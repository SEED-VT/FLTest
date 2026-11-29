"""Sequential causal-LM oracle, without Flower or Ray execution machinery."""

from collections import defaultdict
import gc
import random
import socket

import torch

from fltest.core import ClientSubmission, HookContext
from fltest.core.client_selection import resolve_selected_clients
from fltest.core.lm_protocol import learning_rate_for_round
from fltest.core.wiring import build_hook_runner
from fltest.data.causal_lm import (
    causal_manifest, causal_parameter_digest, causal_parameters, evaluate_causal_model, get_causal_model,
    manifest_field, save_adapter_checkpoint, set_causal_parameters, train_causal_model,
    validate_causal_parameters,
)
from fltest.data.utils import aggregate_ndarrays, seed_everything
from fltest.frameworks.base import RunResult


def _empty_cache(spec):
    gc.collect()
    if spec.device == 'cuda':
        torch.cuda.empty_cache()


def _fit_client(spec, loader, parameters, manifest, selected, rnd, cid):
    # Flower reconstructs client hooks per RPC; keep that lifecycle here as well.
    runner = build_hook_runner(spec)
    model = get_causal_model(spec)
    after = None
    try:
        key = manifest_field(spec)
        if causal_manifest(model, spec) != manifest:
            raise ValueError('LM parameter manifest differs between driver and client')
        set_causal_parameters(model, parameters, spec)
        before = HookContext(cfg=spec, framework='reference', run_name=spec.run_name,
                             round=rnd, client_id=cid, client_data=loader,
                             global_state=parameters, selected_clients=selected)
        runner.run('before_client_train', before)
        training_loader = before.client_data if before.client_data is not None else loader
        if spec.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        details = {}
        loss, count = train_causal_model(model, training_loader, spec, rnd, cid, details)
        update = causal_parameters(model, spec)
        after = HookContext(cfg=spec, framework='reference', run_name=spec.run_name,
                            round=rnd, client_id=cid, client_update=update, num_samples=count,
                            global_state=parameters, model=model, selected_clients=selected)
        runner.run('after_client_train', after)
        metrics = {
            'cid': cid, 'train_loss': loss, key: manifest, 'local_steps': spec.lm.local_steps,
            'host': socket.gethostname(), 'trained_sample_ids': details['trained_sample_ids'],
            'poisoned_samples': len(details['poisoned_sample_ids']),
            'peak_memory_mib': torch.cuda.max_memory_reserved() / 1024**2 if spec.device == 'cuda' else 0.,
        }
        for values in (before.metrics, after.metrics):
            metrics.update({k: float(v) for k, v in values.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)})
        if spec.lm.lr_schedule is not None:
            metrics['learning_rate'] = learning_rate_for_round(spec, rnd)
        if spec.lm.micro_batch_size is not None:
            metrics.update(micro_batch_size=spec.lm.micro_batch_size,
                           grad_accum_steps=spec.lm.grad_accum_steps,
                           effective_batch_size=spec.client_batch_size)
        if spec.dataset == 'stackoverflow':
            metrics['user_id'] = loader.dataset[0]['user_id']
        ids = metrics['trained_sample_ids']
        if (type(metrics['cid']) is not int or metrics['cid'] != cid or metrics[key] != manifest
                or not isinstance(ids, list) or any(type(sid) is not int or sid < 0 for sid in ids)
                or count <= 0 or len(ids) != len(set(ids)) or len(ids) != count):
            raise ValueError('Invalid causal-LM client identity, manifest or trained sample IDs')
        update = after.client_update if after.client_update is not None else update
        validate_causal_parameters(update, parameters)
        return update, count, dict(metrics, num_samples=count)
    finally:
        if after is not None:
            after.model = None
        del model
        _empty_cache(spec)


def _evaluate(spec, loader, parameters, manifest, rnd, history, runner, extra_metrics, metadata):
    model = get_causal_model(spec)
    ctx = None
    try:
        if causal_manifest(model, spec) != manifest:
            raise ValueError('LM evaluation parameter manifest differs from initialization')
        set_causal_parameters(model, parameters, spec)
        details = {}
        loss, accuracy = evaluate_causal_model(model, loader, spec, details)
        metrics = {'accuracy': accuracy, 'loss': loss, **details['metrics']}
        if rnd:
            metrics.update(extra_metrics)
            metrics['zero_shot_gap'] = accuracy - history[0]['accuracy']
            if (spec.dataset == 'stackoverflow' or spec.lm.medical is not None
                    or spec.lm.finance_benchmarks is not None):
                metrics['zero_shot_loss_reduction'] = history[0]['loss'] - loss
            if spec.lm.finance_benchmarks is not None:
                for name in ('fpb', 'fiqa', 'tfns', 'finance_benchmark'):
                    metrics[name + '_zero_shot_gap'] = metrics[name + '_accuracy'] - history[0][name + '_accuracy']
        ctx = HookContext(cfg=spec, framework='reference', run_name=spec.run_name, round=rnd,
                          global_state=parameters, model=model, test_data=loader,
                          metrics=metrics, history=history)
        runner.run('after_round', ctx)
        history.setdefault(rnd, {}).update(ctx.metrics)
        history[rnd]['predictions'] = details['predictions']
        if 'user_metrics' in details:
            history[rnd]['heldout_user_metrics'] = details['user_metrics']
        if 'benchmark_predictions' in details:
            history[rnd]['finance_benchmark_predictions'] = details['benchmark_predictions']
        if rnd == spec.num_rounds:
            return save_adapter_checkpoint(model, spec, metadata)
    finally:
        if ctx is not None:
            ctx.model = None
        del model
        _empty_cache(spec)


def run_causal_simulation(spec, data, runner):
    seed_everything(spec.seed)
    history = {}
    loaders, test_loader = dict(data['c2loader']), data['test_loader']
    metadata = data.get('metadata', {})
    model = get_causal_model(spec)
    try:
        parameters, manifest = causal_parameters(model, spec), causal_manifest(model, spec)
    finally:
        del model
        _empty_cache(spec)
    runner.run('before_simulation', HookContext(
        cfg=spec, framework='reference', run_name=spec.run_name, dist_dict=loaders,
        test_data=test_loader, history=history, global_state=parameters,
    ))
    ctx_data = HookContext(cfg=spec, framework='reference', run_name=spec.run_name,
                           dist_dict=loaders, test_data=test_loader, history=history)
    runner.run('on_data_distribute', ctx_data)
    loaders = ctx_data.dist_dict if ctx_data.dist_dict is not None else loaders
    initial_digest = causal_parameter_digest(parameters)
    _evaluate(spec, test_loader, parameters, manifest, 0, history, runner, {}, metadata)
    for rnd in range(1, spec.num_rounds + 1):
        selected = tuple(range(spec.num_clients))
        if spec.clients_per_round is not None:
            selected = tuple(sorted(random.Random(spec.seed + rnd).sample(selected, spec.clients_per_round)))
        ctx = HookContext(cfg=spec, framework='reference', run_name=spec.run_name, round=rnd,
                          global_state=parameters, selected_clients=selected, history=history)
        runner.run('before_round', ctx)
        selected = resolve_selected_clients(ctx.selected_clients, spec.num_clients)
        if any(cid not in loaders for cid in selected):
            raise ValueError('Selected causal-LM client data is unavailable')
        responses = [_fit_client(spec, loaders[cid], parameters, manifest, selected, rnd, cid) for cid in selected]
        responses.sort(key=lambda response: response[2]['cid'])
        history.setdefault(rnd, {})['clients'] = [metrics for _, _, metrics in responses]
        submissions = tuple(ClientSubmission(metrics['cid'], tuple(update), count)
                            for update, count, metrics in responses)
        ctx = HookContext(cfg=spec, framework='reference', run_name=spec.run_name, round=rnd,
                          updates_and_weights=[(update, count) for update, count, _ in responses],
                          client_submissions=submissions, global_state=parameters,
                          selected_clients=selected, history=history)
        runner.run('before_aggregate', ctx)
        updates = ctx.updates_and_weights if ctx.updates_and_weights is not None else [(u, n) for u, n, _ in responses]
        aggregated = aggregate_ndarrays(updates)
        ctx.new_global_state = aggregated
        runner.run('on_aggregate', ctx)
        aggregated = ctx.new_global_state if ctx.new_global_state is not None else aggregated
        validate_causal_parameters(aggregated, parameters)
        parameters = aggregated
        ctx.new_global_state = parameters
        runner.run('after_aggregate', ctx)
        numerics = defaultdict(list)
        for _, _, metrics in responses:
            for key, value in metrics.items():
                if key not in ('cid', 'num_samples') and isinstance(value, (int, float)):
                    numerics[key].append(float(value))
        extra = {key: sum(values) / len(values) for key, values in numerics.items()}
        extra.update(ctx.metrics)
        # Release submissions before evaluation, especially for full-model runs.
        del responses, submissions, updates, ctx
        checkpoint = _evaluate(spec, test_loader, parameters, manifest, rnd, history, runner, extra, metadata)
    if set(history) != set(range(spec.num_rounds + 1)):
        raise RuntimeError('Causal-LM run ended without evaluation of every round')
    final = HookContext(cfg=spec, framework='reference', run_name=spec.run_name,
                        global_state=parameters, test_data=test_loader, history=history,
                        metrics=dict(history[spec.num_rounds]), final_accuracy=history[spec.num_rounds]['accuracy'])
    runner.run('after_simulation', final)
    extras = dict(final.extras)
    extras.update(data=metadata, checkpoint=checkpoint, execution={'mode': 'sequential', 'host': socket.gethostname()})
    extras[manifest_field(spec)] = manifest
    extras['initial_parameters_sha256'] = initial_digest
    return RunResult(run_id=spec.run_id, run_name=spec.run_name, framework='reference',
                     history=history, final=dict(final.metrics), extras=extras)
