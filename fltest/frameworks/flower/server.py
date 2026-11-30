"""Flower ServerApp + hooked FedAvg strategy.

``HookedFedAvg`` aggregates with FLTest's own ``aggregate_ndarrays`` (the same weighted
mean the reference backend uses) so the two backends differ only in execution machinery,
not aggregation math — tightening cross-framework differential parity. It emits the
server-side lifecycle hooks (``before_round`` → ``after_round``); robust-aggregation
defenses that replace ``ctx.updates_and_weights`` at ``before_aggregate`` therefore take
effect here too.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import random
from typing import Dict, List

from flwr.common import Code, GetPropertiesIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

from fltest.core import ClientSubmission, HookContext, HookRunner
from fltest.core.client_selection import resolve_selected_clients
from fltest.core.config import RunSpec
from fltest.data.models import get_model, model_weight_sum, test
from fltest.data.utils import aggregate_ndarrays
from fltest.frameworks.flower.utils import get_parameters, set_parameters


def fit_config(server_round: int) -> Dict[str, int]:
    """Send the lifecycle round to clients so their hook contexts match the server."""
    return {"server_round": server_round}


class HookedFedAvg(FedAvg):
    def __init__(self, hook_runner: HookRunner, spec: RunSpec, history: Dict, **kwargs):
        initial_parameters = kwargs.get("initial_parameters")
        super().__init__(**kwargs)
        self._hooks = hook_runner
        self._spec = spec
        self._history = history
        self._last_fit_metrics: Dict[str, float] = {}
        self._last_server_metrics: Dict = {}
        self._client_id_by_proxy: Dict[str, int] = {}
        self._selected_clients = ()
        self._global_state = (
            parameters_to_ndarrays(initial_parameters) if initial_parameters is not None else None
        )

    def configure_fit(self, server_round, parameters, client_manager):
        """Run before_round before dispatch, then retain only selected FLTest clients."""
        selected = tuple(range(self._spec.num_clients))
        if self._spec.clients_per_round is not None:
            selected = tuple(sorted(random.Random(self._spec.seed + server_round).sample(
                selected, self._spec.clients_per_round
            )))
        ctx = HookContext(
            cfg=self._spec, framework="flwr", run_name=self._spec.run_name,
            round=server_round, global_state=parameters_to_ndarrays(parameters),
            selected_clients=selected, history=self._history,
        )
        self._hooks.run("before_round", ctx)
        selected = resolve_selected_clients(ctx.selected_clients, self._spec.num_clients)
        self._selected_clients = selected

        configured = super().configure_fit(server_round, parameters, client_manager)
        if self._spec.task == "causal_lm":
            for _, instruction in configured:
                instruction.config["selected_clients"] = json.dumps(selected)
                if self._spec.lm.lr_schedule is not None:
                    from fltest.core.lm_protocol import learning_rate_for_round

                    instruction.config["learning_rate"] = learning_rate_for_round(self._spec, server_round)
        if selected == tuple(range(self._spec.num_clients)) or not configured:
            return configured

        unknown = [proxy for proxy, _ in configured if proxy.cid not in self._client_id_by_proxy]
        if unknown:
            # Flower's driver polls each RPC at one-second intervals. Serial
            # discovery adds that wait for every virtual client in large cohorts.
            with ThreadPoolExecutor(max_workers=min(64, len(unknown))) as executor:
                pending = {
                    executor.submit(proxy.get_properties, GetPropertiesIns({}),
                                    timeout=None, group_id=server_round): proxy for proxy in unknown
                }
                for future in as_completed(pending):
                    proxy = pending[future]
                    response = future.result()
                    client_id = response.properties.get("cid") if response.status.code == Code.OK else None
                    if (
                        not isinstance(client_id, int) or isinstance(client_id, bool)
                        or not 0 <= client_id < self._spec.num_clients
                    ):
                        raise ValueError(
                            "Selective before_round requires every Flower client to report "
                            "a valid partition ID in get_properties"
                        )
                    self._client_id_by_proxy[proxy.cid] = client_id

        by_client_id = {}
        for proxy, fit_ins in configured:
            client_id = self._client_id_by_proxy[proxy.cid]
            if client_id in by_client_id:
                raise ValueError(f"Flower clients report duplicate partition ID {client_id}")
            by_client_id[client_id] = (proxy, fit_ins)

        missing = [cid for cid in selected if cid not in by_client_id]
        if missing:
            raise ValueError(f"Selected Flower clients are unavailable: {missing}")
        return [by_client_id[cid] for cid in selected]

    def aggregate_fit(self, server_round, results, failures):
        successful = [(p, r) for p, r in results if r.status.code == Code.OK]
        if self._spec.task == "causal_lm":
            from fltest.data.causal_lm import manifest_field, validate_causal_parameters

            ids = [r.metrics.get("cid") for _, r in successful]
            if (failures or any(type(cid) is not int for cid in ids)
                    or len(ids) != len(self._selected_clients) or set(ids) != set(self._selected_clients)):
                raise RuntimeError(f"Causal-LM round {server_round} has missing or failed clients")
            # RPC completion order must not choose floating-point summation or tie order.
            successful.sort(key=lambda result: result[1].metrics['cid'])
            for _, response in successful:
                if self._spec.lm.lr_schedule is not None:
                    from fltest.core.lm_protocol import validate_round_learning_rate

                    validate_round_learning_rate(self._spec, server_round, response.metrics.get("learning_rate"))
                if response.num_examples <= 0:
                    raise ValueError("Causal-LM client trained on no examples")
                key = manifest_field(self._spec)
                if response.metrics.get(key) != getattr(self, "_" + key):
                    raise ValueError("LM parameter manifest differs in a client update")
                used = json.loads(response.metrics["trained_sample_ids"])
                if (not isinstance(used, list) or any(type(sid) is not int or sid < 0 for sid in used)
                        or len(set(used)) != response.num_examples or len(used) != response.num_examples):
                    raise ValueError("Invalid causal-LM trained sample IDs")
            self._history.setdefault(server_round, {})["clients"] = [
                dict(response.metrics, num_samples=response.num_examples,
                     trained_sample_ids=json.loads(response.metrics["trained_sample_ids"]))
                for _, response in successful
            ]
        if not successful:
            return None, {}

        updates_and_weights = []
        client_submissions = []
        for _, response in successful:
            client_id = response.metrics.get("cid")
            if not isinstance(client_id, int) or isinstance(client_id, bool):
                # Custom Flower clients may not report FLTest's partition ID. Preserve
                # their existing aggregation behavior without inventing an identity.
                client_id = None
            update = parameters_to_ndarrays(response.parameters)
            if self._spec.task == "causal_lm":
                validate_causal_parameters(update, self._global_state)
                if self._spec.lm.method == "full":
                    # Decoded weights are the owned aggregation inputs. Drop the
                    # wire copy now instead of retaining two full models per client.
                    response.parameters.tensors.clear()
            updates_and_weights.append((update, response.num_examples))
            client_submissions.append(
                ClientSubmission(client_id, tuple(update), response.num_examples)
            )

        ctx = HookContext(
            cfg=self._spec, framework="flwr", run_name=self._spec.run_name, round=server_round,
            updates_and_weights=updates_and_weights,
            client_submissions=tuple(client_submissions), global_state=self._global_state,
            selected_clients=self._selected_clients,
        )
        self._hooks.run("before_aggregate", ctx)
        uw = ctx.updates_and_weights if ctx.updates_and_weights is not None else updates_and_weights

        aggregated = aggregate_ndarrays(uw)
        ctx.new_global_state = aggregated
        self._hooks.run("on_aggregate", ctx)
        aggregated = ctx.new_global_state if ctx.new_global_state is not None else aggregated
        if self._spec.task == "causal_lm":
            validate_causal_parameters(aggregated, self._global_state)
        ctx.new_global_state = aggregated
        self._global_state = aggregated
        self._hooks.run("after_aggregate", ctx)
        self._last_server_metrics = dict(ctx.metrics)

        # Surface client-side hook metrics (e.g. DLG reconstruction) by averaging numerics.
        acc: Dict[str, List[float]] = defaultdict(list)
        for _, r in successful:
            for k, v in r.metrics.items():
                if k != "cid" and isinstance(v, (int, float)):
                    acc[k].append(float(v))
        self._last_fit_metrics = {k: sum(v) / len(v) for k, v in acc.items()}

        return ndarrays_to_parameters(aggregated), dict(self._last_fit_metrics)


def get_server_app(spec: RunSpec, hook_runner: HookRunner, history: Dict, test_loader, state_holder: Dict,
                   initial_params=None) -> ServerApp:
    if initial_params is None:
        init_model = get_model(
            spec.model_name, spec.model_cache_path, channels=spec.channels,
            num_classes=spec.num_classes, deterministic=spec.deterministic,
        )
        initial_params = get_parameters(init_model)
    initial_parameters = ndarrays_to_parameters(initial_params)

    def evaluate_fn(server_round, parameters, config):
        if spec.task == "causal_lm":
            import torch
            from fltest.data.causal_lm import (
                evaluate_causal_model, get_causal_model, save_adapter_checkpoint,
                set_causal_parameters,
            )

            net = get_causal_model(spec)
            ctx = None
            try:
                set_causal_parameters(net, parameters, spec)
                details = {}
                loss, acc = evaluate_causal_model(net, test_loader, spec, details=details)
                state_holder["final_params"] = list(parameters)
                metrics = {"accuracy": acc, "loss": loss, **details["metrics"]}
                strategy = getattr(evaluate_fn, "_strategy", None)
                if server_round > 0:
                    metrics.update(strategy._last_fit_metrics)
                    metrics.update(strategy._last_server_metrics)
                    metrics["zero_shot_gap"] = acc - history[0]["accuracy"]
                    if (spec.dataset == "stackoverflow" or spec.lm.medical is not None
                            or spec.lm.finance_benchmarks is not None):
                        metrics["zero_shot_loss_reduction"] = history[0]["loss"] - loss
                    if spec.lm.finance_benchmarks is not None:
                        for name in ('fpb', 'fiqa', 'tfns', 'finance_benchmark'):
                            key = name + '_accuracy'
                            metrics[name + '_zero_shot_gap'] = metrics[key] - history[0][key]
                ctx = HookContext(
                    cfg=spec, framework="flwr", run_name=spec.run_name, round=server_round,
                    global_state=parameters, model=net, test_data=test_loader,
                    metrics=metrics, history=history,
                )
                hook_runner.run("after_round", ctx)
                history.setdefault(server_round, {}).update(ctx.metrics)
                history[server_round]["predictions"] = details["predictions"]
                if "user_metrics" in details:
                    history[server_round]["heldout_user_metrics"] = details["user_metrics"]
                if "benchmark_predictions" in details:
                    history[server_round]['finance_benchmark_predictions'] = details['benchmark_predictions']
                if server_round == spec.num_rounds:
                    state_holder["checkpoint"] = save_adapter_checkpoint(
                        net, spec, state_holder["data_metadata"]
                    )
                return loss, {"accuracy": acc}
            finally:
                if ctx is not None:
                    ctx.model = None
                del net
                gc.collect()
                if spec.device == "cuda":
                    torch.cuda.empty_cache()
        net = get_model(
            spec.model_name, spec.model_cache_path, channels=spec.channels,
            num_classes=spec.num_classes, deterministic=spec.deterministic,
        ).to(spec.device)
        set_parameters(net, parameters)
        state_holder["final_params"] = list(parameters)  # for driver-side after_simulation hooks
        loss, acc = test(net, test_loader, device=spec.device, loss_fn=spec.loss_fn)

        ctx = HookContext(
            cfg=spec, framework="flwr", run_name=spec.run_name, round=server_round,
            global_state=parameters, model=net, test_data=test_loader, history=history,
        )
        ctx.record(loss=loss, accuracy=acc, gm_weight_sum=model_weight_sum(net))
        # merge client-side fit metrics captured during aggregation of this round
        strat_metrics = getattr(evaluate_fn, "_strategy", None)
        if strat_metrics is not None:
            ctx.metrics.update(strat_metrics._last_fit_metrics)
            ctx.metrics.update(strat_metrics._last_server_metrics)
        hook_runner.run("after_round", ctx)
        if server_round > 0:
            history[server_round] = dict(ctx.metrics)
        return loss, {"accuracy": acc}

    def server_fn(context):
        def round_config(server_round):
            config = fit_config(server_round)
            if spec.task == "causal_lm":
                from fltest.data.causal_lm import manifest_field

                key = manifest_field(spec)
                config[key] = state_holder[key]
            return config

        strategy = HookedFedAvg(
            hook_runner=hook_runner, spec=spec, history=history,
            fraction_fit=1.0, fraction_evaluate=0.0,
            min_fit_clients=spec.num_clients, min_evaluate_clients=0,
            min_available_clients=spec.num_clients,
            evaluate_fn=evaluate_fn, on_fit_config_fn=round_config,
            initial_parameters=initial_parameters,
        )
        if spec.task == "causal_lm":
            from fltest.data.causal_lm import manifest_field

            key = manifest_field(spec)
            setattr(strategy, "_" + key, state_holder[key])
        evaluate_fn._strategy = strategy  # let evaluate read the round's fit metrics
        return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=spec.num_rounds))

    return ServerApp(server_fn=server_fn)
