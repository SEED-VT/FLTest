"""Scheduled optimizer updates and observed clean-baseline learning warnings."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from fltest.core import HookRunner
from fltest.core.config import TestConfig, load_config
from fltest.core.lm_protocol import learning_rate_for_round, validate_round_learning_rate
from fltest.core.orchestrator import Orchestrator, expand_run_specs
from fltest.data.causal_lm import LMCollator, train_causal_model
from fltest.frameworks.base import RunResult
from fltest.pitfalls import check_learning_gap


def protocol_spec(*, schedule=True, gap=None, **overrides):
    opts = dict(precision="fp32", quantization=None, seq_len=16, local_steps=1,
                gradient_checkpointing=False)
    if schedule:
        opts['lr_schedule'] = {'min_lr': .01}
    if gap is not None:
        opts['learning_gap'] = gap
    config = dict(task='causal_lm', dataset='hf:flwrlabs/fingpt-sentiment-train',
                  model_name='hf:example/model', device='cpu', num_clients=2, dataset_partitions=2,
                  num_rounds=3, client_batch_size=2, client_lr=.1, optimizer='SGD', lm=opts,
                  client_resources={'num_cpus': 1, 'num_gpus': 0}, runs=[{'framework': 'flwr'}])
    config.update(overrides)
    return expand_run_specs(TestConfig(**config))[0]


def test_cosine_schedule_endpoints_monotonicity_and_single_round():
    spec = protocol_spec(num_rounds=15)
    rates = [learning_rate_for_round(spec, rnd) for rnd in range(1, 16)]
    assert rates[0] == .1 and rates[-1] == .01
    assert rates[7] == pytest.approx(.055)
    assert all(a > b for a, b in zip(rates, rates[1:]))
    assert learning_rate_for_round(protocol_spec(num_rounds=1), 1) == .1
    assert learning_rate_for_round(protocol_spec(schedule=False), 2) == .1


@pytest.mark.parametrize('rnd', [0, -1, 4, True, 1.5])
def test_schedule_rejects_nontraining_rounds(rnd):
    with pytest.raises(ValueError, match='integer training round'):
        learning_rate_for_round(protocol_spec(), rnd)


@pytest.mark.parametrize('value', [None, True, '0.1', .2, float('nan'), float('inf')])
def test_schedule_rejects_inconsistent_wire_rates(value):
    with pytest.raises(ValueError, match='Scheduled learning rate differs'):
        validate_round_learning_rate(protocol_spec(), 1, value)


@pytest.mark.parametrize('field,value,message', [
    ('lr_schedule', {'min_lr': .2}, 'must not exceed'),
    ('lr_schedule', {'min_lr': -1}, 'greater than or equal'),
    ('lr_schedule', {'min_lr': float('nan')}, 'finite'),
    ('lr_schedule', {'name': 'linear'}, 'cosine_over_rounds'),
    ('learning_gap', {'min_improvement': float('inf')}, 'finite'),
    ('learning_gap', {'min_improvement': 2}, 'fraction'),
    ('learning_gap', {'metric': 'made_up'}, 'accuracy'),
])
def test_training_protocol_config_guards(field, value, message):
    opts = protocol_spec().lm.model_dump()
    opts[field] = value
    with pytest.raises(ValueError, match=message):
        protocol_spec(lm=opts)


def test_protocol_options_affect_identity_but_legacy_defaults_do_not():
    root = Path(__file__).resolve().parents[1]
    for file, expected in [('finance_learning_check.yaml', '48abed612c'),
                           ('medical_smoke.yaml', 'dd6623f137')]:
        spec = expand_run_specs(load_config(root / 'examples/configs' / file))[0]
        assert spec.run_id == expected
        assert 'lr_schedule' not in spec.lm.run_settings()
        assert 'learning_gap' not in spec.lm.run_settings()
    assert protocol_spec().run_id != protocol_spec(schedule=False).run_id
    assert protocol_spec(gap={'enabled': False}).run_id != protocol_spec().run_id


class QuadraticModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.0]))

    def forward(self, **kwargs):
        return SimpleNamespace(loss=(self.weight - .25).square().mean())


def toy_loader(cid=0):
    return DataLoader([
        {'input_ids': [3, 4, 2], 'labels': [-100, 4, 2], 'sample_id': cid * 2 + i}
        for i in range(2)
    ], batch_size=2, collate_fn=LMCollator(2))


def test_actual_optimizer_uses_the_scheduled_rate_without_mutating_the_spec():
    spec, model = protocol_spec(), QuadraticModel()
    expected = 0.0
    for rnd, rate in enumerate((.1, .055, .01), 1):
        details = {}
        loss, count = train_causal_model(model, toy_loader(), spec, rnd, 0, details)
        expected -= rate * 2 * (expected - .25)
        assert model.weight.item() == pytest.approx(expected, abs=1e-7)
        assert count == 2 and np.isfinite(loss)
        assert details['trained_sample_ids'] == [0, 1]
    assert spec.client_lr == .1


def test_schedule_crosses_the_flower_server_client_and_aggregation_contract(monkeypatch):
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
    from fltest.frameworks.flower.client import FlowerClient
    from fltest.frameworks.flower.server import HookedFedAvg

    monkeypatch.setattr('fltest.data.causal_lm.get_causal_model', lambda spec: QuadraticModel())
    monkeypatch.setattr('fltest.data.causal_lm.causal_manifest', lambda model, spec: 'toy')
    monkeypatch.setattr('fltest.data.causal_lm.causal_parameters',
                        lambda model, spec: [model.weight.detach().numpy().copy()])
    def restore(model, parameters, spec):
        with torch.no_grad():
            model.weight.copy_(torch.from_numpy(parameters[0]))
    monkeypatch.setattr('fltest.data.causal_lm.set_causal_parameters', restore)
    spec = protocol_spec()
    clients = [FlowerClient(toy_loader(cid), spec, cid, HookRunner()).to_client() for cid in range(2)]
    proxies = [SimpleNamespace(cid=str(cid)) for cid in range(2)]
    class Manager:
        def num_available(self):
            return 2
        def sample(self, num_clients, min_num_clients):
            return proxies
    parameters = ndarrays_to_parameters([np.array([0.0], dtype=np.float32)])
    history = {}
    strategy = HookedFedAvg(HookRunner(), spec, history, initial_parameters=parameters,
                            min_fit_clients=2, min_available_clients=2,
                            on_fit_config_fn=lambda rnd: {'server_round': rnd, 'adapter_manifest': 'toy'})
    strategy._adapter_manifest = 'toy'
    expected = 0.0
    for rnd, rate in enumerate((.1, .055, .01), 1):
        instructions = strategy.configure_fit(rnd, parameters, Manager())
        responses = [(proxy, clients[int(proxy.cid)].fit(ins)) for proxy, ins in instructions]
        assert all(ins.config['learning_rate'] == pytest.approx(rate) for _, ins in instructions)
        if rnd == 2:
            actual = responses[0][1].metrics['learning_rate']
            responses[0][1].metrics['learning_rate'] = .1
            with pytest.raises(ValueError, match='Scheduled learning rate differs'):
                strategy.aggregate_fit(rnd, responses, [])
            responses[0][1].metrics['learning_rate'] = actual
        parameters, metrics = strategy.aggregate_fit(rnd, responses, [])
        expected -= rate * 2 * (expected - .25)
        np.testing.assert_allclose(parameters_to_ndarrays(parameters)[0], [expected], atol=1e-7)
        assert metrics['learning_rate'] == pytest.approx(rate)
        assert all(c['learning_rate'] == pytest.approx(rate) for c in history[rnd]['clients'])


def result_dict(*, spec=None, baseline=.4, final=.41, metric='accuracy'):
    spec = spec or protocol_spec()
    return RunResult(run_id=spec.run_id, run_name='clean', framework='flwr', params=spec.summary(),
                     history={0: {metric: baseline}}, final={metric: final}).to_dict()


@pytest.mark.parametrize('metric,baseline,final,warns', [
    ('accuracy', .4, .4, True), ('accuracy', .4, .3, True),
    ('accuracy', .4, .41, True), ('accuracy', .4, .5, False),
    ('loss', 2., 1.99, True), ('loss', 2., 1.9, False), ('loss', 2., 2.1, True),
])
def test_learning_gap_direction_and_findings(metric, baseline, final, warns):
    spec = protocol_spec(gap={'metric': metric})
    findings = check_learning_gap(result_dict(spec=spec, metric=metric, baseline=baseline, final=final))
    assert bool(findings) == warns
    if warns:
        assert findings[0].pitfall == 'P3_lm_learning_gap'
        expected = final - baseline if metric == 'accuracy' else baseline - final
        assert findings[0].evidence['improvement'] == pytest.approx(expected)


def test_learning_gap_applies_only_to_successful_clean_lm_runs_with_evidence():
    for overrides in ({'status': 'failed'}, {'history': {}}, {'final': {'accuracy': float('nan')}}):
        result = result_dict()
        result.update(overrides)
        assert not check_learning_gap(result)
    for field, value in [('task', 'classification'), ('attacks', [{'name': 'sign_flip'}]),
                         ('defenses', [{'name': 'norm_clip'}])]:
        result = result_dict()
        result['params'][field] = value
        assert not check_learning_gap(result)
    assert not check_learning_gap(result_dict(spec=protocol_spec(gap={'enabled': False})))
    boundary = protocol_spec(gap={'min_improvement': .125})
    assert not check_learning_gap(result_dict(spec=boundary, baseline=.25, final=.375))


def test_orchestrator_persists_warnings_and_the_cli_prints_them(monkeypatch, capsys):
    from fltest.testing.report import print_run_matrix

    spec = protocol_spec()
    run = RunResult(run_id=spec.run_id, run_name='clean', framework='flwr',
                    history={0: {'accuracy': .4}}, final={'accuracy': .41})
    monkeypatch.setattr('fltest.core.orchestrator.prepare_data', lambda spec: {})
    monkeypatch.setattr('fltest.core.orchestrator.get_adapter', lambda framework: SimpleNamespace(
        run_simulation=lambda *args: run))
    observed = Orchestrator(verbose=False).run_spec(spec)
    assert observed.status == 'success'
    assert observed.extras['pitfalls'][0]['evidence']['baseline'] == .4
    print_run_matrix('observed', [observed])
    assert '[MEDIUM] P3_lm_learning_gap' in capsys.readouterr().out


def test_pitfalls_command_rechecks_saved_reports(tmp_path):
    from click.testing import CliRunner
    from fltest.cli import cli

    root = Path(__file__).resolve().parents[1]
    report = tmp_path / 'run.json'
    report.write_text(json.dumps({'runs': [result_dict()]}))
    result = CliRunner().invoke(cli, ['pitfalls', str(root / 'examples/configs/finance_smoke.yaml'),
                                     '--report', str(report)])
    assert result.exit_code == 0, result.output
    assert 'P3_lm_learning_gap' in result.output and 'baseline=0.4' in result.output
    report.write_text('{"runs": "bad"}')
    result = CliRunner().invoke(cli, ['pitfalls', str(root / 'examples/configs/finance_smoke.yaml'),
                                     '--report', str(report)])
    assert result.exit_code != 0 and 'runs list' in result.output


def test_report_does_not_round_small_scheduled_rates_to_zero(capsys):
    from fltest.testing.report import print_run_matrix

    spec = protocol_spec()
    run = RunResult(run_id=spec.run_id, run_name='clean', framework='flwr',
                    params=spec.summary(), final={'accuracy': .4, 'learning_rate': 1e-6})
    print_run_matrix('scheduled', [run])
    output = capsys.readouterr().out
    assert '1.00e-06' in output
