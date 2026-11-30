"""Differential testing for FL frameworks and PPFL techniques (slide 21).

Two modes:

* **cross_framework** — runs that differ *only* by framework should reach the same final
  metric within tolerance. Surfaces framework-implementation divergences (the kind that
  found the AppFL CUDA-on-CPU bug).
* **determinism** — running the same spec twice must give identical results. Surfaces
  hidden nondeterminism / state leakage.
"""

from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from fltest.core.config import RunSpec, TestConfig
from fltest.core.orchestrator import Orchestrator, RunMatrix
from fltest.frameworks.base import RunResult
from fltest.testing.report import TestOutcome
from fltest.testing.rules import parity

# Spec fields that define the *logical* experiment (everything but the backend identity).
_LOGICAL_FIELDS = (
    "dataset", "data_distribution", "dirichlet_alpha", "classes_per_partition",
    "model_name", "num_clients", "num_rounds", "client_epochs", "client_lr",
    "client_batch_size", "optimizer", "seed",
)


def logical_key(spec: RunSpec) -> str:
    payload: Dict[str, Any] = {f: getattr(spec, f) for f in _LOGICAL_FIELDS}
    payload["attacks"] = [(a.name, a.params, a.target_clients) for a in spec.attacks]
    payload["defenses"] = [(d.name, d.params) for d in spec.defenses]
    if spec.task == 'causal_lm':
        lm = spec.lm.run_settings()
        lm.pop('checkpoint_dir', None)  # artifact destinations do not change training
        payload.update(task=spec.task, lm=lm, tokenizer=spec.tokenizer_id(),
                       clients_per_round=spec.clients_per_round,
                       client_resources=spec.client_resources.model_dump(), device=spec.device,
                       deterministic=spec.deterministic, dataset_partitions=spec.dataset_partitions,
                       server_batch_size=spec.server_batch_size, max_test_data_size=spec.max_test_data_size,
                       loss_fn=spec.loss_fn)
    return json.dumps(payload, sort_keys=True, default=str)


def _lm_execution_signature(result, rounds):
    history = {int(key): value for key, value in result.history.items()}
    if set(history) != set(range(rounds + 1)):
        raise ValueError('missing round-0 or trained-round evaluation')
    signature = []
    for rnd in range(1, rounds + 1):
        clients = history[rnd].get('clients')
        if not isinstance(clients, list) or not clients:
            raise ValueError(f'missing client evidence in round {rnd}')
        ids = [client.get('cid') for client in clients]
        if any(type(cid) is not int for cid in ids) or len(ids) != len(set(ids)):
            raise ValueError(f'invalid client identities in round {rnd}')
        records = []
        for client in sorted(clients, key=lambda value: value['cid']):
            samples = client.get('trained_sample_ids')
            if (not isinstance(samples, list) or not samples
                    or any(type(sid) is not int or sid < 0 for sid in samples)
                    or len(samples) != len(set(samples)) or len(samples) != client.get('num_samples')):
                raise ValueError(f'invalid trained-record evidence in round {rnd}')
            records.append({**{key: client[key] for key in (
                'cid', 'num_samples', 'poisoned_samples', 'user_id', 'learning_rate',
            ) if key in client}, 'trained_sample_ids': sorted(samples)})
        signature.append(records)
    return signature


def _lm_evidence_error(members):
    first_spec, first = members[0]
    key = 'parameter_manifest' if first_spec.lm.method == 'full' else 'adapter_manifest'
    for _, result in members:
        if ('data' not in result.extras or not result.extras.get(key)
                or not result.extras.get('initial_parameters_sha256')):
            return 'missing LM data provenance, parameter manifest or initialization digest'
    baseline = json.loads(json.dumps(first.extras['data'], default=str))
    for spec, result in members[1:]:
        if json.loads(json.dumps(result.extras['data'], default=str)) != baseline:
            return 'LM data provenance differs between backends'
        if result.extras[key] != first.extras[key]:
            return 'LM parameter manifests differ between backends'
        if result.extras['initial_parameters_sha256'] != first.extras['initial_parameters_sha256']:
            return 'LM initial parameter values differ between backends'
    try:
        signatures = [_lm_execution_signature(result, spec.num_rounds) for spec, result in members]
    except (ValueError, TypeError, KeyError) as exc:
        return f'invalid LM execution evidence: {exc}'
    if any(signature != signatures[0] for signature in signatures[1:]):
        return 'LM selected clients, trained records, sample weights or poisoning/schedule evidence differs'
    return None


def _lm_round_metrics(members, metric, tolerance):
    histories = [{int(key): value for key, value in result.history.items()} for _, result in members]
    evidence = {}
    for rnd in range(members[0][0].num_rounds + 1):
        values = [history[rnd].get(metric) for history in histories]
        if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in values):
            return False, f'missing, nonfinite or invalid {metric} in round {rnd}', evidence
        evidence[str(rnd)] = values
        ok, detail = parity(values, tolerance)
        if not ok:
            return False, f'round {rnd}: {detail}', evidence
    return True, 'all rounds agree', evidence


def _lm_checkpoint_evidence(spec, first, second, tolerance):
    """Compare saved tensors, bounding temporary comparison arrays for full models."""
    import numpy as np
    from safetensors import safe_open

    paths = [Path(result.extras['checkpoint']).resolve() for result in (first, second)]
    if paths[0] == paths[1]:
        raise ValueError('repeat runs must retain distinct checkpoint directories')
    filename = 'model.safetensors' if spec.lm.method == 'full' else 'adapter_model.safetensors'
    maximum, count = 0., 0
    with safe_open(str(paths[0] / filename), framework='numpy') as a, \
            safe_open(str(paths[1] / filename), framework='numpy') as b:
        if not list(a.keys()) or set(a.keys()) != set(b.keys()):
            raise ValueError('checkpoint tensor names differ or are empty')
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f'checkpoint shape or dtype differs: {key}')
            x, y = x.reshape(-1), y.reshape(-1)
            for start in range(0, len(x), 65536):
                left, right = x[start:start + 65536], y[start:start + 65536]
                if not np.isfinite(left).all() or not np.isfinite(right).all():
                    raise ValueError(f'nonfinite checkpoint tensor: {key}')
                if len(left):
                    maximum = max(maximum, float(np.max(np.abs(left.astype('float64') - right))))
            count += 1
    return maximum <= tolerance, {'tensor_count': count, 'max_abs_delta': maximum}


def compare_lm_repeats(spec, first, second, metric='accuracy', eps=1e-4):
    """Audit two completed attempts without running training again."""
    if not math.isfinite(eps) or eps < 0:
        raise ValueError('repeatability tolerance must be finite and nonnegative')
    label = f'{spec.run_name} [{spec.framework}] {spec.dataset} c{spec.num_clients} r{spec.num_rounds}'
    def outcome(status, detail, evidence=None):
        return TestOutcome('differential', label, status, detail, evidence or {})
    if first.status != 'success' or second.status != 'success':
        return outcome('FAIL', 'a repeat run errored')
    members = [(spec, first), (spec, second)]
    error = _lm_evidence_error(members)
    if error:
        return outcome('FAIL', error)
    values = [result.final.get(metric) for _, result in members]
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in values):
        return outcome('FAIL', f'missing, nonfinite or invalid final {metric}')
    ok, detail = parity(values, eps)
    if not ok:
        return outcome('FAIL', f'final {metric}: {detail}')
    ok, detail, rounds = _lm_round_metrics(members, metric, eps)
    evidence = {'final': values, 'rounds': rounds, 'tolerance': eps}
    if not ok:
        return outcome('FAIL', detail, evidence)
    keys = ['predictions']
    if spec.dataset == 'stackoverflow':
        keys.append('heldout_user_metrics')
    if spec.lm.finance_benchmarks is not None:
        keys.append('finance_benchmark_predictions')
    histories = [{int(k): v for k, v in result.history.items()} for _, result in members]
    for rnd in range(spec.num_rounds + 1):
        for key in keys:
            if any(key not in history[rnd] for history in histories):
                return outcome('FAIL', f'missing {key} in round {rnd}', evidence)
            if histories[0][rnd][key] != histories[1][rnd][key]:
                return outcome('FAIL', f'{key} differs in round {rnd}', evidence)
    try:
        from safetensors import SafetensorError
        ok, checkpoint = _lm_checkpoint_evidence(spec, first, second, eps)
    except (OSError, ValueError, TypeError, KeyError, SafetensorError) as exc:
        return outcome('FAIL', f'invalid checkpoint evidence: {exc}', evidence)
    evidence['checkpoint'] = checkpoint
    return outcome('PASS' if ok else 'FAIL',
                   f'all rounds and predictions agree; checkpoint max|Δ|={checkpoint["max_abs_delta"]:.2e} (eps={eps})',
                   evidence)


@dataclass
class DifferentialReport:
    mode: str
    metric: str
    tolerance: float
    outcomes: List[TestOutcome] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(o.status != "FAIL" for o in self.outcomes)


class DifferentialTester:
    def __init__(self, orchestrator: Optional[Orchestrator] = None):
        self.orchestrator = orchestrator or Orchestrator()

    def cross_framework(self, matrix: RunMatrix, metric: str = "accuracy", tolerance: float = 0.05) -> DifferentialReport:
        report = DifferentialReport(mode="cross_framework", metric=metric, tolerance=tolerance)

        groups: Dict[str, List[tuple]] = {}
        for spec, result in zip(matrix.specs, matrix.results):
            groups.setdefault(logical_key(spec), []).append((spec, result))

        for key, members in groups.items():
            frameworks = [s.framework for s, _ in members]
            sample = members[0][0]
            label = f"{sample.dataset}/{sample.data_distribution} {sample.model_name} " \
                    f"c{sample.num_clients} r{sample.num_rounds} :: {frameworks}"
            if len(members) < 2:
                report.outcomes.append(TestOutcome(
                    "differential", label, "SKIP", "need >=2 frameworks on the same config"))
                continue
            failed = [r for _, r in members if r.status != "success"]
            if failed:
                report.outcomes.append(TestOutcome(
                    "differential", label, "FAIL",
                    f"{len(failed)} run(s) errored: {[r.framework for r in failed]}"))
                continue
            if sample.task == 'causal_lm':
                backends = {'flwr' if name == 'flower' else name for name in frameworks}
                if len(backends) < 2:
                    report.outcomes.append(TestOutcome(
                        'differential', label, 'SKIP', 'need >=2 distinct backends, not repeated aliases'))
                    continue
                error = _lm_evidence_error(members)
                if error:
                    report.outcomes.append(TestOutcome('differential', label, 'FAIL', error))
                    continue
            vals = [r.final.get(metric) for _, r in members]
            if any(v is None for v in vals):
                report.outcomes.append(TestOutcome(
                    "differential", label, "FAIL" if sample.task == 'causal_lm' else "SKIP",
                    f"metric '{metric}' missing in some runs"))
                continue
            if sample.task == 'causal_lm' and any(
                isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) for value in vals
            ):
                report.outcomes.append(TestOutcome('differential', label, 'FAIL', f'nonfinite or invalid {metric}'))
                continue
            ok, detail = parity(vals, tolerance)
            evidence = {"frameworks": frameworks, metric: [round(v, 4) for v in vals]}
            if sample.task == 'causal_lm':
                round_ok, round_detail, by_round = _lm_round_metrics(members, metric, tolerance)
                if not round_ok:
                    ok, detail = False, round_detail
                evidence['rounds'] = by_round
            report.outcomes.append(TestOutcome(
                "differential", label, "PASS" if ok else "FAIL", detail,
                evidence=evidence))
        return report

    def determinism(self, config: TestConfig, metric: str = "accuracy", eps: float = 1e-4) -> DifferentialReport:
        from fltest.core.orchestrator import expand_run_specs

        report = DifferentialReport(mode="determinism", metric=metric, tolerance=eps)
        for spec in expand_run_specs(config):
            r1 = self.orchestrator.run_spec(spec)
            r2 = self.orchestrator.run_spec(spec)
            if spec.task == 'causal_lm':
                report.outcomes.append(compare_lm_repeats(spec, r1, r2, metric, eps))
                continue
            label = f"{spec.run_name} [{spec.framework}] {spec.dataset} c{spec.num_clients} r{spec.num_rounds}"
            if r1.status != "success" or r2.status != "success":
                report.outcomes.append(TestOutcome("differential", label, "FAIL", "a repeat run errored"))
                continue
            v1, v2 = r1.final.get(metric), r2.final.get(metric)
            if v1 is None or v2 is None:
                report.outcomes.append(TestOutcome("differential", label, "SKIP", f"metric '{metric}' missing"))
                continue
            ok = abs(v1 - v2) <= eps
            report.outcomes.append(TestOutcome(
                "differential", label, "PASS" if ok else "FAIL",
                f"run1={v1:.6f} run2={v2:.6f} |Δ|={abs(v1 - v2):.2e} (eps={eps})"))
        return report
