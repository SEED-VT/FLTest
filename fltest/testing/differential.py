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
                by_round = {}
                for rnd in range(sample.num_rounds + 1):
                    values = [{int(k): v for k, v in result.history.items()}[rnd].get(metric)
                              for _, result in members]
                    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                           for v in values):
                        ok = False
                        detail = f'missing, nonfinite or invalid {metric} in round {rnd}'
                        break
                    round_ok, round_detail = parity(values, tolerance)
                    by_round[str(rnd)] = values
                    if not round_ok:
                        ok = False
                        detail = f'round {rnd}: {round_detail}'
                        break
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
