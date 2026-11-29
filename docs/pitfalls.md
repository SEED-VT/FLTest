# Pitfall checker

The pitfall checker inspects a config (before or without running it) and flags the common
FL-evaluation mistakes from the project, then recommends concrete counter-experiments.
Code: `fltest/pitfalls/`.

```bash
fltest pitfalls <config.yaml>
```

## Detectors

| Id | Pitfall | Triggers when… | Severity |
|----|---------|----------------|----------|
| `P1_threat_models` | Inadequate threat models | no attacks, or only naive ones (`gaussian`/`label_flip`/`sign_flip`) | high / medium |
| `P2_dataset` | Dataset sensitivities | MNIST-only, or only class-balanced datasets | medium / low |
| `P3_iid_only` | IID-only evaluation | every `data_distribution` is `iid` | high |
| `P3_no_personalized` | No personalized metric | `per_client` not in `metrics` | medium |
| `P3_lm_learning_gap` | Small LM learning signal | a successful clean causal-LM run improves less than its configured minimum over round 0 | medium |
| `P4_misconfig_dp` | Misconfigured DP | `gradient_noise` with `sigma=0` (no privacy) or very large | high / low |
| `P4_misconfig_secagg` | Misconfigured secure aggregation | `secure_aggregation` with no mask, or `mpc_aggregation` with too few `quant_bits`, a `modulus` too small for the summed aggregate, or dropouts it cannot recover from | high / medium |
| `P4_untested_secagg` | SecAgg correctness untested | masking configured with no `secagg_lossless` relation to check that the masks cancel | medium |
| `P4_secagg_vs_robust` | Masking + robust aggregation | `secure_aggregation` combined with `krum`/`trimmed_mean`/`median` — a real server cannot inspect masked updates, so the pair over-states the stack | medium |
| `P5_subtle_leakage` | Subtle privacy leakage | no privacy attack (`membership_inference` or `dlg`) included | medium |
| `P6_user_expertise` | Mismatched defense | only perturbation defenses against non-naive attacks | low |

## Recommendations

The learning-gap detector needs observed metrics. `fltest run` checks successful
causal-LM baselines automatically, writes findings to `extras.pitfalls`, and prints
them below the run matrix without failing the run. Runs containing attacks or
defenses are excluded: they do not establish the clean learning signal. Failed
runs and missing/nonfinite evidence do not produce a small-gap finding.

Defaults use `accuracy` and a minimum absolute improvement of `0.02` (two percentage
points). Configure `lm.learning_gap` with `enabled`, `metric` (`accuracy` or `loss`),
and `min_improvement`. With Finance benchmarks enabled, `finance_benchmark_accuracy`
can check their mean. Accuracy is higher-is-better; loss is lower-is-better, with
the threshold expressed in absolute cross-entropy units. This heuristic is not a
statistical significance test. To check an existing report without retraining:

```bash
fltest pitfalls examples/configs/finance_smoke.yaml --report reports/finance_smoke_run.json
```

The command combines static checks on the supplied config with learning-gap checks
using each saved run's own parameters and round-0/final metrics. It recomputes the
finding instead of trusting previously stored warnings.

For each finding the recommender emits a copy-pasteable YAML fragment, ordered by severity.
Example output:

```
[HIGH  ] IID-only data distribution  (P3_iid_only)
    Only IID is evaluated; ~50% of works do this even though IID is easiest to defend.
    → Sweep data_distribution over ['iid','dirichlet','pathological'].

# IID-only data distribution (high)
data_distribution: [iid, dirichlet, pathological]
```

Merge the fragment and the pitfall clears on the next check (e.g. the list form satisfies
the [fuzzer](fuzzing.md) and exercises non-IID).

## Programmatic use

```python
from fltest.core.config import load_config
from fltest.pitfalls import check_config, recommend

cfg = load_config("my_conf.yaml")
findings = check_config(cfg)
for f in findings:
    print(f.severity, f.pitfall, f.message)
for r in recommend(findings):
    print(r["title"], r["counter_experiment"])
```

Add or tune detectors in `fltest/pitfalls/checker.py` and their counter-experiments in
`fltest/pitfalls/recommender.py`.
