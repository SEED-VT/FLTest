# Finance causal-LM runs

Install the optional language-model dependencies in the same environment on every
Ray node. The `lm` extra adds Transformers, PEFT, Accelerate, SentencePiece, and Linux bitsandbytes.

```bash
pip install -e ".[lm,dev]"
```

`examples/configs/finance_smoke.yaml` runs two clients for two rounds with
`HuggingFaceTB/SmolLM2-135M-Instruct`, 4-bit NF4 loading, FP16 computation, and LoRA.
Each round performs two local optimizer steps with batches of two examples. It uses
up to 32 training examples per client and 16 held-out evaluation examples.
`finance_learning_check.yaml` increases training to five rounds of ten local steps,
using the same holdout seed and pinned model and dataset revisions.
`finance_mistral_memory_check.yaml` runs one Mistral-7B client for one optimizer
step at batch size 16 with a sequence limit of 512 and four evaluation examples.
`finance_mistral_smoke.yaml` tests two Mistral clients for two rounds on the GPU
cluster. `finance_mistral_round_timing.yaml` times one round with ten sampled clients
from fifty IID partitions, each taking ten local steps with batches of sixteen.

For the two-node SPHERE reservation, start Ray on `a` and `b` from identical FLTest
environments. Each machine needs an installed copy of this branch at the same absolute
path and access to the specified Hugging Face model revision. Set `HF_HOME` and the
config's cache directories on storage with enough free space before larger runs.
Select a writable directory on each machine for Ray's temporary files.

```bash
# On a, using its dedicated experiment LAN address
ray start --head --node-ip-address=10.0.1.1 --port=6379 \
  --num-cpus=24 --num-gpus=1 --include-dashboard=false \
  --object-store-memory=4000000000 --disable-usage-stats

# On b
ray start --address=10.0.1.1:6379 --node-ip-address=10.0.1.2 \
  --num-cpus=24 --num-gpus=1 --object-store-memory=4000000000 \
  --disable-usage-stats

# On a
export FLTEST_RAY_ADDRESS=10.0.1.1:6379
fltest run examples/configs/finance_smoke.yaml
```

`task: causal_lm` selects the Finance implementation for `framework: flwr`.
`lm` holds precision, quantization, LoRA rank and alpha, sequence length, local steps,
gradient checkpointing, holdout fraction, and checkpoint directory. For a CPU FP32
development run, set `device: cpu`, `lm.precision: fp32`, `lm.quantization: null`,
`total_gpus: 0`, and `client_resources.num_gpus: 0`.

The loader groups inputs by Unicode-normalized, case-folded text with whitespace
collapsed, then hashes the group with the run seed to choose the holdout. Every copy
of an input stays on the same side of the split, including conflicting labels.
The remaining examples are shuffled and divided into balanced IID shards.
The original nine Finance sentiment labels are retained. The prompt uses the model's
chat template with an explicit request to reply using only the sentiment label.
Only response and EOS tokens contribute to training and held-out loss.
Long prompts are truncated from the left to keep the complete response in the sequence.

`clients_per_round` samples stable partition IDs from a seed and round number.
`client_resources` specifies the CPU and GPU share per worker. The server waits for
all selected clients and rejects incomplete rounds or incompatible adapter tensors.
FedAvg weights each update by the number of distinct examples that client used in
its local steps. Model discovery never allocates a client model.

The JSON report includes round 0 and every trained round. `accuracy` is the fraction
of greedy generated sentiment labels matching the target. A bare label or an explicit
first-sentence assertion such as "The sentiment of this tweet is negative." is accepted.
Ambiguous text and unrelated quoted labels receive no predicted label. `exact_match`
retains the strict score for the entire normalized response. `label_parse_rate` records
the fraction with a recognized label, and each round includes raw responses and targets.
`loss` is mean response cross-entropy, weighted by supervised token count.
`train_loss` records client training loss. `zero_shot_gap` is trained accuracy minus
round-0 accuracy. The small holdout is intended for pipeline verification.
LM runs require `loss_fn: CrossEntropyLoss` and `client_epochs: 1`; the number of
local optimizer steps is controlled by `lm.local_steps`.

## Round learning rates and learning signal

For FPB, FIQA and TFNS evaluation, opt into `lm.finance_benchmarks` as described in
the [Finance benchmark guide](finance-benchmarks.md). Their metrics supplement the
FinGPT holdout, and benchmark-overlapping training records are excluded explicitly.

`client_lr` remains constant unless `lm.lr_schedule` is set. The optional
`cosine_over_rounds` schedule uses `client_lr` as its maximum and `min_lr` as its
minimum. Round 1 uses the maximum; the last training round uses the minimum, with
cosine interpolation between them. A one-round run uses the maximum. Each client's
local optimizer steps within a round use that round's rate. Micro-batching does not
change the schedule. The server sends the rate, clients validate and report it,
and aggregation rejects inconsistent rates. Reports retain client and round
`learning_rate` values. Existing configuration identities stay unchanged when the
new settings are omitted or retain their defaults.

```yaml
client_lr: 5.0e-5
lm:
  lr_schedule: {name: cosine_over_rounds, min_lr: 1.0e-6}
  learning_gap: {metric: accuracy, min_improvement: 0.02}
```

Merge these fields into the existing `lm` block. `min_lr` must be finite,
nonnegative, and no greater than `client_lr`. `finance_schedule_smoke.yaml` tests
three rounds at `5e-5`, `2.55e-5`, and `1e-6` with SmolLM2-135M-Instruct.

Successful clean LM runs automatically compare final accuracy with round 0 and
warn when the absolute gain is below two percentage points. Findings appear in
`extras.pitfalls` and terminal output; they do not mark training as failed. Set
`lm.learning_gap.metric: loss` to check an absolute response/next-token loss
reduction, adjust `min_improvement` for the evaluation, or set `enabled: false` to
disable this check. With Finance benchmarks enabled, `metric: finance_benchmark_accuracy`
checks their unweighted mean instead. Runs with attacks or defenses are excluded. Medical accuracy
uses PubMedQA while its loss uses held-out flashcards. See the
[pitfall guide](pitfalls.md) for rechecking saved reports. A short smoke run and
this heuristic cannot establish benchmark quality or statistical significance.

The report also records model, tokenizer, and dataset revisions, the dataset fingerprint,
holdout group digest, selected client IDs, hosts, sample counts, and GPU memory figures.
`extras.checkpoint` points to an adapter plus tokenizer and run metadata. The final
directory appears atomically after saving succeeds, with a unique name for each attempt.
An LM run that fails writes its error to the report and exits with a nonzero status.

Run `ray stop` on both nodes after the experiment finishes. Stop background Ray
processes before switching to a different Python environment.

## Text attacks and adapter defenses

`finance_attacks_smoke.yaml` checks text attacks and each supported adapter defense
through `fltest run`. It uses SmolLM2-135M, five IID client shards, two local steps,
and sixteen held-out examples. Most runs select two clients per round; robust
aggregation runs select five so Krum and trimming have enough submissions. These
are integration checks. Their small sample counts do not establish attack efficacy
or a defense's effectiveness.

```bash
FLTEST_RAY_ADDRESS=10.0.1.1:6379 fltest run examples/configs/finance_attacks_smoke.yaml
```

`label_flip` changes the supervised Finance response for `target_clients`. Its default
mapping reverses positive and negative polarity while preserving intensity and leaving
neutral unchanged. An explicit `mapping: {positive: negative, negative: positive}`
changes only the named labels. Finance mappings use strings from the nine labels;
the classification task retains its numeric label rotation.
The existing `sign_flip` and `gaussian` update attacks can also operate on the LoRA arrays.

`backdoor` requires a nonempty `trigger` string and a sentiment `target_label`.
It appends the trigger to the input of a deterministic fraction of the attacker's
training records and trains their response toward the target. `infection_rate` is a
probability per source record, selected from the seed, client, round, and source ID;
it does not round down to zero in a one-example batch. Training preserves the clean
source records. Each client's `poisoned_samples` counts distinct modified records consumed
in successful optimizer steps; the round-level value averages client counts.
At round 0 and after each round, `attack_success_rate`
measures target-label generation on triggered held-out records, excluding examples
whose clean label is already the target. `backdoor_evaluation_samples` is its denominator.

`membership_inference` takes `target_client` and `max_samples`. It scores per-record
mean response cross-entropy on the current global model, excluding prompt and padding
tokens. Members are the target client's distinct source records used in successful
optimizer steps through the current round. Allocated records that have never trained
the model are excluded. Nonmembers come from the held-out split. Reports include
the actual probe counts, `membership_inference_auc`, and `membership_loss_gap`.
At round 0, or before the target has trained, the member count is zero and no AUC
is reported. Probes select source IDs in sorted order up to `max_samples` per set.
This implementation requires unpoisoned training records when membership inference
is enabled. It measures leakage through the global model; secure aggregation does
not remove that observation channel.

Each client's `trained_sample_ids` list uses original row indices from the pinned
dataset revision. IDs survive splitting, shuffling, truncation, poisoning, and
transport from Ray workers; client weights count distinct consumed IDs. The report
retains those lists by round so sampled participation and member sets are auditable.

Supported defenses are `norm_clip`, `gradient_noise`, `median`, `trimmed_mean`, `krum`,
`fldetector`, `secure_aggregation`, and `mpc_aggregation`. They operate only on LoRA
arrays. Gradient noise is seeded separately for each client and round; it provides
no privacy accountant or claimed differential-privacy budget. Krum requires more
than `2*f+2` participating clients, and trimming requires more than `2*trim`.
The same checks apply after any server-side filtering. FLDetector retains its
existing history-based detection logic and needs enough rounds to build that history.

Float secure aggregation uses the actual selected partition IDs, requires every
selected client to succeed, and follows optional client clipping/noise. It cannot
be combined with server-side filtering or robust aggregation. Fixed-point MPC
records quantization error, overflow, and dropout diagnostics against plain FedAvg
on the same adapter updates. These secure-aggregation implementations simulate
masking and ring arithmetic; they do not implement cryptographic key exchange.
Choose one aggregation defense per run. Configuration validation rejects unsupported
LM attacks, metrics, and incompatible defense combinations before loading a model.

The [Stack Overflow application](stackoverflow.md) adds user-partitioned Parquet data,
full-model training, and next-token evaluation. The [Medical application](medical.md)
adds micro-batched flashcard training and PubMedQA subset evaluation. Optional DoRA
remains follow-up work. The [reference backend](reference-causal-lm.md) supports
sequential LM execution and comparisons against Flower.

The [repeatability checks](differential-testing.md#mode-2-determinism) compare two
attempts per backend, including per-round evidence and checkpoint tensors.
`examples/configs/finance_long_learning_check.yaml` provides a 15-round SmolLM2
learning check with four IID clients, two selected per round, effective batch 8,
ten local steps and a cosine learning-rate schedule. It uses 256 training rows
per client and a fixed 64-record holdout. The configured warning threshold is a
two-percentage-point accuracy gain from round zero; a loss reduction alone does
not satisfy that threshold. This is a scaled learning check, separate from the
full 50-client Mistral benchmark configuration.
