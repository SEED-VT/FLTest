# Reference causal-LM execution

`framework: reference` runs Finance, Stack Overflow and Medical LM tasks in a
sequential PyTorch loop. It supports LoRA and full-model updates, round-zero and
per-round evaluation, checkpoints, client sampling, schedules, micro-batching,
and the same supported attack/defense hooks as Flower.

The loop has no Flower or Ray execution dependency. It shares FLTest's data,
model, local-training, evaluation and aggregation helpers with Flower. This makes
it an oracle for orchestration and transport differences; it does not independently
validate those shared algorithms. Client hooks are reconstructed for every fit,
matching Flower worker RPC lifecycles. Updates are aggregated in client-ID order
in both LM backends, independent of RPC completion order.

Install the LM extra as described in [installation](installation.md). Reference
runs on the local CPU or GPU selected by `device`. `client_resources` remains
required for a common comparison configuration, but reference executes one client
at a time and does not allocate Ray resources or use other nodes.

## Run a small comparison

The supplied GPU configurations use SmolLM2-135M, two trained rounds and capped
evaluation data. Start the two-node Ray cluster for the Flower half as described
in [multi-node execution](multi-node.md), then run:

```bash
export FLTEST_RAY_ADDRESS=10.0.1.1:6379
fltest diff examples/configs/finance_reference_parity.yaml
fltest diff examples/configs/stackoverflow_reference_parity.yaml
fltest diff examples/configs/medical_reference_parity.yaml
```

Stack Overflow requires the local user-partitioned Parquet exports described in
its [application guide](stackoverflow.md). Each configuration executes reference
first and Flower second. These are integration comparisons, not full benchmark
or learning experiments. GPU loss tolerance is explicitly `0.02`; choose a
tolerance appropriate to the model, precision and metric for larger comparisons.

## What parity checks

LM comparison groups include training, tokenizer, precision, resources and
evaluation settings; checkpoint destinations are excluded. At least two distinct
backends must be present (`flower` and `flwr` count as one).

Before comparing the requested metric, the checker requires matching data
provenance, parameter manifests, an initialization SHA-256 fingerprint, and a
complete round history. Every trained round must show matching client IDs,
successful training-record IDs, sample weights, poisoning counts, user identities
and learning rates when present. It compares the requested finite metric at
round zero, every trained round and the final summary. Missing evidence fails
the comparison; legacy LM results without initialization fingerprints must be rerun.

This checks backend agreement within tolerance. GPU repeatability, long clean
learning runs and full attack/defense grids remain separate validation work.
