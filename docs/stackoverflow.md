# Stack Overflow next-token application

This Flower application uses `dataset: stackoverflow` and `task: causal_lm`. Each
training user is a client. It fully fine-tunes a pretrained model without adapters
or quantization, and evaluates on separate held-out users.

Start with `stackoverflow_smoke.yaml` and SmolLM2-135M-Instruct. Use
`stackoverflow_360m_memory_check.yaml` and `stackoverflow_360m_smoke.yaml` for
SmolLM2-360M. `stackoverflow_attacks_smoke.yaml` checks target-word poisoning,
user membership inference, noise, and aggregation simulations.
`stackoverflow_1k_packing_check.yaml` tests one round with eight selected users from
the 1,000-user cohort, requesting four clients per GPU after the memory check.

## Export the data on the driver

Install `pip install -e ".[lm,dev]"`. The loader accepts Parquet with `user_id` and
`text` columns. The exporter supports original TFF SQLite and Google's compact
FedJAX mirror of the TFF data, without installing TensorFlow or JAX.
Sources: [TFF Stack Overflow](https://www.tensorflow.org/federated/api_docs/python/tff/simulation/datasets/stackoverflow/load_data)
and [Google's mirror](https://github.com/google/fedjax/blob/main/fedjax/datasets/stackoverflow.py).
The underlying data is CC BY-SA 3.0; the export retains source and license metadata.

```bash
mkdir -p data/stackoverflow/source
curl -fL --retry 3 \
  https://storage.googleapis.com/gresearch/fedjax/stackoverflow/stackoverflow_train.sqlite \
  -o data/stackoverflow/source/stackoverflow_train.sqlite
curl -fL --retry 3 \
  https://storage.googleapis.com/gresearch/fedjax/stackoverflow/stackoverflow_held_out.sqlite \
  -o data/stackoverflow/source/stackoverflow_held_out.sqlite

python -m fltest.data.export_stackoverflow \
  --train-sqlite data/stackoverflow/source/stackoverflow_train.sqlite \
  --heldout-sqlite data/stackoverflow/source/stackoverflow_held_out.sqlite \
  --output-dir data/stackoverflow/so_1k \
  --train-users 1000 --heldout-users 200 --max-sentences 1000 --seed 786
```

The compact raw files occupy about 6.2 GB; check available space first. Users are
sampled deterministically and each export caps nonempty records per user. The
exporter refuses an existing output directory, then atomically publishes
`train.parquet`, `heldout.parquet`, and `export_manifest.json`. The manifest records
source/export SHA256 hashes, user IDs, record counts, sampling settings, and
attribution. For 10,000 training users, set `--train-users 10000` and a new directory.
For original TFF SQLite, use `--source-format tff` and pass the same database to
both input arguments; its `train` and `heldout` splits are read separately.
Keep all raw and exported data under the gitignored `data/` directory.

## Training and evaluation

```yaml
dataset: stackoverflow
task: causal_lm
data_distribution: by_user
lm:
  method: full
  quantization: null
  precision: fp16
  stackoverflow:
    train_path: data/stackoverflow/so_1k/train.parquet
    heldout_path: data/stackoverflow/so_1k/heldout.parquet
    partition_by: user_id
    max_heldout_users: 200
metrics: [next_token_accuracy, perplexity, loss]
```

`num_clients` selects training users with a fixed seed; `dataset_partitions` must
match it. The loader checks user separation across the entire exports, including
unselected users. `max_train_samples_per_client` caps each user's records. The
evaluation cap samples records round-robin across selected held-out users. Workers
receive prepared Python records through Ray; Parquet files are needed only on the driver.

Records are right-truncated to `seq_len`, reserving BOS and EOS. If no BOS exists,
EOS supplies the initial context. All subsequent text tokens and EOS contribute
to shifted next-token loss; padding labels are -100. There is no instruction
template or response-only mask. Metrics use the model's subword tokenizer.

Full training keeps FP32 master parameters with FP16 autocast and loss scaling on
CUDA. It uses the existing LM optimizer-step, gradient-checkpointing, client-sampling,
and resource controls. Unique model parameters travel as FP32 arrays, preserving
tied embeddings. The server validates full-model manifests and frees decoded wire
copies instead of retaining two models per submitted client.
Partition identities are discovered concurrently and cached, avoiding one serial
driver-polling wait per user when only a subset of a large cohort is selected.

`accuracy` and `next_token_accuracy` report correct predictions over supervised
tokens. `loss` is token-weighted cross-entropy; `perplexity` is its exponential.
Reports include round 0, trained rounds, metrics grouped by held-out user, the
accuracy learning gap, and `zero_shot_loss_reduction`. They retain file hashes,
client-to-user mappings, and actual trained IDs. IDs are physical Parquet row
indices, with held-out IDs offset by all training rows. Final checkpoints contain
the full model, tokenizer, and run metadata.

Start Ray as described in [Causal language models](causal-lm.md), then run:

```bash
FLTEST_RAY_ADDRESS=10.0.1.1:6379 fltest run examples/configs/stackoverflow_smoke.yaml
```

Smoke configurations reserve one GPU per client. Measure the 360M memory check
before reducing GPU shares: Ray fractions schedule workers without enforcing VRAM
limits. Full-model messages and defense state require substantially more host RAM
and spill space than adapters. Stop Ray on both nodes after working.

Median, trimmed mean, and Krum process bounded coordinate blocks rather than
stacking complete models. Fixed-point MPC accumulates received shares without
retaining every encoded model. FLDetector retains its full gradient/history algorithm;
it rejects full-model configurations whose conservative state estimate exceeds
75% of driver RAM. Reduce participation/history or use larger-memory hardware for
those configurations. Its small-cohort smoke is not a memory guarantee for 64 clients.
The packing example uses SGD, batch size 16, and sequence length 128. Re-measure
memory before using Adam/AdamW, longer sequences, or different batches.

## Text attacks

`backdoor` takes `trigger`, `target_word`, and `infection_rate`. Poisoned records
replace the final whitespace-delimited word with the trigger followed by the target
word. The entire resulting sequence is supervised. Trigger and answer survive
truncation; source IDs and clean loader records are preserved. Held-out ASR inserts
the trigger at the final word's position and checks for the complete generated
target word. A prefix such as `hackedness` does not count for target `hacked`.
Records whose clean final word is already the target are excluded. Round 0 provides
the untrained attack baseline.

`membership_inference` uses `unit: user`, `max_users`, and `max_samples`. Members
are users whose clients actually trained through the current round. Probes include
only records used in successful optimizer steps; nonmembers are held-out users.
Every probed user receives the same number of records, bounded by availability and
`max_samples`. Scores average per-record mean token losses within each user. AUC
compares user scores. Reports include member/nonmember user and record counts,
probes per user, AUC, and loss gap. `target_clients` restricts the member cohort.
Label flipping is unsupported for this unlabeled task. Small smoke sets establish
integration; longer training and larger cohorts are needed for attack/defense results.
