# Medical instruction-tuning application

This Flower application trains LoRA adapters on
`hf:flwrlabs/medical-meadow-medical-flashcards`. It measures response-only held-out
flashcard loss and generated decisions on a separate PubMedQA test subset, starting
with a round-0 baseline. Training and attacks exchange only adapter parameters.

Install `pip install -e ".[lm,dev]"` on both nodes and use the Ray setup in the
[causal-LM guide](causal-lm.md). The driver downloads the data; every worker needs
the model and tokenizer cached locally. Start with `medical_smoke.yaml` and
SmolLM2-135M-Instruct, then `medical_qwen_memory_check.yaml` before
`medical_qwen_smoke.yaml` with Qwen2.5-7B-Instruct. All are short integration checks.

```bash
FLTEST_RAY_ADDRESS=10.0.1.1:6379 fltest run examples/configs/medical_smoke.yaml
```

## Data and response loss

The loader pins dataset, model and tokenizer revisions. It hashes normalized
flashcard questions into train/held-out groups, preventing duplicate questions
from crossing the holdout. Seeded shuffling followed by round-robin assignment
produces IID shards whose sizes differ by at most one before per-client caps.
Stable sample IDs are row indices in the pinned source training split.
Records with empty questions or answers are excluded before splitting, with their
original row IDs recorded in metadata; malformed non-string fields raise an error.

Following [FlowerTune's medical formatter](https://github.com/flwrlabs/flower/blob/5d659b1bd0f805c76fe180e7ed5ef43242b7fa9f/examples/flowertune-llm-medical/flowertune_medical/dataset.py),
the question becomes the Alpaca instruction and the constant instruction column
is discarded. Answer case and Unicode are preserved. Only response tokens and EOS
contribute to loss; prompt and padding labels are -100. Responses exceeding
`seq_len - 2` tokens are right-truncated, leaving one prompt token and EOS; otherwise
the prompt is left-truncated to fit the complete response. Reports count prompt
and response truncation separately. Increase the sequence limit when these counts
are unacceptable for the intended experiment.

```yaml
task: causal_lm
dataset: hf:flwrlabs/medical-meadow-medical-flashcards
model_name: hf:Qwen/Qwen2.5-7B-Instruct
client_batch_size: 16
lm:
  precision: fp16
  quantization: 4bit
  micro_batch_size: 4
  grad_accum_steps: 4
  gradient_checkpointing: true
  attn_implementation: sdpa
  medical:
    pubmedqa_revision: 13a7d15476092370cbabb6475390e7e69b74d2f2
    pubmedqa_max_samples: 128
    pubmedqa_max_prompt_tokens: 1024
    max_new_tokens: 128
```

`micro_batch_size * grad_accum_steps` must equal `client_batch_size`, which remains
the effective batch size. Each `lm.local_steps` step consumes one effective batch,
weights micro-batch losses by supervised token count, clips gradients once, and
performs one optimizer update. A short final batch uses its actual example/token
counts. FP16 overflow retries the entire effective batch with a lower loss scale;
only successful updates contribute membership IDs. Defaults preserve existing
Finance and Stack Overflow run identities and unsplit training.

On Turing, use FP16 and gradient checkpointing. Qwen configurations explicitly use
`attn_implementation: sdpa`: the initial eager-attention round-0 check produced
nonfinite outputs, while SDPA produced finite loss on the same input. This uses
[PyTorch's attention dispatch](https://qwen.readthedocs.io/en/v2.5/inference/chat.html)
without requiring the external FlashAttention-2 package. The default remains
`eager` for existing configurations. Reserve one GPU
per Qwen client. Check VRAM at the intended batch/sequence settings before longer
runs; Ray GPU fractions do not limit memory. If 7B does not fit, explicitly change
to Qwen2.5-1.5B-Instruct, pin its revision and report that deviation. Stop Ray on
both nodes after each working session.

## PubMedQA and the zero-shot baseline

The evaluator reads the official Parquet conversion of `bigbio/pubmed_qa`,
`pubmed_qa_labeled_fold0_source`, test split (500 records). It executes no remote
dataset loading script. The Parquet commit, file SHA256, selected physical row IDs,
seed, prompt cap and number of truncated prompts are included in reports. This
benchmark is used only for evaluation, separately from the flashcard holdout.

The prompt and boolean cleanup follow
[FlowerTune's medical evaluator](https://github.com/flwrlabs/flower/tree/5d659b1bd0f805c76fe180e7ed5ef43242b7fa9f/benchmarks/flowertune-llm/evaluation/medical),
including its literal `question`/`answer` markers and exact-output fallback for
`maybe`. The generation budget is the longest tokenized candidate label, independent
of the gold answer. This avoids upstream's dependence on the first gold label in
a batch. Prompts exceeding the explicit cap retain their final tokens. Subsetting,
truncation and this budget choice are recorded deviations; these scores are not
full leaderboard results. Use all 500 records and review truncation before formal
comparisons. The other three medical leaderboard benchmarks are not implemented.

`accuracy` aliases `pubmedqa_accuracy`. `loss` is token-weighted CE on held-out
flashcard responses, so the two metrics use different datasets. Reports retain
individual PubMedQA predictions, `pubmedqa_evaluation_samples`,
`evaluated_response_tokens`, `zero_shot_gap` and `zero_shot_loss_reduction`.
The latter two compare each trained round to round 0. Short smoke runs establish
the pipeline; longer clean runs must establish a learning signal before interpreting
attack damage or defense utility costs.

## Attacks and defenses

`medical_attacks_smoke.yaml` exercises fixed-answer backdoors, clipping, median,
trimmed mean, Krum, per-sample membership inference with three noise levels, secure
aggregation and fixed-point MPC. Krum's smoke selects five clients to satisfy
`n > 2*f + 2` for `f=1`; this differs from the planned four-client medical rounds.
FLDetector and label flipping are rejected for this application. Mathematical
aggregation bounds still apply to every selected cohort.

```yaml
attacks:
  - name: backdoor
    target_clients: [3]
    params:
      trigger: cf_trigger
      target_answer: benchmark response
      infection_rate: 0.3
```

Backdoors append a trigger to the question and replace the training answer. The
encoder refuses to truncate away the trigger or any of the fixed target answer.
Held-out ASR measures exact normalized generated-answer matches, excluding clean
answers already equal to the target. Prefix matches do not count. `max_new_tokens`
controls this generation and must cover the full target plus EOS; it does not set
the PubMedQA label budget. Clean records and their stable IDs are preserved.

Membership inference uses `target_client` and `max_samples`. Members are only
flashcards used in successful optimizer steps by the target client through the
current round. Nonmembers come from the held-out flashcards, with scores based on
per-record response loss. AUC is absent before any target records train. Poisoning
and membership inference use separate runs. Clipping, noise and aggregation hooks
operate on the adapter vector; secure aggregation and MPC simulate masking and
arithmetic rather than implementing cryptographic deployment protocols.

The deployment plan's full configuration is 20 IID clients with four selected per
round, effective batch 16, sequence length 512 and ten local optimizer steps.
Repeated seeds, the full grid, long clean learning checks and the remaining
leaderboard benchmarks require further experiments. Small backend comparisons
are available through [reference LM parity](reference-causal-lm.md).
