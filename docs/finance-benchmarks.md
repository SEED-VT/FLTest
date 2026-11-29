# Finance benchmark evaluation

Set `lm.finance_benchmarks` on a Finance causal-LM run to evaluate FPB, FIQA and
TFNS at round 0 and after each training round. This supplements the existing
FinGPT holdout: `accuracy` and `loss` keep their original meanings. Existing
configurations without the new block retain their training data and run identities.

Start with `finance_benchmarks_smoke.yaml` on SmolLM2-135M-Instruct, then
`finance_benchmarks_mistral_smoke.yaml` on Mistral-7B-Instruct-v0.3. Each uses two
clients, two rounds, four examples per benchmark and a 16-new-token cap. These are
integration checks. `finance_benchmarks_clean.yaml` provides the planned 50-client,
10-participant, 15-round Mistral baseline with ten local steps, batch 16, sequence
limit 512, a cosine learning-rate schedule, and complete benchmark evaluation.
It must be timed against the available reservation before running the full baseline.

```bash
FLTEST_RAY_ADDRESS=10.0.1.1:6379 fltest run examples/configs/finance_benchmarks_smoke.yaml
```

Use the environment and two-node Ray instructions in the [causal-LM guide](causal-lm.md).
Models must be cached on each worker; benchmark files are needed only on the driver.

## Source and split protocol

The implementation follows the dataset selection, prompts and three-class scorer
in [FlowerTune's Finance evaluation code](https://github.com/flwrlabs/flower/tree/5d659b1bd0f805c76fe180e7ed5ef43242b7fa9f/benchmarks/flowertune-llm/evaluation/finance).
The source commit is recorded in each benchmark's metadata. The loader downloads
data files directly and executes no remote dataset script.

| Benchmark | Pinned source | Evaluation selection | Full evaluation rows |
|---|---|---|---|
| FPB | `takala/financial_phrasebank`, `sentences_50agree` from the original ZIP | `train_test_split(test_size=0.25, seed=42)['test']` | 1,212 |
| FIQA | `pauri32/fiqa-2018` CSV files | concatenate train, validation, test in that order; take the same seeded 25% test split | 304 |
| TFNS | `zeroshot/twitter-financial-news-sentiment` | original validation file, unchanged order | 2,388 |

FPB uses negative/neutral/positive labels. TFNS's numeric mapping differs: 0 is
negative, 1 positive and 2 neutral. FIQA scores below -0.1 are negative, scores
from -0.1 up to but excluding 0.1 are neutral, and scores at least 0.1 are positive.
FIQA `post` records request tweet sentiment; other records request news sentiment.
The evaluation seed is fixed at 42 independently of the FL training seed.

Metadata records source commit revisions, file SHA256 hashes, source/evaluation
counts, stable row IDs, selected-content hashes and the full evaluation-ID digest.
FPB row IDs refer to line indices in the named Latin-1 ZIP member. FIQA IDs include
their original split and row index. TFNS IDs refer to validation row indices.
FPB's source license is CC BY-NC-SA 3.0; retain its attribution and license when
redistributing source data. Cached datasets stay under the ignored data directory.

## Training overlap

The pinned benchmark sets contain normalized exact text matches in the FinGPT
source. When enabled, the loader removes every matching group from the candidate
training pool before capping and IID sharding. All copies of a matching
input are removed, retaining original source-row IDs for all remaining records.
Seeded shuffling precedes filtering so the FinGPT holdout split, ordering and cap
remain unchanged when enabling benchmark evaluation. Reports include excluded training
row IDs, the pre-exclusion count and the exclusion definition.

Exclusions use the full evaluation sets even for capped smokes, so increasing an
evaluation cap does not change the training pool. Normalization uses NFKC, case
folding and collapsed whitespace. This protects the current fine-tuning data from
these exact overlaps; it does not establish independence from model pretraining
or detect paraphrases. Excluding overlaps is a recorded difference from the
reference training corpus and should be reported in benchmark comparisons.

## Generation and scoring

Prompts have the literal form `Instruction: ...`, `Input: ...`, `Answer: ` rather
than the FinGPT chat template. Default generation is single-example greedy decoding
with a total prompt-plus-output budget of 512 tokens. It uses the existing pad/EOS
token and cache, without resizing the model vocabulary. Overlong prompts fail with
their benchmark ID rather than being silently truncated. Setting `max_new_tokens`
adds an optional output cap within the total budget.

For comparability, the reference score decodes the complete sequence, extracts
text after the first `Answer: ` marker, and looks for `positive` or `Positive`
first, then `negative` or `Negative`, otherwise choosing neutral. Thus malformed
answers can receive neutral credit, and an answer mentioning both positive and
negative can receive positive credit. Reports retain the extracted response,
actual generated completion, permissive prediction and strict parsed polarity.

`fpb_accuracy`, `fiqa_accuracy` and `tfns_accuracy` use that reference scorer.
`finance_benchmark_accuracy` is their unweighted mean, not a pooled per-record
accuracy. Each benchmark additionally reports strict accuracy, label parse rate,
evaluation count and its gap from round 0. Raw benchmark predictions are stored
separately under each history entry's `finance_benchmark_predictions`.

The metadata lists deviations: single-example greedy decoding, avoiding the
reference evaluator's new padding embedding, training-overlap exclusions, any
subset/output cap, and any total-token budget differing from 512. These diagnostics
do not replace the reference score or certify leaderboard parity. Full benchmark
scores and strict diagnostics should be reviewed together.

```yaml
lm:
  finance_benchmarks:
    max_samples_per_benchmark: null  # full evaluation sets
    max_total_tokens: 512
    max_new_tokens: null            # use the remaining total-token budget
  learning_gap:
    metric: finance_benchmark_accuracy
    min_improvement: 0.02
metrics: [accuracy, loss, fpb_accuracy, fiqa_accuracy, tfns_accuracy, finance_benchmark_accuracy]
```

Merge this into the existing `lm` block. Omitting `finance_benchmarks` disables the
extra datasets. Raising `max_test_data_size` changes only the FinGPT holdout cap;
`max_samples_per_benchmark` controls each separate benchmark. Full sets are the
default, while the smoke examples cap them explicitly. Short smokes do not establish
model quality, learning significance or attack/defense effectiveness.
