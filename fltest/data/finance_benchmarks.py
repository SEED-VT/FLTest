"""Pinned FlowerTune Finance datasets, evaluation splits, prompts and diagnostics."""

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

import torch

from fltest.data.causal_lm import _autocast, finance_response_label, normalize_text

FLOWERTUNE_REVISION = "5d659b1bd0f805c76fe180e7ed5ef43242b7fa9f"
SOURCES = {
    "fpb": ("takala/financial_phrasebank", ["data/FinancialPhraseBank-v1.0.zip"]),
    "fiqa": ("pauri32/fiqa-2018", ["train.csv", "validation.csv", "test.csv"]),
    "tfns": ("zeroshot/twitter-financial-news-sentiment", ["sent_valid.csv"]),
}


def benchmark_instruction(kind):
    return f"What is the sentiment of this {kind}? Please choose an answer from {{negative/neutral/positive}}."


def benchmark_prompt(row):
    return f"Instruction: {row['instruction']}\nInput: {row['input']}\nAnswer: "


def fiqa_label(score):
    value = float(score)
    if not math.isfinite(value):
        raise ValueError("FIQA sentiment scores must be finite")
    return "negative" if value < -.1 else "neutral" if value < .1 else "positive"


def benchmark_label(response):
    # Preserve upstream's positive-first, case-sensitive matching and neutral fallback.
    if "positive" in response or "Positive" in response:
        return "positive"
    if "negative" in response or "Negative" in response:
        return "negative"
    return "neutral"


def strict_polarity(response):
    label = finance_response_label(response)
    if label is None:
        return None
    return "positive" if label.endswith("positive") else "negative" if label.endswith("negative") else "neutral"


def read_benchmark_source(name, paths):
    rows = []
    if name == "fpb":
        with zipfile.ZipFile(paths[0]) as archive:
            # Read a named member in memory; do not extract executable archive contents.
            text = archive.read("FinancialPhraseBank-v1.0/Sentences_50Agree.txt").decode("iso-8859-1")
        for index, line in enumerate(text.splitlines()):
            sentence, label = line.rsplit("@", 1)
            rows.append({"id": f"train:{index}", "input": sentence, "target": label.strip(),
                         "instruction": benchmark_instruction("news")})
    elif name == "fiqa":
        for split, path in zip(("train", "validation", "test"), paths):
            with open(path, encoding="utf-8-sig", newline="") as stream:
                for index, row in enumerate(csv.DictReader(stream)):
                    rows.append({"id": f"{split}:{index}", "input": row["sentence"],
                                 "target": fiqa_label(row["sentiment_score"]),
                                 "instruction": benchmark_instruction("tweet" if row["format"] == "post" else "news")})
    elif name == "tfns":
        labels = {0: "negative", 1: "positive", 2: "neutral"}
        with open(paths[0], encoding="utf-8-sig", newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                rows.append({"id": f"validation:{index}", "input": row["text"],
                             "target": labels[int(row["label"])], "instruction": benchmark_instruction("tweet")})
    else:
        raise ValueError(f"Unknown Finance benchmark: {name}")
    if not rows or any(not row["input"].strip() or row["target"] not in ("negative", "neutral", "positive") for row in rows):
        raise ValueError(f"Invalid or empty {name} benchmark records")
    return rows


def official_evaluation_rows(name, rows):
    if name == "tfns":
        return list(rows)
    from datasets import Dataset

    return Dataset.from_list(rows).train_test_split(test_size=.25, seed=42)["test"].to_list()


def prepare_finance_benchmarks(spec, tokenizer):
    from huggingface_hub import HfApi, hf_hub_download

    opts = spec.lm.finance_benchmarks
    prepared, metadata, groups = {}, {}, {}
    for name, (repo, files) in SOURCES.items():
        revision = getattr(opts, name + "_revision")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            revision = HfApi().dataset_info(repo, revision=revision).sha
            setattr(opts, name + "_revision", revision)
        paths = [hf_hub_download(repo, file, repo_type="dataset", revision=revision,
                                 cache_dir=spec.dataset_cache_path) for file in files]
        source = read_benchmark_source(name, paths)
        evaluation = official_evaluation_rows(name, source)
        # Exclude the full evaluation group set even when the smoke scores only a subset.
        groups[name] = {normalize_text(row["input"]) for row in evaluation}
        selected = evaluation[:opts.max_samples_per_benchmark] if opts.max_samples_per_benchmark else evaluation
        encoded = []
        for row in selected:
            prompt = benchmark_prompt(row)
            tokens = tokenizer.encode(prompt, add_special_tokens=True)
            if not tokens or len(tokens) >= opts.max_total_tokens:
                raise ValueError(f"{name} {row['id']}: benchmark prompt must fit below max_total_tokens; prompts are not silently truncated")
            budget = opts.max_total_tokens - len(tokens)
            if opts.max_new_tokens is not None:
                budget = min(budget, opts.max_new_tokens)
            encoded.append({"id": row["id"], "target": row["target"], "prompt_ids": tokens,
                            "max_new_tokens": budget})
        prepared[name] = encoded
        deviations = ["single-example greedy generation", "existing pad token without vocabulary resizing",
                      "exact normalized benchmark groups excluded from the training pool"]
        if len(selected) != len(evaluation):
            deviations.append("capped evaluation subset")
        if opts.max_new_tokens is not None:
            deviations.append("explicit new-token generation cap")
        if opts.max_total_tokens != 512:
            deviations.append("total-token budget differs from upstream 512")
        metadata[name] = {
            "dataset": repo, "revision": revision, "source_files": files,
            "source_files_sha256": {file: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                    for file, path in zip(files, paths)},
            "source_rows": len(source), "full_evaluation_rows": len(evaluation), "evaluation_rows": len(encoded),
            "evaluation_ids": [row["id"] for row in encoded],
            "full_evaluation_ids_sha256": hashlib.sha256(json.dumps([row['id'] for row in evaluation]).encode()).hexdigest(),
            "evaluation_content_sha256": hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest(),
            "split": "validation" if name == "tfns" else "test_size=0.25, seed=42",
            "source_split_order": ["validation"] if name == "tfns" else ["train"] if name == "fpb" else ["train", "validation", "test"],
            "max_total_tokens": opts.max_total_tokens, "max_new_tokens": opts.max_new_tokens,
            "prompt_source": f"flwrlabs/flower@{FLOWERTUNE_REVISION}:benchmarks/flowertune-llm/evaluation/finance",
            "scoring": "upstream positive-first substring matching, otherwise negative, otherwise neutral",
            "deviations": deviations,
        }
    return prepared, metadata, groups


@torch.no_grad()
def evaluate_finance_benchmarks(model, tokenizer, prepared, spec):
    if set(prepared) != set(SOURCES):
        raise ValueError("The Finance benchmark mean requires FPB, FIQA and TFNS")
    model.eval()
    metrics, predictions = {}, {}
    for name, rows in prepared.items():
        records = []
        for row in rows:
            inputs = torch.tensor([row["prompt_ids"]], device=spec.device)
            with _autocast(spec):
                generated = model.generate(
                    input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    max_new_tokens=row["max_new_tokens"], do_sample=False, num_beams=1,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
            # Reproduce the reference evaluator's first 'Answer: ' extraction.
            decoded = tokenizer.decode(generated[0], skip_special_tokens=True)
            pieces = decoded.split("Answer: ")
            response = pieces[1] if len(pieces) > 1 else "None"
            completion = tokenizer.decode(generated[0, len(row["prompt_ids"]):], skip_special_tokens=True)
            records.append({"id": row["id"], "target": row["target"], "response": response,
                            "generated_completion": completion, "predicted_label": benchmark_label(response),
                            "strict_predicted_label": strict_polarity(completion),
                            "generation_budget": row["max_new_tokens"]})
        if not records:
            raise ValueError(f"Empty {name} evaluation")
        metrics[name + "_accuracy"] = sum(r['predicted_label'] == r['target'] for r in records) / len(records)
        metrics[name + "_strict_accuracy"] = sum(r['strict_predicted_label'] == r['target'] for r in records) / len(records)
        metrics[name + "_label_parse_rate"] = sum(r['strict_predicted_label'] is not None for r in records) / len(records)
        metrics[name + "_evaluation_samples"] = len(records)
        predictions[name] = records
    metrics["finance_benchmark_accuracy"] = sum(metrics[name + "_accuracy"] for name in SOURCES) / 3
    return metrics, predictions
