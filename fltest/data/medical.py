"""Medical flashcard instruction tuning and a pinned PubMedQA evaluation subset."""

import hashlib
import json
from pathlib import Path
import random
import re

import torch
from torch.utils.data import DataLoader

from fltest.data.causal_lm import (
    LMCollator, _autocast, _model_inputs, load_tokenizer, normalize_text,
    resolve_model_revisions, split_finance_rows,
)

PUBMEDQA_DATASET = "bigbio/pubmed_qa"
PUBMEDQA_FILE = "pubmed_qa_labeled_fold0_source/test/0000.parquet"
FLOWERTUNE_REVISION = "5d659b1bd0f805c76fe180e7ed5ef43242b7fa9f"
PUBMEDQA_INSTRUCTION = (
    "As an expert doctor in clinical science and medical knowledge, can you tell me "
    "if the following statement is correct? Answer yes, no, or maybe."
)


def medical_prompt(question):
    # FlowerTune's medical formatter discards the constant instruction column.
    return (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n### Instruction:\n{question}\n### Response: "
    )


def encode_medical_row(row, tokenizer, seq_len, sample_id, *, trigger=None, require_complete=False):
    question, answer = row["input"].strip(), row["output"].strip()
    if not question or not answer:
        raise ValueError("Medical records require a nonempty question and answer")
    prompt = tokenizer.encode(medical_prompt(question), add_special_tokens=True)
    response = tokenizer.encode(answer, add_special_tokens=False)
    if not prompt or not response:
        raise ValueError("Medical records must encode to nonempty prompt and response tokens")
    response_truncated = len(response) > seq_len - 2
    if require_complete and response_truncated:
        raise ValueError("seq_len must preserve the complete medical backdoor target answer")
    response = response[:seq_len - 2] + [tokenizer.eos_token_id]
    prompt_truncated = len(prompt) > seq_len - len(response)
    prompt = prompt[-(seq_len - len(response)):]
    if trigger is not None and trigger not in tokenizer.decode(prompt, skip_special_tokens=True):
        raise ValueError("seq_len must preserve the medical trigger and complete target answer")
    return {
        "input_ids": prompt + response, "labels": [-100] * len(prompt) + response,
        "prompt_ids": prompt, "response": answer, "sample_id": sample_id,
        "medical_row": dict(row), "prompt_truncated": prompt_truncated,
        "response_truncated": response_truncated,
    }


def pubmedqa_prompt(row):
    context = "\n".join(row["CONTEXTS"])
    prompt = f"{PUBMEDQA_INSTRUCTION}\n{context}\n{row['QUESTION']}\nThe answer is:\n"
    return f"<|im_start|>question\n{prompt}<|im_end|>\n<|im_start|>answer\n"


def pubmedqa_answer(output):
    """FlowerTune's boolean cleanup, including its exact-output fallback for maybe."""
    original = output.lower()
    text = original
    if "\n##" in text:
        text = text.split("\n##")[1].split("\n")[0].strip()
    text = re.sub(r"[^a-zA-Z0-9]", " ", text).strip()
    text = re.sub(" +", " ", text)
    for source, target in (("yesyes", "yes"), ("nono", "no"), ("yesno", "yes"), ("noyes", "no")):
        if source in text:
            text = text.replace(source, target)
            break
    return text if text in ("yes", "no") else original


def prepare_pubmedqa(spec, tokenizer):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    opts = spec.lm.medical
    # Read the official Parquet conversion, not an executable dataset loading script.
    opts.pubmedqa_revision = HfApi().dataset_info(
        PUBMEDQA_DATASET, revision=opts.pubmedqa_revision or "refs/convert/parquet",
    ).sha
    path = hf_hub_download(
        PUBMEDQA_DATASET, PUBMEDQA_FILE, repo_type="dataset", revision=opts.pubmedqa_revision,
        cache_dir=spec.dataset_cache_path,
    )
    rows = [dict(row, id=str(index)) for index, row in enumerate(pq.read_table(path).to_pylist())]
    random.Random(spec.seed).shuffle(rows)
    prepared = []
    # A fixed budget for all candidate labels avoids conditioning generation on gold.
    budget = max(len(tokenizer.encode(label, add_special_tokens=False)) for label in ("yes", "no", "maybe"))
    for row in rows[:opts.pubmedqa_max_samples]:
        label = row["final_decision"].strip().lower()
        if label not in ("yes", "no", "maybe"):
            raise ValueError("Unexpected PubMedQA decision")
        encoded = tokenizer.encode(pubmedqa_prompt(row), add_special_tokens=True)
        if not encoded:
            raise ValueError("PubMedQA prompt must have tokens")
        prepared.append({
            "id": str(row["id"]), "gold": label,
            "prompt_ids": encoded[-opts.pubmedqa_max_prompt_tokens:],
            "prompt_truncated": len(encoded) > opts.pubmedqa_max_prompt_tokens,
            "max_new_tokens": budget,
        })
    if not prepared:
        raise ValueError("PubMedQA subset is empty")
    return prepared, {
        "dataset": PUBMEDQA_DATASET, "config": "pubmed_qa_labeled_fold0_source", "split": "test",
        "parquet_revision": opts.pubmedqa_revision, "parquet_path": PUBMEDQA_FILE,
        "file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "subset_ids": [row["id"] for row in prepared], "subset_seed": spec.seed,
        "id_definition": "zero-based physical row index in the pinned PubMedQA test Parquet file",
        "source_rows": len(rows), "evaluation_rows": len(prepared),
        "truncated_prompts": sum(row["prompt_truncated"] for row in prepared),
        "prompt_token_cap": opts.pubmedqa_max_prompt_tokens, "generation_token_budget": budget,
        "prompt_source": f"flwrlabs/flower@{FLOWERTUNE_REVISION}:benchmarks/flowertune-llm/evaluation/medical",
        "deviations": ["seeded subset", "explicit prompt token cap", "gold-independent generation budget"],
    }


def prepare_medical_data(spec):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    resolve_model_revisions(spec)
    dataset_id = spec.dataset.removeprefix("hf:")
    spec.lm.dataset_revision = HfApi().dataset_info(dataset_id, revision=spec.lm.dataset_revision).sha
    raw = load_dataset(dataset_id, split="train", revision=spec.lm.dataset_revision,
                       cache_dir=spec.dataset_cache_path, keep_in_memory=True)
    rows, excluded = [], []
    for sid, row in enumerate(raw):
        if any(not isinstance(row.get(key), str) for key in ("input", "output")):
            raise ValueError(f"Invalid medical question/answer at source row {sid}")
        if not row["input"].strip() or not row["output"].strip():
            excluded.append(sid)
            continue
        rows.append(dict(row, source_id=sid))
    # Hash normalized question groups so repeated questions cannot cross the holdout.
    train, heldout = split_finance_rows(rows, spec.lm.holdout_fraction, spec.seed)
    random.Random(spec.seed).shuffle(train)
    random.Random(spec.seed + 1).shuffle(heldout)
    if len(train) < spec.num_clients:
        raise ValueError("Medical training split has fewer records than clients")
    tokenizer = load_tokenizer(spec)
    collator = LMCollator(tokenizer.pad_token_id)
    loaders = {}
    for cid in range(spec.num_clients):
        shard = train[cid::spec.num_clients]
        if spec.lm.max_train_samples_per_client is not None:
            shard = shard[:spec.lm.max_train_samples_per_client]
        encoded = [encode_medical_row(row, tokenizer, spec.lm.seq_len, row["source_id"]) for row in shard]
        loaders[cid] = DataLoader(encoded, batch_size=spec.client_batch_size, shuffle=True, collate_fn=collator)
    evaluation = [encode_medical_row(row, tokenizer, spec.lm.seq_len, row["source_id"])
                  for row in heldout[:spec.max_test_data_size]]
    test = DataLoader(evaluation, batch_size=spec.server_batch_size, collate_fn=collator)
    test.pubmedqa_rows, benchmark_metadata = prepare_pubmedqa(spec, tokenizer)
    selected = [row for loader in loaders.values() for row in loader.dataset]
    return {"c2loader": loaders, "test_loader": test, "metadata": {
        "model_revision": spec.lm.model_revision, "tokenizer_revision": spec.lm.tokenizer_revision,
        "dataset_revision": spec.lm.dataset_revision, "dataset_fingerprint": raw._fingerprint,
        "source_rows": len(raw), "excluded_empty_row_ids": excluded,
        "split_seed": spec.seed, "train_rows": len(train), "holdout_rows": len(heldout),
        "holdout_groups_sha256": hashlib.sha256(json.dumps(sorted({normalize_text(r['input']) for r in heldout})).encode()).hexdigest(),
        "client_rows": {cid: len(loader.dataset) for cid, loader in loaders.items()},
        "evaluation_rows": len(evaluation), "pubmedqa": benchmark_metadata,
        "training_truncated_prompts": sum(row["prompt_truncated"] for row in selected),
        "training_truncated_responses": sum(row["response_truncated"] for row in selected),
        "evaluation_truncated_prompts": sum(row["prompt_truncated"] for row in evaluation),
        "evaluation_truncated_responses": sum(row["response_truncated"] for row in evaluation),
        "accuracy_definition": "generated decision accuracy on the pinned PubMedQA test subset",
        "loss_definition": "token-weighted response-only CE on held-out flashcard questions, including EOS",
        "sample_id_definition": "row index in the pinned medical flashcards train split",
    }}


@torch.no_grad()
def evaluate_medical_model(model, loader, spec, details=None):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        # Bound evaluation activation memory independently of the effective training batch.
        width = spec.lm.micro_batch_size or spec.server_batch_size
        for start in range(0, len(batch["sample_id"]), width):
            inputs = _model_inputs({key: batch[key][start:start + width] for key in (
                "input_ids", "attention_mask", "labels",
            )}, spec.device)
            count = int((inputs["labels"][:, 1:] != -100).sum())
            with _autocast(spec):
                loss = model(**inputs).loss
            if count == 0 or not torch.isfinite(loss):
                raise ValueError("Invalid medical held-out response loss")
            total_loss += loss.item() * count
            total_tokens += count
    if not total_tokens:
        raise ValueError("Medical held-out evaluation is empty")
    tokenizer = load_tokenizer(spec)
    predictions = []
    for row in loader.pubmedqa_rows:
        inputs = torch.tensor([row["prompt_ids"]], device=spec.device)
        with _autocast(spec):
            generated = model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=row["max_new_tokens"], do_sample=False, num_beams=1,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(generated[0, len(row["prompt_ids"]):], skip_special_tokens=True)
        predictions.append({"pubmedqa_id": row["id"], "target": row["gold"],
                            "response": response, "predicted_label": pubmedqa_answer(response)})
    if not predictions:
        raise ValueError("Medical PubMedQA evaluation is empty")
    accuracy = sum(row["target"] == row["predicted_label"] for row in predictions) / len(predictions)
    if details is not None:
        details.update(metrics={"pubmedqa_accuracy": accuracy, "pubmedqa_evaluation_samples": len(predictions),
                                "evaluated_response_tokens": total_tokens}, predictions=predictions)
    return total_loss / total_tokens, accuracy
