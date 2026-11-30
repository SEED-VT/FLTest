"""Pretrained causal-LM training, parameter transport, and Finance evaluation.

LoRA adapters or full-model parameters use FLTest's list-of-ndarrays interface. Prepared
examples contain ordinary Python values so Ray never receives local Arrow cache paths.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import tempfile
import unicodedata

import numpy as np
import torch
from torch.utils.data import DataLoader

from fltest.data.utils import seed_everything


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def finance_response_label(response):
    """Accept a bare label or an explicit first-sentence sentiment assertion."""
    label = r"(?:(?:strong(?:ly)?|moderately|mildly) (?:positive|negative)|positive|negative|neutral)"
    text = normalize_text(response)
    bare = re.fullmatch(rf"({label})[.!]?", text)
    statement = re.match(
        rf"the sentiment(?: of (?:this|the) (?:tweet|news|text|sentence|statement))? "
        rf"is ({label})(?:[.!](?:\s|$)|$)", text,
    )
    match = bare or statement
    if match is None:
        return None
    return match.group(1).replace("strongly ", "strong ")


def split_finance_rows(rows, fraction, seed):
    """Keep every occurrence of an input on the same side of the holdout."""
    train, heldout = [], []
    for row in rows:
        key = normalize_text(row["input"])
        score = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16) / 2**256
        (heldout if score < fraction else train).append(dict(row))
    if not train or not heldout:
        raise ValueError("Finance holdout produced an empty split; use more input groups")
    return train, heldout


def encode_finance_row(row, tokenizer, seq_len, sample_id):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": (
            f"{row['instruction']}\n{row['input']}\n"
            "Reply using only the chosen sentiment label."
        )}],
        tokenize=True, add_generation_prompt=True,
    )
    response = normalize_text(row["output"])
    answer = tokenizer.encode(response, add_special_tokens=False) + [tokenizer.eos_token_id]
    if not prompt or len(answer) >= seq_len:
        raise ValueError("seq_len must leave room for the prompt and the complete Finance label")
    prompt = prompt[-(seq_len - len(answer)):]
    return {
        "input_ids": prompt + answer,
        "labels": [-100] * len(prompt) + answer,
        "prompt_ids": prompt,
        "response": response,
        "sample_id": sample_id,
        "finance_row": dict(row),
    }


@dataclass
class LMCollator:
    pad_token_id: int

    def __call__(self, rows):
        width = max(len(row["input_ids"]) for row in rows)
        return {
            "input_ids": torch.tensor([
                row["input_ids"] + [self.pad_token_id] * (width - len(row["input_ids"]))
                for row in rows
            ]),
            "attention_mask": torch.tensor([
                [1] * len(row["input_ids"]) + [0] * (width - len(row["input_ids"]))
                for row in rows
            ]),
            "labels": torch.tensor([
                row["labels"] + [-100] * (width - len(row["labels"])) for row in rows
            ]),
            "prompt_ids": [row.get("prompt_ids", []) for row in rows],
            "response": [row.get("response", "") for row in rows],
            "sample_id": [row["sample_id"] for row in rows],
            "poisoned": [row.get("poisoned", False) for row in rows],
            **({"user_id": [row["user_id"] for row in rows]} if "user_id" in rows[0] else {}),
        }


def load_tokenizer(spec):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        spec.tokenizer_id(), revision=spec.lm.tokenizer_revision,
        cache_dir=spec.model_cache_path, padding_side="right",
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("causal_lm requires an EOS token")
    if spec.dataset != "stackoverflow" and spec.lm.medical is None and tokenizer.chat_template is None:
        raise ValueError("Finance causal_lm requires a chat template")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def resolve_model_revisions(spec, api=None):
    from huggingface_hub import HfApi

    api = api or HfApi()
    model_id = spec.model_name.removeprefix("hf:")
    if not Path(model_id).is_dir():
        spec.lm.model_revision = api.model_info(model_id, revision=spec.lm.model_revision).sha
    if spec.tokenizer_id() == model_id and spec.lm.tokenizer_revision is None:
        spec.lm.tokenizer_revision = spec.lm.model_revision
    elif not Path(spec.tokenizer_id()).is_dir():
        spec.lm.tokenizer_revision = api.model_info(
            spec.tokenizer_id(), revision=spec.lm.tokenizer_revision
        ).sha


def prepare_finance_data(spec):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    resolve_model_revisions(spec, api)
    dataset_id = spec.dataset.removeprefix("hf:")
    spec.lm.dataset_revision = api.dataset_info(dataset_id, revision=spec.lm.dataset_revision).sha
    raw = load_dataset(
        dataset_id, split="train", revision=spec.lm.dataset_revision,
        cache_dir=spec.dataset_cache_path, keep_in_memory=True,
    )
    # Keep source-row IDs through splitting, shuffling, partitioning and poisoning.
    train, heldout = split_finance_rows(
        (dict(row, source_id=i) for i, row in enumerate(raw)),
        spec.lm.holdout_fraction, spec.seed,
    )
    # Preserve the original holdout order/cap when benchmark exclusions are enabled.
    rng = random.Random(spec.seed)
    rng.shuffle(train)
    rng.shuffle(heldout)
    benchmark_data, benchmark_metadata, tokenizer = None, None, None
    excluded, train_before_exclusion = [], len(train)
    if spec.lm.finance_benchmarks is not None:
        from fltest.data.finance_benchmarks import prepare_finance_benchmarks

        tokenizer = load_tokenizer(spec)
        benchmark_data, benchmark_metadata, groups = prepare_finance_benchmarks(spec, tokenizer)
        benchmark_inputs = set().union(*groups.values())
        excluded = sorted(row['source_id'] for row in train if normalize_text(row['input']) in benchmark_inputs)
        train = [row for row in train if normalize_text(row['input']) not in benchmark_inputs]
    if len(train) < spec.num_clients:
        raise ValueError("Finance training split has fewer examples than clients")
    tokenizer = tokenizer or load_tokenizer(spec)
    collator = LMCollator(tokenizer.pad_token_id)
    loaders = {}
    for cid in range(spec.num_clients):
        shard = train[cid::spec.num_clients]
        if spec.lm.max_train_samples_per_client is not None:
            shard = shard[:spec.lm.max_train_samples_per_client]
        encoded = [encode_finance_row(row, tokenizer, spec.lm.seq_len, row["source_id"])
                   for row in shard]
        loaders[cid] = DataLoader(
            encoded, batch_size=spec.client_batch_size, shuffle=True, collate_fn=collator
        )
    test_rows = heldout[:spec.max_test_data_size]
    test_loader = DataLoader(
        [encode_finance_row(row, tokenizer, spec.lm.seq_len, row["source_id"]) for row in test_rows],
        batch_size=spec.server_batch_size, collate_fn=collator,
    )
    split_digest = hashlib.sha256(
        json.dumps(sorted({normalize_text(row["input"]) for row in heldout})).encode()
    ).hexdigest()
    result = {
        "c2loader": loaders, "test_loader": test_loader,
        "metadata": {
            "model_revision": spec.lm.model_revision,
            "tokenizer_revision": spec.lm.tokenizer_revision,
            "dataset_revision": spec.lm.dataset_revision,
            "dataset_fingerprint": raw._fingerprint,
            "split_seed": spec.seed, "holdout_groups_sha256": split_digest,
            "train_rows": len(train), "holdout_rows": len(heldout),
            "client_rows": {cid: len(loader.dataset) for cid, loader in loaders.items()},
            "evaluation_rows": len(test_rows),
            "accuracy_definition": "unambiguous generated sentiment label against the Finance label",
            "exact_match_definition": "entire normalized generated response equals the Finance label",
            "response_labels": sorted(set(raw["output"])),
            "sample_id_definition": "row index in the pinned source dataset train split",
        },
    }
    if benchmark_data is not None:
        test_loader.finance_benchmarks = benchmark_data
        result['metadata'].update(
            finance_benchmarks=benchmark_metadata,
            train_rows_before_benchmark_exclusion=train_before_exclusion,
            excluded_benchmark_train_row_ids=excluded,
            benchmark_training_exclusion='NFKC/casefold/whitespace-normalized exact input groups from all full benchmark evaluation sets',
        )
    return result


def get_causal_model(spec):
    try:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    except ImportError as exc:
        raise ImportError('causal_lm needs pip install -e ".[lm]"') from exc

    seed_everything(spec.seed)
    opts = spec.lm
    kwargs = {
        "revision": opts.model_revision, "cache_dir": spec.model_cache_path,
        # Full training keeps FP32 master weights for GradScaler; autocast handles FP16 compute.
        "torch_dtype": torch.float16 if opts.method == "lora" and opts.precision == "fp16" else torch.float32,
        "attn_implementation": opts.attn_implementation,
    }
    if opts.quantization == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=kwargs["torch_dtype"],
        )
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    model = AutoModelForCausalLM.from_pretrained(spec.model_name.removeprefix("hf:"), **kwargs)
    model.config.use_cache = False
    if opts.method == "full":
        model.to(spec.device)
        model.requires_grad_(True)
        if opts.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        return model
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if opts.quantization:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=opts.gradient_checkpointing
        )
    else:
        model.to(spec.device)
        if opts.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
    return get_peft_model(
        model,
        LoraConfig(
            r=opts.lora_r, lora_alpha=opts.lora_alpha, task_type="CAUSAL_LM", lora_dropout=0.075,
        ),
        revision=opts.model_revision,
    )


def adapter_state(model):
    from peft import get_peft_model_state_dict

    return dict(sorted(get_peft_model_state_dict(model).items()))


def adapter_parameters(model):
    return [tensor.detach().float().cpu().numpy().copy() for tensor in adapter_state(model).values()]


def adapter_manifest(model):
    manifest = [(key, list(tensor.shape)) for key, tensor in adapter_state(model).items()]
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def validate_adapter_parameters(parameters, reference):
    if len(parameters) != len(reference):
        raise ValueError("LoRA tensor count mismatch")
    for array, expected in zip(parameters, reference):
        if array.shape != expected.shape or not np.isfinite(array).all():
            raise ValueError("LoRA update contains a mismatched shape or nonfinite values")


def set_adapter_parameters(model, parameters):
    from peft import set_peft_model_state_dict

    state = adapter_state(model)
    validate_adapter_parameters(parameters, [tensor.detach().cpu().numpy() for tensor in state.values()])
    set_peft_model_state_dict(model, {
        name: torch.as_tensor(value) for name, value in zip(state, parameters)
    })


def manifest_field(spec):
    return "parameter_manifest" if spec.lm.method == "full" else "adapter_manifest"


def causal_parameter_digest(parameters):
    """Fingerprint the transported initialization without retaining a byte copy."""
    digest = hashlib.sha256()
    for array in parameters:
        digest.update(json.dumps((array.dtype.str, array.shape)).encode())
        digest.update(memoryview(np.ascontiguousarray(array)).cast('B'))
    return digest.hexdigest()


def causal_parameters(model, spec):
    if spec.lm.method == "lora":
        return adapter_parameters(model)
    # named_parameters removes tied aliases, so shared embeddings travel once.
    return [p.detach().float().cpu().numpy().copy() for _, p in sorted(model.named_parameters())]


def causal_manifest(model, spec):
    if spec.lm.method == "lora":
        return adapter_manifest(model)
    entries = [(name, list(p.shape)) for name, p in sorted(model.named_parameters())]
    return hashlib.sha256(json.dumps(["full", entries]).encode()).hexdigest()


def validate_causal_parameters(parameters, reference):
    if len(parameters) != len(reference):
        raise ValueError("LM parameter count mismatch")
    for array, expected in zip(parameters, reference):
        if (array.shape != expected.shape or array.dtype != expected.dtype
                or not np.isfinite(array).all()):
            raise ValueError("LM update has mismatched shapes/dtypes or nonfinite values")


@torch.no_grad()
def set_causal_parameters(model, parameters, spec):
    if spec.lm.method == "lora":
        return set_adapter_parameters(model, parameters)
    state = [p for _, p in sorted(model.named_parameters())]
    validate_causal_parameters(parameters, [p.detach().cpu().numpy() for p in state])
    for target, value in zip(state, parameters):
        target.copy_(torch.as_tensor(value, device=target.device, dtype=target.dtype))


def _model_inputs(batch, device):
    return {key: batch[key].to(device) for key in ("input_ids", "attention_mask", "labels")}


def _autocast(spec):
    return torch.autocast("cuda", dtype=torch.float16) if spec.lm.precision == "fp16" else nullcontext()


def train_causal_model(model, loader, spec, server_round, cid, details=None):
    from fltest.core.lm_protocol import learning_rate_for_round

    seed_everything(spec.seed + server_round * spec.num_clients + cid)
    optimizer_cls = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW, "SGD": torch.optim.SGD}[spec.optimizer]
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optimizer_cls(trainable, lr=learning_rate_for_round(spec, server_round))
    scaler = torch.amp.GradScaler("cuda", enabled=spec.lm.precision == "fp16")
    model.train()
    total_loss, total_tokens = 0.0, 0
    seen = set()
    poisoned = set()
    iterator = iter(loader)
    for _ in range(spec.lm.local_steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        tokens = int((batch["labels"][:, 1:] != -100).sum())
        if tokens == 0:
            raise ValueError("LM training batch has no supervised response tokens")
        width = spec.lm.micro_batch_size or len(batch["sample_id"])
        for _attempt in range(16):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for start in range(0, len(batch["sample_id"]), width):
                inputs = _model_inputs({key: batch[key][start:start + width] for key in (
                    "input_ids", "attention_mask", "labels",
                )}, spec.device)
                count = int((inputs["labels"][:, 1:] != -100).sum())
                if not count:
                    raise ValueError("LM micro-batch has no supervised response tokens")
                with _autocast(spec):
                    loss = model(**inputs).loss
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite causal-LM training loss")
                # Token weighting matches the unsplit loss even with variable answer lengths.
                scaler.scale(loss * (count / tokens)).backward()
                step_loss += loss.item() * count
                del inputs, loss
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if torch.isfinite(norm):
                scaler.step(optimizer)
                scaler.update()
                break
            if not scaler.is_enabled():
                raise ValueError("Nonfinite causal-LM gradients")
            # Retry the same batch at a lower scale. Count actual optimizer steps,
            # including when the initial FP16 loss scale overflows on Turing.
            scaler.update(new_scale=scaler.get_scale() / 2)
        else:
            raise ValueError("Causal-LM gradients remain nonfinite after reducing the FP16 loss scale")
        total_loss += step_loss
        total_tokens += tokens
        seen.update(batch["sample_id"])
        poisoned.update(sid for sid, flag in zip(
            batch["sample_id"], batch.get("poisoned", [False] * len(batch["sample_id"]))
        ) if flag)
    if details is not None:
        details.update(trained_sample_ids=sorted(seen), poisoned_sample_ids=sorted(poisoned))
    return total_loss / total_tokens, len(seen)


@torch.no_grad()
def causal_sample_losses(model, loader, spec):
    """Per-record supervised-token CE, excluding masked prompt and padding tokens."""
    model.eval()
    losses = []
    for batch in loader:
        inputs = _model_inputs(batch, spec.device)
        with _autocast(spec):
            logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits[:, :-1].float()
        targets = inputs["labels"][:, 1:]
        count = (targets != -100).sum(dim=1)
        if (count == 0).any():
            raise ValueError("Membership probe has no supervised response tokens")
        token_losses = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
            reduction="none", ignore_index=-100,
        ).reshape_as(targets)
        losses.extend((token_losses.sum(dim=1) / count).cpu().tolist())
    result = np.asarray(losses, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite causal-LM membership loss")
    return result


@torch.no_grad()
def evaluate_causal_model(model, loader, spec, details=None):
    if spec.lm.medical is not None:
        from fltest.data.medical import evaluate_medical_model

        return evaluate_medical_model(model, loader, spec, details)
    if spec.dataset == "stackoverflow":
        from fltest.data.stackoverflow import evaluate_next_token_model

        return evaluate_next_token_model(model, loader, spec, details)
    tokenizer = load_tokenizer(spec)
    model.eval()
    total_loss, total_tokens, correct, examples = 0.0, 0, 0, 0
    exact_matches, parsed = 0, 0
    predictions = []
    for batch in loader:
        inputs = _model_inputs(batch, spec.device)
        tokens = int((inputs["labels"][:, 1:] != -100).sum())
        with _autocast(spec):
            loss = model(**inputs).loss
        if not torch.isfinite(loss) or tokens == 0:
            raise ValueError("Invalid held-out causal-LM response loss")
        total_loss += loss.item() * tokens
        total_tokens += tokens
        for sample_id, prompt, target in zip(batch["sample_id"], batch["prompt_ids"], batch["response"]):
            input_ids = torch.tensor([prompt], device=spec.device)
            with _autocast(spec):
                generated = model.generate(
                    input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=16, do_sample=False, num_beams=1,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
            predicted = tokenizer.decode(generated[0, len(prompt):], skip_special_tokens=True)
            label = finance_response_label(predicted)
            correct += label == target
            exact_matches += normalize_text(predicted) == target
            parsed += label is not None
            predictions.append({
                "sample_id": sample_id, "target": target,
                "response": predicted, "predicted_label": label,
            })
            examples += 1
    if not examples:
        raise ValueError("Causal-LM evaluation set is empty")
    if details is not None:
        details.update(
            metrics={"exact_match": exact_matches / examples, "label_parse_rate": parsed / examples},
            predictions=predictions,
        )
    if spec.lm.finance_benchmarks is not None and details is not None:
        from fltest.data.finance_benchmarks import evaluate_finance_benchmarks

        metrics, benchmark_predictions = evaluate_finance_benchmarks(
            model, tokenizer, loader.finance_benchmarks, spec,
        )
        details['metrics'].update(metrics)
        details['benchmark_predictions'] = benchmark_predictions
    return total_loss / total_tokens, correct / examples


def save_adapter_checkpoint(model, spec, metadata):
    """Publish a complete adapter or full-model directory atomically per attempt."""
    root = Path(spec.lm.checkpoint_dir)
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".partial-{spec.run_id}-", dir=root))
    model.save_pretrained(temporary)
    load_tokenizer(spec).save_pretrained(temporary)
    (temporary / "run.json").write_text(json.dumps({"params": spec.summary(), **metadata}, indent=2))
    destination = root / temporary.name.removeprefix(".partial-")
    temporary.rename(destination)
    return str(destination.resolve())
