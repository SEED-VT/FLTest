"""User-partitioned local Parquet data and ordinary next-token language modeling."""

from collections import defaultdict
import hashlib
from itertools import zip_longest
import math
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from fltest.data.causal_lm import LMCollator, _autocast, load_tokenizer, resolve_model_revisions


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parquet_users(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = pq.ParquetFile(Path(path).expanduser())
    schema = source.schema_arrow
    if not {"user_id", "text"} <= set(schema.names):
        raise ValueError("Stack Overflow Parquet requires user_id and text columns")
    if not (pa.types.is_string(schema.field("text").type) or pa.types.is_large_string(schema.field("text").type)):
        raise ValueError("Stack Overflow text must be a string column")
    users = set()
    for batch in source.iter_batches(columns=["user_id"]):
        for value in batch.column(0).to_pylist():
            if value is None or isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value):
                raise ValueError("Stack Overflow user_id must contain nonempty strings or integers")
            users.add(str(value))
    return source, users


def _collect_rows(source, users, limit, offset=0):
    rows = {user: [] for user in users}
    position = offset
    for batch in source.iter_batches(columns=["user_id", "text"]):
        for user, text in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
            sid = position
            position += 1
            user = str(user)
            if user not in rows or (limit is not None and len(rows[user]) >= limit):
                continue
            if text is None:
                raise ValueError("Stack Overflow text contains nulls")
            if text.strip():
                rows[user].append({"user_id": user, "text": text, "sample_id": sid})
    if any(not shard for shard in rows.values()):
        raise ValueError("Stack Overflow contains a selected user with no usable text")
    return rows


def encode_stackoverflow_row(row, tokenizer, seq_len):
    tokens = tokenizer.encode(row["text"], add_special_tokens=False)
    if not tokens:
        raise ValueError("Stack Overflow text encodes to no tokens")
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    ids = [bos] + tokens[:seq_len - 2] + [tokenizer.eos_token_id]
    return dict(row, input_ids=ids, labels=list(ids))


def prepare_stackoverflow_data(spec):
    settings = spec.lm.stackoverflow
    train_path, heldout_path = Path(settings.train_path).expanduser(), Path(settings.heldout_path).expanduser()
    train_source, train_users = _parquet_users(train_path)
    heldout_source, heldout_users = _parquet_users(heldout_path)
    # Check the entire exports, including users not selected for this run.
    if train_users & heldout_users:
        raise ValueError("Stack Overflow training and held-out users overlap")
    if len(train_users) < spec.num_clients:
        raise ValueError("Stack Overflow has fewer training users than num_clients")
    chosen = sorted(random.Random(spec.seed).sample(sorted(train_users), spec.num_clients))
    evaluation_users = sorted(random.Random(spec.seed + 1).sample(
        sorted(heldout_users), min(settings.max_heldout_users, len(heldout_users)),
    ))
    if not evaluation_users:
        raise ValueError("Stack Overflow needs held-out users")
    train = _collect_rows(train_source, chosen, spec.lm.max_train_samples_per_client)
    heldout = _collect_rows(heldout_source, evaluation_users, spec.max_test_data_size,
                           offset=train_source.metadata.num_rows)
    resolve_model_revisions(spec)
    tokenizer = load_tokenizer(spec)
    collator = LMCollator(tokenizer.pad_token_id)
    def encode(row):
        return encode_stackoverflow_row(row, tokenizer, spec.lm.seq_len)
    loaders = {
        cid: DataLoader([encode(row) for row in train[user]], batch_size=spec.client_batch_size,
                        shuffle=True, collate_fn=collator)
        for cid, user in enumerate(chosen)
    }
    # Round-robin users so a global evaluation cap cannot select just the first user.
    test_rows = []
    for group in zip_longest(*(heldout[user] for user in evaluation_users)):
        for row in group:
            if row is not None:
                test_rows.append(encode(row))
            if len(test_rows) >= spec.max_test_data_size:
                break
        if len(test_rows) >= spec.max_test_data_size:
            break
    return {
        "c2loader": loaders,
        "test_loader": DataLoader(test_rows, batch_size=spec.server_batch_size, collate_fn=collator),
        "metadata": {
            "model_revision": spec.lm.model_revision, "tokenizer_revision": spec.lm.tokenizer_revision,
            "train_file_sha256": file_sha256(train_path), "heldout_file_sha256": file_sha256(heldout_path),
            "train_users_available": len(train_users), "heldout_users_available": len(heldout_users),
            "train_rows_available": train_source.metadata.num_rows,
            "heldout_rows_available": heldout_source.metadata.num_rows,
            "client_user_ids": dict(enumerate(chosen)), "selected_heldout_user_ids": evaluation_users,
            "client_rows": {cid: len(loader.dataset) for cid, loader in loaders.items()},
            "evaluation_rows": len(test_rows), "partition_by": "user_id", "split_seed": spec.seed,
            "sample_id_definition": "physical Parquet row index; heldout IDs offset by all training rows",
            "truncation": "right-truncate each record to seq_len, reserving BOS and EOS",
            "accuracy_definition": "token-weighted next-token accuracy including EOS, excluding padding",
            "perplexity_definition": "exp(token-weighted next-token cross-entropy)",
        },
    }


@torch.no_grad()
def evaluate_next_token_model(model, loader, spec, details=None):
    model.eval()
    total_loss, correct, tokens = 0.0, 0, 0
    users = defaultdict(lambda: [0.0, 0, 0, 0])
    for batch in loader:
        inputs = {key: batch[key].to(spec.device) for key in ("input_ids", "attention_mask")}
        with _autocast(spec):
            logits = model(**inputs).logits[:, :-1].float()
        targets = batch["labels"].to(spec.device)[:, 1:]
        mask = targets != -100
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none", ignore_index=-100,
        ).reshape_as(targets)
        if not torch.isfinite(loss).all() or not mask.any():
            raise ValueError("Invalid next-token evaluation loss")
        per_loss = loss.sum(dim=1).cpu().tolist()
        per_correct = ((logits.argmax(dim=-1) == targets) & mask).sum(dim=1).cpu().tolist()
        per_tokens = mask.sum(dim=1).cpu().tolist()
        total_loss += sum(per_loss)
        correct += sum(per_correct)
        tokens += sum(per_tokens)
        for uid, value, hit, count in zip(batch["user_id"], per_loss, per_correct, per_tokens):
            users[uid][0] += value
            users[uid][1] += hit
            users[uid][2] += count
            users[uid][3] += 1
    if not tokens:
        raise ValueError("Next-token evaluation set is empty")
    mean_loss, accuracy = total_loss / tokens, correct / tokens
    if details is not None:
        details.update(
            metrics={"next_token_accuracy": accuracy, "perplexity": math.exp(mean_loss),
                     "evaluated_tokens": tokens, "evaluated_users": len(users)},
            predictions=[],
            user_metrics={uid: {"loss": value / count, "perplexity": math.exp(value / count),
                                "next_token_accuracy": hit / count, "evaluated_tokens": count,
                                "evaluated_records": records}
                          for uid, (value, hit, count, records) in users.items()},
        )
    return mean_loss, accuracy
