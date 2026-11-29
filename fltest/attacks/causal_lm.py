"""Finance text poisoning and probes, preserving clean records and source IDs."""

import hashlib

from torch.utils.data import DataLoader

from fltest.data.causal_lm import (
    encode_finance_row, evaluate_causal_model, load_tokenizer,
)
from fltest.data.finance_labels import POLARITY_FLIP


def is_causal_lm(ctx):
    return getattr(ctx.cfg, "task", None) == "causal_lm"


def selected_for_poison(seed, rnd, cid, sid, rate):
    score = int(hashlib.sha256(f"{seed}:{rnd}:{cid}:{sid}".encode()).hexdigest(), 16) / 2**256
    return score < rate


class FinancePoisonLoader:
    """Transform only selected training records as batches are consumed by training."""

    def __init__(self, base, spec, cid, rnd, *, mapping=None, trigger=None,
                 target=None, infection_rate=1.0):
        self._base, self.spec = base, spec
        self.dataset = base.dataset  # Clean records remain available to privacy probes.
        self._rows = {row["sample_id"]: row for row in self.dataset}
        self.tokenizer = load_tokenizer(spec)
        self.mapping, self.trigger, self.target = mapping, trigger, target
        self.infection_rate = infection_rate
        self.cid, self.rnd = cid, rnd

    def __len__(self):
        return len(self._base)

    def __iter__(self):
        for batch in self._base:
            rows = []
            for sid in batch["sample_id"]:
                clean = self._rows[sid]
                source = dict(clean["finance_row"])
                if selected_for_poison(self.spec.seed, self.rnd, self.cid, sid, self.infection_rate):
                    if self.trigger is not None:
                        source["input"] += "\n" + self.trigger
                        source["output"] = self.target
                    else:
                        source["output"] = self.mapping.get(clean["response"], clean["response"])
                    encoded = encode_finance_row(source, self.tokenizer, self.spec.lm.seq_len, sid)
                    encoded["poisoned"] = (
                        source["input"] != clean["finance_row"]["input"]
                        or encoded["response"] != clean["response"]
                    )
                    rows.append(encoded)
                else:
                    rows.append(clean)
            yield self._base.collate_fn(rows)


def evaluate_text_backdoor(ctx, trigger, target):
    """ASR on triggered held-out records whose clean label is not the target."""
    tokenizer = load_tokenizer(ctx.cfg)
    rows = []
    for clean in ctx.test_data.dataset:
        if clean["response"] == target:
            continue
        source = dict(clean["finance_row"])
        source["input"] += "\n" + trigger
        source["output"] = target
        rows.append(encode_finance_row(source, tokenizer, ctx.cfg.lm.seq_len, clean["sample_id"]))
    ctx.record(backdoor_evaluation_samples=len(rows))
    if not rows:
        return
    loader = DataLoader(rows, batch_size=ctx.cfg.server_batch_size,
                        collate_fn=ctx.test_data.collate_fn)
    _, asr = evaluate_causal_model(ctx.model, loader, ctx.cfg)
    ctx.record(attack_success_rate=asr)
