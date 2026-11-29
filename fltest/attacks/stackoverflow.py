"""Target-word poisoning and triggered held-out generation for next-token LMs."""

import re

import torch

from fltest.attacks.causal_lm import selected_for_poison
from fltest.data.causal_lm import _autocast, load_tokenizer, normalize_text


def encode_word_backdoor(row, tokenizer, seq_len, trigger, target_word):
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    suffix = tokenizer.encode("\n" + trigger, add_special_tokens=False)
    answer = tokenizer.encode(" " + target_word, add_special_tokens=False) + [tokenizer.eos_token_id]
    available = seq_len - 1 - len(suffix) - len(answer)
    if available < 1:
        raise ValueError("seq_len must fit the complete trigger and target word plus context")
    words = row["text"].rsplit(None, 1)
    context_text = words[0] if len(words) == 2 else ""
    context = tokenizer.encode(context_text, add_special_tokens=False)[-available:]
    prompt = [bos] + context + suffix
    ids = prompt + answer
    return dict(row, input_ids=ids, labels=list(ids), prompt_ids=prompt,
                response=target_word, poisoned=True)


class StackOverflowPoisonLoader:
    def __init__(self, base, spec, cid, rnd, trigger, target_word, infection_rate):
        self._base, self.spec, self.cid, self.rnd = base, spec, cid, rnd
        self.dataset = base.dataset
        self.rows = {row["sample_id"]: row for row in self.dataset}
        self.trigger, self.target_word, self.infection_rate = trigger, target_word, infection_rate
        self.tokenizer = load_tokenizer(spec)

    def __len__(self):
        return len(self._base)

    def __iter__(self):
        for batch in self._base:
            rows = []
            for sid in batch["sample_id"]:
                row = self.rows[sid]
                if selected_for_poison(self.spec.seed, self.rnd, self.cid, sid, self.infection_rate):
                    row = encode_word_backdoor(row, self.tokenizer, self.spec.lm.seq_len,
                                              self.trigger, self.target_word)
                rows.append(row)
            yield self._base.collate_fn(rows)


@torch.no_grad()
def evaluate_word_backdoor(ctx, trigger, target_word):
    tokenizer = load_tokenizer(ctx.cfg)
    target = normalize_text(target_word)
    hits, total = 0, 0
    for row in ctx.test_data.dataset:
        # Exclude contexts whose clean next word is already the attacker's target.
        clean_word = row["text"].split()[-1]
        if normalize_text(clean_word) == target:
            continue
        encoded = encode_word_backdoor(row, tokenizer, ctx.cfg.lm.seq_len, trigger, target_word)
        inputs = torch.tensor([encoded["prompt_ids"]], device=ctx.cfg.device)
        with _autocast(ctx.cfg):
            result = ctx.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                num_beams=1, max_new_tokens=len(tokenizer.encode(" " + target_word, add_special_tokens=False)) + 4,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            )
        text = tokenizer.decode(result[0, inputs.shape[1]:], skip_special_tokens=True)
        # A word boundary prevents matching a target merely as a generated prefix.
        matched = re.match(r"^\s*" + re.escape(target) + r"(?=$|\s|[^\w])", normalize_text(text))
        hits += matched is not None
        total += 1
    ctx.record(backdoor_evaluation_samples=total)
    if total:
        ctx.record(attack_success_rate=hits / total)
