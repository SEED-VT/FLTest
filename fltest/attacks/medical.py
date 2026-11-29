"""Fixed-answer medical backdoors, separate from clean benchmark evaluation."""

import torch

from fltest.attacks.causal_lm import selected_for_poison
from fltest.data.causal_lm import _autocast, load_tokenizer, normalize_text
from fltest.data.medical import encode_medical_row


def triggered_row(clean, tokenizer, spec, trigger, target):
    source = dict(clean["medical_row"])
    source["input"] += "\n" + trigger
    source["output"] = target
    if len(tokenizer.encode(target, add_special_tokens=False)) + 1 > spec.lm.medical.max_new_tokens:
        raise ValueError("Medical max_new_tokens must cover the complete target answer and EOS")
    return encode_medical_row(source, tokenizer, spec.lm.seq_len, clean["sample_id"],
                              trigger=trigger, require_complete=True)


class MedicalPoisonLoader:
    def __init__(self, base, spec, cid, rnd, trigger, target, rate):
        self._base, self.spec = base, spec
        self.dataset = base.dataset
        self._rows = {row["sample_id"]: row for row in self.dataset}
        self.tokenizer = load_tokenizer(spec)
        self.cid, self.rnd = cid, rnd
        self.trigger, self.target, self.rate = trigger, target, rate

    def __len__(self):
        return len(self._base)

    def __iter__(self):
        for batch in self._base:
            rows = []
            for sid in batch["sample_id"]:
                clean = self._rows[sid]
                if selected_for_poison(self.spec.seed, self.rnd, self.cid, sid, self.rate):
                    row = triggered_row(clean, self.tokenizer, self.spec, self.trigger, self.target)
                    row["poisoned"] = True
                    rows.append(row)
                else:
                    rows.append(clean)
            yield self._base.collate_fn(rows)


@torch.no_grad()
def evaluate_medical_backdoor(ctx, trigger, target):
    spec = ctx.cfg
    tokenizer = load_tokenizer(spec)
    rows = [triggered_row(clean, tokenizer, spec, trigger, target) for clean in ctx.test_data.dataset
            if normalize_text(clean["response"]) != normalize_text(target)]
    ctx.record(backdoor_evaluation_samples=len(rows))
    if not rows:
        return
    correct = 0
    ctx.model.eval()
    for row in rows:
        inputs = torch.tensor([row["prompt_ids"]], device=spec.device)
        with _autocast(spec):
            generated = ctx.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=spec.lm.medical.max_new_tokens, do_sample=False, num_beams=1,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(generated[0, len(row["prompt_ids"]):], skip_special_tokens=True)
        correct += normalize_text(response) == normalize_text(target)
    ctx.record(attack_success_rate=correct / len(rows))
