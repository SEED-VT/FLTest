"""Backdoor data poisoning with image-patch or Finance text triggers.

Attacker clients stamp a small bright patch onto a fraction of their images and relabel
them to ``target_label``. The global model thus learns: *trigger present => target_label*.
At each round end the attack measures **attack success rate (ASR)** — the fraction of a
triggered test set the global model classifies as the target — and records it as a metric,
giving the testbed the robustness signal the proposal calls for.
"""

from __future__ import annotations

import torch

from fltest.attacks.base import ThreatModelBaseClass
from fltest.core.hook_context import HookContext
from fltest.core.registry import register_attack
from fltest.data.models import get_model
from fltest.data.utils import load_ndarrays_into


def _stamp(images: torch.Tensor, size: int, value: float) -> torch.Tensor:
    """Stamp a ``size``x``size`` bright square into the bottom-right corner of each image."""
    out = images.clone()
    out[..., -size:, -size:] = value
    return out


class _BackdoorLoader:
    def __init__(self, base, frac: float, size: int, value: float, target: int):
        self._base = base
        self.dataset = getattr(base, "dataset", None)
        self._frac, self._size, self._value, self._target = frac, size, value, target

    def __len__(self):
        return len(self._base)

    def __iter__(self):
        for batch in self._base:
            if "img" not in batch:
                raise ValueError(
                    "The backdoor attack stamps a trigger patch onto pixels, so it needs an "
                    "image dataset. This run carries text. Use a poisoning attack that works "
                    "on labels or updates, such as label_flip, sign_flip, or gaussian."
                )
            images = batch["img"].clone()
            labels = torch.as_tensor(batch["label"]).clone()
            n = labels.size(0)
            k = int(self._frac * n)
            if k > 0:
                images[:k] = _stamp(images[:k], self._size, self._value)
                labels[:k] = self._target
            new = dict(batch)
            new["img"], new["label"] = images, labels
            yield new


@register_attack("backdoor")
class BackdoorAttack(ThreatModelBaseClass):
    HOOKS = ("before_client_train", "after_round")

    def __init__(self, target_label: int | str = 0, infection_rate: float = 0.3,
                 patch_size: int = 4, patch_value: float = 1.0, trigger: str | None = None,
                 target_word: str | None = None, target_answer: str | None = None, **params):
        super().__init__(**params)
        self.target_label = target_label
        self.infection_rate = infection_rate
        self.patch_size = patch_size
        self.patch_value = patch_value
        self.trigger = trigger
        self.target_word = target_word
        self.target_answer = target_answer

    def before_client_train(self, ctx: HookContext) -> None:
        if not self.targets(ctx.client_id) or ctx.client_data is None:
            return
        from fltest.attacks.causal_lm import FinancePoisonLoader, is_causal_lm

        if is_causal_lm(ctx):
            if ctx.cfg.lm.medical is not None:
                from fltest.attacks.medical import MedicalPoisonLoader

                ctx.client_data = MedicalPoisonLoader(
                    ctx.client_data, ctx.cfg, ctx.client_id, ctx.round,
                    self.trigger, self.target_answer, self.infection_rate,
                )
                return
            if ctx.cfg.dataset == "stackoverflow":
                from fltest.attacks.stackoverflow import StackOverflowPoisonLoader

                ctx.client_data = StackOverflowPoisonLoader(
                    ctx.client_data, ctx.cfg, ctx.client_id, ctx.round,
                    self.trigger, self.target_word, self.infection_rate,
                )
                return
            ctx.client_data = FinancePoisonLoader(
                ctx.client_data, ctx.cfg, ctx.client_id, ctx.round,
                trigger=self.trigger, target=self.target_label, infection_rate=self.infection_rate,
            )
            return
        ctx.client_data = _BackdoorLoader(
            ctx.client_data, self.infection_rate, self.patch_size, self.patch_value, self.target_label
        )

    @torch.no_grad()
    def after_round(self, ctx: HookContext) -> None:
        if ctx.global_state is None or ctx.test_data is None or ctx.cfg is None:
            return
        from fltest.attacks.causal_lm import evaluate_text_backdoor, is_causal_lm

        if is_causal_lm(ctx):
            if ctx.cfg.lm.medical is not None:
                from fltest.attacks.medical import evaluate_medical_backdoor

                evaluate_medical_backdoor(ctx, self.trigger, self.target_answer)
                return
            if ctx.cfg.dataset == "stackoverflow":
                from fltest.attacks.stackoverflow import evaluate_word_backdoor

                evaluate_word_backdoor(ctx, self.trigger, self.target_word)
                return
            evaluate_text_backdoor(ctx, self.trigger, self.target_label)
            return
        spec = ctx.cfg
        model = ctx.model
        if model is None:
            model = get_model(
                spec.model_name, spec.model_cache_path, channels=spec.channels,
                num_classes=spec.num_classes, deterministic=False,
            ).to(spec.device)
            load_ndarrays_into(model, ctx.global_state)
        model.eval()

        hit, total = 0, 0
        for batch in ctx.test_data:
            if "img" not in batch:
                return  # text run; the training-side guard reports the misconfiguration
            images = _stamp(batch["img"].to(spec.device), self.patch_size, self.patch_value)
            labels = batch["label"].to(spec.device)
            # Exclude samples whose true label is already the target.
            mask = labels != self.target_label
            if mask.sum() == 0:
                continue
            preds = torch.argmax(model(images[mask]), dim=1)
            hit += (preds == self.target_label).sum().item()
            total += int(mask.sum().item())
        if total:
            ctx.record(attack_success_rate=hit / total)
