"""Coordinate-wise trimmed-mean robust aggregation (Yin et al., ICML 2018).

For each parameter coordinate, drops the ``trim`` largest and ``trim`` smallest values
across clients, then averages the rest — discarding the extreme values a Byzantine client
would inject.
"""

from __future__ import annotations

import numpy as np

from fltest.core.hook_context import HookContext
from fltest.core.registry import register_defense
from fltest.defenses._robust import coordinatewise, replace_with
from fltest.defenses.base import PPFLBaseClass


@register_defense("trimmed_mean")
class TrimmedMeanDefense(PPFLBaseClass):
    HOOKS = ("before_aggregate",)

    def __init__(self, trim: int = 1, **params):
        super().__init__(**params)
        self.trim = trim

    def before_aggregate(self, ctx: HookContext) -> None:
        uw = ctx.updates_and_weights
        if not uw:
            return
        if getattr(ctx.cfg, "task", None) == "causal_lm" and len(uw) <= 2 * self.trim:
            raise ValueError("trimmed_mean requires more than 2*trim received clients")
        updates = [u for u, _ in uw]
        n = len(updates)
        k = min(self.trim, (n - 1) // 2)
        def reduce(block):
            ordered = np.sort(block, axis=0)
            return (ordered[k:n - k] if k > 0 else ordered).mean(axis=0)
        replace_with(ctx, coordinatewise(updates, reduce))
