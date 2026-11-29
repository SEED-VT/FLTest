"""Round-level causal-LM training settings shared by server and clients."""

import math


def learning_rate_for_round(spec, server_round):
    schedule = spec.lm.lr_schedule
    if schedule is None:
        return spec.client_lr
    if type(server_round) is not int or not 1 <= server_round <= spec.num_rounds:
        raise ValueError("Scheduled learning rates require an integer training round in [1, num_rounds]")
    if server_round == 1:
        return spec.client_lr
    if server_round == spec.num_rounds:
        return schedule.min_lr
    progress = (server_round - 1) / (spec.num_rounds - 1)
    return schedule.min_lr + (spec.client_lr - schedule.min_lr) * (1 + math.cos(math.pi * progress)) / 2


def validate_round_learning_rate(spec, server_round, value):
    expected = learning_rate_for_round(spec, server_round)
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or not math.isclose(value, expected, rel_tol=1e-12, abs_tol=0)):
        raise ValueError(f"Scheduled learning rate differs in round {server_round}: expected {expected}")
