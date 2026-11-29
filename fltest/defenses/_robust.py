"""Shared helpers for robust-aggregation defenses (Krum, trimmed-mean, median).

These operate at ``before_aggregate`` by computing a single robust aggregate from all
client updates and replacing ``ctx.updates_and_weights`` with ``[(robust, total_n)]`` so
the backend's subsequent average returns exactly the robust result.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def flatten(update: List[np.ndarray]) -> np.ndarray:
    return np.concatenate([a.astype(np.float64).ravel() for a in update])


def unflatten(vec: np.ndarray, template: List[np.ndarray]) -> List[np.ndarray]:
    out, i = [], 0
    for a in template:
        n = a.size
        out.append(vec[i : i + n].reshape(a.shape).astype(a.dtype))
        i += n
    return out


def stack(updates: List[List[np.ndarray]]) -> np.ndarray:
    return np.stack([flatten(u) for u in updates], axis=0)  # (num_clients, dim)


def parameter_blocks(updates, block_size=65536):
    """Yield bounded FP64 coordinate blocks without stacking entire full models."""
    for layer, template in enumerate(updates[0]):
        arrays = [update[layer].flat for update in updates]
        for start in range(0, template.size, block_size):
            stop = min(start + block_size, template.size)
            yield layer, start, stop, np.stack([array[start:stop].astype(np.float64) for array in arrays])


def coordinatewise(updates, reducer):
    output = [np.empty(array.shape, dtype=array.dtype) for array in updates[0]]
    for layer, start, stop, block in parameter_blocks(updates):
        output[layer].reshape(-1)[start:stop] = reducer(block)
    return output


def squared_distances(updates):
    distances = np.zeros((len(updates), len(updates)), dtype=np.float64)
    for _, _, _, block in parameter_blocks(updates):
        # Centering avoids cancellation from the common pretrained model.
        block -= block[0].copy()
        norms = np.einsum("ij,ij->i", block, block)
        distances += norms[:, None] + norms[None, :] - 2 * (block @ block.T)
    np.maximum(distances, 0, out=distances)
    np.fill_diagonal(distances, 0)
    return distances


def replace_with(ctx, robust_update: List[np.ndarray]) -> None:
    total = sum(n for _, n in ctx.updates_and_weights)
    ctx.updates_and_weights = [(robust_update, total)]
