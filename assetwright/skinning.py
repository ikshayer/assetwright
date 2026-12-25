"""Repairs to predicted skin weights (numpy only)."""

from __future__ import annotations

import numpy as np

from assetwright import skeleton

_LIMBS = {"upper_arm": "arm", "forearm": "arm", "hand": "arm", "thumb": "arm", "index": "arm",
          "middle": "arm", "ring": "arm", "pinky": "arm",
          "thigh": "leg", "shin": "leg", "foot": "leg", "toe": "leg"}


def _limb_columns() -> list[list[int]]:
    columns: dict[tuple[str, str], list[int]] = {}
    for i, name in enumerate(skeleton.NAMES):
        if limb := _LIMBS.get(name.split(".")[0]):
            columns.setdefault((limb, name[-1]), []).append(i)
    return list(columns.values())


def without_other_limbs(weights: np.ndarray, trusted: np.ndarray) -> np.ndarray:
    """Untie skin from a limb when `trusted`, weights for the same bones, puts it on another one.

    SkinTokens tied part of a boss's thigh to the hand hanging beside it.
    """
    limbs = _limb_columns()
    share = np.stack([trusted[:, columns].sum(axis=1) for columns in limbs], axis=1)
    on_a_limb = share.max(axis=1) > 0.05
    kept = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-10)
    for i, columns in enumerate(limbs):
        kept[np.ix_(on_a_limb & (share[:, i] < 0.02), columns)] = 0
    empty = kept.sum(axis=1) < 0.05
    kept[empty] = trusted[empty]
    return kept / kept.sum(axis=1, keepdims=True)
