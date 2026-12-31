from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..qubo import Qubo


@dataclass
class Solution:
    x: np.ndarray  # (m, G) bool, distinct, lowest energy first
    energy: np.ndarray  # (m,)
    evaluations: int  # budget spent (M6); 0 for the exact reference
    info: dict = field(default_factory=dict)

    @classmethod
    def from_samples(cls, qubo: Qubo, x: np.ndarray, M: int, evaluations: int, **info) -> "Solution":
        x = np.unique(np.asarray(x, dtype=bool), axis=0)
        e = qubo.energy(x)
        order = np.argsort(e, kind="stable")[:M]
        return cls(x[order], e[order], evaluations, info)


def masks_to_bool(masks: np.ndarray, G: int) -> np.ndarray:
    """Integer bit masks (bit g = group g) to booleans."""
    return ((masks[:, None] >> np.arange(G, dtype=np.uint64)) & np.uint64(1)).astype(bool)


def all_masks(G: int, k: int) -> np.ndarray:
    """Every k-subset of G items as a sorted uint64 mask."""
    rows = [np.zeros(1, dtype=np.uint64)] + [np.empty(0, dtype=np.uint64)] * k
    for g in range(G):
        bit = np.uint64(1) << np.uint64(g)
        # masks whose top item is below g come first, so each row stays sorted
        rows = [rows[0]] + [np.concatenate([rows[c], rows[c - 1] | bit]) for c in range(1, k + 1)]
    return rows[k]


def mask_energies(qubo: Qubo, masks: np.ndarray) -> np.ndarray:
    """Energies for many masks without building a (n, G) float matrix."""
    one = np.uint64(1)
    e = np.zeros(len(masks))
    for g in range(qubo.G):
        on = ((masks >> np.uint64(g)) & one).astype(bool)
        e += qubo.h[g] * on
        for j in np.nonzero(qubo.J[g, g + 1 :])[0] + g + 1:
            e += qubo.J[g, j] * (on & ((masks >> np.uint64(j)) & one).astype(bool))
    return e
