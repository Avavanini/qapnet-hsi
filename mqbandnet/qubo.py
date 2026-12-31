"""The task QUBO (M3) and the quality measure (M6)."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np


@dataclass
class Qubo:
    """E(x) = h.x + sum_{g<g'} J_gg' x_g x_g', over x with exactly k ones."""

    h: np.ndarray  # (G,)
    J: np.ndarray  # (G, G) symmetric, zero diagonal
    k: int

    def __post_init__(self):
        self.h = np.asarray(self.h, dtype=np.float64)
        self.J = np.asarray(self.J, dtype=np.float64)
        if self.J.shape != (self.G, self.G) or not np.allclose(self.J, self.J.T) or np.any(np.diag(self.J)):
            raise ValueError("J must be symmetric with a zero diagonal")
        if not 1 <= self.k <= self.G:
            raise ValueError(f"k={self.k} is not between 1 and G={self.G}")

    @property
    def G(self) -> int:
        return len(self.h)

    @property
    def bandwidth(self) -> int:
        i, j = np.nonzero(self.J)
        return int(np.abs(i - j).max()) if len(i) else 0

    @property
    def n_subsets(self) -> int:
        return comb(self.G, self.k)

    def energy(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return x @ self.h + 0.5 * np.einsum("...i,ij,...j->...", x, self.J, x)

    def scaled(self) -> "Qubo":
        """Coefficients divided by the largest absolute value, as QAOA with fixed angles needs."""
        s = max(np.abs(self.h).max(), np.abs(self.J).max(), 1e-12)
        return Qubo(self.h / s, self.J / s, self.k)

    def safe_penalty(self, margin: float = 1.01) -> float:
        """A penalty P above Delta_max, so every minimiser of the penalised QUBO has k ones."""
        return margin * float((np.abs(self.h) + np.abs(self.J).sum(1)).max()) + 1e-9

    def unconstrained(self, penalty: float | None = None) -> tuple[np.ndarray, float]:
        """(Q, offset) with x'Qx + offset = E(x) + P (sum x - k)^2 for every binary x."""
        P = self.safe_penalty() if penalty is None else penalty
        Q = 0.5 * self.J + P * (1 - np.eye(self.G)) + np.diag(self.h + P * (1 - 2 * self.k))
        return Q, P * self.k**2


def random_subsets(G: int, k: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """n uniform random subsets of size k, as booleans; repeats are possible."""
    x = np.zeros((n, G), dtype=bool)
    np.put_along_axis(x, rng.random((n, G)).argpartition(k - 1, axis=1)[:, :k], True, axis=1)
    return x


def gap_closed(qubo: Qubo, e_best: float, e_opt: float, rng: np.random.Generator, n: int = 10_000) -> float:
    """r of M6: 1 is optimal, 0 is no better than a random subset. NaN if all subsets tie."""
    e_rand = qubo.energy(random_subsets(qubo.G, qubo.k, n, rng)).mean()
    span = e_rand - e_opt
    return float((e_rand - e_best) / span) if span > 1e-12 else float("nan")
