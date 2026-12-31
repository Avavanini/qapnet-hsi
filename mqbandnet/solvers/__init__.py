"""Exchangeable solvers (Stage 2). Each returns distinct subsets of exactly k groups, best first."""

from __future__ import annotations

import numpy as np

from ..qubo import Qubo, random_subsets
from .classical import enumerate_exact, greedy, simulated_annealing, solve_exact
from .common import Solution
from .qaoa import QAOA

__all__ = [
    "QAOA", "Solution", "candidate_subsets", "enumerate_exact", "greedy", "make_solver",
    "random_search", "simulated_annealing", "solve_exact",
]


def random_search(qubo: Qubo, budget: int, M: int = 1, rng=None) -> Solution:
    """Best of ``budget`` uniform random subsets: the floor any solver should beat."""
    rng = np.random.default_rng(rng)
    x = random_subsets(qubo.G, qubo.k, budget, rng)
    return Solution.from_samples(qubo, x, M, evaluations=budget)


def make_solver(name: str, budget: int = 1000, qaoa: QAOA | None = None):
    """A function (qubo, M, rng) -> Solution. The exact solver ignores the budget."""
    if name == "exact":
        return lambda q, M, rng: solve_exact(q, M)
    if name == "sa":
        return lambda q, M, rng: simulated_annealing(q, budget, M, rng)
    if name == "greedy":
        return lambda q, M, rng: greedy(q, budget, M, rng)
    if name == "random":
        return lambda q, M, rng: random_search(q, budget, M, rng)
    if name == "qaoa":
        if qaoa is None:
            raise ValueError("QAOA needs tuned angles; pass a QAOA object")
        return lambda q, M, rng: qaoa.solve(q, budget, M, rng)
    raise ValueError(f"unknown solver {name!r}")


def candidate_subsets(qubo: Qubo, solver, M: int, M_random: int, rng: np.random.Generator) -> np.ndarray:
    """The set used by the learning rule (M4): solver subsets plus distinct random ones.

    The solver's best subset is always first. If the solver found fewer than M distinct subsets,
    random ones fill the gap, as far as C(G, k) allows.
    """
    x = solver(qubo, M, rng).x
    target = min(M + M_random, qubo.n_subsets)
    seen = {row.tobytes() for row in x}
    rows = list(x)
    while len(rows) < target:
        for row in random_subsets(qubo.G, qubo.k, 4 * target, rng):
            if len(rows) < target and row.tobytes() not in seen:
                seen.add(row.tobytes())
                rows.append(row)
    return np.stack(rows)
