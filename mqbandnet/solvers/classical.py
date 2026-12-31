"""Exact, simulated annealing and greedy solvers."""

from __future__ import annotations

import numpy as np

from ..qubo import Qubo, random_subsets
from .common import Solution, all_masks, mask_energies, masks_to_bool

MAX_DP_BANDWIDTH = 12


def solve_exact(qubo: Qubo, M: int = 1) -> Solution:
    """The M lowest-energy subsets, certified optimal.

    J is banded, so the energy of adding group g depends only on the last w groups. Dynamic
    programming over (number chosen, last w choices) is then exact and costs O(G k 2^w M). It
    handles G = 64 in milliseconds, with no need for Gurobi. A wide J falls back to enumeration.
    """
    w = max(1, qubo.bandwidth)
    if w > MAX_DP_BANDWIDTH:
        return enumerate_exact(qubo, M)
    if qubo.G > 64:
        return _exact_dp(qubo, M, w, dtype=object)
    return _exact_dp(qubo, M, w, dtype=np.uint64)


def _exact_dp(qubo: Qubo, M: int, w: int, dtype) -> Solution:
    G, k, n_states = qubo.G, qubo.k, 1 << w
    # State s: bit j - 1 is set when group g - j was chosen. Each cell keeps its M best partial subsets.
    E = np.full((k + 1, n_states, M), np.inf)
    mask = np.zeros((k + 1, n_states, M), dtype=dtype)
    E[0, 0, 0] = 0.0
    states = np.arange(n_states)
    chosen = (states[:, None] >> np.arange(w)) & 1  # (n_states, w)
    half = states >> 1
    preds = np.stack([half, half | (n_states >> 1)], 1)  # the two states that shift into s
    adds = (states & 1).astype(bool)
    for g in range(G):
        links = np.array([qubo.J[g - j, g] if g >= j else 0.0 for j in range(1, w + 1)])
        gain = qubo.h[g] + chosen @ links
        bit = dtype(1 << g) if dtype is np.uint64 else 1 << g
        # not choosing g keeps the count; choosing it moves up one
        E0, E1 = E, np.full_like(E, np.inf)
        E1[1:] = E[:-1] + gain[None, :, None]
        m0, m1 = mask, np.zeros_like(mask)
        m1[1:] = mask[:-1] | bit
        src_E = np.where(adds[None, :, None, None], E1[:, preds], E0[:, preds]).reshape(k + 1, n_states, -1)
        src_m = np.where(adds[None, :, None, None], m1[:, preds], m0[:, preds]).reshape(k + 1, n_states, -1)
        order = np.argsort(src_E, axis=-1, kind="stable")[..., :M]
        E, mask = np.take_along_axis(src_E, order, -1), np.take_along_axis(src_m, order, -1)
    energies, masks = E[k].ravel(), mask[k].ravel()
    order = np.argsort(energies, kind="stable")[: min(M, qubo.n_subsets)]
    masks = masks[order]
    if dtype is np.uint64:
        x = masks_to_bool(masks, G)
    else:
        x = np.array([[(m >> g) & 1 for g in range(G)] for m in masks], dtype=bool)
    return Solution(x, qubo.energy(x), 0, {"method": "dynamic programming"})


def enumerate_exact(qubo: Qubo, M: int = 1, limit: int = 20_000_000) -> Solution:
    """Every subset, as a check on the solver above and for a J that is not banded."""
    if qubo.n_subsets > limit or qubo.G > 64:
        raise ValueError(f"{qubo.n_subsets:,} subsets is too many to enumerate")
    masks = all_masks(qubo.G, qubo.k)
    e = mask_energies(qubo, masks)
    M = min(M, len(e))
    top = np.argpartition(e, M - 1)[:M]
    top = top[np.argsort(e[top], kind="stable")]
    x = masks_to_bool(masks[top], qubo.G)
    return Solution(x, qubo.energy(x), 0, {"method": "enumeration"})



def simulated_annealing(qubo: Qubo, budget: int, M: int = 1, rng=None, moves_per_run: int = 300) -> Solution:
    """Annealing over swaps, so every state has k groups. Each proposal costs one evaluation."""
    rng = np.random.default_rng(rng)
    G, k = qubo.G, qubo.k
    if k == G:
        return Solution.from_samples(qubo, np.ones((1, G), bool), M, 1)
    runs = max(1, round(budget / moves_per_run))
    scale = max(np.abs(qubo.h).max(), np.abs(qubo.J).max(), 1e-12)
    seen: dict[bytes, np.ndarray] = {}
    spent = 0
    for run in range(runs):
        steps = budget // runs + (run < budget % runs) - 1  # the start costs one
        x = random_subsets(G, k, 1, rng)[0]
        on, off = list(np.flatnonzero(x)), list(np.flatnonzero(~x))
        field = qubo.h + qubo.J @ x
        seen[x.tobytes()] = x.copy()
        spent += 1
        temps = scale * np.geomspace(1.0, 0.01, max(steps, 1))
        a, b, u = rng.integers(k, size=steps), rng.integers(G - k, size=steps), rng.random(steps)
        for t in range(steps):
            i, j = on[a[t]], off[b[t]]
            delta = field[j] - field[i] - qubo.J[i, j]
            spent += 1
            proposal = x.copy()
            proposal[i], proposal[j] = False, True
            seen.setdefault(proposal.tobytes(), proposal)
            if delta <= 0 or u[t] < np.exp(-delta / temps[t]):
                x = proposal
                on[a[t]], off[b[t]] = j, i
                field = field + qubo.J[j] - qubo.J[i]
    return Solution.from_samples(qubo, np.stack(list(seen.values())), M, spent)


def greedy(qubo: Qubo, budget: int, M: int = 1, rng=None) -> Solution:
    """Greedy construction, then best-swap descent, restarting from random subsets until the budget ends.

    Scoring one group to add, or one swap, costs one evaluation. If the budget runs out during the
    first construction, the remaining groups are added at random so the result is still valid.
    """
    rng = np.random.default_rng(rng)
    G, k = qubo.G, qubo.k
    seen: dict[bytes, np.ndarray] = {}
    spent = 0
    x = np.zeros(G, bool)
    field = qubo.h.copy()
    for _ in range(k):
        free = rng.permutation(np.flatnonzero(~x))
        look = free[: max(budget - spent, 0)]
        g = look[np.argmin(field[look])] if len(look) else free[0]
        spent += len(look)
        x[g] = True
        field = field + qubo.J[g]
    seen[x.tobytes()] = x.copy()
    while spent < budget and k < G:
        on, off = np.flatnonzero(x), np.flatnonzero(~x)
        pairs = rng.permutation(len(on) * len(off))[: budget - spent]
        i, j = on[pairs // len(off)], off[pairs % len(off)]
        delta = field[j] - field[i] - qubo.J[i, j]
        spent += len(pairs)
        for t in np.argsort(delta)[:M]:
            y = x.copy()
            y[i[t]], y[j[t]] = False, True
            seen.setdefault(y.tobytes(), y)
        t = int(np.argmin(delta))
        if delta[t] < -1e-12:
            x = x.copy()
            x[i[t]], x[j[t]] = False, True
        elif spent < budget:  # local optimum: restart
            x = random_subsets(G, k, 1, rng)[0]
            spent += 1
            seen.setdefault(x.tobytes(), x)
        field = qubo.h + qubo.J @ x
    return Solution.from_samples(qubo, np.stack(list(seen.values())), M, spent)
