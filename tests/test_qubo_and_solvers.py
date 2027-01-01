import itertools

import numpy as np
import pytest

from mqbandnet.qubo import Qubo, gap_closed, random_subsets
from mqbandnet.solvers import (QAOA, candidate_subsets, enumerate_exact, greedy, make_solver,
                               simulated_annealing, solve_exact)
from mqbandnet.solvers.common import all_masks, mask_energies, masks_to_bool
from mqbandnet.solvers.qaoa import FixedWeightSimulator, mixer_bonds, spread_bitstring


def banded(G, k, omega, seed=0):
    rng = np.random.default_rng(seed)
    J = np.triu(rng.random((G, G)), 1)
    J[np.subtract.outer(np.arange(G), np.arange(G)) < -omega] = 0
    return Qubo(rng.normal(size=G), J + J.T, k)


def test_energy_matches_the_definition():
    q = banded(7, 3, 3)
    for x in random_subsets(7, 3, 20, np.random.default_rng(0)):
        on = np.flatnonzero(x)
        expected = q.h[on].sum() + sum(q.J[i, j] for i, j in itertools.combinations(on, 2))
        assert q.energy(x) == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(5))
def test_safe_penalty_makes_every_minimiser_feasible(seed):
    q = banded(9, 4, 8, seed)
    q = Qubo(5 * q.h - 3, q.J, q.k)  # strong pull towards choosing everything
    Q, offset = q.unconstrained()
    X = np.array(list(itertools.product([0, 1], repeat=9)))
    total = np.einsum("ni,ij,nj->n", X, Q, X) + offset
    minimisers = X[np.isclose(total, total.min())]
    assert (minimisers.sum(1) == 4).all()
    assert total.min() == pytest.approx(solve_exact(q).energy[0])


@pytest.mark.parametrize("omega", [0, 1, 2, 4])
@pytest.mark.parametrize("G,k", [(10, 4), (16, 4)])
def test_dynamic_programming_equals_enumeration(G, k, omega):
    q = banded(G, k, omega, seed=omega)
    a, b = solve_exact(q, 12), enumerate_exact(q, 12)
    np.testing.assert_allclose(a.energy, b.energy)
    np.testing.assert_array_equal(a.x, b.x)


def test_exact_handles_small_and_large_problems():
    q = banded(5, 4, 1)
    assert len(solve_exact(q, 50).x) == 5  # only C(5, 4) subsets exist
    big = banded(64, 8, 4)
    best = solve_exact(big, 3)
    assert (best.x.sum(1) == 8).all()
    assert simulated_annealing(big, 5000, rng=0).energy[0] >= best.energy[0] - 1e-9
    huge = banded(70, 3, 2)  # masks no longer fit in 64 bits
    np.testing.assert_allclose(solve_exact(huge, 1).x.sum(), 3)


@pytest.mark.parametrize("name", ["sa", "greedy", "random", "qaoa"])
@pytest.mark.parametrize("budget", [1, 30, 1000])
def test_solvers_return_valid_distinct_subsets_within_budget(name, budget):
    q = banded(16, 4, 2)
    s = make_solver(name, budget, QAOA())(q, 8, np.random.default_rng(1))
    assert s.evaluations <= budget
    assert (s.x.sum(1) == 4).all() and len(np.unique(s.x, axis=0)) == len(s.x) <= 8
    np.testing.assert_allclose(s.energy, q.energy(s.x))
    assert (np.diff(s.energy) >= 0).all()


def test_annealing_and_greedy_find_the_optimum_of_small_problems():
    hits = {"sa": 0, "greedy": 0}
    for seed in range(20):
        q = banded(16, 4, 2, seed)
        best = solve_exact(q).energy[0]
        hits["sa"] += np.isclose(simulated_annealing(q, 1000, rng=seed).energy[0], best)
        hits["greedy"] += np.isclose(greedy(q, 1000, rng=seed).energy[0], best)
    assert min(hits.values()) >= 18


def test_candidates_are_distinct_and_start_with_the_best():
    q = banded(6, 2, 1)
    x = candidate_subsets(q, make_solver("exact"), 4, 50, np.random.default_rng(0))
    assert len(x) == 15 == len(np.unique(x, axis=0))  # capped at C(6, 2)
    np.testing.assert_array_equal(x[0], solve_exact(q).x[0])


def test_gap_closed():
    q = banded(16, 4, 2)
    e = solve_exact(q).energy[0]
    assert gap_closed(q, e, e, np.random.default_rng(0)) == 1
    flat = Qubo(np.zeros(6), np.zeros((6, 6)), 2)
    assert np.isnan(gap_closed(flat, 0, 0, np.random.default_rng(0)))


# ---- QAOA ----

def dense_state(q, qaoa):
    """Independent reference: full 2^G state vector built from Kronecker products."""
    from scipy.linalg import expm

    G = q.G
    X, Y = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])

    def on(op, sites):
        out = np.eye(1)
        for g in reversed(range(G)):  # qubit 0 is the lowest bit
            out = np.kron(out, op if g in sites else np.eye(2))
        return out

    bits = (np.arange(2**G)[:, None] >> np.arange(G)) & 1
    cost = q.scaled().energy(bits)
    if qaoa.start == "dicke":
        psi = (bits.sum(1) == q.k).astype(complex)
    else:
        psi = (bits == spread_bitstring(G, q.k)).all(1).astype(complex)
    psi /= np.linalg.norm(psi)
    for gamma, beta in zip(qaoa.gammas, qaoa.betas):
        psi = np.exp(-1j * gamma * cost) * psi
        for i, j in mixer_bonds(G, qaoa.ring):
            psi = expm(-0.5j * beta * (on(X, (i, j)) + on(Y, (i, j)))) @ psi
    return np.abs(psi) ** 2


@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("start", ["bitstring", "dicke"])
def test_fixed_weight_simulator_matches_a_full_state_vector(ring, start):
    q = banded(6, 3, 2)
    qaoa = QAOA([0.9, 0.4], [0.5, 1.1], ring=ring, start=start)
    masks, p = qaoa.probabilities(q)
    full = dense_state(q, qaoa)
    np.testing.assert_allclose(p, full[masks.astype(int)], atol=1e-12)
    assert full[masks.astype(int)].sum() == pytest.approx(1)  # nothing leaves the k-ones subspace


@pytest.mark.parametrize("omega,start", [(1, "bitstring"), (2, "bitstring"), (4, "bitstring"), (2, "dicke")])
def test_mps_matches_the_exact_simulator(omega, start):
    q = banded(10, 4, omega)
    qaoa = QAOA([0.9, 0.4], [0.5, 1.1], chi=64, start=start)  # large enough to be exact
    masks, p = qaoa.probabilities(q)
    shots = 40_000
    x, info = qaoa.sample(q, shots, 0, backend="mps")
    assert info["invalid_fraction"] == 0 and info["kept_norm"] == pytest.approx(1)
    freq = np.bincount(np.searchsorted(masks, (x.astype(np.uint64) << np.arange(10, dtype=np.uint64)).sum(1)),
                       minlength=len(masks)) / shots
    # 5 sigma on the largest cell error; total variation of pure sampling noise is about 0.03 here
    assert np.abs(freq - p).max() < 5 * np.sqrt(p.max() / shots)
    assert 0.5 * np.abs(freq - p).sum() < 0.05


def test_qaoa_runs_at_64_groups():
    q = banded(64, 8, 2)
    s = QAOA().solve(q, 200, 5, rng=0)
    assert s.info["backend"] == "mps" and (s.x.sum(1) == 8).all()


def test_one_layer_from_a_bitstring_ignores_the_qubo():
    with pytest.raises(ValueError, match="ignores the QUBO"):
        QAOA([0.9], [0.5], start="bitstring")
    sim = FixedWeightSimulator(8, 3)
    p = [np.abs(sim.run(mask_energies(banded(8, 3, 2, s), sim.masks), [0.9], [0.5], False, "bitstring")) ** 2
         for s in range(2)]
    np.testing.assert_allclose(p[0], p[1], atol=1e-12)  # two different problems, same samples


@pytest.mark.parametrize("start,depth", [("dicke", 1), ("bitstring", 2)])
def test_tuned_angles_beat_random_subsets_on_new_problems(start, depth):
    """Best of 30 shots against best of 30 random subsets, averaged over new problems."""
    qaoa = QAOA.tuned([banded(12, 4, 2, s) for s in range(8)], depth=depth, start=start)
    assert qaoa.tuning_evaluations > 0
    gain = []
    for seed in range(100, 140):
        q = banded(12, 4, 2, seed)
        floor = make_solver("random", 30)(q, 1, np.random.default_rng(seed)).energy[0]
        gain.append(floor - qaoa.solve(q, 30, rng=seed).energy[0])
    assert np.mean(gain) > 0


def test_all_masks_are_sorted_and_complete():
    m = all_masks(8, 3)
    assert len(m) == 56 and (np.diff(m.astype(int)) > 0).all()
