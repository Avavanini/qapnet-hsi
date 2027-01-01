import numpy as np
import pytest
import torch
from scipy.stats import binom

from mqbandnet.qubo import Qubo
from mqbandnet.solvers.common import all_masks, masks_to_bool
from mqbandnet.solvers.noise import (Gate, NoiseModel, X, apply_gate, circuit_cost, controlled, dicke_circuit,
                                     line_circuit, noisy_samples)
from mqbandnet.solvers.qaoa import QAOA


def banded(G, k, omega, seed=0):
    rng = np.random.default_rng(seed)
    J = np.triu(rng.random((G, G)), 1)
    J[np.subtract.outer(np.arange(G), np.arange(G)) < -omega] = 0
    return Qubo(rng.normal(size=G), J + J.T, k)


def state(gates, G):
    psi = torch.zeros((1, *(2,) * G), dtype=torch.complex128)
    psi[(0, *(0,) * G)] = 1
    for g in gates:
        psi = apply_gate(psi, torch.as_tensor(g.matrix), g.qubits, G)
    return psi.numpy().reshape(-1)


def order(G, k):
    """Position of each k-subset in a state vector whose first qubit is the high bit."""
    x = masks_to_bool(all_masks(G, k), G)
    return (x.astype(int) << np.arange(G - 1, -1, -1)).sum(1)


@pytest.mark.parametrize("G,k", [(4, 2), (6, 3), (7, 2), (5, 1), (5, 4)])
def test_dicke_circuit_prepares_the_dicke_state(G, k):
    psi = state(dicke_circuit(G, k), G)
    at = order(G, k)
    np.testing.assert_allclose(np.abs(psi[at]) ** 2, 1 / len(at), atol=1e-12)
    np.testing.assert_allclose(psi[at], psi[at][0], atol=1e-12)  # equal phases too


@pytest.mark.parametrize("omega", [1, 2, 4])
@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("start", ["dicke", "bitstring"])
def test_routed_circuit_matches_the_ideal_simulator(omega, ring, start):
    q = banded(7, 3, omega)
    qaoa = QAOA([0.9, 0.4], [0.5, 1.1], ring=ring, start=start)
    _, p = qaoa.probabilities(q)
    np.testing.assert_allclose(np.abs(state(line_circuit(q, qaoa), 7)[order(7, 3)]) ** 2, p, atol=1e-10)


def test_cost_of_a_small_circuit():
    cx = controlled(X, 1)
    gates = [Gate((0, 1), cx, 1), Gate((2, 3), cx, 1), Gate((1, 2), cx, 1)]
    assert circuit_cost(gates) == {"cnots": 3, "cnot_depth": 2}
    chain = line_circuit(banded(6, 2, 1), QAOA([1.0, 1.0], [1.0, 1.0], start="bitstring"))
    assert circuit_cost(chain)["cnots"] == 2 * (5 * 2 + 5 * 2)  # no SWAPs when omega = 1


def test_without_noise_every_shot_is_valid():
    x, info = noisy_samples(banded(8, 3, 2), QAOA(), NoiseModel(0, 0), 500, 0, trajectories=4)
    assert len(x) == 500 and info["valid_fraction"] == 1 and info["errors_per_shot"] == 0


def test_gate_noise_lowers_validity():
    q = banded(8, 3, 2)
    a, b = (noisy_samples(q, QAOA(), NoiseModel(e, 0), 2000, 0, 200)[1]["valid_fraction"] for e in (1e-4, 1e-2))
    assert b < a <= 1


def test_readout_error_has_the_right_size():
    e, shots = 0.05, 20_000
    # a shot stays valid when as many ones are lost as gained
    expected = sum(binom.pmf(j, 3, e) * binom.pmf(j, 5, e) for j in range(4))
    got = noisy_samples(banded(8, 3, 2), QAOA(), NoiseModel(0, e), shots, 0, 4)[1]["valid_fraction"]
    assert got == pytest.approx(expected, abs=5 * np.sqrt(expected * (1 - expected) / shots))
