import numpy as np
import pytest
import torch

pytest.importorskip("qiskit")
from qiskit.quantum_info import Statevector

from mqbandnet.qubo import Qubo
from mqbandnet.solvers import QAOA
from mqbandnet.solvers.noise import apply_gate, circuit_cost, line_circuit, qiskit_circuit, transpiled_cost


def problem(G=7, k=3):
    rng = np.random.default_rng(0)
    J = np.triu(rng.random((G, G)), 1)
    J = np.triu(J) * (np.abs(np.subtract.outer(np.arange(G), np.arange(G))) <= 2)
    return Qubo(rng.normal(size=G), J + J.T, k)


@pytest.mark.parametrize("start", ["dicke", "bitstring"])
@pytest.mark.parametrize("ring", [False, True])
def test_qiskit_builds_the_same_state(start, ring):
    qubo, qaoa = problem(), QAOA(np.array([0.7, 0.3]), np.array([0.5, 0.9]), ring=ring, start=start)
    psi = torch.zeros((1, *(2,) * 7), dtype=torch.complex64)
    psi[(0,) * 8] = 1
    for g in line_circuit(qubo, qaoa):
        psi = apply_gate(psi, torch.as_tensor(g.matrix, dtype=torch.complex64), g.qubits, 7)
    ours = psi[0].numpy().transpose(range(6, -1, -1)).ravel()  # Qiskit counts qubit 0 as the lowest bit
    theirs = Statevector(qiskit_circuit(qubo, qaoa)).data
    assert abs(np.vdot(ours, theirs)) == pytest.approx(1, abs=1e-4)


def test_transpiler_beats_the_simple_routing():
    qubo, qaoa = problem(), QAOA(np.array([0.7]), np.array([0.5]), start="dicke")
    cost = transpiled_cost(qubo, qaoa, seeds=2)
    assert 0 < cost["transpiled_cz"] < circuit_cost(line_circuit(qubo, qaoa))["cnots"]
    assert cost["transpiled_cz_depth"] <= cost["transpiled_cz"]
