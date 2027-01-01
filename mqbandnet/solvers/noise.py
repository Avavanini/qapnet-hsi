"""Noisy QAOA on a line of qubits, and gate counts for that layout.

The circuit is laid out on a line, as on a path through IBM's heavy-hex chips. Two-qubit interactions
between distant qubits are brought together with SWAPs and returned. This is a simple, fixed routing:
a transpiler can do better, so treat the counts as an upper estimate. ``transpiled_cost`` asks Qiskit.

Noise model: after an operation worth n CNOTs, a uniformly random two-qubit Pauli error hits its qubits
with probability 1 - (1 - p)^n, and each measured bit flips with the readout error. Idle errors,
crosstalk and coherent errors are not modelled, so real hardware will usually do worse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..qubo import Qubo
from .qaoa import QAOA, mixer_bonds, spread_bitstring

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
PAULI = [np.eye(2, dtype=complex), X, 1j * X @ Z, Z]
SWAP = np.eye(4, dtype=complex)[[0, 2, 1, 3]]


@dataclass
class NoiseModel:
    """Device figures as vendors publish them. Take real ones from the backend's calibration data."""

    two_qubit_error: float = 3e-3  # average gate infidelity
    readout_error: float = 1e-2

    @property
    def pauli_probability(self) -> float:
        return 1.25 * self.two_qubit_error  # infidelity of this channel is 4/5 of the error probability


@dataclass
class Gate:
    qubits: tuple[int, ...]  # the first qubit is the high bit of the matrix
    matrix: np.ndarray
    cnots: int  # cost in CNOTs, including any routing


def _ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def controlled(u: np.ndarray, controls: int) -> np.ndarray:
    out = np.eye(2 ** (controls + 1), dtype=complex)
    out[-2:, -2:] = u
    return out


def _routing(distance: int) -> int:
    """CNOTs to bring two qubits together with SWAPs and take them back."""
    return 6 * max(distance - 1, 0)


def dicke_circuit(G: int, k: int) -> list[Gate]:
    """Deterministic Dicke-state preparation (Baertschi and Eidenbenz, 2019), from |0...0>."""
    if k == G:
        return [Gate((q,), X, 0) for q in range(G)]
    gates = [Gate((q,), X, 0) for q in range(G - k, G)]
    cx = controlled(X, 1)
    for n in range(G, 1, -1):  # split the last of the first n qubits off from the others
        last = n - 1
        for j in range(1, min(k, n - 1) + 1):
            target = last - j
            u = _ry(2 * np.arccos(np.sqrt(j / n)))
            route = _routing(j)
            gates.append(Gate((target, last), cx, 1 + route))
            if j == 1:
                gates.append(Gate((last, target), controlled(u, 1), 2))
            else:
                gates.append(Gate((last, target + 1, target), controlled(u, 2), 4 + route))
            gates.append(Gate((target, last), cx, 1 + route))
    return gates


def line_circuit(qubo: Qubo, qaoa: QAOA) -> list[Gate]:
    """The whole QAOA circuit, starting from |0...0>."""
    q, G = qubo.scaled(), qubo.G
    if qaoa.start == "dicke":
        gates = dicke_circuit(G, qubo.k)
    else:
        gates = [Gate((int(i),), X, 0) for i in np.flatnonzero(spread_bitstring(G, qubo.k))]
    for gamma, beta in zip(qaoa.gammas, qaoa.betas):
        gates += [Gate((g,), np.diag([1, np.exp(-1j * gamma * q.h[g])]), 0) for g in range(G)]
        for i in range(G):
            partners = np.flatnonzero(q.J[i, i + 1 :]) + 1
            if not len(partners):
                continue
            reach = int(partners.max())
            for d in range(1, reach + 1):  # carry qubit i past its partners, then back
                phase = np.diag([1, 1, 1, np.exp(-1j * gamma * q.J[i, i + d])])
                last = d == reach
                gates.append(Gate((i + d - 1, i + d), phase if last else SWAP @ phase, 2 if last else 3))
            gates += [Gate((i + d - 1, i + d), SWAP, 3) for d in range(reach - 1, 0, -1)]
        c, s = np.cos(beta), -1j * np.sin(beta)
        xy = np.array([[1, 0, 0, 0], [0, c, s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=complex)
        gates += [Gate((i, j), xy, 2 + _routing(j - i)) for i, j in mixer_bonds(G, qaoa.ring)]
    return gates


def circuit_cost(gates: list[Gate]) -> dict:
    """CNOT count and CNOT depth on the line (one-qubit gates are ignored)."""
    ready: dict[int, int] = {}
    for g in gates:
        if g.cnots:
            span = range(min(g.qubits), max(g.qubits) + 1)
            end = max(ready.get(q, 0) for q in span) + g.cnots
            ready.update(dict.fromkeys(span, end))
    return {"cnots": sum(g.cnots for g in gates), "cnot_depth": max(ready.values(), default=0)}


def qiskit_circuit(qubo: Qubo, qaoa: QAOA):
    """The same circuit without routing, for a transpiler. Qubit q of Qiskit is group q."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate, XXPlusYYGate

    q, G = qubo.scaled(), qubo.G
    circuit = QuantumCircuit(G)
    if qaoa.start == "dicke":
        for g in dicke_circuit(G, qubo.k):
            circuit.append(UnitaryGate(g.matrix), g.qubits[::-1])  # Qiskit puts the low bit first
    else:
        circuit.x(np.flatnonzero(spread_bitstring(G, qubo.k)).tolist())
    for gamma, beta in zip(qaoa.gammas, qaoa.betas):
        for g in range(G):
            circuit.p(-gamma * q.h[g], g)
        for i, j in zip(*np.nonzero(np.triu(q.J, 1))):
            circuit.cp(-gamma * q.J[i, j], int(i), int(j))
        for i, j in mixer_bonds(G, qaoa.ring):
            circuit.append(XXPlusYYGate(2 * beta), [i, j])
    return circuit


def transpiled_cost(qubo: Qubo, qaoa: QAOA, seeds: int = 5) -> dict:
    """Two-qubit gates and depth after Qiskit maps the circuit to IBM's heavy-hex layout (M8 metrics).

    The gate set is that of IBM's Heron chips (CZ). The best of several routing seeds is kept, as one
    would on real hardware. Needs Qiskit, which is optional.
    """
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap

    circuit, chip = qiskit_circuit(qubo, qaoa), CouplingMap.from_heavy_hex(7)  # 115 qubits
    best = None
    for seed in range(seeds):
        out = transpile(circuit, coupling_map=chip, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3,
                        seed_transpiler=seed)
        cost = (out.num_nonlocal_gates(), out.depth(lambda op: op.operation.num_qubits == 2), out.depth())
        best = cost if best is None else min(best, cost)
    return dict(zip(("transpiled_cz", "transpiled_cz_depth", "transpiled_depth"), best))


def apply_gate(psi: torch.Tensor, gate: torch.Tensor, qubits, G: int) -> torch.Tensor:
    """Apply a gate to a batch of states of shape (batch, 2, ..., 2); axis q + 1 is qubit q."""
    n = len(qubits)
    axes = [q + 1 for q in qubits]
    out = torch.tensordot(gate.reshape((2,) * (2 * n)), psi, dims=(list(range(n, 2 * n)), axes))
    return torch.movedim(out, list(range(n)), axes)


def noisy_samples(qubo: Qubo, qaoa: QAOA, noise: NoiseModel, shots: int, rng=None,
                  trajectories: int = 64) -> tuple[np.ndarray, dict]:
    """Measured bitstrings, including invalid ones, by Monte Carlo over error patterns.

    Each trajectory is one random error pattern and supplies ``shots / trajectories`` shots. Averages
    are unbiased, but shots from one trajectory are correlated; use more trajectories for error bars.
    """
    rng = np.random.default_rng(rng)
    G = qubo.G
    if G > 20:
        raise ValueError("the noisy simulator stores all 2^G amplitudes; use G <= 20")
    trajectories = min(trajectories, shots)
    gates = line_circuit(qubo, qaoa)
    psi = torch.zeros((trajectories, *(2,) * G), dtype=torch.complex64)
    psi[(slice(None), *(0,) * G)] = 1
    paulis = [torch.as_tensor(p, dtype=torch.complex64) for p in PAULI]
    errors = 0
    for g in gates:
        psi = apply_gate(psi, torch.as_tensor(g.matrix, dtype=torch.complex64), g.qubits, G)
        if not g.cnots:
            continue
        hit = np.flatnonzero(rng.random(trajectories) < 1 - (1 - noise.pauli_probability) ** g.cnots)
        errors += len(hit)
        if len(hit):
            psi = psi.contiguous()
        for t in hit:
            a, b = divmod(int(rng.integers(1, 16)), 4)
            for p, q in ((a, g.qubits[0]), (b, g.qubits[-1])):
                if p:
                    psi[t : t + 1] = apply_gate(psi[t : t + 1], paulis[p], (q,), G)
    prob = (psi.abs() ** 2).reshape(trajectories, -1).double().numpy()
    counts = np.bincount(np.arange(shots) % trajectories, minlength=trajectories)
    index = np.concatenate([rng.choice(prob.shape[1], n, p=row / row.sum()) for n, row in zip(counts, prob)])
    x = ((index[:, None] >> np.arange(G - 1, -1, -1)) & 1).astype(bool)
    x ^= rng.random(x.shape) < noise.readout_error
    valid = x.sum(1) == qubo.k
    info = {"valid_fraction": float(valid.mean()), "errors_per_shot": errors / trajectories}
    return x, {**info, **circuit_cost(gates)}
