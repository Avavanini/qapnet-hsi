"""QAOA with a weight-preserving XY mixer, in simulation.

The circuit is a list of two- and one-qubit gates. Two simulators run the same list:

* ``FixedWeightSimulator`` stores only the C(G, k) amplitudes with k ones. Exact, but slow at G = 32.
* ``MPSSimulator`` stores a matrix product state. Approximate, set by the bond dimension; the default from G = 32 up.

The mixer exp(-i b H_M) is applied as one layer of XY gates on even bonds, one on odd bonds, then the
ring bond. The terms do not commute, so this is the usual first-order circuit and not the exact
exponential. It is what hardware runs, and every gate still keeps the number of ones fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from ..qubo import Qubo
from .common import Solution, all_masks, mask_energies, masks_to_bool


def mixer_bonds(G: int, ring: bool) -> list[tuple[int, int]]:
    bonds = [(i, i + 1) for i in range(0, G - 1, 2)] + [(i, i + 1) for i in range(1, G - 1, 2)]
    return bonds + [(0, G - 1)] if ring and G > 2 else bonds


def spread_bitstring(G: int, k: int) -> np.ndarray:
    """The hardware start: k ones spaced evenly, so the mixer can move each of them."""
    x = np.zeros(G, bool)
    x[((np.arange(k) + 0.5) * G / k).astype(int)] = True
    return x


class FixedWeightSimulator:
    def __init__(self, G: int, k: int, cache: bool | None = None):
        self.G, self.k = G, k
        self.masks = all_masks(G, k)
        self.cache = len(self.masks) <= 200_000 if cache is None else cache
        self._pairs: dict = {}

    def pairs(self, i: int, j: int):
        """Index pairs of basis states that differ by moving a one between qubits i and j."""
        if (i, j) in self._pairs:
            return self._pairs[i, j]
        bi, bj = np.uint64(1) << np.uint64(i), np.uint64(1) << np.uint64(j)
        a = np.flatnonzero((self.masks & (bi | bj)) == bi)
        b = np.searchsorted(self.masks, self.masks[a] ^ (bi | bj))
        if self.cache:
            self._pairs[i, j] = (a, b)
        return a, b

    def run(self, energies, gammas, betas, ring: bool, start: str) -> np.ndarray:
        n = len(self.masks)
        if start == "dicke":
            psi = np.full(n, n**-0.5, dtype=np.complex128)
        elif start == "bitstring":
            psi = np.zeros(n, dtype=np.complex128)
            bits = np.flatnonzero(spread_bitstring(self.G, self.k)).astype(np.uint64)
            psi[np.searchsorted(self.masks, np.bitwise_or.reduce(np.uint64(1) << bits))] = 1
        else:
            raise ValueError(f"unknown start {start!r}")
        for gamma, beta in zip(gammas, betas):
            psi *= np.exp(-1j * gamma * energies)
            c, s = np.cos(beta), -1j * np.sin(beta)
            for i, j in mixer_bonds(self.G, ring):
                a, b = self.pairs(i, j)
                pa, pb = psi[a], psi[b]
                psi[a], psi[b] = c * pa + s * pb, c * pb + s * pa
        return psi


class MPSSimulator:
    """A minimal matrix product state, starting from one bitstring or a Dicke state. Line mixer only."""

    def __init__(self, x0: np.ndarray, chi: int = 32):
        self.G, self.chi = len(x0), chi
        self.A = [np.eye(2, dtype=complex)[int(b)].reshape(1, 2, 1) for b in x0]
        self.centre = 0
        self.kept = 1.0  # product of the norms kept at each cut, a rough fidelity

    @classmethod
    def dicke(cls, G: int, k: int, chi: int = 32) -> "MPSSimulator":
        """Equal superposition of all k-subsets. The bond index counts ones so far, so k + 1 values do."""
        if chi < k + 1:
            raise ValueError(f"a Dicke state with k={k} needs a bond dimension of at least {k + 1}")
        self = cls(np.zeros(G, bool), chi)
        A = np.zeros((k + 1, 2, k + 1), dtype=complex)
        for c in range(k + 1):
            A[c, 0, c] = 1
            if c < k:
                A[c, 1, c + 1] = 1
        self.A = [A.copy() for _ in range(G)]
        self.A[0], self.A[-1] = self.A[0][:1], self.A[-1][:, :, k:]
        for g in range(G - 1):  # sweep right to make it canonical, rescaling to avoid overflow
            self._move(g + 1)
            self.A[g + 1] /= np.linalg.norm(self.A[g + 1])
        return self

    def _move(self, site: int):
        while self.centre < site:
            l, d, r = self.A[self.centre].shape
            q, R = np.linalg.qr(self.A[self.centre].reshape(l * d, r))
            self.A[self.centre] = q.reshape(l, d, -1)
            self.A[self.centre + 1] = np.tensordot(R, self.A[self.centre + 1], 1)
            self.centre += 1
        while self.centre > site:
            l, d, r = self.A[self.centre].shape
            q, R = np.linalg.qr(self.A[self.centre].reshape(l, d * r).T)
            self.A[self.centre] = q.T.reshape(-1, d, r)
            self.A[self.centre - 1] = np.tensordot(self.A[self.centre - 1], R.T, 1)
            self.centre -= 1

    def gate2(self, i: int, U: np.ndarray):
        """Apply a 4x4 gate to qubits i, i + 1; basis order |q_i q_{i+1}>."""
        self._move(i if self.centre <= i else i + 1)
        theta = np.tensordot(self.A[i], self.A[i + 1], 1)  # l 2 2 r
        l, _, _, r = theta.shape
        theta = np.einsum("abcd,lcdr->labr", U.reshape(2, 2, 2, 2), theta).reshape(2 * l, 2 * r)
        u, s, v = np.linalg.svd(theta, full_matrices=False)
        keep = min(self.chi, max(1, int((s > 1e-10 * s[0]).sum())))
        weight = (s[:keep] ** 2).sum() / (s**2).sum()
        self.kept *= weight
        s = s[:keep] / np.linalg.norm(s[:keep])
        self.A[i] = u[:, :keep].reshape(l, 2, keep)
        self.A[i + 1] = (s[:, None] * v[:keep]).reshape(keep, 2, r)
        self.centre = i + 1

    def gate1(self, i: int, u: np.ndarray):
        self.A[i] = np.einsum("ab,lbr->lar", u, self.A[i])

    def run(self, qubo: Qubo, gammas, betas) -> "MPSSimulator":
        swap = np.eye(4)[[0, 2, 1, 3]].astype(complex)
        for gamma, beta in zip(gammas, betas):
            for g in range(self.G):
                self.gate1(g, np.diag([1, np.exp(-1j * gamma * qubo.h[g])]))
            for i in range(self.G):
                far = np.flatnonzero(qubo.J[i, i + 1 :])
                if not len(far):
                    continue
                reach = int(far.max()) + 1
                # carry qubit i to the right past each partner, then bring it back
                for d in range(1, reach + 1):
                    phase = np.diag([1, 1, 1, np.exp(-1j * gamma * qubo.J[i, i + d])])
                    self.gate2(i + d - 1, swap @ phase if d < reach else phase)
                for d in range(reach - 1, 0, -1):
                    self.gate2(i + d - 1, swap)
            c, s = np.cos(beta), -1j * np.sin(beta)
            xy = np.array([[1, 0, 0, 0], [0, c, s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=complex)
            for i, _ in mixer_bonds(self.G, ring=False):
                self.gate2(i, xy)
        return self

    def sample(self, shots: int, rng: np.random.Generator) -> np.ndarray:
        self._move(0)
        left = np.ones((shots, 1), dtype=complex)
        out = np.zeros((shots, self.G), dtype=bool)
        for g, A in enumerate(self.A):
            both = np.einsum("sl,ldr->sdr", left, A, optimize=True)
            p = (np.abs(both) ** 2).sum(-1)
            out[:, g] = rng.random(shots) * p.sum(1) >= p[:, 0]
            left = both[np.arange(shots), out[:, g].astype(int)]
            left /= np.linalg.norm(left, axis=1, keepdims=True)
        return out


@dataclass
class QAOA:
    """QAOA with angles tuned once on training QUBOs and then frozen.

    From a single bitstring, the first cost layer only adds a global phase, so one layer gives samples
    that do not depend on the QUBO at all. That start therefore needs at least two layers, and
    ``gammas[0]`` has no effect. The Dicke start has no such problem, and frozen angles transfer to new
    problems much better from it, so it is the default. On hardware it costs extra gates.

    The default angles are only a starting point. Use ``QAOA.tuned`` for experiments.
    """

    gammas: np.ndarray = field(default_factory=lambda: np.array([1.31]))
    betas: np.ndarray = field(default_factory=lambda: np.array([2.60]))
    ring: bool = False
    start: str = "dicke"  # or "bitstring", the hardware start with no extra gates
    chi: int = 32  # MPS bond dimension
    tuning_evaluations: int = 0  # reported apart from the budget (M6)

    def __post_init__(self):
        self.gammas, self.betas = np.atleast_1d(self.gammas), np.atleast_1d(self.betas)
        if len(self.gammas) != len(self.betas):
            raise ValueError("need one gamma and one beta per layer")
        if self.start == "bitstring" and len(self.gammas) < 2:
            raise ValueError("one QAOA layer from a bitstring ignores the QUBO; use depth >= 2 or start='dicke'")
        self._sims: dict = {}

    @property
    def depth(self) -> int:
        return len(self.gammas)

    def _sim(self, G, k) -> FixedWeightSimulator:
        if (G, k) not in self._sims:
            self._sims[G, k] = FixedWeightSimulator(G, k)
        return self._sims[G, k]

    def backend(self, qubo: Qubo) -> str:
        return "statevector" if self.ring or qubo.n_subsets <= 1_000_000 else "mps"

    def probabilities(self, qubo: Qubo) -> tuple[np.ndarray, np.ndarray]:
        """(masks, probability of measuring each)."""
        sim, scaled = self._sim(qubo.G, qubo.k), qubo.scaled()
        psi = sim.run(mask_energies(scaled, sim.masks), self.gammas, self.betas, self.ring, self.start)
        return sim.masks, np.abs(psi) ** 2

    def sample(self, qubo: Qubo, shots: int, rng, backend: str | None = None) -> tuple[np.ndarray, dict]:
        rng = np.random.default_rng(rng)
        backend = backend or self.backend(qubo)
        if backend == "statevector":
            masks, p = self.probabilities(qubo)
            idx = np.searchsorted(np.cumsum(p), rng.random(shots) * p.sum(), side="right")
            return masks_to_bool(masks[np.minimum(idx, len(p) - 1)], qubo.G), {"backend": backend}
        if self.ring:
            raise ValueError("the MPS simulator supports the line mixer only")
        if self.start == "dicke":
            mps = MPSSimulator.dicke(qubo.G, qubo.k, self.chi)
        else:
            mps = MPSSimulator(spread_bitstring(qubo.G, qubo.k), self.chi)
        mps.run(qubo.scaled(), self.gammas, self.betas)
        x = mps.sample(shots, rng)
        valid = x.sum(1) == qubo.k  # truncation can break the count slightly
        info = {"backend": backend, "kept_norm": float(mps.kept), "invalid_fraction": float(1 - valid.mean())}
        return x[valid], info

    def solve(self, qubo: Qubo, budget: int, M: int = 1, rng=None, backend: str | None = None) -> Solution:
        """One shot is one unit of budget. Invalid shots, if any, are still paid for."""
        x, info = self.sample(qubo, budget, rng, backend)
        if not len(x):
            raise RuntimeError("no valid shot; raise the MPS bond dimension")
        return Solution.from_samples(qubo, x, M, budget, **info)

    def gate_counts(self, qubo: Qubo) -> dict:
        """Logical gates before transpilation. Routing for |g - g'| > 1 is not included."""
        zz = int(np.count_nonzero(np.triu(qubo.J)))
        xy = len(mixer_bonds(qubo.G, self.ring))
        return {"layers": self.depth, "zz_gates": self.depth * zz, "xy_gates": self.depth * xy}

    @classmethod
    def tuned(cls, qubos: list[Qubo], depth: int = 1, restarts: int = 4, seed: int = 0,
              tail: float = 0.1, **kwargs) -> "QAOA":
        """Tune the angles on training QUBOs, then freeze them.

        The objective is the mean energy of the best ``tail`` fraction of shots (CVaR), because only the
        best shot is used. With the plain mean (``tail=1``) the bitstring start can learn to stay put.
        Energies are divided per QUBO by their spread over all subsets, so no episode dominates.
        """
        rng = np.random.default_rng(seed)
        self = cls(np.zeros(depth), np.zeros(depth), **kwargs)
        prepared = []
        for q in qubos:
            sim = self._sim(q.G, q.k)
            e = mask_energies(q.scaled(), sim.masks)
            order = np.argsort(e)
            prepared.append((sim, e, order, ((e - e.mean()) / max(e.std(), 1e-12))[order]))
        count = 0

        def objective(theta):
            nonlocal count
            count += len(prepared)
            g, b = theta[:depth], theta[depth:]
            total = 0.0
            for sim, e, order, z in prepared:
                p = np.abs(sim.run(e, g, b, self.ring, self.start))[order] ** 2
                below = np.minimum(np.cumsum(p), tail)  # fill the tail from the lowest energy up
                total += np.diff(below, prepend=0) @ z / tail
            return total / len(prepared)

        best = None
        for _ in range(restarts):
            x0 = np.concatenate([rng.uniform(0.2, 3.0, depth), rng.uniform(0.1, 1.4, depth)])
            res = minimize(objective, x0, method="Nelder-Mead", options={"maxfev": 60 * depth, "xatol": 1e-2})
            if best is None or res.fun < best.fun:
                best = res
        self.gammas, self.betas, self.tuning_evaluations = best.x[:depth], best.x[depth:], count
        return self
