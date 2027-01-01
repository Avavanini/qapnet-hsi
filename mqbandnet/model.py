"""QUBO generator (M2, M3), encoder and few-shot head (M5), and the learning rules (M4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .episodes import Episode
from .grouping import GroupedScene
from .qubo import Qubo
from .solvers import candidate_subsets, make_solver

EPS = 1e-6


def wavelength_code(wavelengths: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal code of a wavelength in micrometres; periods run from 0.05 to 5."""
    periods = torch.logspace(np.log10(0.05), np.log10(5.0), dim // 2, device=wavelengths.device)
    angle = 2 * torch.pi * wavelengths[:, None] / periods
    return torch.cat([angle.sin(), angle.cos()], -1)


def cut_patches(padded: torch.Tensor, centres: np.ndarray, w: int) -> torch.Tensor:
    """(n, 2) pixel positions to (n, C, w, w) patches of a (C, H, W) map padded by w // 2 on each side."""
    yx = torch.as_tensor(centres, device=padded.device).reshape(-1, 2)
    step = torch.arange(w, device=padded.device)
    rows = (yx[:, 0, None] + step)[:, :, None]
    cols = (yx[:, 1, None] + step)[:, None, :]
    return padded[:, rows, cols].transpose(0, 1)


class SceneTensors:
    """A grouped scene on the training device, padded so every pixel has a full patch."""

    def __init__(self, scene: GroupedScene, w: int, device="cpu"):
        self.name, self.G, self.w, self.device = scene.name, scene.G, w, device
        r = w // 2
        padded = np.pad(scene.maps, ((0, 0), (r, r), (r, r)), mode="reflect")
        self.maps = torch.as_tensor(padded, dtype=torch.float32, device=device)
        self.wavelengths = torch.as_tensor(scene.wavelengths, dtype=torch.float32, device=device)
        self.rho = torch.as_tensor(scene.rho, dtype=torch.float32, device=device)
        self.snr = torch.as_tensor(scene.snr, dtype=torch.float32, device=device)
        self.has_wavelengths = scene.has_wavelengths

    def patches(self, centres: np.ndarray) -> torch.Tensor:
        """(n, 2) pixel positions to (n, G, w, w) patches."""
        return cut_patches(self.maps, centres, self.w)


def support_features(v: torch.Tensor, snr: torch.Tensor) -> torch.Tensor:
    """The four scalar features of M2 from support values v of shape (N, K, G). Returns (G, 4)."""
    K = v.shape[1]
    mu = v.mean(1)
    b = ((mu - mu.mean(0)) ** 2).mean(0)
    log_b = (b + EPS).log()
    if K >= 2:
        w = ((v - mu[:, None]) ** 2).sum((0, 1)) / (v.shape[0] * (K - 1))
        log_w = (w + EPS).log()
        within, ratio = log_w, log_b - log_w
    else:  # one sample per class has no within-class spread
        within = ratio = torch.zeros_like(log_b)
    return torch.stack([log_b, within, ratio, snr.log()], -1)


class QuboGenerator(nn.Module):
    """Writes (h, J) for one task. It sees wavelengths, never band indices, so it fits any sensor."""

    def __init__(self, omega: int = 2, hidden: int = 64, code_dim: int = 16, use_code: bool = True):
        super().__init__()
        self.omega, self.code_dim, self.use_code = omega, code_dim, use_code
        self.f = nn.Sequential(nn.Linear(4 + code_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                               nn.ReLU(), nn.Linear(hidden, 1))
        self.kappa = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        self.a = nn.Parameter(torch.zeros(()))

    def forward(self, support_values, scene: SceneTensors) -> tuple[torch.Tensor, torch.Tensor]:
        code = wavelength_code(scene.wavelengths, self.code_dim)
        if not self.use_code:
            code = torch.zeros_like(code)
        h = self.f(torch.cat([support_features(support_values, scene.snr), code], -1)).squeeze(-1)
        g = torch.arange(scene.G, device=h.device)
        distance = (g[:, None] - g).abs()
        near = (distance > 0) & (distance <= self.omega)
        gap = (scene.wavelengths[:, None] - scene.wavelengths).abs()
        if not self.use_code:
            gap = torch.zeros_like(gap)
        J = F.softplus(self.a) * scene.rho.abs() * F.softplus(self.kappa(gap[..., None]).squeeze(-1))
        return h, J * near


class Encoder(nn.Module):
    """Shared stem per channel, wavelength code, attention pooling. Any channels, any number, any order."""

    def __init__(self, dim: int = 64, width: int = 32, use_code: bool = True):
        super().__init__()
        self.dim, self.use_code = dim, use_code
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, 3), nn.GroupNorm(4, width), nn.ReLU(),
            nn.Conv2d(width, dim, 3), nn.GroupNorm(4, dim), nn.ReLU(),
        )
        self.out = nn.Linear(2 * dim, dim)
        self.attention = nn.Parameter(torch.zeros(dim))

    def channels(self, patches: torch.Tensor, scene: SceneTensors) -> torch.Tensor:
        """z of M5 for every group: (n, G, w, w) to (n, G, dim). Does not depend on the subset."""
        n, G, w, _ = patches.shape
        x = self.stem(patches.reshape(n * G, 1, w, w))
        centre = x[..., x.shape[-2] // 2, x.shape[-1] // 2]
        z = self.out(torch.cat([x.mean((-2, -1)), centre], -1)).view(n, G, self.dim)
        if self.use_code and scene.has_wavelengths:
            z = z + wavelength_code(scene.wavelengths, self.dim)
        return z

    def pool(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Pool (n, G, dim) over each subset in x (M, G); returns unit vectors (M, n, dim)."""
        score = z @ self.attention  # (n, G)
        weight = x[:, None] * (score - score.amax(-1, keepdim=True)).exp()
        alpha = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)
        return F.normalize(torch.einsum("mng,ngd->mnd", alpha, z), dim=-1)


SELECTORS = ("qubo", "gumbel", "fixed", "random", "all")
ESTIMATORS = ("weighted", "reinforce", "straight_through")


@dataclass
class ModelConfig:
    selector: str = "qubo"  # how groups are chosen; see SELECTORS
    k: int = 4
    omega: int = 2  # 0 removes the pair term
    M: int = 8
    M_random: int = 4
    estimator: str = "weighted"  # the rule of M4, or an ablation
    dim: int = 64
    use_code: bool = True
    scale_h: bool = False  # standardise h within each task, so that h and J stay comparable
    explore: float = 0.0  # weight of an extra encoder loss on random subsets

    def __post_init__(self):
        if self.selector not in SELECTORS or self.estimator not in ESTIMATORS:
            raise ValueError(f"unknown selector {self.selector!r} or estimator {self.estimator!r}")


def energies(h: torch.Tensor, J: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return x @ h + 0.5 * torch.einsum("mi,ij,mj->m", x, J, x)


def subset_weights(E: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q and T of M4. T is the spread of the energies and is treated as a constant."""
    T = E.detach().std(unbiased=False) + EPS
    return torch.softmax(-E / T, 0), T


class MQBandNet(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.generator = QuboGenerator(cfg.omega, use_code=cfg.use_code)
        self.encoder = Encoder(cfg.dim, use_code=cfg.use_code)
        self.log_tau = nn.Parameter(torch.tensor(-1.5))
        self.solver = make_solver("exact")

    # -- Stage 1 -------------------------------------------------------------------------------
    def coefficients(self, ep: Episode, scene: SceneTensors) -> tuple[torch.Tensor, torch.Tensor]:
        N, K, _ = ep.support.shape
        r = scene.w // 2
        at = torch.as_tensor(ep.support, device=scene.device)
        v = scene.maps[:, at[..., 0] + r, at[..., 1] + r].permute(1, 2, 0)  # (N, K, G)
        h, J = self.generator(v, scene)
        if self.cfg.scale_h:
            # M4 ignores the overall scale of (h, J), so nothing stops h from growing until J no longer
            # matters. A shift of h changes no comparison either, because every subset has k groups.
            h = (h - h.mean()) / (h.std() + EPS)
        return h, J

    def qubo(self, ep: Episode, scene: SceneTensors) -> Qubo:
        with torch.no_grad():
            h, J = self.coefficients(ep, scene)
        J = J.double().cpu().numpy()
        return Qubo(h.double().cpu().numpy(), (J + J.T) / 2, self.cfg.k)

    # -- Stages 3 and 4 ------------------------------------------------------------------------
    def logits(self, ep: Episode, scene: SceneTensors, x: torch.Tensor) -> torch.Tensor:
        """Query logits for each subset: (M, N * Q, N).

        The stem sees one channel at a time, so it runs once per episode for all G groups. Only the
        pooling is repeated per subset, which avoids the factor-M encoder cost.
        """
        N, K, _ = ep.support.shape
        z = self.encoder.channels(scene.patches(np.concatenate([ep.support.reshape(-1, 2),
                                                                ep.query.reshape(-1, 2)])), scene)
        e = self.encoder.pool(z, x)
        prototypes = e[:, : N * K].reshape(len(x), N, K, -1).mean(2)
        return -torch.cdist(e[:, N * K :], prototypes).pow(2) / self.log_tau.exp()

    def losses(self, ep, scene, x) -> torch.Tensor:
        """Few-shot loss of each subset (M,)."""
        out = self.logits(ep, scene, x)
        N, Q, _ = ep.query.shape
        y = torch.arange(N, device=out.device).repeat_interleave(Q).repeat(len(x))
        return F.cross_entropy(out.flatten(0, 1), y, reduction="none").view(len(x), -1).mean(1)

    def training_loss(self, ep: Episode, scene: SceneTensors, rng: np.random.Generator, fixed_x=None):
        cfg = self.cfg
        if cfg.selector in ("all", "fixed", "random"):
            return self.losses(ep, scene, self.select(ep, scene, rng, fixed_x)).mean()
        h, J = self.coefficients(ep, scene)
        if cfg.selector == "gumbel":  # same scorer, no pair term, straight-through top-k
            noisy = -h / h.detach().std().clamp_min(EPS) - torch.empty_like(h).exponential_().log()
            soft = cfg.k * torch.softmax(noisy, 0)
            hard = torch.zeros_like(h).scatter(0, noisy.topk(cfg.k).indices, 1.0)
            x = torch.cat([(hard + soft - soft.detach())[None], self._random_subsets(h, rng)])
            return self._explored(self.losses(ep, scene, x), 1)

        q_np = Qubo(h.detach().double().cpu().numpy(), _symmetric(J), cfg.k)
        x = candidate_subsets(q_np, self.solver, cfg.M, cfg.M_random, rng)
        x = torch.as_tensor(x, dtype=torch.float32, device=h.device)
        if cfg.estimator == "straight_through":
            # The best subset goes forward; backward, dL/dx_g is passed on to the energy of adding g.
            best = x[0]
            field = h + J @ best
            soft = torch.sigmoid(-field / field.detach().std().clamp_min(EPS))
            return self.losses(ep, scene, (best + soft - soft.detach())[None]).mean()
        q, _ = subset_weights(energies(h, J, x))
        if cfg.estimator == "reinforce":
            m = torch.multinomial(q.detach(), 1)
            picked = self.losses(ep, scene, x[torch.cat([m, m.new_zeros(1)])])  # baseline: best subset
            advantage = (picked[0] - picked[1]).detach()
            return picked[0] + advantage * q[m[0]].log()
        losses = self.losses(ep, scene, torch.cat([x, self._random_subsets(h, rng)]))
        return self._explored(torch.cat([q * losses[: len(x)], losses[len(x) :]]), len(x))

    def _random_subsets(self, h, rng) -> torch.Tensor:
        """Subsets that train the encoder only, so that it does not fit just the groups chosen so far."""
        n = self.cfg.M_random if self.cfg.explore else 0
        x = np.zeros((n, len(h)), dtype=np.float32)
        for row in x:
            row[rng.choice(len(h), self.cfg.k, replace=False)] = 1
        return torch.as_tensor(x, device=h.device)

    def _explored(self, losses, n: int) -> torch.Tensor:
        """The task loss, in the first n entries, plus the mean loss of the random subsets."""
        main = losses[:n].sum()
        return main + self.cfg.explore * losses[n:].mean() if len(losses) > n else main

    # -- Test time -----------------------------------------------------------------------------
    @torch.no_grad()
    def select(self, ep, scene, rng, fixed_x=None, solver=None) -> torch.Tensor:
        """The one subset used for prediction, as a (1, G) tensor. Uses no query labels."""
        cfg, G = self.cfg, scene.G
        if cfg.selector == "all":
            x = np.ones(G)
        elif cfg.selector == "fixed":
            if fixed_x is None:
                raise ValueError("the fixed selector needs a subset")
            x = fixed_x
        elif cfg.selector == "random":
            x = np.zeros(G)
            x[rng.choice(G, cfg.k, replace=False)] = 1
        else:
            qubo = self.qubo(ep, scene)
            if cfg.selector == "gumbel":
                qubo = Qubo(qubo.h, np.zeros_like(qubo.J), cfg.k)
            x = (solver or self.solver)(qubo, 1, rng).x[0]
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=scene.device)[None]

    @torch.no_grad()
    def predict(self, ep, scene, x) -> np.ndarray:
        """Predicted class index for each query, shape (M, N, Q)."""
        N, Q, _ = ep.query.shape
        return self.logits(ep, scene, x).argmax(-1).view(len(x), N, Q).cpu().numpy()


def _symmetric(J: torch.Tensor) -> np.ndarray:
    J = J.detach().double().cpu().numpy()
    return (J + J.T) / 2
