"""M3BS, the zero-shot band selector of Feng et al. (arXiv:2406.07949), rebuilt from the paper.

No official code was found, so this is a reimplementation and its results must be reported as such.
The paper fixes the graph network, the three teachers and their vote, the losses and the
meta-learning loop. It leaves these points open, and this file fills them in as follows:

- Each patch gives one graph; band scores are averaged over patches.
- The feature-distance scale c is the median distance in the graph, and the edge threshold keeps the
  999 strongest edges ("fewer than 1000 edges").
- Each graph layer has its own mixing weights for its three bases, and batch normalisation uses the
  statistics of the current batch, because scenes differ.
- The classifier sees the chosen bands multiplied by their scores, so its loss reaches the graph network.
- The learning-rate decay is 0.99 per epoch, and the loss weights are trained as logarithms with Adam.
- At most ``pool`` labelled pixels per scene are used, to fit in memory.
- The teachers are compact versions of the cited ideas, not their authors' code: BS-Nets with fully
  connected layers; a particle swarm with fractional-order velocity around a small CNN (SICNN);
  and a CNN behind one ternary weight per band (TWCNN).

The target scene is used without labels. MQ-BandNet compares subsets of band-groups, so band scores are
averaged within each group and the k best groups are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from .grouping import band_patches
from .scenes import Scene


@dataclass
class M3BSConfig:
    n_bands: int = 20
    w: int = 33
    epochs: int = 400  # one meta-update per epoch
    batch: int = 128
    lr_inner: float = 1e-3
    lr_outer: float = 1e-3
    decay: float = 0.99
    inner_steps: int = 1
    max_edges: int = 999
    pool: int = 500
    teacher_steps: int = 1000
    particles: int = 8
    swarm_iterations: int = 8
    fitness_steps: int = 60


# -- graph network ---------------------------------------------------------------------------------
def band_graph(x: torch.Tensor, max_edges: int) -> torch.Tensor:
    """Normalised adjacency (n, B, B) from band features x of shape (n, B, P)."""
    n, B, _ = x.shape
    distance = torch.cdist(x, x)
    upper = torch.triu_indices(B, B, 1, device=x.device)
    pairs = distance[:, upper[0], upper[1]]
    c = pairs.median(1).values.clamp_min(1e-6)[:, None]
    strength = torch.exp(-(upper[1] - upper[0]) / B) + torch.exp(-pairs / c)
    top = strength.topk(min(max_edges, strength.shape[1]), 1).indices
    kept = torch.zeros_like(strength).scatter(1, top, strength.gather(1, top))
    A = x.new_zeros(n, B, B)
    A[:, upper[0], upper[1]] = kept
    A = A + A.transpose(1, 2) + torch.eye(B, device=x.device)
    d = A.sum(-1).rsqrt()
    return d[:, :, None] * A * d[:, None]


class MixedGraphLayer(nn.Module):
    """A graph convolution whose weight is an input-dependent mix of three bases."""

    def __init__(self, inputs: int, outputs: int, bases: int = 3):
        super().__init__()
        self.bases = nn.Parameter(
            torch.stack([nn.init.xavier_uniform_(torch.empty(inputs, outputs)) for _ in range(bases)])
        )
        self.mix = nn.Linear(inputs, bases, bias=False)
        self.norm = nn.BatchNorm1d(outputs, track_running_stats=False)

    def forward(self, A, x):
        alpha = torch.sigmoid(self.mix(x.mean(1)))  # (n, bases)
        h = torch.einsum("nbkq,nk->nbq", torch.einsum("nbp,kpq->nbkq", A @ x, self.bases), alpha)
        return self.norm(h.flatten(0, 1)).view_as(h)


class BandScorer(nn.Module):
    def __init__(self, features: int, hidden: int = 256):
        super().__init__()
        self.first, self.second = MixedGraphLayer(features, hidden), MixedGraphLayer(hidden, 1)

    def forward(self, patches, max_edges: int):
        """(n, B, w, w) patches to (n, B) score logits."""
        x = patches.flatten(2)
        A = band_graph(x, max_edges)
        return self.second(A, self.first(A, x).relu()).squeeze(-1)


def classifier(channels: int, n_classes: int, widths=(64, 128, 256, 512, 1024)) -> nn.Sequential:
    layers, last = [], channels
    for width in widths:
        layers += [nn.Conv2d(last, width, 5, padding=2), nn.BatchNorm2d(width), nn.ReLU(),
                   nn.MaxPool2d(2, ceil_mode=True)]
        last = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(last, n_classes))


def choose(patches, logits, m: int) -> torch.Tensor:
    """The m best bands on average, in spectral order, scaled by their scores."""
    bands = logits.detach().mean(0).topk(m).indices.sort().values
    return patches[:, bands] * torch.sigmoid(logits[:, bands])[..., None, None]


# -- teachers --------------------------------------------------------------------------------------
def _batches(n: int, size: int, steps: int, rng):
    for _ in range(steps):
        yield rng.choice(n, min(size, n), replace=False)


def teach_bs_nets(x, y, m, cfg, rng):
    """BS-Nets: bands re-weighted by attention must rebuild the spectrum; the L1 term keeps few."""
    s = x[:, :, x.shape[2] // 2, x.shape[3] // 2]
    s = (s - s.amin(0)) / (s.amax(0) - s.amin(0)).clamp_min(1e-6)
    B = s.shape[1]
    attention = nn.Sequential(nn.BatchNorm1d(B), nn.Linear(B, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                              nn.Linear(128, B), nn.Sigmoid()).to(x.device)
    rebuild = nn.Sequential(nn.Linear(B, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 256),
                            nn.ReLU(), nn.Linear(256, B), nn.Sigmoid()).to(x.device)
    opt = torch.optim.Adam([*attention.parameters(), *rebuild.parameters()], 2e-3)
    for i in _batches(len(s), 64, cfg.teacher_steps, rng):
        a = attention(s[i])
        loss = F.mse_loss(rebuild(a * s[i]), s[i]) + 0.01 * a.abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    attention.eval()
    with torch.no_grad():
        return attention(s).mean(0).topk(m).indices.cpu().numpy()


def _small_cnn(channels, n_classes):
    return nn.Sequential(nn.Conv2d(channels, 32, 3), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 64, 3),
                         nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(64, n_classes))


def teach_sicnn(x, y, m, cfg, rng, alpha=0.6):
    """SICNN: a particle swarm with fractional-order velocity; fitness is a CNN's held-out accuracy."""
    n, B = len(x), x.shape[1]
    order = rng.permutation(n)
    held, used = order[: n // 3], order[n // 3 :]
    n_classes, cache = int(y.max()) + 1, {}

    def fitness(bands):
        key = tuple(sorted(bands))
        if key not in cache:
            net, part = _small_cnn(m, n_classes).to(x.device), x[:, list(key)]
            opt = torch.optim.Adam(net.parameters(), 3e-3)
            for i in _batches(len(used), 64, cfg.fitness_steps, rng):
                loss = F.cross_entropy(net(part[used[i]]), y[used[i]])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                cache[key] = float((net(part[held]).argmax(1) == y[held]).float().mean())
        return cache[key]

    def decode(p):
        return np.argsort(-p)[:m]  # the m largest coordinates of a particle are its bands

    pos = rng.random((cfg.particles, B))
    past = [np.zeros_like(pos)] * 4  # the last four velocities carry the fractional-order memory
    weights = [alpha, alpha * (1 - alpha) / 2, alpha * (1 - alpha) * (2 - alpha) / 6,
               alpha * (1 - alpha) * (2 - alpha) * (3 - alpha) / 24]
    best, score = pos.copy(), np.array([fitness(decode(p)) for p in pos])
    for _ in range(cfg.swarm_iterations):
        lead = best[score.argmax()]
        r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
        v = sum(c * p for c, p in zip(weights, past)) + 1.5 * r1 * (best - pos) + 1.5 * r2 * (lead - pos)
        past, pos = [v, *past[:3]], np.clip(pos + v, 0, 1)
        new = np.array([fitness(decode(p)) for p in pos])
        better = new > score
        best[better], score[better] = pos[better], new[better]
    return decode(best[score.argmax()])


def teach_twcnn(x, y, m, cfg, rng):
    """TWCNN: one weight in {-a, 0, a} per band in front of a CNN; the strongest m weights win."""
    B = x.shape[1]
    weight = nn.Parameter(1 + 0.1 * torch.randn(B, device=x.device))
    net = _small_cnn(B, int(y.max()) + 1).to(x.device)
    opt = torch.optim.Adam([weight, *net.parameters()], 1e-3, weight_decay=1e-4)
    for i in _batches(len(x), 64, cfg.teacher_steps, rng):
        size = weight.detach().abs()
        big = size > 0.7 * size.mean()
        ternary = weight.detach().sign() * big * size[big].mean()
        w = ternary + weight - weight.detach()  # straight-through
        loss = F.cross_entropy(net(x[i] * w[:, None, None]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weight.detach().abs().topk(m).indices.cpu().numpy()


TEACHERS = {"BS-Nets": teach_bs_nets, "SICNN": teach_sicnn, "TWCNN": teach_twcnn}


def vote(picks: list[np.ndarray], B: int, m: int, rng) -> np.ndarray:
    """1 for the m bands with the most teacher votes, ties broken at random; 0 for the others."""
    votes = np.zeros(B)
    for p in picks:
        votes[p] += 1
    label = np.zeros(B, dtype=np.float32)
    label[np.argsort(-(votes + 0.5 * rng.random(B)))[:m]] = 1
    return label


# -- meta-training ---------------------------------------------------------------------------------
class M3BS:
    def __init__(self, cfg: M3BSConfig = M3BSConfig(), device: str = "cpu", seed: int = 0):
        self.cfg, self.device, self.rng = cfg, device, np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.scorer = BandScorer(cfg.w**2).to(device)
        self.teacher_bands: dict[str, dict[str, list[int]]] = {}

    def _task(self, scene: Scene, log=print):
        """A tenth of each class, at most ``pool`` pixels in all, as patches, labels and teacher votes."""
        cfg, chosen = self.cfg, []
        for c in np.unique(scene.gt[scene.gt > 0]):
            at = np.argwhere(scene.gt == c)
            chosen.append(at[self.rng.choice(len(at), max(len(at) // 10, min(len(at), 4)), replace=False)])
        at = np.concatenate(chosen)
        if len(at) > cfg.pool:
            at = at[self.rng.choice(len(at), cfg.pool, replace=False)]
        _, y = np.unique(scene.gt[at[:, 0], at[:, 1]], return_inverse=True)
        x, y = torch.as_tensor(band_patches(scene, at, cfg.w)), torch.as_tensor(y, device=self.device)
        B, m, middle = x.shape[1], min(cfg.n_bands, x.shape[1]), cfg.w // 2
        small = x[..., middle - 4 : middle + 5, middle - 4 : middle + 5].to(self.device)
        picks = {name: teach(small, y, m, cfg, self.rng) for name, teach in TEACHERS.items()}
        self.teacher_bands[scene.name] = {name: sorted(map(int, p)) for name, p in picks.items()}
        log(f"  m3bs teachers done for {scene.name}")
        label = torch.as_tensor(vote(list(picks.values()), B, m, self.rng), device=self.device)
        order, cut = self.rng.permutation(len(x)), max(int(0.3 * len(x)), 2)
        return dict(x=x, y=y, label=label, m=m, support=order[:cut], query=order[cut:],
                    net=classifier(m, int(y.max()) + 1).to(self.device))

    def _pick(self, task, part):
        i = self.rng.choice(task[part], min(self.cfg.batch, len(task[part])), replace=False)
        return task["x"][i].to(self.device), task["y"][torch.as_tensor(i, device=self.device)]

    def fit(self, scenes: list[Scene], log=print) -> "M3BS":
        cfg, tasks = self.cfg, [self._task(s, log) for s in scenes]
        log_lambda = torch.zeros(2, device=self.device, requires_grad=True)
        params = dict(self.scorer.named_parameters())
        opt = torch.optim.Adam(
            [*params.values(), log_lambda, *(p for t in tasks for p in t["net"].parameters())], cfg.lr_outer
        )
        schedule = torch.optim.lr_scheduler.ExponentialLR(opt, cfg.decay)

        def band_loss(logits, task):
            return F.binary_cross_entropy_with_logits(logits, task["label"].expand_as(logits))

        for epoch in range(cfg.epochs):
            opt.zero_grad()
            shown = []
            for task in tasks:
                fast = {k: p.detach().clone().requires_grad_() for k, p in params.items()}
                for _ in range(cfg.inner_steps):  # first-order: the inner step is not differentiated
                    logits = functional_call(self.scorer, fast, (self._pick(task, "support")[0], cfg.max_edges))
                    grads = torch.autograd.grad(band_loss(logits, task), list(fast.values()))
                    fast = {k: (p - cfg.lr_inner * g).detach().requires_grad_()
                            for (k, p), g in zip(fast.items(), grads)}
                x, y = self._pick(task, "query")
                logits = functional_call(self.scorer, fast, (x, cfg.max_edges))
                class_loss = F.cross_entropy(task["net"](choose(x, logits, task["m"])), y)
                losses = torch.stack([band_loss(logits, task), class_loss])
                (log_lambda.exp() @ losses - 0.5 * log_lambda.sum()).backward()
                for k, p in params.items():
                    p.grad = fast[k].grad if p.grad is None else p.grad + fast[k].grad
                picked = logits.detach().mean(0).topk(task["m"]).indices
                shown.append(torch.cat([losses.detach(), task["label"][picked].mean()[None]]))
            opt.step()
            schedule.step()
            if (epoch + 1) % max(cfg.epochs // 4, 1) == 0:
                bands, classes, agree = torch.stack(shown).mean(0).tolist()
                log(f"  m3bs {epoch + 1}/{cfg.epochs} band loss {bands:.3f} class loss {classes:.3f} "
                    f"agreement with the teachers' vote {agree:.0%}")
        return self

    @torch.no_grad()
    def band_scores(self, scene: Scene, n_pixels: int = 512) -> np.ndarray:
        """Average score of each band over random pixels. Labels are never read."""
        H, W = scene.cube.shape[:2]
        at = np.stack([self.rng.integers(H, size=n_pixels), self.rng.integers(W, size=n_pixels)], 1)
        x = torch.as_tensor(band_patches(scene, at, self.cfg.w))
        parts = [torch.sigmoid(self.scorer(b.to(self.device), self.cfg.max_edges)) for b in x.split(self.cfg.batch)]
        return torch.cat(parts).mean(0).cpu().numpy()


def best_groups(band_scores: np.ndarray, edges: np.ndarray, k: int) -> np.ndarray:
    """The k groups with the highest mean band score, as a 0/1 vector."""
    means = np.array([band_scores[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    x = np.zeros(len(means))
    x[np.argsort(-means)[:k]] = 1
    return x
