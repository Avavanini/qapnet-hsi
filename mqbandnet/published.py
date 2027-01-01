"""E1 with published few-shot methods: SPN and DCFSL under random and leakage-free episodes.

Both methods learn from the K labelled pixels of each target class, so one run is: draw K labelled
pixels per class, train, then score many 5-way episodes whose support set is those labelled pixels.
Each run does this twice, with labelled and query pixels drawn at random from one pool, and with
them drawn from separated blocks. Separation uses each method's own patch width.

SPN (Pal et al., 2022) is ported from the authors' TensorFlow notebooks, which are MIT licensed
(Copyright (c) 2022 Debabrata Pal). DCFSL (Li et al., 2022) has no licence, so none of its code is
here: its network is imported from a clone that you make yourself, and only the training loop around
it is written here, following the paper.

Differences from the released code, for both protocols alike:

- DCFSL's script reports the best of its test accuracies during training. Here the last model is
  scored, because choosing by test accuracy is itself a leak.
- SPN's notebooks train on some classes of a scene and test on the rest. Scenes here are too short of
  separated classes for that, so SPN is trained on the source scenes, then tuned on the labelled pixels.
- On a GPU the convolutions run in 16 bits, to halve the time.
- SPN's variance loss is differentiated, as the paper describes; the notebook detaches it by accident.
"""

from __future__ import annotations

import importlib.util
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .episodes import QUERY, SUPPORT, Episode, EpisodeSampler
from .grouping import band_patches
from .model import cut_patches
from .scenes import Scene


def labelled_pool(scene: Scene, per_class: int, min_class: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Up to ``per_class`` random pixels of every class with at least ``min_class``; classes renumbered."""
    at, y = [], []
    for c in np.unique(scene.gt[scene.gt > 0]):
        where = np.argwhere(scene.gt == c)
        if len(where) >= min_class:
            at.append(where[rng.choice(len(where), min(per_class, len(where)), replace=False)])
            y.append(np.full(len(at[-1]), len(y)))
    return np.concatenate(at), np.concatenate(y)


def draw_task(y: np.ndarray, n_way: int, k: int, q: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers of a support (n_way, k) and query (n_way, q) set from labelled rows."""
    classes = rng.choice(np.unique(y), n_way, replace=False)
    rows = np.stack([rng.choice(np.flatnonzero(y == c), k + q, replace=False) for c in classes])
    return rows[:, :k], rows[:, k:]


# -- SPN -------------------------------------------------------------------------------------------
class DropBlock3d(nn.Module):
    """Drops cubes of features, each channel on its own. Always on, as SPN averages over dropout."""

    def __init__(self, keep: float = 0.7, size: int = 3):
        super().__init__()
        self.keep, self.size = keep, size

    def forward(self, x):
        b, inner = self.size, [n - self.size + 1 for n in x.shape[2:]]
        gamma = (1 - self.keep) * math.prod(x.shape[2:]) / b**3 / math.prod(inner)
        seeds = (torch.rand(*x.shape[:2], *inner, device=x.device) < gamma).to(x.dtype)
        mask = 1 - F.max_pool3d(F.pad(seeds, [b // 2] * 6), b, 1, b // 2)
        return x * mask * mask.numel() / mask.sum()


def half_precision(x: torch.Tensor):
    """Run convolutions in bfloat16 on a GPU, which halves the time there; losses stay in 32 bits."""
    return torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda)


class SPNEncoder(nn.Module):
    def __init__(self, depth: int = 30, w: int = 11):
        super().__init__()
        self.volume = nn.Sequential(  # axes are height, width, spectrum
            nn.Conv3d(1, 8, (3, 3, 7), padding=(1, 1, 3)), nn.ReLU(), DropBlock3d(),
            nn.Conv3d(8, 16, (3, 3, 5), padding=(1, 1, 2)), nn.ReLU(), DropBlock3d(),
            nn.Conv3d(16, 32, 3), nn.ReLU(),
        )
        self.plane = nn.Sequential(nn.Conv2d(32 * (depth - 2), 64, 3), nn.ReLU(), nn.Flatten())
        self.hidden, self.out = nn.Linear(64 * (w - 4) ** 2, 256), nn.Linear(256, 128)

    def forward(self, x):
        """(n, depth, w, w) patches to (n, 128)."""
        v = self.volume(x.permute(0, 2, 3, 1)[:, None])  # (n, 32, h, w, d)
        h = self.plane(v.permute(0, 1, 4, 2, 3).flatten(1, 2))
        h = F.dropout(h, 0.4, training=True)  # dropout stays on at test time
        return self.out(F.dropout(self.hidden(h).relu(), 0.4, training=True)).relu()


def scene_components(scene: Scene, n: int = 30, max_pixels: int = 100_000):
    """Whitened principal components of the raw bands: a function from band patches to (n, depth, w, w)."""
    flat = scene.cube.reshape(-1, scene.cube.shape[2])
    step = max(len(flat) // max_pixels, 1)
    z = np.asarray(flat[::step], dtype=np.float64)
    mean = z.mean(0)
    values, vectors = np.linalg.eigh(np.cov((z - mean).T))
    load = vectors[:, ::-1][:, :n] / np.sqrt(np.maximum(values[::-1][:n], 1e-12))
    load *= np.sign(load[np.abs(load).argmax(0), np.arange(n)])

    def project(patches):
        return np.einsum("nbhw,bc->nchw", patches - mean[None, :, None, None], load, optimize=True).astype(np.float32)

    return project


@dataclass
class SPN:
    train_episodes: int = 5000
    tune_episodes: int = 4100
    passes: int = 25  # Monte-Carlo passes
    lr: float = 1e-5
    variance_weight: float = 5.0
    n_query: int = 15
    width: int = 11
    name: str = "SPN"

    def load(self, scene: Scene, at) -> np.ndarray:
        if not hasattr(self, "_project"):
            self._project = {}
        if scene.name not in self._project:
            self._project[scene.name] = scene_components(scene)
        return self._project[scene.name](band_patches(scene, at, self.width, standardise=False))

    def channels(self, scene: Scene) -> np.ndarray:
        """The whole scene as (30, H, W) components, the same ones that ``load`` cuts patches from."""
        self.load(scene, np.zeros((1, 2), dtype=int))
        return self._project[scene.name](np.moveaxis(scene.cube, 2, 0)[None])[0]

    def _probabilities(self, net, support, query):
        """(passes, queries, classes) log-probabilities; support is (N, K, ...)."""
        N, K = support.shape[:2]
        x = torch.cat([support.flatten(0, 1), query])

        def one_pass(x):
            with half_precision(x):
                z = net(x)
            z = z.float()
            centre = z[: N * K].view(N, K, -1).mean(1)
            return F.log_softmax(-torch.cdist(z[N * K :], centre).pow(2) / z.shape[1], -1)

        # The variance loss ties all passes together. Recomputing each one in the backward pass, with the
        # same dropout, gives the same gradient without keeping every pass in GPU memory.
        if torch.is_grad_enabled():
            return torch.stack([checkpoint(one_pass, x, use_reentrant=False) for _ in range(self.passes)])
        return torch.stack([one_pass(x) for _ in range(self.passes)])

    def _step(self, net, opt, support, query):
        y = torch.arange(len(support), device=query.device).repeat_interleave(len(query) // len(support))
        logp = self._probabilities(net, support, query)
        right = logp[:, torch.arange(len(y)), y]
        spread = (right.exp().var(0, unbiased=False) + 1e-12).sqrt().sum()
        loss = -right.mean(1).sum() + self.variance_weight * spread
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()

    def pretrain(self, sources: list[Scene], n_way, k_shot, device, rng, log=print):
        torch.manual_seed(int(rng.integers(2**31)))
        net = SPNEncoder(w=self.width).to(device)
        opt, pools = torch.optim.Adam(net.parameters(), self.lr), []
        for s in sources:
            at, y = labelled_pool(s, 200, k_shot + self.n_query, rng)
            pools.append((torch.as_tensor(self.load(s, at), device=device), y))
        for step in range(self.train_episodes):
            x, y = pools[step % len(pools)]
            s, q = draw_task(y, n_way, k_shot, self.n_query, rng)
            loss = self._step(net, opt, x[torch.as_tensor(s, device=device)], x[torch.as_tensor(q.ravel(), device=device)])
            if (step + 1) % max(self.train_episodes // 4, 1) == 0:
                log(f"    SPN {step + 1}/{self.train_episodes} loss {loss:.2f}")
        return {k: v.detach().clone() for k, v in net.state_dict().items()}

    def adapt(self, state, sources, support, n_way, device, rng, log=print):
        """Tune on tasks with one support pixel per class, the other labelled pixels being queries."""
        net = SPNEncoder(w=self.width).to(device)
        net.load_state_dict(state)
        K = support.shape[1]
        if K >= 2:  # one labelled pixel leaves nothing to tune with
            opt = torch.optim.Adam(net.parameters(), self.lr)
            for _ in range(self.tune_episodes):
                classes = rng.choice(len(support), min(n_way, len(support)), replace=False)
                x = support[torch.as_tensor(classes, device=device)][:, torch.as_tensor(rng.permutation(K), device=device)]
                self._step(net, opt, x[:, :1], x[:, 1:].flatten(0, 1))

        @torch.no_grad()
        def predict(s, q):
            return self._probabilities(net, s, q).exp().mean(0).argmax(-1)

        return predict


# -- DCFSL -----------------------------------------------------------------------------------------
def dcfsl_modules(folder: str | Path):
    """The authors' network definitions, from a clone of github.com/Li-ZK/DCFSL-2021."""
    path = Path(folder) / "models.py"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; clone https://github.com/Li-ZK/DCFSL-2021 first")
    spec = importlib.util.spec_from_file_location("dcfsl_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # their reversal schedule calls np.float, which NumPy has removed
    module.calc_coeff = lambda i, high=1.0, low=0.0, alpha=10.0, max_iter=10000.0: float(
        2 * (high - low) / (1 + math.exp(-alpha * i / max_iter)) - (high - low) + low
    )
    return module


class DCFSLNetwork(nn.Module):
    """One band mapping per domain in front of a shared 3-D residual encoder and a class layer."""

    def __init__(self, models, source_bands, target_bands, n_classes):
        super().__init__()
        self.maps = nn.ModuleDict({"source": models.Mapping(source_bands, 100), "target": models.Mapping(target_bands, 100)})
        self.encoder = models.D_Res_3d_CNN(1, 8, 16)
        self.classes = nn.Linear(160, n_classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.ones_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                nn.init.normal_(m.weight, 1.0, 0.02)

    def forward(self, x, domain):
        with half_precision(x):
            z = self.encoder(self.maps[domain](x))
        z = z.float()
        return z, self.classes(z)


@dataclass
class DCFSL:
    folder: str = "baselines/DCFSL-2021"
    train_episodes: int = 10000
    lr: float = 1e-3
    n_query: int = 19
    augmented: int = 200  # noisy copies per target class
    width: int = 9
    name: str = "DCFSL"

    def load(self, scene: Scene, at) -> np.ndarray:
        return band_patches(scene, at, self.width)

    def channels(self, scene: Scene) -> np.ndarray:
        """The whole scene as standardised bands, (B, H, W)."""
        flat = band_patches(scene, np.indices(scene.gt.shape).reshape(2, -1).T, 1)
        return flat[..., 0, 0].T.reshape(-1, *scene.gt.shape)

    def pretrain(self, sources, n_way, k_shot, device, rng, log=print):
        if len(sources) != 1:
            raise ValueError("DCFSL learns from one source scene, because its band mapping is per scene")
        at, y = labelled_pool(sources[0], 200, 200, rng)
        return torch.as_tensor(self.load(sources[0], at), device=device), y

    def adapt(self, state, sources, support, n_way, device, rng, log=print):
        source, source_y = state
        models = dcfsl_modules(self.folder)
        ways = min(len(support), len(np.unique(source_y)))
        torch.manual_seed(int(rng.integers(2**31)))
        net = DCFSLNetwork(models, source.shape[1], support.shape[2], ways).to(device)
        critic, mixer = models.DomainClassifier().to(device), models.RandomLayer([160, ways], 1024)
        for m in critic.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.ones_(m.bias)
        mixer.random_matrix = [m.to(device) for m in mixer.random_matrix]
        opt = torch.optim.Adam([*net.parameters(), *critic.parameters()], self.lr)

        # radiation noise: a random gain per copy plus Gaussian noise
        copies = math.ceil(self.augmented / support.shape[1])
        target = support.flatten(0, 1).repeat_interleave(copies, 0)
        gain = torch.empty(len(target), 1, 1, 1, device=device).uniform_(0.9, 1.1)
        target = gain * target + torch.randn_like(target) / 25
        target_y = np.repeat(np.arange(len(support)), support.shape[1] * copies)
        data = {"source": (source, source_y), "target": (target, target_y)}
        y = torch.arange(ways, device=device).repeat_interleave(self.n_query)
        right = 0
        for step in range(self.train_episodes):
            here, other = ("source", "target") if step % 2 == 0 else ("target", "source")
            x, labels = data[here]
            s, q = draw_task(labels, ways, 1, self.n_query, rng)
            rows = torch.as_tensor(np.concatenate([s.ravel(), q.ravel()]), device=device)
            far = data[other][0][torch.as_tensor(rng.integers(len(data[other][0]), size=128), device=device)]
            z, out = net(x[rows], here)
            z2, out2 = net(far, other)
            logits = -torch.cdist(z[ways:], z[:ways]).pow(2)
            domain = torch.cat([torch.full((len(z),), float(here == "source")), torch.full((len(z2),), float(other == "source"))])
            mixed = mixer.forward([torch.cat([z, z2]), torch.cat([out, out2]).softmax(1)])
            loss = F.cross_entropy(logits, y) + F.binary_cross_entropy_with_logits(
                critic(mixed, step)[:, 0], domain.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            right += (logits.argmax(1) == y).sum()
            if (step + 1) % max(self.train_episodes // 4, 1) == 0:
                log(f"    DCFSL {step + 1}/{self.train_episodes} loss {loss.item():.2f}")
        net.eval()

        @torch.no_grad()
        def predict(s, q):
            N, K = s.shape[:2]
            a, b = net(s.flatten(0, 1), "target")[0], net(q, "target")[0]
            return torch.cdist(b, a).argmin(1) // K  # nearest labelled pixel, as in the paper

        return predict


def make_published(name: str, settings: dict):
    if name == "s4l":
        from .s4l_fsc import S4LFSC

        return S4LFSC(**settings)
    return {"spn": SPN, "dcfsl": DCFSL}[name](**settings)


PUBLISHED = ("spn", "dcfsl", "s4l")


# -- the audit -------------------------------------------------------------------------------------
def labelled_episodes(sampler: EpisodeSampler, classes, k, n_query, n_way, n, rng):
    """One labelled set of k pixels per class, and n episodes that all use it as support."""
    support, query = {}, {}
    for c in classes:
        s = sampler.pools[SUPPORT][c]
        i = rng.choice(len(s), k, replace=False)
        support[c] = s[i]
        query[c] = np.delete(s, i, 0) if sampler.protocol == "random" else sampler.pools[QUERY][c]
    episodes = []
    for _ in range(n):
        chosen = rng.choice(classes, n_way, replace=False)
        q = [query[c][rng.choice(len(query[c]), n_query, replace=False)] for c in chosen]
        episodes.append(Episode(chosen, np.stack([support[c] for c in chosen]), np.stack(q)))
    return np.stack([support[c] for c in classes]), episodes


def audit_scene(method, sources, state, scene: Scene, *, n_way, k_shot, n_query, block, min_count, seed,
                n_episodes, device, log=print) -> dict:
    """One run of one method on one scene: accuracy of every episode under both protocols."""
    block = max(block, method.width)
    separated = EpisodeSampler(scene.gt, n_way, k_shot, n_query, method.width, block, "blocks", seed, None, min_count)
    mixed = EpisodeSampler(scene.gt, n_way, k_shot, n_query, method.width, block, "random", seed,
                           separated.classes, min_count)
    classes = np.intersect1d(separated.classes, mixed.classes)
    r = method.width // 2
    maps = np.pad(method.channels(scene), ((0, 0), (r, r), (r, r)), mode="reflect")
    maps = torch.as_tensor(maps, device=device)
    result = {"classes": [int(c) for c in classes], "dropped": separated.dropped}
    for name, sampler in (("random", mixed), ("blocks", separated)):
        rng = np.random.default_rng([seed, 7])  # the same draws for both protocols
        labelled, episodes = labelled_episodes(sampler, classes, k_shot, n_query, n_way, n_episodes, rng)
        start = time.time()
        x = cut_patches(maps, labelled.reshape(-1, 2), method.width)
        x = x.view(len(classes), k_shot, *x.shape[1:])
        predict = method.adapt(state, sources, x, n_way, device, rng, log)
        index = {c: i for i, c in enumerate(classes)}
        y = np.repeat(np.arange(n_way), n_query)
        oa = []
        for e in episodes:
            s = x[torch.as_tensor([index[c] for c in e.classes], device=device)]
            q = cut_patches(maps, e.query, method.width)
            oa.append(100 * float((predict(s, q).cpu().numpy() == y).mean()))
        result[name] = oa
        log(f"    {scene.name} {method.name} {name}: OA {np.mean(oa):.2f} ({time.time() - start:.0f} s)")
    return result
