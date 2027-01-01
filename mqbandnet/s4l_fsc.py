"""S4L-FSC (Chen et al., arXiv:2505.12482) for the leakage audit, ported from the authors' MIT code.

Ported from github.com/Wenchen-Chen/S4L-FSC (MIT licence, see the notice in that repository), which
builds on DCFSL and FSCF-SSL. Three stages, as in the released script:

1. a VGG network with ImageNet weights learns from small natural pictures, by 1-shot episodes and by
   telling six flips and rotations apart;
2. a spectral network learns from source-scene pixels, by 1-shot episodes and by rebuilding spectra
   with 75% of the bands hidden;
3. both are joined and tuned on noisy copies of the labelled target pixels, by 1-shot episodes and by
   agreement between two augmented views (the TWIST loss).

Differences from the script: the last model is scored, not the one with the best test accuracy; noisy
copies are drawn fresh at each step instead of 200 fixed ones, which would not fit in GPU memory; and
the pictures come from a public miniImageNet copy whose training part has all 100 classes.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .grouping import band_patches
from .published import draw_task, half_precision, labelled_pool
from .scenes import Scene

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # of the rotation task
FEW_SHOT_MEAN, FEW_SHOT_STD = 0.92206, 0.08426  # the script's own figures for the episodes


# -- pictures --------------------------------------------------------------------------------------
def load_pictures(folder: str | Path):
    """Pictures with the shorter side cut to 33 pixels, and their classes, from parquet files.

    The small copies are kept in one file next to the originals, so this is slow only once.
    """
    folder = Path(folder)
    cache = folder / "small_pictures.npz"
    if not cache.exists():
        import pyarrow.parquet as pq
        from PIL import Image

        files = sorted(folder.glob("train-*.parquet"))
        if not files:
            raise FileNotFoundError(f"no train-*.parquet files in {folder}")
        flat, shapes, labels = [], [], []
        for file in files:
            for batch in pq.ParquetFile(file).iter_batches(256):
                for row in batch.to_pylist():
                    im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                    w, h = im.size
                    size = (33, max(33 * h // w, 33)) if w <= h else (max(33 * w // h, 33), 33)
                    a = np.asarray(im.resize(size, Image.BILINEAR))
                    flat.append(a.ravel())
                    shapes.append(a.shape[:2])
                    labels.append(row["label"])
        np.savez(cache, flat=np.concatenate(flat), shapes=np.array(shapes), labels=np.array(labels))
    data = np.load(cache)
    ends = np.cumsum(data["shapes"].prod(1) * 3)
    flat = data["flat"]
    pictures = [flat[e - h * w * 3 : e].reshape(h, w, 3) for e, (h, w) in zip(ends, data["shapes"])]
    return pictures, data["labels"]


def _resized(picture, box=None) -> torch.Tensor:
    x = torch.from_numpy(np.array(picture)).permute(2, 0, 1)[None].float() / 255
    if box is not None:
        i, j, h, w = box
        x = x[..., i : i + h, j : j + w]
    return F.interpolate(x, (33, 33), mode="bilinear", align_corners=False, antialias=True)[0]


def random_crop_box(H, W, rng, scale=(0.08, 1.0)):
    """The box of torchvision's RandomResizedCrop, which the script uses."""
    for _ in range(10):
        area, ratio = H * W * rng.uniform(*scale), np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
        w, h = round(np.sqrt(area * ratio)), round(np.sqrt(area / ratio))
        if 0 < w <= W and 0 < h <= H:
            return int(rng.integers(H - h + 1)), int(rng.integers(W - w + 1)), h, w
    side = min(H, W)
    return (H - side) // 2, (W - side) // 2, side, side


def six_views(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Four rotations and two flips of each picture, with the label of each view."""
    views = [torch.rot90(x, k, (2, 3)) for k in range(4)] + [x.flip(3), x.flip(2)]
    return torch.cat(views), torch.arange(6, device=x.device).repeat_interleave(len(x))


# -- networks --------------------------------------------------------------------------------------
def _conv(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())


class SpatialNetwork(nn.Module):
    """The first seven VGG16 layers, one new convolution, and 100 outputs."""

    def __init__(self):
        super().__init__()
        plan, layers, last = [64, 64, "P", 128, 128, "P", 256, 256, 256, "P"], [], 3
        for step in plan:
            layers.append(nn.MaxPool2d(2) if step == "P" else _conv(last, step))
            last = last if step == "P" else step
        self.vgg = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Conv2d(256, 512, 3), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Flatten(), nn.Linear(512, 100))

    def forward(self, x):
        return self.head(self.vgg(x))

    def load_imagenet(self, path: str | Path):
        """Copy the matching layers of torchvision's vgg16_bn weights, in order."""
        source = torch.load(path, map_location="cpu", weights_only=True)
        theirs = [v for k, v in source.items() if k.startswith("features.") and "num_batches" not in k]
        mine = [k for k in self.vgg.state_dict() if "num_batches" not in k]
        self.vgg.load_state_dict(dict(zip(mine, theirs)), strict=False)


class SpectralNetwork(nn.Module):
    """A small residual 1-D network over a spectrum, with 100 outputs."""

    def __init__(self, bands: int):
        super().__init__()
        self.first = nn.Sequential(nn.Conv1d(1, 24, 7, stride=2), nn.BatchNorm1d(24), nn.ReLU())
        self.residual = nn.Sequential(nn.Conv1d(24, 24, 7, padding=3), nn.BatchNorm1d(24), nn.ReLU(),
                                      nn.Conv1d(24, 24, 7, padding=3))
        self.join = nn.Sequential(nn.BatchNorm1d(24), nn.ReLU())
        self.last = nn.Sequential(nn.Conv1d(24, 128, (bands - 7) // 2 + 1), nn.BatchNorm1d(128), nn.ReLU(),
                                  nn.Flatten(), nn.Linear(128, 100))

    def forward(self, s):
        h = self.first(s[:, None])
        return self.last(self.join(h + self.residual(h)))


class JointNetwork(nn.Module):
    def __init__(self, bands: int, classes: int):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(bands, 3, 1, bias=False), nn.BatchNorm2d(3))
        self.spatial, self.spectral = SpatialNetwork(), SpectralNetwork(bands)
        self.fc, self.out = nn.Linear(200, 64, bias=False), nn.Linear(64, classes, bias=False)
        self.twist_norm = nn.BatchNorm1d(classes, affine=False)

    def forward(self, x, view: bool = False):
        with half_precision(x):
            spatial = self.spatial(self.reduce(x))
        middle = x.shape[-1] // 2
        z = torch.cat([spatial.float(), self.spectral(x[:, :, middle, middle])], 1)
        if view:  # input of the TWIST loss
            return self.twist_norm(self.out(self.fc(F.dropout(z, 0.15, self.training)).relu())).softmax(1)
        return self.out(F.dropout(self.fc(z).relu(), 0.5, self.training))


def twist_loss(p1, p2) -> torch.Tensor:
    """Agreement of two views, sharp predictions, and balanced classes, as in the script."""
    a, b = p1.clamp_min(1e-12), p2.clamp_min(1e-12)
    kl = (b * (b.log() - a.log())).sum(1).mean()
    mean = a.mean(0)
    return kl - (a * a.log()).sum(1).mean() + (mean * mean.log()).sum()


def augment(x: torch.Tensor, rng) -> torch.Tensor:
    """One random view of a batch: either gain and noise, or crop, flips and rotation."""
    if rng.random() >= 0.5:
        return rng.uniform(0.9, 1.1) * x + torch.randn_like(x) / 25
    i, j, h, w = random_crop_box(*x.shape[2:], rng, (0.7, 1.0))
    x = F.interpolate(x[..., i : i + h, j : j + w], x.shape[2:], mode="bicubic", align_corners=False, antialias=True)
    if rng.random() < 0.5:
        x = x.flip(3)
    if rng.random() < 0.5:
        x = x.flip(2)
    return torch.rot90(x, int(rng.integers(1, 4)), (2, 3)) if rng.random() < 0.5 else x


def _episode_loss(z, ways: int, n_query: int) -> torch.Tensor:
    """One-shot loss; the first rows of z are the support, then the queries class by class."""
    y = torch.arange(ways, device=z.device).repeat_interleave(n_query)
    return F.cross_entropy(-torch.cdist(z[ways:], z[:ways]).pow(2), y)


def _step(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()


# -- the method ------------------------------------------------------------------------------------
@dataclass
class S4LFSC:
    weights: str = "data/s4l/vgg16_bn-6c64b313.pth"
    pictures: str = "data/s4l/mini_imagenet"
    picture_episodes: int = 1100
    spectral_episodes: int = 700
    train_episodes: int = 1000
    picture_batch: int = 128
    lr: float = 1e-3
    n_query: int = 19
    width: int = 33
    name: str = "S4L-FSC"

    def load(self, scene: Scene, at) -> np.ndarray:
        return band_patches(scene, at, self.width)

    def channels(self, scene: Scene) -> np.ndarray:
        flat = band_patches(scene, np.indices(scene.gt.shape).reshape(2, -1).T, 1)
        return flat[..., 0, 0].T.reshape(-1, *scene.gt.shape)

    def pretrain(self, sources, n_way, k_shot, device, rng, log=print):
        """Source spectra; stages 1 and 2 wait for ``adapt``, as they depend on the target's sizes."""
        if len(sources) != 1:
            raise ValueError("S4L-FSC learns from one source scene")
        at, y = labelled_pool(sources[0], 10**9, 400, rng)
        x = torch.as_tensor(band_patches(sources[0], at, 1)[..., 0, 0], device=device)
        return {"spectra": x, "y": y, "seed": int(rng.integers(2**31)), "spatial": {}, "spectral": {}}

    def _spatial(self, ways, seed, device, log):
        torch.manual_seed(seed)
        rng, net = np.random.default_rng(seed), SpatialNetwork()
        net.load_imagenet(self.weights)
        net.to(device)
        views = nn.Linear(100, 6).to(device)
        opt = torch.optim.Adam([*net.parameters(), *views.parameters()], self.lr)
        pictures, labels = load_pictures(self.pictures)
        mean, std = (torch.tensor(v, device=device)[:, None, None] for v in (MEAN, STD))
        for step in range(self.picture_episodes):
            s, q = draw_task(labels, ways, 1, self.n_query, rng)
            x = torch.stack([_resized(pictures[i]) for i in [*s.ravel(), *q.ravel()]]).to(device)
            turned = [pictures[i] for i in rng.choice(len(pictures), min(self.picture_batch, len(pictures)), replace=False)]
            turned = torch.stack([_resized(p, random_crop_box(*p.shape[:2], rng)) for p in turned]).to(device)
            turned, kind = six_views((turned - mean) / std)
            with half_precision(x):
                # separate passes, so that batch normalisation matches the script
                z = torch.cat([net(part) for part in ((x - FEW_SHOT_MEAN) / FEW_SHOT_STD).split([ways, len(x) - ways])])
                t = net(turned)
            loss = _episode_loss(z.float(), ways, self.n_query) + F.cross_entropy(views(t.float().relu()), kind)
            _step(opt, loss)
            if (step + 1) % max(self.picture_episodes // 2, 1) == 0:
                log(f"    S4L-FSC pictures {step + 1}/{self.picture_episodes} loss {loss.item():.2f}")
        # the last convolution and the output layer start afresh in stage 3, as in the script
        return {k: v.cpu() for k, v in net.vgg.state_dict().items()}

    def _spectral(self, state, bands, ways, device, log):
        torch.manual_seed(state["seed"])
        rng, x, y = np.random.default_rng(state["seed"]), state["spectra"], state["y"]
        pool = np.concatenate([rng.choice(np.flatnonzero(y == c), 400, replace=False) for c in np.unique(y)])
        net, into = SpectralNetwork(bands).to(device), nn.Linear(x.shape[1], bands).to(device)
        out = nn.Sequential(nn.Linear(100, 256), nn.ReLU(), nn.Linear(256, ways)).to(device)
        rebuild = nn.Linear(100, x.shape[1]).to(device)
        opt = torch.optim.Adam([p for m in (net, into, out, rebuild) for p in m.parameters()], self.lr)
        hidden = max(1, int(0.75 * x.shape[1]))
        for step in range(self.spectral_episodes):
            s, q = draw_task(y[pool], min(ways, len(np.unique(y))), 1, self.n_query, rng)
            rows = torch.as_tensor(pool[np.concatenate([s.ravel(), q.ravel()])], device=device)
            z = torch.cat([out(net(into(part))) for part in x[rows].split([len(s), q.size])])
            few = _episode_loss(z, len(s), self.n_query)
            full = x[torch.as_tensor(rng.integers(len(x), size=1024), device=device)]
            order = torch.rand_like(full).argsort(1)
            loss = few + F.mse_loss(rebuild(net(into(full * (order >= hidden)))), full)
            _step(opt, loss)
        log(f"    S4L-FSC spectra {self.spectral_episodes} loss {loss.item():.2f}")
        return {k: v.cpu() for k, v in net.state_dict().items()}

    def adapt(self, state, sources, support, n_way, device, rng, log=print):
        C, K, bands = support.shape[:3]
        if C not in state["spatial"]:
            state["spatial"][C] = self._spatial(C, state["seed"], device, log)
        if (bands, C) not in state["spectral"]:
            state["spectral"][bands, C] = self._spectral(state, bands, C, device, log)
        torch.manual_seed(int(rng.integers(2**31)))
        net = JointNetwork(bands, C).to(device)
        net.spatial.vgg.load_state_dict(state["spatial"][C])
        net.spectral.load_state_dict(state["spectral"][bands, C])
        opt = torch.optim.Adam(net.parameters(), self.lr)
        flat, classes = support.flatten(0, 1), np.arange(C)
        for step in range(self.train_episodes):
            # one support copy per class, then the query copies, each of a random labelled pixel
            owner = np.concatenate([classes, np.repeat(classes, self.n_query)])
            x = flat[torch.as_tensor(owner * K + rng.integers(K, size=len(owner)), device=device)]
            gain = torch.empty(len(x), 1, 1, 1, device=device).uniform_(0.9, 1.1)
            x = gain * x + torch.randn_like(x) / 25
            # support and query pass separately, so that batch normalisation matches the script
            few = _episode_loss(torch.cat([net(x[:C]), net(x[C:])]), C, self.n_query)
            p1, p2 = net(augment(flat, rng), view=True), net(augment(flat, rng), view=True)
            loss = few + (twist_loss(p1, p2) + twist_loss(p2, p1)) / 2
            _step(opt, loss)
            if (step + 1) % max(self.train_episodes // 2, 1) == 0:
                log(f"    S4L-FSC {step + 1}/{self.train_episodes} loss {loss.item():.2f}")
        net.eval()

        @torch.no_grad()
        def predict(s, q):
            return torch.cdist(net(q), net(s.flatten(0, 1))).argmin(1) // s.shape[1]  # nearest labelled pixel

        return predict
