"""Stage 0: contiguous band-groups and label-free scene statistics (M1, noise part of M2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scenes import Scene


@dataclass
class GroupedScene:
    """Everything later stages need from a scene. No labels are used to build it, except ``gt`` itself."""

    name: str
    maps: np.ndarray  # (G, H, W) group values v_g
    gt: np.ndarray  # (H, W)
    wavelengths: np.ndarray  # (G,) centre wavelength, micrometres
    rho: np.ndarray  # (G, G) correlation between groups over all pixels
    snr: np.ndarray  # (G,)
    edges: np.ndarray  # (G + 1,) band index where each group starts, then B
    has_wavelengths: bool = True  # False for PCA components

    @property
    def G(self) -> int:
        return len(self.maps)


def segment_bands(corr: np.ndarray, G: int) -> np.ndarray:
    """Split bands into G contiguous groups, optimally, from their correlation matrix.

    For standardised bands, replacing a group by its mean loses |g| - sum(corr in g) / |g|. Dynamic
    programming finds the split with the smallest total loss. Returns the G + 1 group edges.
    """
    B = len(corr)
    if not 1 <= G <= B:
        raise ValueError(f"cannot split {B} bands into {G} groups")
    S = np.zeros((B + 1, B + 1))
    S[1:, 1:] = corr.cumsum(0).cumsum(1)
    i, j = np.arange(B + 1)[:, None], np.arange(B + 1)[None]
    block = S[j, j] - S[i, j] - S[j, i] + S[i, i]
    trace = np.concatenate([[0], np.cumsum(np.diag(corr))])
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = np.where(j > i, trace[j] - trace[i] - block / (j - i), np.inf)  # bands i..j-1
    best = np.full(B + 1, np.inf)
    best[0] = 0
    back = np.zeros((G + 1, B + 1), dtype=int)
    for g in range(1, G + 1):
        total = best[:, None] + cost
        back[g] = total.argmin(0)
        best = total.min(0)
    edges = [B]
    for g in range(G, 0, -1):
        edges.append(back[g, edges[-1]])
    return np.array(edges[::-1])


def _standardised_pixels(cube, mean, std, max_pixels, seed=0):
    flat = cube.reshape(-1, cube.shape[2])
    if len(flat) > max_pixels:
        flat = flat[np.random.default_rng(seed).choice(len(flat), max_pixels, replace=False)]
    return (flat - mean) / std


def _band_moments(cube):
    mean = np.array([cube[..., b].mean(dtype=np.float64) for b in range(cube.shape[2])])
    std = np.array([cube[..., b].std(dtype=np.float64) for b in range(cube.shape[2])])
    std[std < 1e-8] = 1.0  # a constant band becomes zero instead of dividing by zero
    return mean, std


def _statistics(maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    G = len(maps)
    flat = maps.reshape(G, -1).astype(np.float64)
    centred = flat - flat.mean(1, keepdims=True)
    cov = centred @ centred.T / centred.shape[1]
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    rho = np.clip(cov / np.outer(sd, sd), -1, 1)
    noise = 0.5 * ((maps[:, :, :-1].astype(np.float64) - maps[:, :, 1:]) ** 2).mean((1, 2))
    snr = np.maximum(np.diag(cov), 1e-12) / np.maximum(noise, 1e-12)
    return rho, snr


def group_scene(scene: Scene, G: int | None, max_pixels: int = 200_000) -> GroupedScene:
    """Run Stage 0. ``G=None`` keeps every band as its own group (the all-bands baseline)."""
    mean, std = _band_moments(scene.cube)
    B = scene.cube.shape[2]
    if G is None or G == B:
        edges = np.arange(B + 1)
    else:
        z = _standardised_pixels(scene.cube, mean, std, max_pixels)
        edges = segment_bands(z.T @ z / len(z), G)
    H, W = scene.gt.shape
    maps = np.zeros((len(edges) - 1, H, W), dtype=np.float32)
    centres = np.zeros(len(maps))
    for g, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        for b in range(lo, hi):
            maps[g] += (scene.cube[..., b] - mean[b]) / std[b]
        maps[g] /= hi - lo
        centres[g] = scene.wavelengths[lo:hi].mean()
    rho, snr = _statistics(maps)
    return GroupedScene(scene.name, maps, scene.gt, centres, rho, snr, edges)


def pca_scene(scene: Scene, k: int, max_pixels: int = 200_000) -> GroupedScene:
    """The PCA baseline: k principal components, each scaled to unit variance, as channels."""
    mean, std = _band_moments(scene.cube)
    z = _standardised_pixels(scene.cube, mean, std, max_pixels)
    values, vectors = np.linalg.eigh(z.T @ z / len(z))
    order = np.argsort(values)[::-1][:k]
    load = vectors[:, order] / np.sqrt(np.maximum(values[order], 1e-12))
    load *= np.sign(load[np.abs(load).argmax(0), np.arange(k)])  # fix the arbitrary sign
    maps = np.zeros((k, *scene.gt.shape), dtype=np.float32)
    for b in range(scene.cube.shape[2]):
        maps += (load[b][:, None, None] * ((scene.cube[..., b] - mean[b]) / std[b])).astype(np.float32)
    rho, snr = _statistics(maps)
    return GroupedScene(scene.name, maps, scene.gt, np.zeros(k), rho, snr, np.arange(k + 1), False)


def band_patches(scene: Scene, centres: np.ndarray, w: int, standardise: bool = True) -> np.ndarray:
    """(n, 2) pixel positions to (n, B, w, w) patches of every band, read one band at a time.

    Reading by band keeps memory small for scenes that do not fit in memory. Edges are mirrored.
    """
    r, centres = w // 2, np.asarray(centres).reshape(-1, 2)
    step = np.arange(w)
    rows, cols = (centres[:, 0, None] + step)[:, :, None], (centres[:, 1, None] + step)[:, None, :]
    out = np.empty((len(centres), scene.cube.shape[2], w, w), dtype=np.float32)
    for b in range(out.shape[1]):
        band = np.asarray(scene.cube[..., b], dtype=np.float32)
        if standardise:
            sd = band.std(dtype=np.float64)
            band = (band - band.mean(dtype=np.float64)) / (sd if sd >= 1e-8 else 1.0)
        out[:, b] = np.pad(band, r, mode="reflect")[rows, cols]
    return out
