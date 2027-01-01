"""Leakage-free episodes (M7), and the usual random episodes for the leakage audit (E1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

SUPPORT, QUERY = 0, 1


@dataclass
class Episode:
    classes: np.ndarray  # (N,) labels in the scene
    support: np.ndarray  # (N, K, 2) row, column
    query: np.ndarray  # (N, Q, 2)


def separate_roles(roles: np.ndarray, w: int) -> np.ndarray:
    """Drop pixels near a role boundary; returns the mask of pixels kept.

    A pixel is kept when every pixel within Chebyshev distance r = (w - 1) / 2 has its own role.
    Take kept pixels p, q with different roles at distance <= 2r. Some pixel m lies within r of both,
    so m would have both roles, a contradiction. Kept pixels of different roles are therefore at
    least w apart, as M7 requires. The strip removed at a straight boundary is w - 1 pixels wide.
    """
    if w % 2 == 0:
        raise ValueError("patch width must be odd")
    return maximum_filter(roles, size=w, mode="nearest") == minimum_filter(roles, size=w, mode="nearest")


def split_blocks(gt: np.ndarray, w: int, block: int, min_count: int, seed: int = 0, tries: int = 200):
    """Give each spatial block a support or query role.

    Tries many random assignments and keeps the one with the most usable classes, then the most
    balanced smallest class. Returns the role map with -1 where pixels were removed.
    """
    H, W = gt.shape
    if block < w:
        raise ValueError(f"blocks of {block} pixels are smaller than the patch width {w}")
    nr, nc = -(-H // block), -(-W // block)
    if nr * nc < 2:
        raise ValueError("block size leaves fewer than two blocks")
    rng = np.random.default_rng(seed)
    # Only labelled pixels matter for the score. A w-wide window touches at most two blocks each way, so
    # it has one role exactly when the blocks under its four corners do.
    y, x = np.nonzero(gt > 0)
    labels, n_labels, r = gt[y, x], int(gt.max()) + 1, w // 2
    rows = [np.clip(y + d, 0, H - 1) // block for d in (-r, r)]
    cols = [np.clip(x + d, 0, W - 1) // block for d in (-r, r)]
    corners = np.stack([a * nc + b for a in rows for b in cols])
    best_key, best_grid = None, None
    for _ in range(tries):
        grid = np.zeros(nr * nc, dtype=np.int8)
        grid[rng.permutation(nr * nc)[: nr * nc // 2]] = QUERY
        role = grid[corners]
        kept = (role == role[0]).all(0)
        counts = np.stack(
            [np.bincount(labels[kept & (role[0] == r)], minlength=n_labels)[1:] for r in (SUPPORT, QUERY)]
        ).min(0)
        usable = counts >= min_count
        key = (int(usable.sum()), int(counts[usable].min()) if usable.any() else 0)
        if best_key is None or key > best_key:
            best_key, best_grid = key, grid
    roles = np.kron(best_grid.reshape(nr, nc), np.ones((block, block), dtype=np.int8))[:H, :W]
    return np.where(separate_roles(roles, w), roles, -1)


class EpisodeSampler:
    """Draws N-way K-shot episodes from one scene.

    protocol="blocks" follows M7. protocol="random" draws support and query pixels from the same
    labelled pool, as most few-shot HSI papers do; it exists only to measure the inflation (E1).
    ``only_classes`` restricts both protocols to the same classes so that the audit is like for like.
    """

    def __init__(
        self, gt, n_way=5, k_shot=1, n_query=15, w=9, block=24, protocol="blocks", split_seed=0,
        only_classes=None, min_count=None,
    ):
        self.n_way, self.k_shot, self.n_query = n_way, k_shot, n_query
        min_count = 3 * (k_shot + n_query) if min_count is None else min_count
        if min_count < max(k_shot, n_query):
            raise ValueError("min_count is smaller than one episode needs")
        present = np.unique(gt[gt > 0])
        if protocol == "blocks":
            roles = split_blocks(gt, w, block, min_count, split_seed)
            pools = [{c: np.argwhere((gt == c) & (roles == r)) for c in present} for r in (SUPPORT, QUERY)]
        elif protocol == "random":
            roles = None
            pool = {c: np.argwhere(gt == c) for c in present}
            pools = [pool, pool]
        else:
            raise ValueError(f"unknown protocol {protocol!r}")
        self.protocol, self.roles, self.pools = protocol, roles, pools
        need = min_count if protocol == "blocks" else 2 * min_count
        self.classes = np.array([c for c in present if min(len(p[c]) for p in pools) >= need], dtype=int)
        self.dropped = [int(c) for c in present if c not in self.classes]
        if only_classes is not None:
            self.classes = np.intersect1d(self.classes, only_classes)
        if len(self.classes) < n_way:
            raise ValueError(
                f"only {len(self.classes)} classes have enough separated pixels for {n_way}-way episodes "
                f"(dropped {self.dropped}); try another block size"
            )

    def sample(self, rng: np.random.Generator) -> Episode:
        classes = rng.choice(self.classes, self.n_way, replace=False)
        support, query = [], []
        for c in classes:
            if self.protocol == "random":
                idx = rng.choice(len(self.pools[0][c]), self.k_shot + self.n_query, replace=False)
                s, q = idx[: self.k_shot], idx[self.k_shot :]
            else:
                s = rng.choice(len(self.pools[SUPPORT][c]), self.k_shot, replace=False)
                q = rng.choice(len(self.pools[QUERY][c]), self.n_query, replace=False)
            support.append(self.pools[SUPPORT][c][s])
            query.append(self.pools[QUERY][c][q])
        return Episode(classes, np.stack(support), np.stack(query))

    def episodes(self, n: int, seed: int) -> list[Episode]:
        """A fixed list, so every method can be scored on the same episodes (M8)."""
        rng = np.random.default_rng(seed)
        return [self.sample(rng) for _ in range(n)]
