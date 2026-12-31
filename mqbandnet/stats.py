"""Metrics and statistics (M8)."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def episode_metrics(pred: np.ndarray) -> tuple[float, float, float]:
    """OA, AA and Cohen's kappa in percent, for predictions of shape (N, Q) where row c is class c."""
    N, Q = pred.shape
    confusion = np.zeros((N, N))
    np.add.at(confusion, (np.repeat(np.arange(N), Q), pred.ravel()), 1)
    n = confusion.sum()
    oa = np.trace(confusion) / n
    aa = (np.diag(confusion) / confusion.sum(1)).mean()
    chance = (confusion.sum(0) * confusion.sum(1)).sum() / n**2
    kappa = (oa - chance) / (1 - chance) if chance < 1 else 0.0
    return 100 * oa, 100 * aa, 100 * kappa


def mean_ci(values: np.ndarray) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def paired_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank test; 1 when every pair ties."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return 1.0 if not np.any(d) else float(wilcoxon(d).pvalue)


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum(np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))), 1)
    out = np.empty_like(p)
    out[order] = adjusted
    return out.tolist()
