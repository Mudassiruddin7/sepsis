"""Small statistics helpers (proportion intervals, cluster bootstrap, homogeneity test, diagnosticity)."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion; (nan, nan) if n == 0."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cluster_bootstrap_ci(values: np.ndarray, clusters: np.ndarray, B: int = 1000, seed: int = 0,
                         alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of the mean of ``values`` resampling whole clusters (patients / hospitals) with replacement."""
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(values)
    values, clusters = values[ok], np.asarray(clusters)[ok]
    if values.size == 0:
        return (math.nan, math.nan)
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        means[b] = sums[pick].sum() / cnts[pick].sum()
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def homogeneity_test(successes: list[int], totals: list[int]) -> dict:
    """Chi-square test that a proportion is the same in every group (e.g. faithful rate across hospitals/datasets)."""
    s, t = np.asarray(successes, float), np.asarray(totals, float)
    keep = t > 0
    s, t = s[keep], t[keep]
    if len(s) < 2:
        return {"chi2": math.nan, "p": math.nan, "dof": 0}
    table = np.stack([s, t - s], axis=1)
    if (table.sum(axis=0) == 0).any():
        return {"chi2": 0.0, "p": 1.0, "dof": len(s) - 1}
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    return {"chi2": float(chi2), "p": float(p), "dof": int(dof)}


def diagnosticity(score_faithful: np.ndarray, score_unfaithful: np.ndarray) -> float:
    """Zaman & Srivastava (EMNLP 2025), Eq. 4: share of pairs in which the metric scores the faithful explanation higher
    (ties count 0.5, so an uninformative metric scores 0.5)."""
    a, b = np.asarray(score_faithful, float), np.asarray(score_unfaithful, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size == 0:
        return math.nan
    return float(np.mean((a > b) + 0.5 * (a == b)))


def auroc_two_samples(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie) - the instance-level detection AUROC of FaithCoT-Bench-style evaluation."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return math.nan
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))
