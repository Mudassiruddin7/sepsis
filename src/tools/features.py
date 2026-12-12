"""Turn a look-back window of raw observations into per-variable summary features (what a deployed model computes)."""
from __future__ import annotations

import numpy as np

from ..schema import CANON_VARS, N_VARS, STATIC_VARS
from ..windows import CaseBatch

STATS = ("last", "hrs_since", "min", "max", "mean", "n_obs")


def last_observed(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(last value, index of last observation) per case and variable; NaN / -1 when nothing was observed."""
    valid = ~np.isnan(X)
    L = X.shape[1]
    idx = np.where(valid, np.arange(L)[None, :, None], -1).max(axis=1)              # (N, V)
    val = np.take_along_axis(X, np.clip(idx, 0, None)[:, None, :], axis=1)[:, 0, :]
    return np.where(idx >= 0, val, np.nan), idx


def window_features(X: np.ndarray) -> np.ndarray:
    """(N, L, V) -> (N, V * len(STATS)) float32, columns ordered variable-major (all stats of var 0, then var 1, ...)."""
    valid = ~np.isnan(X)
    L = X.shape[1]
    n = valid.sum(axis=1).astype(np.float32)                                        # (N, V)
    has = n > 0
    last, idx = last_observed(X)
    hrs = np.where(has, (L - 1 - idx).astype(np.float32), np.nan)
    mn = np.where(has, np.where(valid, X, np.inf).min(axis=1), np.nan)
    mx = np.where(has, np.where(valid, X, -np.inf).max(axis=1), np.nan)
    mean = np.where(has, np.where(valid, X, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)
    F = np.stack([last, hrs, mn, mx, mean, n], axis=2)                              # (N, V, S)
    return F.reshape(X.shape[0], -1).astype(np.float32)


def feature_names(use_context: bool) -> list[str]:
    names = [f"{v}__{s}" for v in CANON_VARS for s in STATS]
    return names + (list(STATIC_VARS) if use_context else [])


def feature_matrix(batch: CaseBatch, use_context: bool) -> np.ndarray:
    F = window_features(batch.X)
    return np.concatenate([F, batch.S], axis=1) if use_context else F


def evidence_map(use_context: bool) -> np.ndarray:
    """(n_features, N_EVIDENCE) 0/1 matrix summing derived features back to the evidence item they came from."""
    n_stats = len(STATS)
    nf = N_VARS * n_stats + (len(STATIC_VARS) if use_context else 0)
    M = np.zeros((nf, N_VARS + len(STATIC_VARS)), dtype=np.float32)
    for j in range(N_VARS):
        M[j * n_stats:(j + 1) * n_stats, j] = 1.0
    if use_context:
        for s in range(len(STATIC_VARS)):
            M[N_VARS * n_stats + s, N_VARS + s] = 1.0
    return M
