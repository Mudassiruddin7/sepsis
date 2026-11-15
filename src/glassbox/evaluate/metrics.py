"""Prediction-performance metrics, including the PhysioNet/CinC 2019 normalised Utility Score.

The npj Digit. Med. 2025 review of 91 sepsis-model studies recommends reporting AUROC *and* the Utility Score on
external data, because AUROC alone hides missed cases and false alarms (median external Utility -0.164).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DT_EARLY, DT_OPTIMAL, DT_LATE = -12.0, -6.0, 3.0
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0


def patient_utility(labels: np.ndarray, preds: np.ndarray) -> float:
    """Total utility of one patient's hourly binary predictions (official Challenge definition)."""
    labels = np.asarray(labels).astype(bool)
    preds = np.asarray(preds).astype(bool)
    n = len(labels)
    t = np.arange(n, dtype=float)
    septic = labels.any()
    t_sepsis = (np.argmax(labels) - DT_OPTIMAL) if septic else np.inf

    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b3 = -m3 * DT_OPTIMAL

    u = np.zeros(n)
    active = t <= t_sepsis + DT_LATE
    if septic:
        tp, fn = active & preds, active & ~preds
        early = t <= t_sepsis + DT_OPTIMAL
        u[tp & early] = np.maximum(m1 * (t[tp & early] - t_sepsis) + b1, U_FP)
        late = tp & ~early
        u[late] = m2 * (t[late] - t_sepsis) + b2
        late_fn = fn & ~early
        u[late_fn] = m3 * (t[late_fn] - t_sepsis) + b3
    else:
        u[preds] = U_FP
    return float(u.sum())


class UtilityEvaluator:
    """Normalised Challenge utility for a fixed set of patients; best/inaction totals are computed once."""

    def __init__(self, labels_per_patient: list[np.ndarray]):
        self.labels = [np.asarray(l) for l in labels_per_patient]
        self.best = self.inaction = 0.0
        for labels in self.labels:
            n = len(labels)
            b = np.zeros(n, dtype=bool)
            if labels.astype(bool).any():
                t_sepsis = np.argmax(labels) - DT_OPTIMAL
                b[int(max(0, t_sepsis + DT_EARLY)):int(min(n, t_sepsis + DT_LATE + 1))] = True
            self.best += patient_utility(labels, b)
            self.inaction += patient_utility(labels, np.zeros(n, dtype=bool))

    def score(self, preds_per_patient: list[np.ndarray]) -> float:
        obs = sum(patient_utility(l, p) for l, p in zip(self.labels, preds_per_patient))
        denom = self.best - self.inaction
        return float((obs - self.inaction) / denom) if denom > 0 else float("nan")


def normalized_utility(groups: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """groups: [(labels, binary_predictions)] per patient -> (observed - inaction) / (best - inaction)."""
    ev = UtilityEvaluator([g[0] for g in groups])
    return ev.score([np.asarray(g[1]) for g in groups])


def _split_by_encounter(meta: pd.DataFrame) -> list[np.ndarray]:
    """Row-index arrays per encounter, rows already in time order."""
    enc = meta["enc_id"].to_numpy()
    cuts = np.flatnonzero(enc[1:] != enc[:-1]) + 1
    return np.split(np.arange(len(enc)), cuts)


def utility_from_frame(meta: pd.DataFrame, risk: np.ndarray, threshold: float) -> float:
    """meta needs enc_id, sepsis_label (rows in time order per encounter)."""
    y = meta["sepsis_label"].to_numpy()
    idx = _split_by_encounter(meta)
    ev = UtilityEvaluator([y[i] for i in idx])
    p = np.asarray(risk) >= threshold
    return ev.score([p[i] for i in idx])


def best_utility_threshold(meta: pd.DataFrame, risk: np.ndarray, n_grid: int = 40) -> tuple[float, float]:
    """Threshold on the risk score that maximises normalised utility (grid over risk quantiles)."""
    risk = np.asarray(risk)
    qs = np.unique(np.quantile(risk, np.linspace(0.80, 0.9995, n_grid)))
    y = meta["sepsis_label"].to_numpy()
    idx = _split_by_encounter(meta)
    ev = UtilityEvaluator([y[i] for i in idx])
    best_t, best_u = float(qs[0]), -np.inf
    for q in qs:
        p = risk >= q
        u = ev.score([p[i] for i in idx])
        if u > best_u:
            best_t, best_u = float(q), u
    return best_t, float(best_u)


def discrimination(y: np.ndarray, risk: np.ndarray) -> dict:
    y = np.asarray(y)
    if y.min() == y.max():
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {"auroc": float(roc_auc_score(y, risk)), "auprc": float(average_precision_score(y, risk))}
