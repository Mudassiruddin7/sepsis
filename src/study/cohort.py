"""Cohort rules and label selection (preregistration.yaml, 'cohort_rules' and 'labels'). Aggregate step counts only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..schema import CANON_VARS

FOLLOW_UP_H = 168


def select_labels(h: pd.DataFrame, e: pd.DataFrame, key: str, rule: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """rule 'primary' (ricu for MIMIC-IV / eICU, Challenge labels for PhysioNet) or 'v1' (pre-registered sensitivity S1)."""
    e = e.copy()
    if key.startswith("physionet"):
        e["onset_hour"] = e["first_label_hour"].astype(float) + 6.0      # Challenge: label from 6 h before onset
        return h, e
    if rule == "v1":
        h = h.assign(sepsis_label=h["sepsis_label_v1"])
        e["sepsis"], e["onset_hour"], e["first_label_hour"] = e["sepsis_v1"], e["onset_hour_v1"], e["first_label_hour_v1"]
    return h, e


def apply_cohort(h: pd.DataFrame, e: pd.DataFrame, key: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Rockenschaub et al. (Crit Care Med 2024) cohort rules, applied to one evaluation set. Returns (hourly, enc, steps)."""
    h = h[h["t"] < FOLLOW_UP_H]
    e = e.set_index("enc_id")
    if "Age" not in e or e["Age"].isna().all():
        e["Age"] = h.groupby("enc_id")["Age"].first().reindex(e.index)
    meas = h[CANON_VARS].notna().any(axis=1).to_numpy()
    hm = h.loc[meas, ["enc_id", "t"]]
    g = hm.groupby("enc_id")["t"]
    bins, first, last = g.size(), g.min(), g.max()
    inner = (hm.groupby("enc_id")["t"].diff() - 1).groupby(hm["enc_id"]).max()
    nh = np.minimum(e["n_hours"].astype(float), FOLLOW_UP_H)
    maxgap = pd.concat([first, nh.reindex(last.index) - 1 - last, inner.reindex(first.index).fillna(0)], axis=1).max(axis=1)
    steps = {"all stays": int(len(e))}
    e = e[e["Age"] >= 18]; steps["adult"] = int(len(e))
    e = e[e["n_hours"] >= 6]; steps[">= 6 ICU hours"] = int(len(e))
    e = e[bins.reindex(e.index).fillna(0) >= 4]; steps[">= 4 measured hourly bins"] = int(len(e))
    e = e[maxgap.reindex(e.index).fillna(np.inf) <= 12]; steps["no gap > 12 h"] = int(len(e))
    sep = e["sepsis"].astype(bool)
    early = sep & ((e["onset_hour"] < 6) if not key.startswith("physionet") else (e["first_label_hour"] <= 0))
    e = e[~early]; steps["onset before hour 6 excluded"] = int(len(e))
    e["sepsis"] = e["sepsis"].astype(bool) & (e["onset_hour"] <= FOLLOW_UP_H)
    if key == "eicu":
        has = e.groupby("hospital_id")["sepsis"].transform("any")
        e = e[has]; steps["hospitals with >= 1 septic stay"] = int(len(e))
    e = e.reset_index()
    h = h[h["enc_id"].isin(set(e["enc_id"]))].reset_index(drop=True)
    steps["septic stays"] = int(e["sepsis"].sum())
    steps["hospitals"] = int(e["hospital_id"].nunique())
    return h, e, steps
