"""Hourly SOFA (Vincent 1996) on the ICU-hour grid, shared by the MIMIC-IV and eICU loaders.

Follows the mimic-code convention: each component is scored from the worst value in the trailing
24 h; missing measurements count as normal (baseline SOFA is assumed 0, as in Singer 2016 and the
PhysioNet/CinC 2019 labels).  Only ``SOFA >= 2`` matters for the Sepsis-3 label, so the details that
cannot change that decision (e.g. ventilator-only points 3-4 for the respiratory score) are handled
approximately and documented on the loaders.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROLL = 24  # hours

COMPONENT_COLS = ["pao2", "fio2", "on_vent", "platelets", "bilirubin", "map", "dopa", "dobut", "epi", "norepi",
                  "gcs", "creatinine", "uo_ml"]


def _points(x: np.ndarray, cuts: list[float], ascending: bool) -> np.ndarray:
    """Score 0..len(cuts) from thresholds. ascending=True: larger value -> more points (>= cut)."""
    p = np.zeros(x.shape, dtype=np.int8)
    with np.errstate(invalid="ignore"):
        for c in cuts:
            p += (x >= c) if ascending else (x < c)
    return p


def resp_points(pao2, fio2, on_vent) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        pf = np.asarray(pao2, float) / np.asarray(fio2, float)
    pts = np.zeros(pf.shape, dtype=np.int8)
    valid = np.isfinite(pf)
    pts[valid & (pf < 400)] = 1
    pts[valid & (pf < 300)] = 2
    vent = np.nan_to_num(np.asarray(on_vent, float), nan=0.0) > 0
    pts[valid & (pf < 200) & vent] = 3
    pts[valid & (pf < 100) & vent] = 4
    return pts


def cv_points(map_, dopa, dobut, epi, norepi) -> np.ndarray:
    z = lambda a: np.nan_to_num(np.asarray(a, float), nan=0.0)
    map_, dopa, dobut, epi, norepi = np.asarray(map_, float), z(dopa), z(dobut), z(epi), z(norepi)
    pts = np.zeros(map_.shape, dtype=np.int8)
    with np.errstate(invalid="ignore"):
        pts[map_ < 70] = 1
    pts[(dopa > 0) | (dobut > 0)] = np.maximum(pts[(dopa > 0) | (dobut > 0)], 2)
    m3 = (dopa > 5) | (epi > 0) | (norepi > 0)
    pts[m3] = np.maximum(pts[m3], 3)
    m4 = (dopa > 15) | (epi > 0.1) | (norepi > 0.1)
    pts[m4] = 4
    return pts


def sofa_hourly(comp: pd.DataFrame) -> pd.DataFrame:
    """comp: one row per (enc_id, t) sorted by (enc_id, t) with ``COMPONENT_COLS`` (NaN = not measured).

    Returns (enc_id, t, sofa_resp, sofa_coag, sofa_liver, sofa_cv, sofa_cns, sofa_renal, sofa) with the
    trailing-24 h worst score for every component.
    """
    for c in COMPONENT_COLS:
        if c not in comp.columns:
            comp = comp.assign(**{c: np.nan})
    x = {c: comp[c].to_numpy(dtype=float) for c in COMPONENT_COLS}

    # renal urine-output criterion needs the trailing-24 h sum, only once a full day has been observed
    uo = pd.Series(x["uo_ml"], index=comp.index)
    uo24 = uo.groupby(comp["enc_id"], sort=False).rolling(ROLL, min_periods=ROLL).sum().reset_index(level=0, drop=True)
    uo24 = uo24.reindex(comp.index).to_numpy()
    uo_pts = np.zeros(len(comp), dtype=np.int8)
    with np.errstate(invalid="ignore"):
        uo_pts[uo24 < 500] = 3
        uo_pts[uo24 < 200] = 4

    pts = pd.DataFrame({
        "enc_id": comp["enc_id"].to_numpy(),
        "t": comp["t"].to_numpy(),
        "sofa_resp": resp_points(x["pao2"], x["fio2"], x["on_vent"]),
        "sofa_coag": _points(x["platelets"], [150, 100, 50, 20], ascending=False),
        "sofa_liver": _points(x["bilirubin"], [1.2, 2.0, 6.0, 12.0], ascending=True),
        "sofa_cv": cv_points(x["map"], x["dopa"], x["dobut"], x["epi"], x["norepi"]),
        "sofa_cns": _points(x["gcs"], [15, 13, 10, 6], ascending=False),
        "sofa_renal": np.maximum(_points(x["creatinine"], [1.2, 2.0, 3.5, 5.0], ascending=True), uo_pts),
    })
    # trailing-24 h worst = rolling max of the points (scores are monotone in severity)
    cols = [c for c in pts.columns if c.startswith("sofa_")]
    rolled = pts.groupby("enc_id", sort=False)[cols].rolling(ROLL, min_periods=1).max().reset_index(level=0, drop=True)
    out = pts[["enc_id", "t"]].copy()
    for c in cols:
        out[c] = rolled[c].to_numpy().astype(np.int8)
    out["sofa"] = out[cols].sum(axis=1).astype(np.int8)
    return out
