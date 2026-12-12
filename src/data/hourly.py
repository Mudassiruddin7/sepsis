"""Helpers that turn irregular timestamped events into the canonical hourly frame."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..schema import CANON_VARS, STATIC_VARS, clip_to_plausible

MAX_HOURS = 336  # PhysioNet/CinC 2019 records are capped at 14 days


def hour_index_from_timedelta(delta: pd.Series) -> np.ndarray:
    """Floor of hours elapsed (works on pandas timedelta series)."""
    return np.floor(delta.dt.total_seconds().to_numpy() / 3600.0).astype(np.int64)


def make_grid(enc: pd.DataFrame) -> pd.DataFrame:
    """Full hourly grid (enc_id, t) for every encounter with ``n_hours`` rows."""
    n = enc["n_hours"].to_numpy(dtype=np.int64)
    ids = np.repeat(enc["enc_id"].to_numpy(), n)
    t = np.concatenate([np.arange(k, dtype=np.int32) for k in n]) if len(n) else np.array([], dtype=np.int32)
    return pd.DataFrame({"enc_id": ids, "t": t})


def aggregate_events(ev: pd.DataFrame) -> pd.DataFrame:
    """ev: (enc_id, t, var, sum, n) partial aggregates -> exact hourly means, long format."""
    g = ev.groupby(["enc_id", "t", "var"], sort=False, observed=True)[["sum", "n"]].sum()
    g["value"] = g["sum"] / g["n"]
    return g["value"].reset_index()


def long_to_wide(long: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if long.empty:
        return pd.DataFrame(columns=["enc_id", "t"] + columns)
    w = long.pivot_table(index=["enc_id", "t"], columns="var", values="value", aggfunc="mean").reset_index()
    w.columns.name = None
    for c in columns:
        if c not in w.columns:
            w[c] = np.nan
    return w[["enc_id", "t"] + columns]


def partial_agg(df: pd.DataFrame, value_col: str = "value") -> pd.DataFrame:
    """df: (enc_id, t, var, value) rows -> (enc_id, t, var, sum, n) so chunks can be combined exactly."""
    g = df.groupby(["enc_id", "t", "var"], sort=False, observed=True)[value_col].agg(["sum", "count"]).reset_index()
    return g.rename(columns={"count": "n"})


def assemble_hourly(enc: pd.DataFrame, wide: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Merge measurements onto the full grid and attach static columns; returns the canonical hourly frame."""
    grid = make_grid(enc)
    df = grid.merge(wide, on=["enc_id", "t"], how="left")
    for c in CANON_VARS:
        if c not in df.columns:
            df[c] = np.nan
    static = enc.set_index("enc_id")[["patient_id", "hospital_id", "Age", "Gender", "HospAdmTime"]]
    df = df.join(static, on="enc_id")
    df["dataset"] = dataset
    df["ICULOS"] = (df["t"] + 1).astype(np.float32)
    df = clip_to_plausible(df)
    for c in CANON_VARS + ["Age", "Gender", "HospAdmTime", "ICULOS"]:
        df[c] = df[c].astype(np.float32)
    df["t"] = df["t"].astype(np.int32)
    return df


def order_columns(df: pd.DataFrame) -> pd.DataFrame:
    lead = ["enc_id", "patient_id", "dataset", "hospital_id", "t"]
    tail = STATIC_VARS + ["sepsis_label"]
    rest = [c for c in df.columns if c not in lead + CANON_VARS + tail]
    return df[lead + CANON_VARS + tail + rest]
