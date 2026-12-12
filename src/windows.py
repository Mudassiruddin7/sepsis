"""Case batches: the raw evidence (look-back window of hourly observations) a decision-support tool receives.

A tool sees *EHR-style input* - observed values with gaps - never engineered features, so the verifier can change
"the evidence the explanation points to" exactly as a hospital audit would, and the tool re-derives its own features.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import CANON_VARS, N_VARS, STATIC_VARS


@dataclass
class CaseBatch:
    X: np.ndarray          # (N, L, V) float32, NaN = not observed / before the start of the record
    S: np.ndarray          # (N, len(STATIC_VARS)) float32: Age, Gender, HospAdmTime, ICULOS
    meta: pd.DataFrame     # N rows: enc_id, patient_id, dataset, hospital_id, t, sepsis_label, ...

    def __len__(self) -> int:
        return self.X.shape[0]

    @property
    def L(self) -> int:
        return self.X.shape[1]

    def copy(self) -> "CaseBatch":
        return CaseBatch(self.X.copy(), self.S.copy(), self.meta)

    def with_X(self, X: np.ndarray) -> "CaseBatch":
        return CaseBatch(X, self.S, self.meta)

    def take(self, idx) -> "CaseBatch":
        idx = np.asarray(idx)
        return CaseBatch(self.X[idx], self.S[idx], self.meta.iloc[idx].reset_index(drop=True))


def concat_batches(batches: list["CaseBatch"]) -> "CaseBatch":
    """Stack case batches that share the same window length (e.g. one sample per dataset)."""
    return CaseBatch(np.concatenate([b.X for b in batches], axis=0), np.concatenate([b.S for b in batches], axis=0),
                     pd.concat([b.meta for b in batches], ignore_index=True))


def check_hourly(hourly: pd.DataFrame) -> None:
    """Windows assume rows sorted by (enc_id, t) with t = 0..T-1 contiguous inside each encounter."""
    same = hourly["enc_id"].to_numpy()[1:] == hourly["enc_id"].to_numpy()[:-1]
    t = hourly["t"].to_numpy()
    if not (np.all(t[1:][same] == t[:-1][same] + 1) and np.all(t[np.r_[True, ~same]] == 0)):
        raise ValueError("hourly frame must be sorted by (enc_id, t) with contiguous hours starting at 0")


def build_batch(hourly: pd.DataFrame, rows: np.ndarray, L: int, meta_cols=None) -> CaseBatch:
    """Look-back windows ending at the given row positions of ``hourly`` (ordered as check_hourly requires)."""
    rows = np.asarray(rows, dtype=np.int64)
    A = hourly[CANON_VARS].to_numpy(dtype=np.float32)
    R = A.shape[0]
    t_row = hourly["t"].to_numpy(dtype=np.int64)
    A_pad = np.concatenate([A, np.full((1, N_VARS), np.nan, dtype=np.float32)], axis=0)
    off = np.arange(-(L - 1), 1, dtype=np.int64)
    idx = rows[:, None] + off[None, :]                       # (N, L)
    start = (rows - t_row[rows])[:, None]                    # first row of each case's encounter
    idx = np.where(idx >= start, idx, R)                     # before the record starts -> NaN row
    X = A_pad[idx]                                           # (N, L, V)
    S = hourly[STATIC_VARS].to_numpy(dtype=np.float32)[rows]
    cols = meta_cols or ["enc_id", "patient_id", "dataset", "hospital_id", "t", "sepsis_label"]
    meta = hourly.iloc[rows][[c for c in cols if c in hourly.columns]].reset_index(drop=True)
    return CaseBatch(X, S, meta)


def build_batch_chunked(hourly: pd.DataFrame, rows: np.ndarray, L: int, fn, chunk: int = 60_000):
    """Apply ``fn(CaseBatch) -> ndarray`` chunk by chunk (keeps memory flat for the 700k-row PhysioNet sets)."""
    out = []
    for s in range(0, len(rows), chunk):
        out.append(fn(build_batch(hourly, rows[s:s + chunk], L)))
    return np.concatenate(out, axis=0) if out else np.array([])
