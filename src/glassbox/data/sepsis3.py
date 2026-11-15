"""Sepsis-3 onset (Singer 2016) with the timing rules used to build the PhysioNet/CinC 2019 labels.

* suspected infection  = IV antibiotic + body-fluid culture:
    antibiotic first -> culture within 24 h;  culture first -> antibiotic within 72 h;
    t_suspicion is the earlier of the two.
* organ dysfunction    = SOFA >= 2 (baseline assumed 0) within [t_suspicion - 24 h, t_suspicion + 12 h].
* t_sepsis = min(t_suspicion, first hour with SOFA >= 2 in that window).
* SepsisLabel(t) = 1 for t >= t_sepsis - 6 h (the Challenge convention).

Times are hours relative to ICU admission and may be negative (events shortly before ICU admission).
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..config import Sepsis3Cfg


def suspicion_times(abx: Iterable[float], cultures: Optional[Iterable[float]], cfg: Sepsis3Cfg,
                    require_culture: bool = True) -> list[float]:
    """All candidate t_suspicion values (sorted, unique)."""
    abx = sorted(float(a) for a in abx if not math.isnan(a))
    if not require_culture:
        return abx[:1] if abx else []
    cult = sorted(float(c) for c in (cultures or []) if not math.isnan(c))
    out = set()
    for a in abx:
        for c in cult:
            if c >= a and c - a <= cfg.abx_first_culture_within_h:
                out.add(a)                       # antibiotic first
            elif c < a and a - c <= cfg.culture_first_abx_within_h:
                out.add(c)                       # culture first
    return sorted(out)


def sepsis_onset(susp: list[float], sofa: np.ndarray, cfg: Sepsis3Cfg) -> tuple[float, float, float]:
    """First qualifying suspicion event -> (t_sepsis, t_suspicion, sofa_at_onset); NaNs if Sepsis-3 not met.

    ``sofa`` is indexed by ICU hour 0..T-1.
    """
    T = len(sofa)
    for s in susp:
        lo = max(0, math.ceil(s - cfg.sofa_window_before_h))
        hi = min(T - 1, math.floor(s + cfg.sofa_window_after_h))
        if hi < lo:
            continue
        idx = np.flatnonzero(sofa[lo:hi + 1] - cfg.baseline_sofa >= 2)
        if idx.size:
            t_sofa = lo + int(idx[0])
            return float(min(s, t_sofa)), float(s), float(sofa[t_sofa])
    return math.nan, math.nan, math.nan


def ricu_onset(susp: list[float], sofa: np.ndarray, cfg: Sepsis3Cfg) -> tuple[float, float, float]:
    """Sepsis-3 as ricu's ``sep3`` defaults (eth-mds.github.io/ricu, read 2026-11-15): only the FIRST suspected-infection
    time (si_window = "first"); SOFA increase >= 2 over the running minimum since ICU admission (delta_cummin) between
    ``ricu_sofa_before_h`` (48) before and ``ricu_sofa_after_h`` (24) after it; onset = earlier of suspicion and SOFA time."""
    if not susp:
        return math.nan, math.nan, math.nan
    s, T = susp[0], len(sofa)
    lo = max(0, math.ceil(s - cfg.ricu_sofa_before_h))
    hi = min(T - 1, math.floor(s + cfg.ricu_sofa_after_h))
    if hi < lo:
        return math.nan, math.nan, math.nan
    d = sofa - np.minimum.accumulate(sofa)
    idx = np.flatnonzero(d[lo:hi + 1] >= 2)
    if not idx.size:
        return math.nan, math.nan, math.nan
    t_sofa = lo + int(idx[0])
    return float(min(s, t_sofa)), float(s), float(sofa[t_sofa])


def label_encounters(hourly_sofa: pd.DataFrame, events: dict[str, tuple[list[float], list[float]]],
                     enc_ids: list[str], cfg: Sepsis3Cfg, require_culture: bool = True) -> pd.DataFrame:
    """Per-encounter Sepsis-3 table under BOTH rules.

    ``onset_hour`` / ``sepsis`` follow ``cfg.rule`` (``ricu`` = pre-registered primary since 2026-11-15; ``v1`` = the rule of
    the 2026-09/10 exploratory runs). ``onset_hour_v1`` / ``sepsis_v1`` always hold the v1 rule (pre-registered sensitivity)
    and ``onset_hour_ricu`` / ``sepsis_ricu`` the ricu rule.
    hourly_sofa: (enc_id, t, sofa) ; events: enc_id -> (antibiotic_hours, culture_hours).
    """
    sofa_by = {k: v["sofa"].to_numpy(dtype=float) for k, v in hourly_sofa.sort_values(["enc_id", "t"]).groupby("enc_id", sort=False)}
    rows = []
    for eid in enc_ids:
        abx, cult = events.get(eid, ([], []))
        s = sofa_by.get(eid, np.zeros(1))
        susp = suspicion_times(abx, cult, cfg, require_culture=require_culture)
        on1, ts1, so1 = sepsis_onset(susp, s, cfg)
        onr, tsr, sor = ricu_onset(susp, s, cfg)
        rows.append((eid, bool(susp), float(np.max(s)) if len(s) else 0.0, on1, ts1, so1, onr, tsr, sor))
    out = pd.DataFrame(rows, columns=["enc_id", "suspected_infection", "max_sofa", "onset_hour_v1", "suspicion_hour_v1",
                                      "sofa_at_onset_v1", "onset_hour_ricu", "suspicion_hour_ricu", "sofa_at_onset_ricu"])
    out["sepsis_v1"] = out["onset_hour_v1"].notna()
    out["sepsis_ricu"] = out["onset_hour_ricu"].notna()
    p = "ricu" if cfg.rule == "ricu" else "v1"
    out["onset_hour"], out["suspicion_hour"], out["sofa_at_onset"] = out[f"onset_hour_{p}"], out[f"suspicion_hour_{p}"], out[f"sofa_at_onset_{p}"]
    out["sepsis"] = out["onset_hour"].notna()
    return out


def hourly_labels(grid: pd.DataFrame, onset_hour: pd.Series, before: int) -> np.ndarray:
    """SepsisLabel per hourly row: 1 where t >= onset - before for encounters with a Sepsis-3 onset."""
    onset = grid["enc_id"].map(onset_hour).to_numpy(dtype=float)
    return (grid["t"].to_numpy() >= onset - before).astype(np.int8)  # NaN onset -> comparison False
