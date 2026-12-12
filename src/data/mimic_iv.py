"""MIMIC-IV (Johnson et al., Sci Data 2023) -> canonical hourly frame + Sepsis-3 labels.

Works on the open-access demo (100 patients) and on the full credentialed release: large tables are
streamed in chunks and filtered to the item ids we need.  Item ids were checked against the release's own
``d_items`` / ``d_labitems`` dictionaries.

Approximations (they cannot change the SOFA >= 2 decision that defines the label, or are documented):
  * arterial vs venous blood gas is not separated; PaO2 is only used when >= 50 mmHg (drops venous samples).
  * intubated patients whose verbal GCS is charted as 'No Response-ETT' are scored as GCS 15 (unassessable = normal).
  * pH / PaCO2 are taken "as drawn" (arterial and venous), whichever the lab reported.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..config import Sepsis3Cfg
from ..schema import CANON_VARS
from . import sepsis3 as s3
from .hourly import (MAX_HOURS, aggregate_events, assemble_hourly, hour_index_from_timedelta, long_to_wide,
                     make_grid, order_columns, partial_agg)
from .sofa import sofa_hourly
from .sources import TableSource

DATASET = "mimic_iv"
LOAD_INFO: dict = {}   # aggregate counts from the last load (no patient data)

# chartevents item -> (canonical var, converter)
_pct = lambda v: np.where(v > 1.0, v / 100.0, v)
_f2c = lambda v: (v - 32.0) * 5.0 / 9.0
CHART_MAP = {
    220045: ("HR", None), 220277: ("O2Sat", None), 223762: ("Temp", None), 223761: ("Temp", _f2c),
    220050: ("SBP", None), 220179: ("SBP", None), 220052: ("MAP", None), 220181: ("MAP", None), 225312: ("MAP", None),
    220051: ("DBP", None), 220180: ("DBP", None), 225310: ("DBP", None),
    220210: ("Resp", None), 224690: ("Resp", None), 223835: ("FiO2", _pct),
}
LAB_MAP = {
    50813: "Lactate", 50912: "Creatinine", 50885: "Bilirubin_total", 51265: "Platelets", 51301: "WBC", 51300: "WBC",
    51006: "BUN", 50931: "Glucose", 50809: "Glucose", 50971: "Potassium", 50822: "Potassium", 51222: "Hgb",
    50811: "Hgb", 50820: "pH", 50818: "PaCO2", 50882: "HCO3", 50803: "HCO3",
}
GCS_ITEMS = {220739: "eye", 223900: "verbal", 223901: "motor"}
VASO = {221906: "norepi", 221289: "epi", 221662: "dopa", 221653: "dobut"}   # all mcg/kg/min in MIMIC-IV
URINE_ITEMS = [226559, 226560, 226561, 226563, 226564, 226565, 226567, 226557, 226558, 227489]
PAO2_ITEM = 50821
INVASIVE_VENT_ITEM = 225792

ABX_REGEX = re.compile(
    r"cefazolin|ceftriaxone|cefepime|ceftazidime|cefuroxime|cefotaxime|cefpodoxime|cephalexin|vancomycin|piperacillin|"
    r"zosyn|meropenem|imipenem|ertapenem|levofloxacin|ciprofloxacin|moxifloxacin|azithromycin|erythromycin|metronidazole|"
    r"ampicillin|amoxicillin|penicillin|nafcillin|oxacillin|clindamycin|gentamicin|tobramycin|amikacin|linezolid|"
    r"daptomycin|doxycycline|aztreonam|sulfamethoxazole|bactrim|tigecycline|colistin|rifampin|minocycline|"
    r"fluconazole|micafungin|caspofungin|voriconazole|amphotericin", re.I)
ABX_EXCLUDE = re.compile(r"ophth|enema|oral liq|otic|topical|ointment|drops|gel|cream|irrigation|nebul|inhal", re.I)


def _stays(src: TableSource) -> pd.DataFrame:
    icu = src.read("icu/icustays", usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime"],
                   parse_dates=["intime", "outtime"])
    adm = src.read("hosp/admissions", usecols=["hadm_id", "admittime"], parse_dates=["admittime"])
    pat = src.read("hosp/patients", usecols=["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group"])
    s = icu.merge(adm, on="hadm_id", how="left").merge(pat, on="subject_id", how="left")
    ok = s["intime"].notna() & s["outtime"].notna() & (s["outtime"] > s["intime"])
    LOAD_INFO["invalid_time_stays_dropped"] = int((~ok).sum())
    s = s[ok]   # missing or reversed ICU in/out time: stay length undefined (as Rockenschaub et al. 2024 exclude)
    s["enc_id"] = DATASET + ":" + s["stay_id"].astype(str)
    s["patient_id"] = DATASET + ":" + s["subject_id"].astype(str)
    s["hospital_id"] = "BIDMC"
    los_h = (s["outtime"] - s["intime"]).dt.total_seconds() / 3600.0
    s["n_hours"] = np.clip(np.ceil(los_h.to_numpy()), 1, MAX_HOURS).astype(int)
    s["Age"] = (s["anchor_age"] + s["intime"].dt.year - s["anchor_year"]).astype(float)
    s["Gender"] = (s["gender"] == "M").astype(float)
    s["HospAdmTime"] = np.minimum(0.0, ((s["admittime"] - s["intime"]).dt.total_seconds() / 3600.0).to_numpy())
    # era: the real admission period (dates are shifted per patient; anchor_year_group is the only true-time signal).
    # Exact for stays in the anchor year; stays in other shifted years inherit the patient's group (approximation).
    s["era"] = s["anchor_year_group"].astype(str) if "anchor_year_group" in s else "unknown"
    return s.reset_index(drop=True)


def _hour_lookup(stays: pd.DataFrame) -> pd.DataFrame:
    return stays.set_index("stay_id")[["enc_id", "intime", "n_hours"]]


_VAR_CODES = {v: i for i, v in enumerate(sorted({v for v, _ in CHART_MAP.values()}))}


def _chart_events(src: TableSource, stays: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One streaming pass over chartevents -> (vital partial aggregates, compact GCS rows).

    Rows are reduced inside each chunk (exact sum/count per stay-hour-variable) and the free-text ``value``
    column is reduced to the single flag GCS needs, so the full release (~430 M rows) never sits in memory.
    """
    lk = _hour_lookup(stays)
    vit_ids, gcs_ids = set(CHART_MAP), set(GCS_ITEMS)
    ids = vit_ids | gcs_ids
    var_of = {i: _VAR_CODES[v] for i, (v, _) in CHART_MAP.items()}
    gcs_parts: list[pd.DataFrame] = []

    def keep(c: pd.DataFrame) -> pd.DataFrame:
        c = c[c["itemid"].isin(ids) & c["stay_id"].isin(lk.index)]
        c = c.join(lk[["intime", "n_hours"]], on="stay_id")
        ct = pd.to_datetime(c["charttime"])
        t = hour_index_from_timedelta(ct - c["intime"])
        ok = ((t >= 0) & (t < c["n_hours"])).to_numpy()
        c, ct, t = c[ok], ct[ok], np.asarray(t)[ok]
        item = c["itemid"].to_numpy()
        g = np.isin(item, list(gcs_ids))
        if g.any():
            gi = item[g]
            gcs_parts.append(pd.DataFrame({
                "stay_id": c["stay_id"].to_numpy()[g], "t": t[g].astype(np.int32), "charttime": ct.to_numpy()[g],
                "comp": pd.Series(gi).map(GCS_ITEMS).to_numpy(), "valuenum": c["valuenum"].to_numpy(dtype=float)[g],
                "ett": (gi == 223900) & c["value"].astype(str).str.contains("ETT", na=False).to_numpy()[g]}))
        v = ~g
        val = c["valuenum"].to_numpy(dtype=float, copy=True)[v]
        vi = item[v]
        for i, (_, fn) in CHART_MAP.items():
            if fn is not None:
                m = vi == i
                val[m] = fn(val[m])
        d = pd.DataFrame({"stay_id": c["stay_id"].to_numpy()[v], "t": t[v].astype(np.int32),
                          "var": pd.Series(vi).map(var_of).to_numpy(dtype=np.int8), "value": val}).dropna()
        out = d.groupby(["stay_id", "t", "var"], sort=False)["value"].agg(["sum", "count"]).reset_index()
        return out.rename(columns={"count": "n"}).astype({"n": np.int32})

    vit = src.read("icu/chartevents", usecols=["stay_id", "charttime", "itemid", "value", "valuenum"], keep=keep)
    gcs = pd.concat(gcs_parts, ignore_index=True) if gcs_parts else pd.DataFrame(
        columns=["stay_id", "t", "charttime", "comp", "valuenum", "ett"])
    names = {i: v for v, i in _VAR_CODES.items()}
    if len(vit):
        vit = vit.groupby(["stay_id", "t", "var"], sort=False)[["sum", "n"]].sum().reset_index()
        vit["enc_id"] = vit["stay_id"].map(lk["enc_id"])
        vit["var"] = vit["var"].map(names)
    if len(gcs):
        gcs["enc_id"] = gcs["stay_id"].map(lk["enc_id"])
    return vit, gcs


def _lab_events(src: TableSource, stays: pd.DataFrame, item_ids: list[int], pre_icu_h: float = 6.0) -> pd.DataFrame:
    """Lab rows mapped onto ICU stays (labs drawn up to ``pre_icu_h`` before admission land in hour 0)."""
    ids = set(item_ids)
    hadms = set(stays["hadm_id"].dropna().astype(int))
    st = stays[["hadm_id", "stay_id", "enc_id", "intime", "outtime", "n_hours"]]

    def keep(c):
        # map each lab row to its ICU stay inside the chunk; labevent_id is unique per row, so the
        # per-chunk de-duplication is identical to de-duplicating the whole table
        c = c[c["itemid"].isin(ids) & c["hadm_id"].isin(hadms) & c["valuenum"].notna()]
        m = c.assign(charttime=pd.to_datetime(c["charttime"])).merge(st, on="hadm_id")
        dt_h = (m["charttime"] - m["intime"]).dt.total_seconds() / 3600.0
        m = m[(dt_h >= -pre_icu_h) & (m["charttime"] <= m["outtime"])].copy()
        m["t"] = np.maximum(0, np.floor(((m["charttime"] - m["intime"]).dt.total_seconds() / 3600.0).to_numpy())).astype(int)
        m = m.sort_values("intime").drop_duplicates("labevent_id", keep="last")   # closest stay if windows overlap
        m = m[m["t"] < m["n_hours"]]
        return m[["enc_id", "t", "itemid", "valuenum"]]

    return src.read("hosp/labevents", usecols=["labevent_id", "hadm_id", "itemid", "charttime", "valuenum"], keep=keep)


def _measurements(src, stays, vit, g, labs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(canonical wide frame, extra-components frame with pao2 / gcs / vent / pressors / urine)."""
    parts = []
    # --- vitals + FiO2 from chartevents (already exact partial aggregates) ---
    if len(vit):
        parts.append(vit[["enc_id", "t", "var", "sum", "n"]].astype({"t": np.int64, "n": np.int64}))
    # --- labs ---
    lm = labs[labs["itemid"].isin(LAB_MAP)]
    parts.append(partial_agg(pd.DataFrame({"enc_id": lm["enc_id"], "t": lm["t"], "var": lm["itemid"].map(LAB_MAP),
                                           "value": lm["valuenum"]})))
    wide = long_to_wide(aggregate_events(pd.concat(parts, ignore_index=True)), CANON_VARS)

    # --- extra SOFA-only inputs ---
    pa = labs[labs["itemid"] == PAO2_ITEM]
    pa = pa[pa["valuenum"] >= 50].groupby(["enc_id", "t"])["valuenum"].min().rename("pao2")
    g = g.astype({"t": np.int64})
    gp = g.pivot_table(index=["enc_id", "t", "charttime"], columns="comp", values="valuenum", aggfunc="first")
    ett = g.groupby(["enc_id", "t", "charttime"])["ett"].any()
    if len(gp):
        gcs = (gp.reindex(columns=["eye", "verbal", "motor"]).sum(axis=1, min_count=3)).where(~ett.reindex(gp.index).fillna(False), 15.0)
        gcs = gcs.groupby(["enc_id", "t"]).min().rename("gcs")
    else:
        gcs = pd.Series(dtype=float, name="gcs")
    extras = pd.concat([pa, gcs], axis=1).reset_index() if len(pa) or len(gcs) else pd.DataFrame(columns=["enc_id", "t"])
    return wide, extras


def _expand_hours(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Rows with starttime/endtime/intime/n_hours -> (row index, hour) for every ICU hour the interval touches.
    Same hours as ``range(max(0, t0), min(n_hours - 1, t1) + 1)``; rows with a missing time are dropped."""
    if not len(d):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    t0 = np.floor((d["starttime"] - d["intime"]).dt.total_seconds().to_numpy() / 3600.0)
    t1 = np.floor((d["endtime"] - d["intime"]).dt.total_seconds().to_numpy() / 3600.0)
    lo, hi = np.maximum(0, t0), np.minimum(d["n_hours"].to_numpy(dtype=float) - 1, t1)
    cnt = np.where(np.isfinite(lo) & np.isfinite(hi), np.maximum(0, hi - lo + 1), 0).astype(np.int64)
    idx = np.repeat(np.arange(len(d)), cnt)
    start = np.repeat(np.cumsum(cnt) - cnt, cnt)
    t = np.repeat(np.nan_to_num(lo).astype(np.int64), cnt) + (np.arange(cnt.sum()) - start)
    return idx, t


def _pressor_and_urine_and_vent(src: TableSource, stays: pd.DataFrame) -> pd.DataFrame:
    lk = _hour_lookup(stays)
    inp = src.read("icu/inputevents", usecols=["stay_id", "starttime", "endtime", "itemid", "rate"],
                   keep=lambda c: c[c["itemid"].isin(VASO) & c["stay_id"].isin(lk.index)],
                   parse_dates=["starttime", "endtime"])
    d = inp.join(lk, on="stay_id").reset_index(drop=True)
    idx, t = _expand_hours(d)
    pv = pd.DataFrame({"enc_id": d["enc_id"].to_numpy()[idx], "t": t,
                       "drug": d["itemid"].map(VASO).to_numpy()[idx],
                       "rate": d["rate"].astype(float).fillna(0.0).to_numpy()[idx]})
    pv = pv.pivot_table(index=["enc_id", "t"], columns="drug", values="rate", aggfunc="max").reset_index() if len(pv) else pd.DataFrame(columns=["enc_id", "t"])

    out = src.read("icu/outputevents", usecols=["stay_id", "charttime", "itemid", "value"],
                   keep=lambda c: c[c["itemid"].isin(URINE_ITEMS) & c["stay_id"].isin(lk.index)], parse_dates=["charttime"])
    if len(out):
        out = out.join(lk, on="stay_id")
        out["t"] = hour_index_from_timedelta(out["charttime"] - out["intime"])
        out = out[(out["t"] >= 0) & (out["t"] < out["n_hours"])]
        uo = out.groupby(["enc_id", "t"])["value"].sum().rename("uo_ml").reset_index()
    else:
        uo = pd.DataFrame(columns=["enc_id", "t", "uo_ml"])

    pe = src.read("icu/procedureevents", usecols=["stay_id", "starttime", "endtime", "itemid"],
                  keep=lambda c: c[(c["itemid"] == INVASIVE_VENT_ITEM) & c["stay_id"].isin(lk.index)],
                  parse_dates=["starttime", "endtime"])
    d = pe.join(lk, on="stay_id").reset_index(drop=True)
    idx, t = _expand_hours(d)
    vent = pd.DataFrame({"enc_id": d["enc_id"].to_numpy()[idx], "t": t, "on_vent": 1.0}).drop_duplicates(["enc_id", "t"])
    res = pv
    for other in (uo, vent):
        res = res.merge(other, on=["enc_id", "t"], how="outer") if len(res) or len(other) else res
    return res if len(res) else pd.DataFrame(columns=["enc_id", "t"])


def _infection_events(src: TableSource, stays: pd.DataFrame, cfg: Sepsis3Cfg) -> dict[str, tuple[list[float], list[float]]]:
    """enc_id -> (antibiotic hours, culture hours) relative to ICU admission (may be negative)."""
    hadms = set(stays["hadm_id"].dropna().astype(int))
    rx = src.read("hosp/prescriptions", usecols=["hadm_id", "starttime", "route", "drug"],
                  keep=lambda c: c[c["hadm_id"].isin(hadms)], parse_dates=["starttime"])
    rx = rx[rx["drug"].astype(str).str.contains(ABX_REGEX) & ~rx["drug"].astype(str).str.contains(ABX_EXCLUDE)]
    rx = rx[rx["route"].astype(str).str.upper().isin({r.upper() for r in cfg.abx_routes}) & rx["starttime"].notna()]
    mb = src.read("hosp/microbiologyevents", usecols=["hadm_id", "chartdate", "charttime", "spec_type_desc"],
                  keep=lambda c: c[c["hadm_id"].isin(hadms)], parse_dates=["chartdate", "charttime"])
    if cfg.culture_types == "blood":
        mb = mb[mb["spec_type_desc"].astype(str).str.contains("BLOOD CULTURE", case=False)]
    mb = mb.assign(ctime=mb["charttime"].fillna(mb["chartdate"]))
    mb = mb[mb["ctime"].notna()]

    look = pd.Timedelta(hours=cfg.pre_icu_lookback_h)
    ev: dict[str, tuple[list[float], list[float]]] = {}
    for kind, df, tcol in ((0, rx, "starttime"), (1, mb, "ctime")):
        m = df.merge(stays[["hadm_id", "enc_id", "intime", "outtime"]], on="hadm_id")
        m = m[(m[tcol] >= m["intime"] - look) & (m[tcol] <= m["outtime"])]
        m = m.assign(h=(m[tcol] - m["intime"]).dt.total_seconds() / 3600.0)
        for eid, h in m.groupby("enc_id")["h"]:
            ev.setdefault(eid, ([], []))[kind].extend(h.tolist())
    return ev


def load_mimic_iv(path, cfg: Sepsis3Cfg | None = None, pre_icu_lab_h: float = 6.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (hourly, enc).  ``enc`` also carries the Sepsis-3 cohort columns (onset_hour, sepsis, ...)."""
    cfg = cfg or Sepsis3Cfg()
    src = TableSource(path)
    stays = _stays(src)
    vit, gcs = _chart_events(src, stays)
    labs = _lab_events(src, stays, list(LAB_MAP) + [PAO2_ITEM], pre_icu_lab_h)
    wide, extras = _measurements(src, stays, vit, gcs, labs)
    del vit, gcs, labs
    hourly = assemble_hourly(stays, wide, DATASET)

    # ---- SOFA on the hourly grid ----
    comp = make_grid(stays)
    comp = comp.merge(extras, on=["enc_id", "t"], how="left")
    comp = comp.merge(_pressor_and_urine_and_vent(src, stays), on=["enc_id", "t"], how="left")
    base = hourly[["enc_id", "t", "Platelets", "Bilirubin_total", "MAP", "Creatinine", "FiO2"]].rename(
        columns={"Platelets": "platelets", "Bilirubin_total": "bilirubin", "MAP": "map", "Creatinine": "creatinine", "FiO2": "fio2"})
    comp = comp.merge(base, on=["enc_id", "t"], how="left")
    # FiO2 for the P/F ratio: last charted value carried forward up to 4 h
    comp = comp.sort_values(["enc_id", "t"]).reset_index(drop=True)
    comp["fio2"] = comp.groupby("enc_id")["fio2"].ffill(limit=4)
    sofa = sofa_hourly(comp)

    events = _infection_events(src, stays, cfg)
    lab = s3.label_encounters(sofa, events, stays["enc_id"].tolist(), cfg, require_culture=True)
    enc = stays[["enc_id", "patient_id", "hospital_id", "n_hours", "Age", "Gender", "HospAdmTime", "era"]].merge(lab, on="enc_id")
    enc["dataset"] = DATASET
    hourly = hourly.merge(sofa[["enc_id", "t", "sofa"]], on=["enc_id", "t"], how="left")
    hourly["sepsis_label"] = s3.hourly_labels(hourly[["enc_id", "t"]], enc.set_index("enc_id")["onset_hour"],
                                              cfg.label_hours_before_onset)
    enc["first_label_hour"] = enc["onset_hour"] - cfg.label_hours_before_onset
    # pre-registered sensitivity labels (v1 rule), always present
    hourly["sepsis_label_v1"] = s3.hourly_labels(hourly[["enc_id", "t"]], enc.set_index("enc_id")["onset_hour_v1"],
                                                 cfg.label_hours_before_onset)
    enc["first_label_hour_v1"] = enc["onset_hour_v1"] - cfg.label_hours_before_onset
    return order_columns(hourly), enc
