"""eICU Collaborative Research Database (Pollard et al., Sci Data 2018) -> canonical hourly frame + Sepsis-3 labels.

Every table is time-stamped in *minutes from ICU-unit admission* (``*offset``), so hour t = floor(offset / 60).

Known deviations from the MIMIC-IV derivation (reported in the compliance report):
  * suspected infection = first IV antibiotic (``eicu_infection_rule = abx_only``).  In the demo only 64 of 2,520
    stays have a ``microLab`` culture and just 1 has both a culture and an antibiotic, so the culture criterion of
    Sepsis-3 cannot be applied.  On the full eICU-CRD use ``abx_and_culture``.
  * no urine-output criterion (the eICU I&O flowsheet is too sparse to sum reliably) and no ventilator-only
    respiratory points; neither can change the SOFA >= 2 decision materially.
  * vasopressor infusion rates come in mixed units; when the dose cannot be converted to mcg/kg/min the drug is
    scored as a low dose (>0, <=0.1), i.e. cardiovascular SOFA 3 for norepinephrine/epinephrine.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..config import Sepsis3Cfg
from ..schema import CANON_VARS
from . import sepsis3 as s3
from .hourly import (MAX_HOURS, aggregate_events, assemble_hourly, long_to_wide, make_grid, order_columns, partial_agg)
from .mimic_iv import ABX_EXCLUDE, ABX_REGEX
from .sofa import sofa_hourly
from .sources import TableSource

DATASET = "eicu"
LOAD_INFO: dict = {}   # aggregate counts from the last load (no patient data)

_pct = lambda v: np.where(v > 1.0, v / 100.0, v)
VITAL_PERIODIC = {"heartrate": "HR", "sao2": "O2Sat", "respiration": "Resp", "temperature": "Temp",
                  "systemicsystolic": "SBP", "systemicdiastolic": "DBP", "systemicmean": "MAP"}
VITAL_APERIODIC = {"noninvasivesystolic": "SBP", "noninvasivediastolic": "DBP", "noninvasivemean": "MAP"}
LAB_MAP = {"lactate": "Lactate", "creatinine": "Creatinine", "total bilirubin": "Bilirubin_total",
           "platelets x 1000": "Platelets", "WBC x 1000": "WBC", "BUN": "BUN", "glucose": "Glucose",
           "bedside glucose": "Glucose", "potassium": "Potassium", "Hgb": "Hgb", "pH": "pH", "paCO2": "PaCO2",
           "HCO3": "HCO3", "bicarbonate": "HCO3", "FiO2": "FiO2"}
IV_ROUTE = re.compile(r"^(?:iv|intraven)", re.I)
PRESSORS = {"norepi": re.compile(r"^norepinephrine", re.I), "epi": re.compile(r"^(?:epinephrine|adrenalin)", re.I),
            "dopa": re.compile(r"^dopamine", re.I), "dobut": re.compile(r"^dobutamine", re.I)}


def _stays(src: TableSource) -> pd.DataFrame:
    p = src.read("patient", usecols=["patientunitstayid", "uniquepid", "gender", "age", "hospitalid",
                                     "hospitaladmitoffset", "unitdischargeoffset", "admissionweight"])
    dis = p["unitdischargeoffset"].to_numpy(dtype=float)
    LOAD_INFO["invalid_time_stays_dropped"] = int((~(np.isfinite(dis) & (dis > 0))).sum())
    p = p[np.isfinite(dis) & (dis > 0)].copy()   # missing or non-positive unit discharge time: stay length undefined
    p["enc_id"] = DATASET + ":" + p["patientunitstayid"].astype(str)
    p["patient_id"] = DATASET + ":" + p["uniquepid"].astype(str)
    p["hospital_id"] = DATASET + ":hosp" + p["hospitalid"].astype(str)
    p["n_hours"] = np.clip(np.ceil(p["unitdischargeoffset"].to_numpy(dtype=float) / 60.0), 1, MAX_HOURS).astype(int)
    p["Age"] = pd.to_numeric(p["age"].astype(str).str.replace(">", "", regex=False).str.strip(), errors="coerce")
    p["Gender"] = p["gender"].map({"Male": 1.0, "Female": 0.0})
    p["HospAdmTime"] = np.minimum(0.0, p["hospitaladmitoffset"].to_numpy(dtype=float) / 60.0)
    return p.reset_index(drop=True)


class _Lookup:
    def __init__(self, stays: pd.DataFrame):
        self.n_hours = stays.set_index("patientunitstayid")["n_hours"]
        self.enc = stays.set_index("patientunitstayid")["enc_id"]

    def hours(self, stay: pd.Series, offset_min: pd.Series, pre_icu_min: float = 0.0):
        """(enc_id, t, valid mask). Offsets in [-pre_icu_min, 0) are folded into hour 0."""
        off = offset_min.to_numpy(dtype=float)
        t = np.floor(off / 60.0)
        t = np.where((off < 0) & (off >= -pre_icu_min), 0, t).astype(np.int64)
        nh = stay.map(self.n_hours).to_numpy(dtype=float)
        valid = np.isfinite(nh) & (t >= 0) & (t < np.nan_to_num(nh, nan=-1))
        return stay.map(self.enc), t, valid


def _wide_measurements(src: TableSource, stays: pd.DataFrame, lk: _Lookup, pre_icu_lab_h: float):
    parts = []

    def periodic(table: str, colmap: dict, pre: float = 0.0):
        idcol, off = "patientunitstayid", "observationoffset"

        def keep(c: pd.DataFrame) -> pd.DataFrame:
            enc, t, ok = lk.hours(c[idcol], c[off], pre)
            long = []
            for col, var in colmap.items():
                v = c[col].to_numpy(dtype=float)
                m = ok & np.isfinite(v)
                long.append(pd.DataFrame({"enc_id": enc[m].to_numpy(), "t": t[m], "var": var, "value": v[m]}))
            return partial_agg(pd.concat(long, ignore_index=True)) if long else pd.DataFrame()

        return src.read(table, usecols=[idcol, off, *colmap], keep=keep)

    parts.append(periodic("vitalperiodic", VITAL_PERIODIC))
    parts.append(periodic("vitalaperiodic", VITAL_APERIODIC))

    def keep_lab(c: pd.DataFrame) -> pd.DataFrame:
        c = c[c["labname"].isin(LAB_MAP) & c["labresult"].notna()]
        enc, t, ok = lk.hours(c["patientunitstayid"], c["labresultoffset"], pre_icu_lab_h * 60)
        v = c["labresult"].to_numpy(dtype=float).copy()
        var = c["labname"].map(LAB_MAP)
        fio2 = (var == "FiO2").to_numpy()
        v[fio2] = _pct(v[fio2])
        d = pd.DataFrame({"enc_id": enc.to_numpy(), "t": t, "var": var.to_numpy(), "value": v})[ok]
        return partial_agg(d)

    lab = src.read("lab", usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"], keep=keep_lab)
    parts.append(lab)

    def keep_resp(c: pd.DataFrame) -> pd.DataFrame:
        c = c[c["respchartvaluelabel"].isin(["FiO2", "FIO2 (%)"])]
        enc, t, ok = lk.hours(c["patientunitstayid"], c["respchartoffset"])
        v = pd.to_numeric(c["respchartvalue"].astype(str).str.replace("%", "", regex=False), errors="coerce").to_numpy(dtype=float)
        v = _pct(v)
        m = ok & np.isfinite(v)
        return partial_agg(pd.DataFrame({"enc_id": enc[m].to_numpy(), "t": t[m], "var": "FiO2", "value": v[m]}))

    parts.append(src.read("respiratorycharting", usecols=["patientunitstayid", "respchartoffset", "respchartvaluelabel", "respchartvalue"], keep=keep_resp))
    long = aggregate_events(pd.concat([p for p in parts if len(p)], ignore_index=True))
    return long_to_wide(long, CANON_VARS), lab


def _sofa_extras(src: TableSource, stays: pd.DataFrame, lk: _Lookup, pre_icu_lab_h: float) -> pd.DataFrame:
    # PaO2 (arterial-like only) ---------------------------------------------------------------
    def keep_pao2(c):
        c = c[(c["labname"] == "paO2") & (c["labresult"] >= 50)]
        enc, t, ok = lk.hours(c["patientunitstayid"], c["labresultoffset"], pre_icu_lab_h * 60)
        return pd.DataFrame({"enc_id": enc.to_numpy(), "t": t, "pao2": c["labresult"].to_numpy()})[ok]

    pa = src.read("lab", usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"], keep=keep_pao2)
    pa = pa.groupby(["enc_id", "t"])["pao2"].min().reset_index() if len(pa) else pd.DataFrame(columns=["enc_id", "t", "pao2"])

    # GCS from nurse charting --------------------------------------------------------------------
    def keep_gcs(c):
        m = (c["nursingchartcelltypevallabel"].isin(["Glasgow coma score"]) & (c["nursingchartcelltypevalname"] == "GCS Total")) | \
            (c["nursingchartcelltypevallabel"] == "Score (Glasgow Coma Scale)")
        c = c[m]
        enc, t, ok = lk.hours(c["patientunitstayid"], c["nursingchartoffset"])
        v = pd.to_numeric(c["nursingchartvalue"], errors="coerce").to_numpy(dtype=float)
        ok = ok & np.isfinite(v) & (v >= 3) & (v <= 15)
        return pd.DataFrame({"enc_id": enc.to_numpy(), "t": t, "gcs": v})[ok]

    g = src.read("nursecharting", usecols=["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevallabel",
                                           "nursingchartcelltypevalname", "nursingchartvalue"], keep=keep_gcs)
    g = g.groupby(["enc_id", "t"])["gcs"].min().reset_index() if len(g) else pd.DataFrame(columns=["enc_id", "t", "gcs"])

    # vasopressor infusions -----------------------------------------------------------------------
    w = stays.set_index("patientunitstayid")["admissionweight"]

    def keep_inf(c):
        rows = []
        name = c["drugname"].astype(str)
        for key, rx in PRESSORS.items():
            m = name.str.contains(rx)
            if not m.any():
                continue
            sub = c[m]
            enc, t, ok = lk.hours(sub["patientunitstayid"], sub["infusionoffset"])
            rate = pd.to_numeric(sub["drugrate"], errors="coerce").to_numpy(dtype=float)
            unit = sub["drugname"].astype(str).str.extract(r"\(([^)]*)\)")[0].fillna("").str.lower().to_numpy()
            wt = sub["patientunitstayid"].map(w).to_numpy(dtype=float)
            dose = np.where(unit == "mcg/kg/min", rate,
                            np.where((unit == "mcg/min") & np.isfinite(wt) & (wt > 0), rate / wt, np.nan))
            dose = np.where(np.isfinite(dose), dose, np.where(rate > 0, 0.05, 0.0))   # unknown unit -> low dose
            active = ok & np.isfinite(rate) & (rate > 0)
            rows.append(pd.DataFrame({"enc_id": enc[active].to_numpy(), "t": t[active], "drug": key, "rate": dose[active]}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["enc_id", "t", "drug", "rate"])

    inf = src.read("infusiondrug", usecols=["patientunitstayid", "infusionoffset", "drugname", "drugrate"], keep=keep_inf)
    if len(inf):
        inf = inf.pivot_table(index=["enc_id", "t"], columns="drug", values="rate", aggfunc="max").reset_index()
    else:
        inf = pd.DataFrame(columns=["enc_id", "t"])
    out = pa
    for other in (g, inf):
        out = out.merge(other, on=["enc_id", "t"], how="outer")
    return out


def _infection_events(src: TableSource, stays: pd.DataFrame, lk: _Lookup, cfg: Sepsis3Cfg):
    look = cfg.pre_icu_lookback_h * 60

    def keep_med(c):
        c = c[c["drugname"].astype(str).str.contains(ABX_REGEX) & ~c["drugname"].astype(str).str.contains(ABX_EXCLUDE)]
        c = c[c["routeadmin"].astype(str).str.contains(IV_ROUTE) & (c["drugordercancelled"].astype(str).str.lower() != "yes")]
        return c[["patientunitstayid", "drugstartoffset"]]

    med = src.read("medication", usecols=["patientunitstayid", "drugstartoffset", "drugname", "routeadmin", "drugordercancelled"], keep=keep_med)
    ev: dict[str, tuple[list[float], list[float]]] = {}
    m = med[med["drugstartoffset"] >= -look]
    for sid, off in m.groupby("patientunitstayid")["drugstartoffset"]:
        ev.setdefault(lk.enc.get(sid), ([], []))[0].extend((off / 60.0).tolist())
    if src.has("microlab"):
        ml = src.read("microlab", usecols=["patientunitstayid", "culturetakenoffset", "culturesite"])
        if cfg.culture_types == "blood":
            ml = ml[ml["culturesite"].astype(str).str.contains("blood", case=False)]
        ml = ml[ml["culturetakenoffset"] >= -look]
        for sid, off in ml.groupby("patientunitstayid")["culturetakenoffset"]:
            ev.setdefault(lk.enc.get(sid), ([], []))[1].extend((off / 60.0).tolist())
    return ev


def load_eicu(path, cfg: Sepsis3Cfg | None = None, pre_icu_lab_h: float = 6.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or Sepsis3Cfg()
    src = TableSource(path)
    stays = _stays(src)
    lk = _Lookup(stays)
    wide, _ = _wide_measurements(src, stays, lk, pre_icu_lab_h)
    hourly = assemble_hourly(stays, wide, DATASET)

    comp = make_grid(stays).merge(_sofa_extras(src, stays, lk, pre_icu_lab_h), on=["enc_id", "t"], how="left")
    base = hourly[["enc_id", "t", "Platelets", "Bilirubin_total", "MAP", "Creatinine", "FiO2"]].rename(
        columns={"Platelets": "platelets", "Bilirubin_total": "bilirubin", "MAP": "map", "Creatinine": "creatinine", "FiO2": "fio2"})
    comp = comp.merge(base, on=["enc_id", "t"], how="left").sort_values(["enc_id", "t"]).reset_index(drop=True)
    comp["fio2"] = comp.groupby("enc_id")["fio2"].ffill(limit=4)
    sofa = sofa_hourly(comp)

    events = _infection_events(src, stays, lk, cfg)
    lab = s3.label_encounters(sofa, events, stays["enc_id"].tolist(), cfg,
                              require_culture=(cfg.eicu_infection_rule == "abx_and_culture"))
    enc = stays[["enc_id", "patient_id", "hospital_id", "n_hours", "Age", "Gender", "HospAdmTime"]].merge(lab, on="enc_id")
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
