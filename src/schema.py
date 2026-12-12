"""Canonical variables shared by every dataset, and the Sepsis-3 clinical anchor.

Every dataset loader maps its raw tables onto ``CANON_VARS`` (hourly, canonical units).
The verifier only perturbs variables that have a *clinical direction*: a reference value that
counts as "normal" and thresholds beyond which the value counts as abnormal according to
SIRS / qSOFA / SOFA / Sepsis-3.  That direction is what lets us say, without asking the tool,
which way the recommendation *should* move when the cited evidence is changed.

Units follow the PhysioNet/CinC 2019 files (the other loaders convert into them).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class VarSpec:
    name: str
    unit: str
    system: str                     # organ system used for the "evidence type" breakdown in the report
    lo: float                       # plausible physiological range (values outside are treated as artefacts)
    hi: float
    reference: float                # "normal" value the verifier moves cited evidence to
    low_abn: Optional[float] = None    # value < low_abn is abnormal (risk-raising) on the low side
    high_abn: Optional[float] = None   # value > high_abn is abnormal (risk-raising) on the high side
    worse_low: Optional[float] = None  # "worsen" target on the low side
    worse_high: Optional[float] = None
    anchor: str = "supportive"      # "sepsis3" (SIRS/qSOFA/SOFA/septic-shock criterion) | "supportive"
    basis: str = ""

    def abnormal_side(self, x: np.ndarray) -> np.ndarray:
        """-1 where the value is abnormally low, +1 where abnormally high, 0 where normal/missing."""
        x = np.asarray(x, dtype=float)
        out = np.zeros(x.shape, dtype=np.int8)
        with np.errstate(invalid="ignore"):
            if self.low_abn is not None:
                out[x < self.low_abn] = -1
            if self.high_abn is not None:
                out[x > self.high_abn] = 1
        return out


_S = VarSpec
# fmt: off
SPECS: list[VarSpec] = [
    # ---- vital signs -----------------------------------------------------------------------
    _S("HR",  "bpm",  "Cardiovascular", 20, 250, 75,  high_abn=90,   worse_high=130, anchor="sepsis3",
       basis="SIRS: heart rate > 90/min"),
    _S("O2Sat", "%",  "Respiratory",    50, 100, 98,  low_abn=94,    worse_low=88,
       basis="NEWS2 SpO2 scale 1 (< 94%)"),
    _S("Temp", "degC", "Inflammatory",  32, 42,  37.0, low_abn=36.0, high_abn=38.0, worse_low=35.0, worse_high=39.5, anchor="sepsis3",
       basis="SIRS: temperature > 38 or < 36 degC"),
    _S("SBP", "mmHg", "Cardiovascular", 40, 260, 120, low_abn=100,   worse_low=80,  anchor="sepsis3",
       basis="qSOFA: systolic BP <= 100 mmHg"),
    _S("MAP", "mmHg", "Cardiovascular", 20, 200, 85,  low_abn=70,    worse_low=55,  anchor="sepsis3",
       basis="SOFA cardiovascular: MAP < 70 mmHg"),
    _S("DBP", "mmHg", "Cardiovascular", 10, 150, 70,  low_abn=50,    worse_low=40,
       basis="hypotension (diastolic < 50 mmHg)"),
    _S("Resp", "/min", "Respiratory",   4,  60,  16,  high_abn=20,   worse_high=30, anchor="sepsis3",
       basis="SIRS: respiratory rate > 20/min (qSOFA >= 22)"),
    # ---- laboratory ------------------------------------------------------------------------
    _S("Lactate", "mmol/L", "Perfusion/Metabolic", 0.2, 25, 1.0, high_abn=2.0, worse_high=5.0, anchor="sepsis3",
       basis="Sepsis-3 septic-shock criterion: lactate > 2 mmol/L"),
    _S("Creatinine", "mg/dL", "Renal", 0.2, 15, 0.9, high_abn=1.2, worse_high=3.5, anchor="sepsis3",
       basis="SOFA renal: creatinine >= 1.2 mg/dL"),
    _S("Bilirubin_total", "mg/dL", "Hepatic", 0.1, 40, 0.6, high_abn=1.2, worse_high=6.0, anchor="sepsis3",
       basis="SOFA liver: bilirubin >= 1.2 mg/dL"),
    _S("Platelets", "10^3/uL", "Coagulation", 5, 1000, 250, low_abn=150, worse_low=50, anchor="sepsis3",
       basis="SOFA coagulation: platelets < 150 x10^3/uL"),
    _S("WBC", "10^3/uL", "Inflammatory", 0.1, 100, 8.0, low_abn=4.0, high_abn=12.0, worse_low=2.0, worse_high=20.0, anchor="sepsis3",
       basis="SIRS: WBC > 12 or < 4 x10^3/uL"),
    _S("BUN", "mg/dL", "Renal", 2, 150, 14, high_abn=20, worse_high=60,
       basis="azotaemia (BUN > 20 mg/dL)"),
    _S("Glucose", "mg/dL", "Perfusion/Metabolic", 30, 800, 100, low_abn=70, high_abn=180, worse_low=50, worse_high=300,
       basis="stress hyperglycaemia (> 180) / hypoglycaemia (< 70 mg/dL)"),
    _S("pH", "", "Perfusion/Metabolic", 6.8, 7.8, 7.40, low_abn=7.35, worse_low=7.20,
       basis="acidaemia (arterial pH < 7.35)"),
    _S("PaCO2", "mmHg", "Respiratory", 10, 120, 40, low_abn=32, high_abn=50, worse_low=25, worse_high=60,
       basis="SIRS: PaCO2 < 32 mmHg; hypercapnia > 50 mmHg"),
    _S("HCO3", "mmol/L", "Perfusion/Metabolic", 5, 45, 24, low_abn=22, worse_low=15,
       basis="metabolic acidosis (bicarbonate < 22 mmol/L)"),
    _S("FiO2", "fraction", "Respiratory", 0.21, 1.0, 0.21, high_abn=0.40, worse_high=0.80,
       basis="supplemental-oxygen requirement (FiO2 > 0.40)"),
]
# Variables the tools may see but that have no Sepsis-3 direction to perturb along.
NO_DIRECTION: list[VarSpec] = [
    _S("Potassium", "mmol/L", "Electrolyte", 2, 8, 4.0),
    _S("Hgb", "g/dL", "Hematologic", 3, 20, 13.5),
]
# fmt: on

TESTABLE_VARS: list[str] = [s.name for s in SPECS]
CANON_VARS: list[str] = TESTABLE_VARS + [s.name for s in NO_DIRECTION]
SPEC: dict[str, VarSpec] = {s.name: s for s in SPECS + NO_DIRECTION}
V_INDEX: dict[str, int] = {v: i for i, v in enumerate(CANON_VARS)}
N_VARS = len(CANON_VARS)
N_TESTABLE = len(TESTABLE_VARS)  # testable variables occupy columns [0, N_TESTABLE) of CANON_VARS

# Context (non-clinical) inputs a tool may use.  They cannot be perturbed along a Sepsis-3 direction,
# so an explanation that cites them is reported as "untestable evidence".
STATIC_VARS: list[str] = ["Age", "Gender", "HospAdmTime", "ICULOS"]
S_INDEX: dict[str, int] = {v: i for i, v in enumerate(STATIC_VARS)}

SYSTEMS: list[str] = sorted({s.system for s in SPECS})


def lo_hi_arrays() -> tuple[np.ndarray, np.ndarray]:
    return (np.array([SPEC[v].lo for v in CANON_VARS]), np.array([SPEC[v].hi for v in CANON_VARS]))


def clip_to_plausible(df, cols=None):
    """Turn physiologically impossible values into NaN (artefacts), in place on a copy."""
    df = df.copy()
    for v in cols or CANON_VARS:
        if v in df.columns:
            s = SPEC[v]
            col = df[v].to_numpy(dtype=float, copy=True)
            col[(col < s.lo) | (col > s.hi)] = np.nan
            df[v] = col
    return df


def abnormal_side_matrix(x: np.ndarray) -> np.ndarray:
    """x: (..., N_TESTABLE) -> int8 array of the same shape with -1/0/+1 abnormal-side codes."""
    out = np.zeros(x.shape, dtype=np.int8)
    for j, v in enumerate(TESTABLE_VARS):
        out[..., j] = SPEC[v].abnormal_side(x[..., j])
    return out
