"""The structured facts an LLM narrator is given, and that the transcription checker verifies its text against.

Facts are exactly what the tool *stated*: its risk, the alert threshold, and its top cited items with their values.  Nothing else
is shown to the narrator: no identifiers, timestamps, dataset or hospital names.
"""
from __future__ import annotations

import numpy as np

from ..schema import N_VARS, STATIC_VARS
from ..tools.base import EVIDENCE, Tool
from ..tools.features import last_observed
from ..windows import CaseBatch

# name -> (phrase used in text, decimals shown, unit, scale applied to the stored value)
DISPLAY: dict[str, tuple[str, int | None, str, float]] = {
    "HR": ("heart rate", 0, "bpm", 1), "O2Sat": ("oxygen saturation", 0, "%", 1), "Temp": ("temperature", 1, "C", 1),
    "SBP": ("systolic blood pressure", 0, "mmHg", 1), "MAP": ("mean arterial pressure", 0, "mmHg", 1),
    "DBP": ("diastolic blood pressure", 0, "mmHg", 1), "Resp": ("respiratory rate", 0, "breaths/min", 1),
    "Lactate": ("lactate", 1, "mmol/L", 1), "Creatinine": ("creatinine", 1, "mg/dL", 1),
    "Bilirubin_total": ("total bilirubin", 1, "mg/dL", 1), "Platelets": ("platelet count", 0, "x10^3/uL", 1),
    "WBC": ("white blood cell count", 1, "x10^3/uL", 1), "BUN": ("blood urea nitrogen", 0, "mg/dL", 1),
    "Glucose": ("glucose", 0, "mg/dL", 1), "Potassium": ("potassium", 1, "mmol/L", 1), "Hgb": ("hemoglobin", 1, "g/dL", 1),
    "pH": ("pH", 2, "", 1), "PaCO2": ("PaCO2", 0, "mmHg", 1), "HCO3": ("bicarbonate", 0, "mmol/L", 1), "FiO2": ("FiO2", 0, "%", 100),
    "Age": ("age", 0, "years", 1), "ICULOS": ("time in the ICU", 0, "hours", 1),
    "HospAdmTime": ("time from hospital admission to ICU admission", 0, "hours", -1), "Gender": ("sex", None, "", 1),
}


def _shown(name: str, raw: float | None):
    """Value exactly as displayed to the narrator (rounded), or None if not measured / not numeric."""
    phrase, dec, unit, scale = DISPLAY[name]
    if raw is None or dec is None or not np.isfinite(raw):
        return None
    v = round(float(raw) * scale, dec)
    return int(v) if dec == 0 else v


def build_facts(tool: Tool, batch: CaseBatch, k: int) -> list[dict]:
    """One facts dict per case: the tool's own top-k explanation, with the values it was computed from."""
    risk = tool.predict(batch)
    expl = tool.explain(batch, k)
    last, _ = last_observed(batch.X)
    out = []
    for n in range(len(batch)):
        items = []
        for r in range(expl.k):
            eid = int(expl.ids[n, r])
            if eid < 0:
                continue
            name = EVIDENCE[eid]
            raw = last[n, eid] if eid < N_VARS else batch.S[n, eid - N_VARS]
            if name == "Gender":
                raw = None
            phrase, dec, unit, _ = DISPLAY[name]
            items.append({"name": name, "phrase": phrase, "value": _shown(name, None if raw is None else float(raw)), "unit": unit,
                          "kind": "context" if eid >= N_VARS else "clinical",
                          "sex": (("male" if batch.S[n, eid - N_VARS] >= 0.5 else "female") if name == "Gender" else None)})
        out.append({"risk_pct": round(100 * float(risk[n]), 1), "threshold_pct": round(100 * float(tool.threshold), 1), "items": items})
    return out
