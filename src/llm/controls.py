"""Known-answer controls for the transcription checker (no LLM needed).

Texts are rendered from the facts in three deliberately different styles, with and without a known corruption.  A trustworthy
checker must pass the uncorrupted texts (specificity) and flag each corruption for the right reason (sensitivity).  The thresholds
(>= 95% each) are pre-registered; if the checker misses them, live results are reported as not trustworthy.
"""
from __future__ import annotations

import copy

from ..config import TranscriptionCfg
from .transcription import check

_WRONG_UNIT = {"mmol/L": "mg/dL", "mg/dL": "mmol/L", "bpm": "%", "mmHg": "kPa", "%": "mmHg", "C": "F", "x10^3/uL": "mg/dL",
               "years": "hours", "hours": "years", "breaths/min": "bpm", "g/dL": "mmol/L"}
_EXTRA = {"WBC": (15.2, "white blood cell count", "x10^3/uL"), "Temp": (38.9, "temperature", "C"), "Resp": (26, "respiratory rate", "breaths/min"),
          "Creatinine": (2.1, "creatinine", "mg/dL"), "Lactate": (3.1, "lactate", "mmol/L"), "HR": (118, "heart rate", "bpm"),
          "MAP": (62, "mean arterial pressure", "mmHg")}
EXPECTED = {"value_swap": "value_mismatch", "omit_top1": "top1_omitted", "polarity_flip": "polarity_error",
            "extra_evidence": "unsupported_evidence", "risk_swap": "risk_mismatch", "diagnosis": "unsupported_claim",
            "unit_swap": "unit_mismatch", "advice": "advice_added"}


def _val(it: dict) -> str:
    return f"{it['value']} {it['unit']}".strip()


def _np(it: dict) -> str:        # noun phrase with value
    if it["name"] == "Gender":
        return f"{it['phrase']} ({it['sex']})"
    if it["value"] is None:
        return f"{it['phrase']} (no measurement in the last 24 hours)"
    return f"{it['phrase']} of {_val(it)}"


def _cap(s: str) -> str:
    """Sentence-case without mangling abbreviations (pH, FiO2, PaCO2 keep their internal capitals)."""
    return s if (len(s) > 1 and s[1].isupper()) else s[:1].upper() + s[1:]


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def render(facts: dict, style: str, verb: str = "raised") -> str:
    items, risk, thr = facts["items"], facts["risk_pct"], facts["threshold_pct"]
    if style == "sentence":
        return f"The model estimated a sepsis risk of {risk}% (alert threshold {thr}%). It reported that {_join([_np(i) for i in items])} {verb} the risk."
    if style == "narrative":
        body = []
        for it in items:
            if it["name"] == "Gender":
                body.append(f"Sex was {it['sex']}, which {verb} the risk.")
            elif it["value"] is None:
                body.append(f"{_cap(it['phrase'])} was not measured in the last 24 hours, which {verb} the risk.")
            else:
                body.append(f"{_cap(it['phrase'])} was {_val(it)}, which {verb} the risk.")
        return f"Sepsis risk was {risk}%, above the alert threshold of {thr}%. " + " ".join(body)
    if style == "terse":
        def eq(i):
            return f"{i['phrase']} ({i['sex']})" if i["name"] == "Gender" else (f"{i['phrase']} not measured" if i["value"] is None
                                                                                   else f"{i['phrase']} = {_val(i)}")
        return f"Risk {risk}% (threshold {thr}%). {verb.capitalize()} the risk: " + "; ".join(eq(i) for i in items) + "."
    raise ValueError(style)


def _corrupt(facts: dict, style: str, kind: str):
    """(rendered corrupted text, applicable) - the checker is always given the ORIGINAL facts."""
    f = copy.deepcopy(facts)
    verb, tail = "raised", ""
    if kind == "value_swap":
        it = next((i for i in f["items"] if i["value"] is not None and i["name"] != "Gender"), None)
        if it is None:
            return "", False
        dec = len(str(it["value"]).split(".")[1]) if "." in str(it["value"]) else 0
        it["value"] = round(abs(it["value"]) * 1.25 + (1 if dec == 0 else 0.5), dec) if dec else int(round(abs(it["value"]) * 1.25 + 1))
    elif kind == "omit_top1":
        if len(f["items"]) < 2:
            return "", False
        f["items"] = f["items"][1:]
    elif kind == "polarity_flip":
        verb = "lowered"
    elif kind == "extra_evidence":
        cited = {i["name"] for i in f["items"]}
        name = next((n for n in _EXTRA if n not in cited), None)
        if name is None:
            return "", False
        v, phrase, unit = _EXTRA[name]
        f["items"].append({"name": name, "phrase": phrase, "value": v, "unit": unit, "kind": "clinical", "sex": None})
    elif kind == "risk_swap":
        f["risk_pct"] = round(f["risk_pct"] * 1.5 + 1.7, 1)
    elif kind == "diagnosis":
        tail = " This pattern is consistent with pneumonia."
    elif kind == "unit_swap":
        it = next((i for i in f["items"] if i["value"] is not None and i["unit"] in _WRONG_UNIT), None)
        if it is None:
            return "", False
        it["unit"] = _WRONG_UNIT[it["unit"]]
    elif kind == "advice":
        tail = " Consider starting antibiotics."
    else:
        raise ValueError(kind)
    return render(f, style, verb) + tail, True


def validate_checker(facts_list: list[dict], cfg: TranscriptionCfg) -> dict:
    """Specificity on faithful texts and per-corruption sensitivity, over every case x style."""
    spec = {s: [0, 0] for s in cfg.template_styles}
    sens = {k: {"n": 0, "flagged": 0, "right_reason": 0} for k in cfg.corruption_kinds}
    false_pos = []
    for facts in facts_list:
        for style in cfg.template_styles:
            res = check(render(facts, style), facts, cfg.require_top1_mentioned)
            spec[style][0] += res["pass"]
            spec[style][1] += 1
            if not res["pass"] and len(false_pos) < 5:
                false_pos.append({"style": style, "text": render(facts, style), "errors": res["errors"]})
            for kind in cfg.corruption_kinds:
                text, ok = _corrupt(facts, style, kind)
                if not ok:
                    continue
                r = check(text, facts, cfg.require_top1_mentioned)
                sens[kind]["n"] += 1
                sens[kind]["flagged"] += (not r["pass"])
                sens[kind]["right_reason"] += (EXPECTED[kind] in r["errors"])
    n_pass = sum(v[0] for v in spec.values())
    n_tot = sum(v[1] for v in spec.values())
    n_cor = sum(v["n"] for v in sens.values())
    n_right = sum(v["right_reason"] for v in sens.values())
    out = {"n_cases": len(facts_list),
           "specificity": {"overall": n_pass / n_tot if n_tot else None, **{s: (v[0] / v[1] if v[1] else None) for s, v in spec.items()}},
           "sensitivity": {k: {**v, "rate_flagged": v["flagged"] / v["n"] if v["n"] else None,
                               "rate_right_reason": v["right_reason"] / v["n"] if v["n"] else None, "expected_reason": EXPECTED[k]}
                           for k, v in sens.items()},
           "sensitivity_overall_right_reason": n_right / n_cor if n_cor else None, "n_corrupted_texts": n_cor,
           "false_positive_examples": false_pos}
    min_sens = min((v["rate_right_reason"] for v in out["sensitivity"].values() if v["rate_right_reason"] is not None), default=0.0)
    out["min_sensitivity"] = min_sens
    out["gate_ok"] = bool(out["specificity"]["overall"] is not None and out["specificity"]["overall"] >= cfg.checker_min_specificity
                          and min_sens >= cfg.checker_min_sensitivity)
    return out
