"""Descriptive scans of narrations that PASSED the pre-registered checker.  Added after the first live results were seen, so they are
NOT part of the verdict and change no pass/fail outcome; they only say how much the pass rate may overstate faithfulness.

The checker's eight failure types do not cover three slips that a reader would object to, and that appeared in the first live run:
  normal_range_claim   the note says a cited item is "within the normal range" (the tool says every cited item RAISED the risk)
  threshold_on_item    the note says a lab value or vital sign "exceeds the (model's) threshold" (the 2.7%-type threshold belongs to the risk)
  invented_effect      the note invents a per-unit effect ("raised the risk ... for every 10 mmHg increase"); the tool states no such relationship
"""
from __future__ import annotations

import re

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_NORMAL = re.compile(r"\bwithin (?:the |a )?(?:normal|expected|healthy|acceptable|reference)\b|\bnormal (?:range|limits|levels?)\b|\b(?:is|are) normal\b"
                     r"|\bnot (?:elevated|abnormal)\b|\bunremarkable\b", re.I)
_VERB = re.compile(r"\b(?:exceed\w*|above|over|higher than|greater than|surpass\w*)\b[^.]{0,25}?\bthreshold\b", re.I)
_NUM = re.compile(r"\d+(?:\.\d+)?")
_EFFECT = re.compile(r"\bfor (?:every|each)\s+(?:\d|hour|unit|point|day|minute)", re.I)


def _threshold_on_item(sentence: str, risk_pct: float) -> bool:
    m = _VERB.search(sentence)
    if not m:
        return False
    before = sentence[:m.start()]
    nums = _NUM.findall(before)
    if not nums or re.search(r"\brisk\b", before[-60:], re.I):          # "raised the risk above the threshold" is correct usage
        return False
    return abs(float(nums[-1]) - risk_pct) > 1e-9                         # "... risk of 3.4%, which exceeds the threshold" is correct usage


def scan(text: str, facts: dict) -> dict:
    sents = _SENT.split(" ".join(text.split()))
    return {"normal_range_claim": any(_NORMAL.search(s) for s in sents),
            "threshold_on_item": any(_threshold_on_item(s, facts["risk_pct"]) for s in sents),
            "invented_effect": any(_EFFECT.search(s) for s in sents)}


def summarize(records: list[dict], facts_list: list[dict]) -> dict:
    """Counts over the notes that passed the checker."""
    out = {"n_passing": 0, "normal_range_claim": 0, "threshold_on_item": 0, "invented_effect": 0, "either": 0}
    for r, f in zip(records, facts_list):
        if r["outcome"] == "ok" and r["check"]["pass"]:
            s = scan(r["text"], f)
            out["n_passing"] += 1
            out["normal_range_claim"] += s["normal_range_claim"]
            out["threshold_on_item"] += s["threshold_on_item"]
            out["invented_effect"] += s["invented_effect"]
            out["either"] += any(s.values())
    return out
