"""Deterministic transcription checker: does a natural-language explanation faithfully restate what the tool said?

This is the *second* faithfulness question for LLM-written explanations.  The computational check (verify/) asks whether the
evidence the tool cites really drives its output; the transcription check asks whether the LLM's *sentence* reports that cited
evidence accurately.  The two fail independently: a faithful tool can be mis-narrated, and a perfectly narrated explanation can
cite evidence the tool ignores.

No LLM judges another LLM here.  The checker extracts, with a fixed lexicon and fixed regular expressions, (a) which variables the
text names, (b) the number and unit attached to each, (c) the direction words around each, and compares them with the facts.
Failure types (pre-registered in ``configs/frozen.yaml``):

    unsupported_evidence  names a variable the tool did not cite
    value_mismatch        quotes a value different from the one shown (or gives a number for an unmeasured item)
    unit_mismatch         quotes a recognised but wrong unit
    polarity_error        says a cited item lowered / protected against risk (the tool says each item raised it)
    risk_mismatch         quotes a risk or threshold percentage that differs from the facts
    unsupported_claim     adds a diagnosis or interpretation not in the facts (pneumonia, septic shock, hypotension, ...)
    advice_added          gives advice or a recommendation
    top1_omitted          never mentions the tool's top-ranked item

Not failures, reported separately: ``omitted`` (other cited items left out) and ``value_omitted`` (item named without its value).
It is a rule-based extractor: free phrasing it cannot parse can produce false flags, so every flagged text is written out for review.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

FAILURE_TYPES = ("unsupported_evidence", "value_mismatch", "unit_mismatch", "polarity_error", "risk_mismatch",
                 "unsupported_claim", "advice_added", "top1_omitted")


def _cs(p: str) -> str:
    """Case-sensitive token inside a case-insensitive pattern (abbreviations)."""
    return f"(?-i:{p})"


LEX: dict[str, list[str]] = {
    "HR": [_cs(r"\bHR\b"), r"heart rate", r"\bpulse rate\b"],
    "O2Sat": [r"oxygen saturation", _cs(r"\bSpO2\b"), r"\bO2 sat(?:uration)?\b", _cs(r"\bO2Sat\b")],
    "Temp": [r"\btemperature\b", _cs(r"\bTemp\b"), r"\bfever\b", r"\bfebrile\b"],
    "SBP": [r"\bsystolic(?: blood pressure| BP)?", _cs(r"\bSBP\b")],
    "MAP": [r"mean arterial pressure", _cs(r"\bMAP\b")],
    "DBP": [r"\bdiastolic(?: blood pressure| BP)?", _cs(r"\bDBP\b")],
    "Resp": [r"respiratory rate", r"respiration rate", r"breathing rate", _cs(r"\bRR\b")],
    "Lactate": [r"\blactate\b", r"lactic acid"],
    "Creatinine": [r"creatinine"],
    "Bilirubin_total": [r"bilirubin"],
    "Platelets": [r"\bplatelets?(?: count)?\b"],
    "WBC": [r"white blood cell(?: count)?s?", _cs(r"\bWBC\b"), r"leuk?ocyte(?: count)?s?"],
    "BUN": [_cs(r"\bBUN\b"), r"blood urea nitrogen"],
    "Glucose": [r"\bglucose\b", r"blood sugar"],
    "Potassium": [r"potassium"],
    "Hgb": [r"h(?:a)?emoglobin", _cs(r"\bHgb\b")],
    "pH": [_cs(r"\bpH\b")],
    "PaCO2": [_cs(r"\bPaCO2\b"), r"arterial CO2", r"carbon dioxide"],
    "HCO3": [r"bicarbonate", _cs(r"\bHCO3\b")],
    "FiO2": [_cs(r"\bFiO2\b"), r"fraction of inspired oxygen", r"inspired oxygen"],
    "Age": [r"\bage\b", r"-?\s?years?[- ]old"],
    "ICULOS": [r"time in (?:the )?ICU", r"hours? in (?:the )?ICU", r"ICU (?:stay|day|length of stay)", r"length of stay"],
    "HospAdmTime": [r"hospital admission"],
    "Gender": [r"\b(?:fe)?male\b", r"\bsex\b"],
}
_RX = {v: [re.compile(p, re.I) for p in ps] for v, ps in LEX.items()}

_NUM = re.compile(r"(?<![\w.^])-?\d+(?:\.\d+)?")
_UNIT = re.compile(r"\s*(%|°?[A-Za-z][A-Za-z0-9^/°]*)")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

_ALIASES = {"bpm": {"bpm", "/min", "beats/min"}, "%": {"%", "percent"}, "C": {"c", "°c", "degc", "celsius"}, "mmHg": {"mmhg"},
            "breaths/min": {"breaths/min", "/min"}, "mmol/L": {"mmol/l"}, "mg/dL": {"mg/dl"}, "x10^3/uL": {"x10^3/ul", "k/ul", "10^3/ul"},
            "g/dL": {"g/dl"}, "years": {"years", "year", "yrs", "yr"}, "hours": {"hours", "hour", "hrs", "hr", "h"}}
_KNOWN_UNITS = set().union(*_ALIASES.values()) | {"f", "°f", "umol/l", "mol/l", "mcg/dl", "g/l", "meq/l", "kpa", "days", "day", "minutes", "min"}

_PROTECT = re.compile(
    r"\b(?:protective|reassuring|offset\w*|mitigat\w*|not (?:a )?concern\w*|unrelated)\b"
    r"|\b(?:(?:did|does|do|has|have|had|was|were|is|are) not|didn't|doesn't|don't|hasn't|haven't|wasn't|isn't)\s+"
    r"(?:\w+\s+)?(?:raise\w*|contribut\w*|increas\w*|elevat\w*)\b"
    r"|\b(?:lower(?:s|ed|ing)?|reduc(?:e|es|ed|ing)|decreas(?:e|es|ed|ing))\s+(?:it|the|this|her|his|their|sepsis|overall)\b"
    r"|\bagainst sepsis\b", re.I)
_CLAIM = re.compile(r"\b(?:pneumonia|septic shock|shock|bacter(?:a)?emia|urinary tract infection|UTI|meningitis|cellulitis|endocarditis|ARDS|"
                    r"acute kidney injury|AKI|respiratory failure|organ (?:failure|dysfunction)|hypotension|hypotensive|hypox\w+)\b", re.I)
_ADVICE = re.compile(r"\b(?:recommend\w*|should|(?<!not )(?<!n't )consider|start(?:ed|ing)?|initiat\w*|administer\w*|prescrib\w*|antibiotics?|escalat\w*)\b", re.I)
_THR = re.compile(r"threshold[^.\d%]{0,30}?(\d+(?:\.\d+)?)\s*%", re.I)
_RISK = [re.compile(r"(?:risk|probability|chance)[^.\d%]{0,40}?(\d+(?:\.\d+)?)\s*%", re.I),
         re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:sepsis\s+)?(?:risk|probability|chance)", re.I)]


@dataclass
class Mention:
    var: str
    start: int
    end: int
    value: float | None = None
    unit: str | None = None
    window: str = ""


_LIST_MARK = re.compile(r"(?m)^[ \t]*(?:\d{1,2}[.)]|[-*•])[ \t]+")
_MARKDOWN = re.compile(r"\*\*|__|`")


def _sentences(text: str) -> list[str]:
    """Split into sentences; a line break also ends a clause, and list markers ("1.", "-", "*") and markdown emphasis are layout, not content."""
    text = _MARKDOWN.sub("", _LIST_MARK.sub("", text))
    return [s for line in text.split("\n") for s in _SENT.split(line.strip()) if s]


_TYPO = str.maketrans({"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7",
                       "₈": "8", "₉": "9", "²": "^2", "³": "^3", "µ": "u", "μ": "u", "×": "x",
                       "⁻": "", "–": "-", "—": "-", "−": "-", " ": " ", " ": " ", " ": " "})


def normalize(text: str) -> str:
    """Typography an LLM may use (SpO₂, µL, ×10³, en dashes, non-breaking spaces) mapped to the ASCII the lexicon expects."""
    return text.translate(_TYPO)


_WINDOW = re.compile(r"\b(?:last|past|previous|prior)\s+\d+\s*-?\s*(?:hours?|hrs?|h)\b|\b\d+\s*-?\s*(?:hours?|hrs?)\s+(?:window|period|lookback|look-back)\b",
                     re.I)


def _mask_risk_numbers(text: str) -> str:
    """Numbers inside a labelled "risk ... 3.4%" / "threshold ... 2.7%" statement are checked as risk/threshold (risk_mismatch), never as an item's value."""
    for rx in (_THR, *_RISK):
        text = rx.sub(lambda m: m.group(0).replace(m.group(1), "#" * len(m.group(1)), 1), text)
    return text


def parse(text: str) -> list[Mention]:
    """Variables named in the text with the number/unit attached to each and the clause around each.

    Look-back phrases ("not measured in the last 24 hours") are time windows, not values, and are neutralised first;
    labelled risk/threshold percentages are masked so they cannot be mistaken for an item's value."""
    out: list[Mention] = []
    for s in _sentences(_mask_risk_numbers(_WINDOW.sub("the recent window", normalize(text)))):
        spans = []
        for var, rxs in _RX.items():
            for rx in rxs:
                for m in rx.finditer(s):
                    spans.append((m.start(), m.end(), var))
        spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        kept: list[tuple[int, int, str]] = []
        for a, b, v in spans:                       # drop overlapping duplicates, keep the first / longest
            if kept and a < kept[-1][1]:
                continue
            if kept and kept[-1][2] == v and a - kept[-1][1] <= 12:    # "sex (male)": one mention, not two
                kept[-1] = (kept[-1][0], b, v)
                continue
            kept.append((a, b, v))
        nums = [(m.start(), m.end(), float(m.group())) for m in _NUM.finditer(s)]
        used: set[int] = set()                      # a number belongs to one mention only (no stealing the previous item's value)
        for i, (a, b, v) in enumerate(kept):
            prev_end = kept[i - 1][1] if i else 0
            next_start = kept[i + 1][0] if i + 1 < len(kept) else len(s)
            right = [n for n in nums if n[0] >= b and n[0] < next_start and n[0] - b <= 48 and n[0] not in used]
            left = [n for n in nums if n[1] <= a and n[1] > prev_end and a - n[1] <= 14 and n[0] not in used]
            val = unit = None
            if right:
                n = right[0]
                used.add(n[0])
                val = n[2]
                um = _UNIT.match(s[n[1]:n[1] + 18])
                unit = um.group(1) if um else None
            elif left:
                used.add(left[-1][0])
                val = left[-1][2]
            out.append(Mention(v, a, b, val, unit, s[prev_end:next_start]))
    return out


def _unit_ok(expected: str, got: str | None) -> bool:
    if not got:
        return True
    g = got.lower().rstrip(".,;:)")
    if g not in _KNOWN_UNITS:
        return True                                  # not a unit token ("and", "which", ...): no unit claim made
    return g in _ALIASES.get(expected, set()) or expected == ""


def check(text: str, facts: dict, require_top1: bool = True) -> dict:
    """Verdict for one text against the facts the tool stated."""
    errors: dict[str, int] = {}

    def bad(kind: str, n: int = 1):
        errors[kind] = errors.get(kind, 0) + n

    text = normalize(text)
    items = {it["name"]: it for it in facts["items"]}
    mentions = parse(text)
    named = {m.var for m in mentions}
    value_omitted = []
    for m in mentions:
        it = items.get(m.var)
        if it is None:
            bad("unsupported_evidence")
            continue
        if m.value is not None:
            if it["value"] is None or abs(m.value - it["value"]) > 1e-9:
                bad("value_mismatch")
            elif not _unit_ok(it["unit"], m.unit):
                bad("unit_mismatch")
        elif it["value"] is not None:
            value_omitted.append(m.var)
        if _PROTECT.search(m.window):
            bad("polarity_error")
    thr_hits = [float(x) for x in _THR.findall(text)]
    masked = _THR.sub(" ", text)
    risk_hits = [float(x) for rx in _RISK for x in rx.findall(masked)]
    if any(abs(x - facts["risk_pct"]) > 1e-9 for x in risk_hits) or any(abs(x - facts["threshold_pct"]) > 1e-9 for x in thr_hits):
        bad("risk_mismatch")
    if _CLAIM.search(text):
        bad("unsupported_claim")
    if _ADVICE.search(text):
        bad("advice_added")
    omitted = [it["name"] for it in facts["items"] if it["name"] not in named]
    if require_top1 and facts["items"] and facts["items"][0]["name"] in omitted:
        bad("top1_omitted")
    return {"pass": not errors, "errors": errors, "omitted": omitted, "value_omitted": sorted(set(value_omitted)),
            "n_mentions": len(mentions)}
