"""Explanation sources for one and the same model.

``native``       the tool's own attribution (TreeSHAP for the ML tool, criteria fired for a rule).
``textbook``     a post-hoc *story*: cites whichever textbook sepsis indicators (SIRS / qSOFA / SOFA / lactate) are abnormal
                 for this patient, most extreme first - clinically plausible by design, but produced without looking at
                 the model.  This is exactly the "convincing account generated after the recommendation" of the proposal.
``random``       cites random abnormal-but-observed evidence (plausible-looking, causally arbitrary).

The last two are *negative references*: a verifier worth using must score them below a faithful explanation.
"""
from __future__ import annotations

import numpy as np

from ..schema import N_TESTABLE, SPEC, TESTABLE_VARS, abnormal_side_matrix
from ..windows import CaseBatch
from .base import N_EVIDENCE, Explanation, Tool, claims_from_attribution
from .features import last_observed


def _abnormal_last(batch: CaseBatch) -> tuple[np.ndarray, np.ndarray]:
    last, _ = last_observed(batch.X)
    last = last[:, :N_TESTABLE]
    return last, abnormal_side_matrix(last)


def _severity(last: np.ndarray, side: np.ndarray) -> np.ndarray:
    """How far past its abnormality threshold each value lies, in units of (threshold -> 'worse' target)."""
    sev = np.zeros(last.shape, dtype=np.float64)
    for j, v in enumerate(TESTABLE_VARS):
        s = SPEC[v]
        x = last[:, j]
        hi = side[:, j] > 0
        lo = side[:, j] < 0
        if s.high_abn is not None and s.worse_high is not None:
            sev[hi, j] = (x[hi] - s.high_abn) / (s.worse_high - s.high_abn)
        if s.low_abn is not None and s.worse_low is not None:
            sev[lo, j] = (s.low_abn - x[lo]) / (s.low_abn - s.worse_low)
    return sev


def textbook_explanation(batch: CaseBatch, k: int) -> Explanation:
    last, side = _abnormal_last(batch)
    sev = _severity(last, side)
    core = np.array([SPEC[v].anchor == "sepsis3" for v in TESTABLE_VARS])
    attr = np.zeros((len(batch), N_EVIDENCE))
    attr[:, :N_TESTABLE] = np.where((side != 0) & core[None, :], sev + 1e-3, 0.0)   # ranks by severity; ties still positive
    return claims_from_attribution(attr, k, "textbook")


def random_explanation(batch: CaseBatch, k: int, seed: int = 0) -> Explanation:
    _, side = _abnormal_last(batch)
    rng = np.random.default_rng(seed)
    attr = np.zeros((len(batch), N_EVIDENCE))
    attr[:, :N_TESTABLE] = np.where(side != 0, rng.random(side.shape) + 1e-3, 0.0)
    return claims_from_attribution(attr, k, "random")


def explain(tool: Tool, batch: CaseBatch, k: int, source: str = "native", seed: int = 0) -> Explanation:
    if source == "native":
        return tool.explain(batch, k)
    if source == "textbook":
        return textbook_explanation(batch, k)
    if source == "random":
        return random_explanation(batch, k, seed)
    raise ValueError(f"unknown explanation source {source!r}")
