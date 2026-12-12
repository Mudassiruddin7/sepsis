"""Openly documented sepsis-alert logic.  The explanation of a rule is the set of criteria that fired, so it is faithful
*by construction*: these tools are the positive controls of the verifier (a correct verifier must not flag them).

* ``SIRSTool``        - >= 2 of 4 SIRS criteria (Bone 1992): HR > 90, RR > 20, temperature > 38 or < 36 degC, WBC > 12 or < 4.
* ``SepsisOrganRule`` - >= 2 of 6 Sepsis-3 organ-dysfunction / hypoperfusion markers (Singer 2016, SOFA sub-score >= 2 or
                        lactate > 2 mmol/L): MAP < 70, creatinine >= 2.0, bilirubin >= 2.0, platelets < 100, lactate > 2.0,
                        SpO2 < 90.
The look-back window is 24 h and the most recent observation of each variable is used (as a bedside score would).
"""
from __future__ import annotations

import numpy as np

from ..schema import V_INDEX
from ..windows import CaseBatch
from .base import N_EVIDENCE, Tool
from .features import last_observed

_I = V_INDEX


def _cmp(x, op, thr):
    with np.errstate(invalid="ignore"):
        return {"gt": x > thr, "lt": x < thr, "ge": x >= thr}[op]


class _RuleTool(Tool):
    """criteria: list of (evidence variable, [(op, threshold), ...]) - a criterion fires if any comparison holds."""

    criteria: list[tuple[str, list[tuple[str, float]]]] = []
    min_criteria = 2

    @property
    def k_claims(self) -> int:
        """A rule's natural explanation lists every criterion that fired."""
        return len(self.criteria)

    def _fired(self, batch: CaseBatch) -> np.ndarray:
        last, _ = last_observed(batch.X)
        cols = []
        for var, tests in self.criteria:
            x = last[:, _I[var]]
            f = np.zeros(len(x), dtype=bool)
            for op, thr in tests:
                f |= _cmp(x, op, thr)
            cols.append(f)
        return np.stack(cols, axis=1)                                             # (N, n_criteria)

    def predict(self, batch: CaseBatch) -> np.ndarray:
        return (self._fired(batch).sum(axis=1) / len(self.criteria)).astype(np.float32)

    def attribution(self, batch: CaseBatch) -> np.ndarray:
        fired = self._fired(batch)
        A = np.zeros((len(batch), N_EVIDENCE), dtype=np.float32)
        for c, (var, _) in enumerate(self.criteria):
            A[fired[:, c], _I[var]] = 1.0 / len(self.criteria)
        return A


class SIRSTool(_RuleTool):
    name = "sirs"
    criteria = [("HR", [("gt", 90)]), ("Resp", [("gt", 20)]), ("Temp", [("gt", 38.0), ("lt", 36.0)]),
                ("WBC", [("gt", 12.0), ("lt", 4.0)])]
    threshold = 1.5 / 4      # alert when >= 2 of 4 criteria fire (threshold sits between counts)


class SepsisOrganRule(_RuleTool):
    name = "organ_rule"
    criteria = [("MAP", [("lt", 70)]), ("Creatinine", [("ge", 2.0)]), ("Bilirubin_total", [("ge", 2.0)]),
                ("Platelets", [("lt", 100)]), ("Lactate", [("gt", 2.0)]), ("O2Sat", [("lt", 90)])]
    threshold = 1.5 / 6      # alert when >= 2 of 6 criteria fire
