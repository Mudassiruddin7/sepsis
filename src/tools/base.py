"""The interface every decision-support tool under test implements.

A tool is a black box that maps EHR evidence (a ``CaseBatch``) to a risk score in [0, 1] and states *which evidence*
it relied on (its explanation).  The verifier never looks inside: it only changes the evidence and watches the score.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..schema import CANON_VARS, STATIC_VARS
from ..windows import CaseBatch

EVIDENCE: list[str] = CANON_VARS + STATIC_VARS      # ids [0, V) clinical variables, [V, V+4) context inputs
E_INDEX: dict[str, int] = {v: i for i, v in enumerate(EVIDENCE)}
N_EVIDENCE = len(EVIDENCE)
N_CLINICAL = len(CANON_VARS)


@dataclass
class Explanation:
    """The evidence a tool *says* raised the risk, most important first (padded with id -1)."""

    ids: np.ndarray        # (N, K) int64 indices into EVIDENCE
    weight: np.ndarray     # (N, K) float32 claimed importance
    source: str = "native"

    @property
    def k(self) -> int:
        return self.ids.shape[1]


def claims_from_attribution(attr: np.ndarray, k: int, source: str = "native") -> Explanation:
    """Top-k *risk-raising* items of a signed attribution matrix (N, N_EVIDENCE)."""
    a = np.where(np.isfinite(attr), attr, 0.0)
    order = np.argsort(-a, axis=1, kind="stable")[:, :k]
    w = np.take_along_axis(a, order, axis=1)
    ids = np.where(w > 0, order, -1)
    return Explanation(ids.astype(np.int64), np.where(w > 0, w, 0.0).astype(np.float32), source)


class Tool:
    name: str = "tool"
    threshold: float = 0.5

    def predict(self, batch: CaseBatch) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def attribution(self, batch: CaseBatch) -> np.ndarray:  # pragma: no cover - interface
        """Signed native contributions to the risk, shape (N, N_EVIDENCE): what the tool itself says drove the score."""
        raise NotImplementedError

    def alerts(self, batch: CaseBatch) -> np.ndarray:
        return self.predict(batch) >= self.threshold

    def explain(self, batch: CaseBatch, k: int) -> Explanation:
        return claims_from_attribution(self.attribution(batch), k, "native")
