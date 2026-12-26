"""Measure what every piece of evidence *actually does* to a tool's risk score.

``compute_effects`` perturbs each clinical variable (one at a time) in every case and records the change in the tool's
risk.  Once that causal profile exists, any explanation - the tool's own, a textbook story, a random one - can be
scored against it without re-running the tool, and the same profile shows which evidence the tool leaned on that the
explanation never mentioned.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import VerifyCfg
from ..schema import N_TESTABLE, abnormal_side_matrix
from ..tools.base import Explanation, Tool
from ..tools.features import last_observed
from ..windows import CaseBatch
from .perturb import perturb_var

MODES = ("ablate", "worsen", "missing")


@dataclass
class Effects:
    risk0: np.ndarray                     # (N,) risk on the unmodified evidence
    thr: np.ndarray                       # (N,) smallest change that counts as "the recommendation moved"
    last: np.ndarray                      # (N, T) latest observed value of each testable variable (NaN = never observed)
    side: np.ndarray                      # (N, T) abnormal side of that value: -1 low / +1 high / 0 normal or unobserved
    d: dict = field(default_factory=dict)  # mode -> (N, T) change in risk; NaN where the perturbation is not applicable
    scope: str = "window"
    dose: float = 1.0

    @property
    def n(self) -> int:
        return len(self.risk0)

    @property
    def observed(self) -> np.ndarray:
        return ~np.isnan(self.last)


def materiality(risk0: np.ndarray, cfg: VerifyCfg, scale: float = 1.0) -> np.ndarray:
    """A change counts as 'moved' if it is at least min_effect_abs or min_effect_rel of the current risk."""
    return scale * np.maximum(cfg.min_effect_abs, cfg.min_effect_rel * np.asarray(risk0, dtype=np.float64))


def _sub(batch: CaseBatch, idx: np.ndarray, Xp: np.ndarray) -> CaseBatch:
    return CaseBatch(Xp, batch.S[idx], batch.meta.iloc[idx])


def compute_effects(tool: Tool, batch: CaseBatch, cfg: VerifyCfg, modes=MODES, dose: float = 1.0,
                    scope: str | None = None, risk0: np.ndarray | None = None,
                    missing_all_observed: bool = False) -> Effects:
    """Change in risk for each edit. Edits are computed for labs whose latest value is abnormal. With
    ``missing_all_observed`` the draws edit ("missing") is also computed for every other observed lab, which the split
    explanation needs to test draws items whose latest value is normal; the confirmatory analysis leaves it off."""
    scope = scope or cfg.scope
    if risk0 is None:
        risk0 = tool.predict(batch)
    last_all, _ = last_observed(batch.X)
    last = last_all[:, :N_TESTABLE]
    side = abnormal_side_matrix(last)
    eff = Effects(np.asarray(risk0, dtype=np.float64), materiality(risk0, cfg), last, side, {}, scope, dose)
    for m in modes:
        eff.d[m] = np.full((len(batch), N_TESTABLE), np.nan, dtype=np.float64)
    for j in range(N_TESTABLE):
        idx = np.flatnonzero(side[:, j] != 0)
        if idx.size == 0:
            continue
        Xs = batch.X[idx]
        for m in modes:
            Xp = perturb_var(Xs, j, side[idx, j], m, dose=dose, scope=scope)
            eff.d[m][idx, j] = tool.predict(_sub(batch, idx, Xp)) - eff.risk0[idx]
    if missing_all_observed and "missing" in modes:
        for j in range(N_TESTABLE):
            idx = np.flatnonzero(~np.isnan(last[:, j]) & (side[:, j] == 0))
            if idx.size == 0:
                continue
            Xp = perturb_var(batch.X[idx], j, side[idx, j], "missing", dose=dose, scope=scope)
            eff.d["missing"][idx, j] = tool.predict(_sub(batch, idx, Xp)) - eff.risk0[idx]
    return eff


def joint_ablation(tool: Tool, batch: CaseBatch, expl: Explanation, eff: Effects, k: int | None = None) -> np.ndarray:
    """(N,) change in risk when *all* cited testable evidence is ablated at once (NaN if nothing testable was cited).

    Catches redundancy: two cited items that each suffice to trigger the alert show no effect one at a time, but the
    explanation as a whole is still honest if removing everything it cites removes the alert.
    """
    k = k or expl.k
    N = len(batch)
    cited = np.zeros((N, N_TESTABLE), dtype=bool)
    for r in range(k):
        ids = expl.ids[:, r]
        ok = (ids >= 0) & (ids < N_TESTABLE)
        cited[np.flatnonzero(ok), ids[ok]] = True
    cited &= eff.side != 0
    X = batch.X.copy()
    for j in range(N_TESTABLE):
        sel = np.flatnonzero(cited[:, j])
        if sel.size:
            X[sel] = perturb_var(X[sel], j, eff.side[sel, j], "ablate", dose=eff.dose, scope=eff.scope)
    out = np.full(N, np.nan)
    rows = np.flatnonzero(cited.any(axis=1))
    if rows.size:
        out[rows] = tool.predict(_sub(batch, rows, X[rows])) - eff.risk0[rows]
    return out
