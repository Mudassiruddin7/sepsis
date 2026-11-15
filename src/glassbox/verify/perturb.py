"""Evidence perturbations, anchored on Sepsis-3 / SIRS / qSOFA reference values (see ``schema.SPECS``).

Given the evidence an explanation cites (variable ``v`` with an abnormal value on side ``s`` in {-1 low, +1 high}):

* ``ablate``  - move it to the clinically normal reference value.  If the value really drove the alert, risk must fall.
* ``worsen``  - move it further into the abnormal range (never back toward normal).  Risk must not fall.
* ``missing`` - delete the observation.  Distinguishes "the tool uses the *value*" from "the tool reacts to the value
                having been *measured*" (a well-known shortcut in sepsis models).

``dose`` in (0, 1] moves the value only part of the way (dose-response check).  ``scope="window"`` edits every observation
of the variable in the look-back window that lies on the cited side; ``scope="last"`` edits only the latest one.
"""
from __future__ import annotations

import numpy as np

from ..schema import N_TESTABLE, SPEC, TESTABLE_VARS

REF = np.array([SPEC[v].reference for v in TESTABLE_VARS], dtype=np.float32)
_nan = np.float32(np.nan)
WORSE_LOW = np.array([SPEC[v].worse_low if SPEC[v].worse_low is not None else _nan for v in TESTABLE_VARS], dtype=np.float32)
WORSE_HIGH = np.array([SPEC[v].worse_high if SPEC[v].worse_high is not None else _nan for v in TESTABLE_VARS], dtype=np.float32)


def perturb_var(X: np.ndarray, j: int, side: np.ndarray, mode: str, dose: float = 1.0, scope: str = "window") -> np.ndarray:
    """Copy of ``X`` (M, L, V) with testable variable ``j`` perturbed for every case in the batch.

    ``side`` (M,) is the abnormal side of each case's cited (latest) value; the caller only passes cases with side != 0.
    """
    assert 0 <= j < N_TESTABLE and mode in ("ablate", "worsen", "missing")
    spec = SPEC[TESTABLE_VARS[j]]
    Xp = X.copy()
    col = Xp[:, :, j]                                            # view into Xp
    observed = ~np.isnan(col)
    if mode == "missing":
        keep = observed
    else:
        keep = observed & (spec.abnormal_side(col) == side[:, None])
    if scope == "last":
        L = col.shape[1]
        last_idx = np.where(observed, np.arange(L)[None, :], -1).max(axis=1)
        keep &= np.arange(L)[None, :] == last_idx[:, None]
    if mode == "missing":
        col[keep] = np.nan
        return Xp
    if mode == "ablate":
        target = np.full(col.shape, REF[j], dtype=np.float32)
    else:                                                        # worsen: only ever move further from normal
        tgt = np.where(side < 0, WORSE_LOW[j], WORSE_HIGH[j]).astype(np.float32)[:, None]
        tgt = np.broadcast_to(tgt, col.shape)
        target = np.where(side[:, None] < 0, np.minimum(tgt, col), np.maximum(tgt, col))
    new = col + np.float32(dose) * (target - col)
    col[keep] = new[keep]
    return Xp
