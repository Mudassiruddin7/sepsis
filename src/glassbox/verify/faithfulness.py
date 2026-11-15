"""Score an explanation against the tool's measured causal profile.

Per cited item ("claim") the verifier records one of six statuses:

  faithful            risk fell by at least the materiality threshold when the cited evidence was normalised  (as claimed)
  no_effect           risk did not move              -> the tool's stated reason did not drive its behaviour     (FLAG)
  wrong_direction     risk *rose* when the evidence was normalised -> the explanation points the wrong way        (FLAG)
  normal_value        the cited value is inside the normal range: an explanation that blames a normal value is
                      clinically implausible and cannot be ablated further (reported, not scored)
  untestable_missing  the cited variable was never observed in the window (a claim about missingness)
  untestable_context  age / gender / ICU-day / admission-time or a variable with no Sepsis-3 direction (reported, not scored)

A case is *faithful* if every scoreable claim among its top-k is faithful and *flagged* otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..schema import N_TESTABLE, SPEC, TESTABLE_VARS
from ..tools.base import EVIDENCE, Explanation
from .effects import Effects
from .stats import wilson

FAITHFUL, NO_EFFECT, WRONG_DIR, NORMAL, UNOBS, CONTEXT, PAD = 0, 1, 2, 3, 4, 5, -1
STATUS_NAMES = {FAITHFUL: "faithful", NO_EFFECT: "no_effect", WRONG_DIR: "wrong_direction", NORMAL: "normal_value",
                UNOBS: "untestable_missing", CONTEXT: "untestable_context"}
SCORED = (FAITHFUL, NO_EFFECT, WRONG_DIR)


@dataclass
class Scored:
    status: np.ndarray          # (N, K) int8 status codes, -1 = no claim in this slot
    d_ablate: np.ndarray        # (N, K) change in risk when the cited evidence is normalised (NaN if not applicable)
    d_worsen: np.ndarray
    d_missing: np.ndarray
    value: np.ndarray           # (N, K) latest observed value of the cited variable
    ids: np.ndarray
    weight: np.ndarray
    thr: np.ndarray             # (N,) materiality threshold used for each case
    cases: pd.DataFrame         # one row per case (verdict, omission metrics, ...)

    def claims(self, meta: pd.DataFrame | None = None) -> pd.DataFrame:
        N, K = self.status.shape
        n_idx, r_idx = np.nonzero(self.status != PAD)
        ids = self.ids[n_idx, r_idx]
        df = pd.DataFrame({
            "case": n_idx, "rank": r_idx + 1, "evidence": [EVIDENCE[i] for i in ids],
            "status": [STATUS_NAMES[s] for s in self.status[n_idx, r_idx]],
            "value": self.value[n_idx, r_idx], "weight": self.weight[n_idx, r_idx],
            "d_ablate": self.d_ablate[n_idx, r_idx], "d_worsen": self.d_worsen[n_idx, r_idx],
            "d_missing": self.d_missing[n_idx, r_idx], "thr": self.thr[n_idx],
            "risk0": self.cases["risk0"].to_numpy()[n_idx],
        })
        df["system"] = [SPEC[e].system if e in SPEC else "Context" for e in df["evidence"]]
        if meta is not None:
            df["dataset"] = meta["dataset"].to_numpy()[n_idx]
            df["hospital_id"] = meta["hospital_id"].to_numpy()[n_idx]
        return df


def score_explanation(expl: Explanation, eff: Effects, k: int | None = None, joint: np.ndarray | None = None,
                      thr_scale: float = 1.0) -> Scored:
    k = min(k or expl.k, expl.k)
    ids = expl.ids[:, :k]
    N = ids.shape[0]
    n = np.arange(N)
    thr = eff.thr * thr_scale
    status = np.full((N, k), PAD, dtype=np.int8)
    da = np.full((N, k), np.nan)
    dw, dm, val = da.copy(), da.copy(), da.copy()
    for r in range(k):
        i = ids[:, r]
        present = i >= 0
        testable = present & (i < N_TESTABLE)
        j = np.clip(i, 0, N_TESTABLE - 1)
        s = np.full(N, PAD, dtype=np.int8)
        s[present & ~testable] = CONTEXT
        obs = eff.observed[n, j]
        side = eff.side[n, j]
        s[testable & ~obs] = UNOBS
        s[testable & obs & (side == 0)] = NORMAL
        act = testable & obs & (side != 0)
        d = eff.d["ablate"][n, j]
        s[act & (d <= -thr)] = FAITHFUL
        s[act & (d >= thr)] = WRONG_DIR
        s[act & (np.abs(d) < thr)] = NO_EFFECT
        status[:, r] = s
        da[:, r] = np.where(act, d, np.nan)
        if "worsen" in eff.d:
            dw[:, r] = np.where(act, eff.d["worsen"][n, j], np.nan)
        if "missing" in eff.d:
            dm[:, r] = np.where(act, eff.d["missing"][n, j], np.nan)
        val[:, r] = np.where(testable, eff.last[n, j], np.nan)
    cases = _case_table(ids, status, expl.weight[:, :k], eff, joint, thr)
    return Scored(status, da, dw, dm, val, ids, expl.weight[:, :k], thr, cases)


def _case_table(ids, status, weight, eff: Effects, joint, thr) -> pd.DataFrame:
    N, K = status.shape
    scored = np.isin(status, SCORED)
    n_f = (status == FAITHFUL).sum(1)
    n_ne = (status == NO_EFFECT).sum(1)
    n_wd = (status == WRONG_DIR).sum(1)
    n_sc = scored.sum(1)
    verdict = np.where((status != PAD).sum(1) == 0, "no_claims",
                       np.where(n_sc == 0, "no_testable", np.where(n_f == n_sc, "faithful", "flagged")))
    reason = np.where(n_wd > 0, "wrong_direction", np.where(n_ne > 0, "no_effect", ""))
    first = np.where(scored.any(1), scored.argmax(1), -1)
    top1 = np.where(first >= 0, status[np.arange(N), np.clip(first, 0, None)], PAD)

    # hidden drivers: what actually moved the risk most vs what was cited
    dab = eff.d["ablate"]
    gain = np.where(np.isfinite(dab), np.maximum(0.0, -dab), 0.0)                      # risk removed by normalising each var
    top_driver = np.where(gain.max(1) >= thr, gain.argmax(1), -1)
    cited = np.zeros((N, N_TESTABLE), dtype=bool)
    for r in range(K):
        ok = (ids[:, r] >= 0) & (ids[:, r] < N_TESTABLE)
        cited[np.flatnonzero(ok), ids[ok, r]] = True
    total = gain.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        coverage = np.where(total > 0, (gain * cited).sum(1) / total, np.nan)
    driver_cited = np.where(top_driver >= 0, cited[np.arange(N), np.clip(top_driver, 0, None)], False)
    jd = np.full(N, np.nan) if joint is None else joint
    return pd.DataFrame({
        "risk0": eff.risk0, "n_cited": (status != PAD).sum(1), "n_scored": n_sc, "n_faithful": n_f, "n_no_effect": n_ne,
        "n_wrong_direction": n_wd, "n_normal_value": (status == NORMAL).sum(1), "n_untestable_missing": (status == UNOBS).sum(1),
        "n_untestable_context": (status == CONTEXT).sum(1), "verdict": verdict, "flag_reason": reason, "top1_status": top1,
        "top_driver": np.where(top_driver >= 0, [TESTABLE_VARS[j] for j in np.clip(top_driver, 0, None)], ""),
        "top_driver_cited": driver_cited, "has_driver": top_driver >= 0, "coverage": coverage,
        "joint_delta": jd, "joint_ok": np.where(np.isfinite(jd), jd <= -thr, np.nan),
        "face_score": np.where(n_sc > 0, n_f / np.maximum(n_sc, 1), np.nan),
    })


def summarize(cases: pd.DataFrame, claims: pd.DataFrame | None = None) -> dict:
    """Headline numbers for one (tool, dataset) block."""
    n = len(cases)
    scored_cases = cases[cases["verdict"].isin(["faithful", "flagged"])]
    nf = int((scored_cases["verdict"] == "faithful").sum())
    ns = len(scored_cases)
    lo, hi = wilson(nf, ns)
    t1 = cases[cases["top1_status"].isin(SCORED)]
    t1f = int((t1["top1_status"] == FAITHFUL).sum())
    t1lo, t1hi = wilson(t1f, len(t1))
    out = {
        "n_cases": n, "n_scored_cases": ns,
        "case_faithful_rate": nf / ns if ns else np.nan, "case_faithful_ci": [lo, hi],
        "case_flagged_rate": 1 - nf / ns if ns else np.nan,
        "top1_faithful_rate": t1f / len(t1) if len(t1) else np.nan, "top1_faithful_ci": [t1lo, t1hi],
        "share_flag_wrong_direction": float((scored_cases["flag_reason"] == "wrong_direction").sum() / max(1, ns - nf)) if ns > nf else 0.0,
        "share_no_testable": float((cases["verdict"] == "no_testable").mean()) if n else np.nan,
        "mean_face_score": float(cases["face_score"].mean()) if n else np.nan,
    }
    jc = cases[cases["joint_ok"].notna()]
    out["joint_pass_rate"] = float(jc["joint_ok"].astype(float).mean()) if len(jc) else np.nan
    dc = cases[cases["has_driver"]]
    out["top_driver_cited_rate"] = float(dc["top_driver_cited"].mean()) if len(dc) else np.nan
    out["mean_coverage"] = float(cases["coverage"].mean()) if cases["coverage"].notna().any() else np.nan
    if claims is not None and len(claims):
        c = claims
        sc = c[c["status"].isin(["faithful", "no_effect", "wrong_direction"])]
        out.update({
            "n_claims": len(c), "n_scored_claims": len(sc),
            "claim_faithful_rate": float((sc["status"] == "faithful").mean()) if len(sc) else np.nan,
            "claim_no_effect_rate": float((sc["status"] == "no_effect").mean()) if len(sc) else np.nan,
            "claim_wrong_direction_rate": float((sc["status"] == "wrong_direction").mean()) if len(sc) else np.nan,
            "share_normal_value_claims": float((c["status"] == "normal_value").mean()),
            "share_untestable_context_claims": float((c["status"] == "untestable_context").mean()),
            "share_untestable_missing_claims": float((c["status"] == "untestable_missing").mean()),
        })
        # among "no effect" claims: does *deleting* the observation still move the risk?  If so the tool keys on the value
        # having been measured (a shortcut), not on the value itself.
        ne = sc[sc["status"] == "no_effect"]
        out["no_effect_measurement_reliance"] = (
            float((ne["d_missing"].abs() >= ne["thr"]).mean()) if len(ne) and ne["d_missing"].notna().any() else np.nan)
        wd = sc[np.isfinite(sc["d_worsen"])]
        out["worsen_sign_violation_rate"] = float((wd["d_worsen"] <= -wd["thr"]).mean()) if len(wd) else np.nan
    return out
