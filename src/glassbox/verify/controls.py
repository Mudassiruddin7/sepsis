"""Does the verifier itself work?  Known-answer controls, in the spirit of Causal Diagnosticity (Zaman & Srivastava, EMNLP 2025).

A faithfulness *metric* can only be trusted if it separates faithful from unfaithful explanations when the answer is
known.  Following that paper we keep the explanation fixed and *edit the model*:

* ``MaskedTool(alpha)``   the tool's dependence on the clinical evidence is attenuated by ``alpha`` (0 = untouched,
                          1 = the tool ignores every observed value).  The tool's own explanation is now unfaithful by
                          construction, to a known degree.  Dose-response: verified faithfulness must fall as alpha rises.
* ``InvertedTool``        the tool's response is mirrored (more abnormal evidence -> *lower* risk): every claim that the
                          evidence raised the risk now points the wrong way.

For rule tools the *unedited* explanation is faithful by construction, which gives exact sensitivity and specificity.
For the ML tool we additionally compare its own explanation with the two negative references in
``tools/explainers.py`` (textbook story, random abnormal evidence) using diagnosticity and flag-rate contrasts.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

from ..config import VerifyCfg
from ..schema import N_TESTABLE
from ..tools.base import Explanation, Tool
from ..tools.explainers import explain
from ..windows import CaseBatch
from .effects import compute_effects, joint_ablation
from .faithfulness import FAITHFUL, NO_EFFECT, WRONG_DIR, score_explanation, summarize
from .perturb import REF
from .stats import auroc_two_samples, diagnosticity


def _reference_patient(batch: CaseBatch) -> CaseBatch:
    """Same observations, every observed clinical value replaced by its normal reference (presence pattern kept)."""
    X = batch.X.copy()
    for j in range(N_TESTABLE):
        col = X[:, :, j]
        col[~np.isnan(col)] = REF[j]
    return batch.with_X(X)


class MaskedTool(Tool):
    def __init__(self, base: Tool, alpha: float):
        self.base, self.alpha = base, float(alpha)
        self.threshold = base.threshold
        self.name = f"{base.name}|masked{alpha:g}"

    def predict(self, batch: CaseBatch) -> np.ndarray:
        r = self.base.predict(batch)
        if self.alpha == 0:
            return r
        return ((1 - self.alpha) * r + self.alpha * self.base.predict(_reference_patient(batch))).astype(np.float32)

    def attribution(self, batch: CaseBatch) -> np.ndarray:
        return self.base.attribution(batch)


class InvertedTool(Tool):
    """Mirror the response about the tool's own alert threshold, in logit space:  logit(r') = 2 logit(theta) - logit(r).

    More abnormal evidence now gives a *lower* risk and alerts become non-alerts (and vice versa).  Mirroring about the
    threshold (rather than about a 'normal patient') keeps r' in a sensible range for every kind of tool, including rules
    whose normal-patient risk is exactly 0.
    """

    def __init__(self, base: Tool):
        self.base = base
        self.threshold = base.threshold
        self.name = f"{base.name}|inverted"

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def predict(self, batch: CaseBatch) -> np.ndarray:
        z = 2 * self._logit(self.base.threshold) - self._logit(self.base.predict(batch))
        return (1 / (1 + np.exp(-z))).astype(np.float32)

    def attribution(self, batch: CaseBatch) -> np.ndarray:
        return self.base.attribution(batch)


def _verify(tool: Tool, batch: CaseBatch, expl: Explanation, cfg: VerifyCfg, k: int, modes=("ablate",)):
    eff = compute_effects(tool, batch, cfg, modes=modes)
    jt = joint_ablation(tool, batch, expl, eff, k)
    sc = score_explanation(expl, eff, k, jt)
    return eff, sc


def _rates(sc) -> dict:
    scored = np.isin(sc.status, (FAITHFUL, NO_EFFECT, WRONG_DIR))
    n = max(1, int(scored.sum()))
    return {"n_scored_claims": int(scored.sum()),
            "claim_faithful_rate": float((sc.status == FAITHFUL).sum() / n),
            "claim_no_effect_rate": float((sc.status == NO_EFFECT).sum() / n),
            "claim_wrong_direction_rate": float((sc.status == WRONG_DIR).sum() / n),
            "case_flag_rate": float((sc.cases["verdict"] == "flagged").sum() / max(1, sc.cases["verdict"].isin(["faithful", "flagged"]).sum()))}


def known_answer_controls(base: Tool, batch: CaseBatch, cfg: VerifyCfg, k: int,
                          alphas=(0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)) -> dict:
    """Model-edit controls with the tool's own (fixed) explanation."""
    expl = base.explain(batch, k)
    out: dict = {"tool": base.name, "n_cases": len(batch), "masked": {}, "inverted": {}}
    base_eff, base_sc = _verify(base, batch, expl, cfg, k)
    out["unedited"] = _rates(base_sc)
    d0 = base_sc.d_ablate
    for a in alphas:
        tool_a = MaskedTool(base, a)
        eff, sc = _verify(tool_a, batch, expl, cfg, k)
        r = _rates(sc)
        both = np.isfinite(sc.d_ablate) & np.isfinite(d0) & (d0 < 0)
        r["mean_effect_ratio"] = float(np.mean(sc.d_ablate[both] / d0[both])) if both.any() else float("nan")   # ~ (1 - alpha)
        out["masked"][f"{a:g}"] = r
    xs = [float(a) for a in out["masked"]]
    ys = [out["masked"][f"{a:g}"]["claim_faithful_rate"] for a in alphas]
    rho = sps.spearmanr(xs, ys)[0] if len(set(ys)) > 1 else float("nan")
    out["dose_response_spearman"] = float(rho)
    _, sc_inv = _verify(InvertedTool(base), batch, expl, cfg, k)
    out["inverted"] = _rates(sc_inv)
    return out


def explanation_source_contrast(tool: Tool, batch: CaseBatch, cfg: VerifyCfg, k: int, seed: int = 0) -> dict:
    """Native vs negative-reference explanations on the SAME model and cases."""
    eff = compute_effects(tool, batch, cfg, modes=("ablate", "worsen", "missing"))
    per = {}
    for src in ("native", "textbook", "random"):
        ex = explain(tool, batch, k, src, seed)
        sc = score_explanation(ex, eff, k, joint_ablation(tool, batch, ex, eff, k))
        per[src] = (sc, summarize(sc.cases, sc.claims(batch.meta)))
    res = {src: {"case_faithful_rate": s["case_faithful_rate"], "case_faithful_ci": s["case_faithful_ci"],
                 "claim_faithful_rate": s.get("claim_faithful_rate"), "n_scored_cases": s["n_scored_cases"],
                 "mean_coverage": s["mean_coverage"], "top_driver_cited_rate": s["top_driver_cited_rate"]}
           for src, (_, s) in per.items()}
    fs = {src: per[src][0].cases["face_score"].to_numpy() for src in per}
    res["diagnosticity_native_vs_textbook"] = diagnosticity(fs["native"], fs["textbook"])
    res["diagnosticity_native_vs_random"] = diagnosticity(fs["native"], fs["random"])
    res["auroc_native_vs_random"] = auroc_two_samples(fs["native"], fs["random"])
    res["auroc_native_vs_textbook"] = auroc_two_samples(fs["native"], fs["textbook"])
    return res
