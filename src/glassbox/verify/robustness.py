"""How stable are the verifier's verdicts?  (Robustness in the sense of RobustX, Jiang et al., IJCAI 2025.)

RobustX asks whether a counterfactual *stays valid* when the model is slightly changed (e.g. retrained).  Here the
"validity" of a faithfulness verdict is tested the same way:

* retraining stability   K models retrained on bootstrap resamples of the training *patients*; the same cases are
                         re-verified with each model.  Reported: spread of the faithful rate, per-case verdict
                         agreement (Fleiss kappa) and agreement of the top cited evidence item.
* protocol sensitivity   faithful rate under different materiality thresholds, numbers of cited items k, and edit scope.
* dose-response          normalising the cited evidence 25/50/75/100 % of the way must lower the risk progressively; the
                         share of faithful claims that also show this monotone response is a stronger causal signal
                         than a single before/after comparison.
"""
from __future__ import annotations

import numpy as np

from ..config import VerifyCfg
from ..schema import N_TESTABLE
from ..tools.base import Tool
from ..windows import CaseBatch
from .effects import compute_effects
from .faithfulness import FAITHFUL, score_explanation, summarize


def fleiss_kappa(ratings: np.ndarray, n_categories: int) -> float:
    """ratings: (n_subjects, n_raters) integer category codes."""
    N, n = ratings.shape
    counts = np.stack([(ratings == c).sum(1) for c in range(n_categories)], axis=1).astype(float)
    P_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    P_bar, p_j = P_i.mean(), counts.sum(0) / (N * n)
    P_e = (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else float("nan")


def retraining_stability(models: list[Tool], batch: CaseBatch, cfg: VerifyCfg, k: int) -> dict:
    verdicts, top1, rates = [], [], []
    per_ev: dict[str, list] = {}
    for m in models:
        eff = compute_effects(m, batch, cfg, modes=("ablate",))
        ex = m.explain(batch, k)
        sc = score_explanation(ex, eff, k, None)
        rates.append(summarize(sc.cases)["case_faithful_rate"])
        cl = sc.claims(batch.meta)
        for ev, g in cl[cl["status"].isin(["faithful", "no_effect", "wrong_direction"])].groupby("evidence"):
            per_ev.setdefault(ev, []).append((float((g["status"] == "faithful").mean()), int(len(g))))
        verdicts.append(np.where(sc.cases["verdict"] == "faithful", 1, np.where(sc.cases["verdict"] == "flagged", 0, -1)))
        top1.append(ex.ids[:, 0])
    V = np.stack(verdicts, axis=1)                                   # (N, K models)
    scored = (V >= 0).all(axis=1)
    out = {"n_models": len(models), "n_cases": int(len(batch)), "faithful_rate_per_model": [float(r) for r in rates],
           "faithful_rate_mean": float(np.mean(rates)), "faithful_rate_sd": float(np.std(rates, ddof=1)) if len(rates) > 1 else float("nan"),
           "faithful_rate_min": float(np.min(rates)), "faithful_rate_max": float(np.max(rates))}
    if scored.sum() > 1 and len(models) > 1:
        Vs = V[scored]
        out["n_cases_scored_by_all"] = int(scored.sum())
        out["verdict_unanimous_share"] = float((Vs == Vs[:, [0]]).all(axis=1).mean())
        out["fleiss_kappa"] = fleiss_kappa(Vs, 2) if len(np.unique(Vs)) > 1 else float("nan")
    T = np.stack(top1, axis=1)
    out["top1_evidence_unanimous_share"] = float((T == T[:, [0]]).all(axis=1).mean())
    # per evidence type: verified rate in each retrained model (which evidence is robustly verified, which is fragile)
    out["by_evidence"] = {ev: {"rates": [r for r, _ in v], "n_scored": [n for _, n in v]}
                          for ev, v in per_ev.items() if len(v) == len(models)}
    return out


THRESHOLD_SCALES = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)


def protocol_sensitivity(tool: Tool, batch: CaseBatch, cfg: VerifyCfg, k: int) -> dict:
    """Verified rate under alternative protocol settings (all computed on the same cases).

    ``threshold_scale`` multiplies the materiality threshold (1.0 = the protocol default); it is reported for the tool's
    own explanation *and* the two negative references, because the point is whether the verifier still tells them apart.
    """
    from ..tools.explainers import explain

    eff = compute_effects(tool, batch, cfg, modes=("ablate",))
    out: dict = {"threshold_scale": {}, "k": {}, "scope": {}}
    for src in ("native", "textbook", "random"):
        ex = explain(tool, batch, max(k, 5), src)
        out["threshold_scale"][src] = {f"{s:g}": summarize(score_explanation(ex, eff, k, None, thr_scale=s).cases)["case_faithful_rate"]
                                       for s in THRESHOLD_SCALES}
    ex = tool.explain(batch, max(k, 5))
    for kk in (1, 3, 5):
        out["k"][str(kk)] = summarize(score_explanation(ex, eff, kk, None).cases)["case_faithful_rate"]
    for scope in ("window", "last"):
        e2 = compute_effects(tool, batch, cfg, modes=("ablate",), scope=scope)
        out["scope"][scope] = summarize(score_explanation(ex, e2, k, None).cases)["case_faithful_rate"]
    return out


def dose_response(tool: Tool, batch: CaseBatch, cfg: VerifyCfg, k: int) -> dict:
    """Share of faithful claims whose risk falls monotonically as the evidence is normalised 25 -> 100 %."""
    doses = cfg.dose_fractions
    ex = tool.explain(batch, k)
    effs = [compute_effects(tool, batch, cfg, modes=("ablate",), dose=d) for d in doses]
    full = score_explanation(ex, effs[-1], k, None)
    n = np.arange(len(batch))
    faithful = full.status == FAITHFUL
    ok = np.zeros_like(faithful)
    strict = np.zeros_like(faithful)
    for r in range(full.status.shape[1]):
        ids = ex.ids[:, r]
        j = np.clip(ids, 0, N_TESTABLE - 1)
        curve = np.stack([e.d["ablate"][n, j] for e in effs], axis=1)             # (N, n_doses); more negative = larger fall
        tol = effs[-1].thr[:, None] / 4
        mono = (np.diff(curve, axis=1) <= tol).all(axis=1)                         # never rises as dose increases
        ok[:, r] = mono & faithful[:, r]
        strict[:, r] = ((curve[:, 0] < 0) & mono) & faithful[:, r]
    nf = max(1, int(faithful.sum()))
    return {"doses": list(doses), "n_faithful_claims": int(faithful.sum()),
            "monotone_share_of_faithful": float(ok.sum() / nf),
            "monotone_and_falls_at_first_dose_share": float(strict.sum() / nf)}
