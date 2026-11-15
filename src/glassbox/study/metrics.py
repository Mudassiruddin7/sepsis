"""Per-alert outcomes and statistics for the pre-registered analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

LABS = ["Lactate", "Creatinine", "Bilirubin_total", "Platelets", "WBC", "BUN", "Glucose", "pH", "PaCO2", "HCO3"]
SCORED = ["faithful", "no_effect", "wrong_direction"]


def lab_claims(claims: pd.DataFrame) -> pd.DataFrame:
    """Scored lab claims with class: value_faithful / measurement_driven / neither (preregistration 'terms')."""
    c = claims[claims["evidence"].isin(LABS) & claims["status"].isin(SCORED)].copy()
    vf = c["status"] == "faithful"
    md = ~vf & (c["d_missing"].abs() >= c["thr"])
    c["lab_class"] = np.where(vf, "value_faithful", np.where(md, "measurement_driven", "neither"))
    return c


def alert_table(cases: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    """One row per alert: lab_citing, LVF_alert (NaN if not lab-citing), category for Fleiss kappa, top-1 verified."""
    lc = lab_claims(claims)
    g = lc.groupby("case")
    n_lab = g.size()
    all_vf = g["lab_class"].agg(lambda s: bool((s == "value_faithful").all()))
    a = cases.copy()
    a["case"] = np.arange(len(a))
    a["n_lab_scored"] = a["case"].map(n_lab).fillna(0).astype(int)
    a["lab_citing"] = a["n_lab_scored"] > 0
    a["LVF_alert"] = a["case"].map(all_vf).astype(float).where(a["lab_citing"])
    a["lab_category"] = np.where(~a["lab_citing"], 0, np.where(a["LVF_alert"] == 1, 1, 2))   # 3 categories for kappa
    a["top1_scored"] = a["top1_status"].isin([0, 1, 2])
    a["top1_verified"] = (a["top1_status"] == 0).astype(float).where(a["top1_scored"])
    return a


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def _resample(values: np.ndarray, clusters: np.ndarray, rng, B: int) -> np.ndarray:
    """B bootstrap means resampling whole clusters with replacement."""
    codes, uniq = pd.factorize(clusters)
    s = np.bincount(codes, weights=values, minlength=len(uniq))
    n = np.bincount(codes, minlength=len(uniq)).astype(float)
    draw = rng.integers(0, len(uniq), size=(B, len(uniq)))
    return s[draw].sum(1) / np.maximum(n[draw].sum(1), 1)


def boot_rate(values, clusters, B=2000, seed=2026) -> dict:
    v, c = np.asarray(values, float), np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if len(v) == 0:
        return {"n": 0, "rate": None, "ci": [None, None]}
    bs = _resample(v, c, np.random.default_rng(seed), B)
    return {"n": int(len(v)), "n_clusters": int(len(np.unique(c))), "rate": float(v.mean()),
            "ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}


def boot_diff(v1, c1, v0, c0, B=2000, seed=2026) -> dict:
    """mean(group 1) - mean(group 0), clusters resampled independently within each group. Two-sided bootstrap p."""
    rng = np.random.default_rng(seed)
    a1, k1 = np.asarray(v1, float), np.asarray(c1)
    a0, k0 = np.asarray(v0, float), np.asarray(c0)
    m1, m0 = np.isfinite(a1), np.isfinite(a0)
    a1, k1, a0, k0 = a1[m1], k1[m1], a0[m0], k0[m0]
    if not len(a1) or not len(a0):
        return {"diff": None, "ci": [None, None], "p": None}
    d = _resample(a1, k1, rng, B) - _resample(a0, k0, rng, B)
    est = float(a1.mean() - a0.mean())
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {"diff": est, "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))], "p": p,
            "n1": int(len(a1)), "n0": int(len(a0))}


def did_boot(groups: dict, B=2000, seed=2026) -> dict:
    """(f_ext - f_int) - (n_ext - n_int) with each of the four groups resampled by its clusters."""
    rng = np.random.default_rng(seed)
    bs, est = {}, {}
    for k, (v, c) in groups.items():
        v, c = np.asarray(v, float), np.asarray(c)
        ok = np.isfinite(v)
        bs[k] = _resample(v[ok], c[ok], rng, B)
        est[k] = float(v[ok].mean())
    d = (bs["f_ext"] - bs["f_int"]) - (bs["n_ext"] - bs["n_int"])
    e = (est["f_ext"] - est["f_int"]) - (est["n_ext"] - est["n_int"])
    return {"did": e, "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "p": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), "components": est}


def fleiss_kappa(cat: np.ndarray, n_categories: int) -> float:
    """cat: (n_subjects, n_raters) integer categories."""
    n_sub, n_rat = cat.shape
    counts = np.stack([(cat == k).sum(1) for k in range(n_categories)], axis=1).astype(float)
    p_j = counts.sum(0) / (n_sub * n_rat)
    P_i = ((counts ** 2).sum(1) - n_rat) / (n_rat * (n_rat - 1))
    Pb, Pe = P_i.mean(), (p_j ** 2).sum()
    return float((Pb - Pe) / (1 - Pe)) if Pe < 1 else float("nan")


def icc_2_1(Y: np.ndarray) -> float:
    """ICC(2,1), two-way random effects, absolute agreement, single rater. Y: (n_subjects, k_raters), no NaN."""
    n, k = Y.shape
    if n < 2 or k < 2:
        return float("nan")
    gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den > 0 else float("nan")


def kappa_boot(cat: np.ndarray, clusters: np.ndarray, n_categories: int, B=500, seed=2026) -> tuple[float, np.ndarray]:
    """Fleiss kappa and its cluster-bootstrap replicates (subjects resampled by cluster)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(clusters)
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    reps = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        reps[b] = fleiss_kappa(cat[idx], n_categories)
    return fleiss_kappa(cat, n_categories), reps


def _wauroc(y: np.ndarray, inv: np.ndarray, n_u: int, w: np.ndarray) -> float:
    """Weighted AUROC with ties counted 1/2; ``inv`` = index of each row's risk among the sorted unique risks."""
    pos = np.bincount(inv, weights=w * y, minlength=n_u)
    neg = np.bincount(inv, weights=w * (1 - y), minlength=n_u)
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (P * N))


def auroc_paired_boot(y, r1, r0, clusters, B: int = 200, seed: int = 2026) -> dict:
    """AUROC(r1) - AUROC(r0) on the same rows, clusters (patients or hospitals) resampled jointly for both models."""
    y = np.asarray(y, float)
    codes, uniq = pd.factorize(np.asarray(clusters))
    u1, i1 = np.unique(np.asarray(r1), return_inverse=True)
    u0, i0 = np.unique(np.asarray(r0), return_inverse=True)
    ones = np.ones(len(y))
    a1, a0 = _wauroc(y, i1, len(u1), ones), _wauroc(y, i0, len(u0), ones)
    rng = np.random.default_rng(seed)
    d = np.empty(B)
    for b in range(B):
        mult = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
        w = mult[codes]
        d[b] = _wauroc(y, i1, len(u1), w) - _wauroc(y, i0, len(u0), w)
    return {"auroc_1": a1, "auroc_0": a0, "diff": a1 - a0, "ci": [float(np.nanquantile(d, 0.025)), float(np.nanquantile(d, 0.975))], "B": B}


def suppress(n: int, min_cell: int = 10) -> bool:
    return n < min_cell
