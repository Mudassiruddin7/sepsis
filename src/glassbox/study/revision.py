"""Analyses requested in the December 2026 review (all EXPLORATORY, after prereg-v1; README item 32).

  thin      cleaner draws test: keep only the most recent draw of the cited lab (its value and time unchanged)
  count     feature-level test: set the cited lab's draw count to 1, every value feature unchanged (own models only)
  mixed     harder checker control: XGBoost trained on synthetic outcomes that use lactate value and draw count in
            known proportions; the checker must recover the proportion
  fair      per-lab, per-citation and lab-mix-standardised rates, per alert and per citation
  stable    spread of the overall rate across the 20 retrains, and per-alert verdict flips
  calib     calibration (Brier, intercept, slope) and alert sensitivity / utility for the model with and without
            measurement features
  denom     denominators: alerts, lab-citing alerts, cited / scored / untestable lab citations

    python -m glassbox.study.revision     -> outputs/study/revision.json (aggregates only)
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .. import pipeline as P
from ..config import load_config
from ..evaluate.metrics import best_utility_threshold
from ..experiments import clean
from ..schema import CANON_VARS, N_VARS, SPEC
from ..tools.features import STATS
from ..verify.effects import compute_effects
from ..verify.faithfulness import score_explanation
from ..windows import CaseBatch, build_batch
from . import metrics as M
from .run import CONFIRM_SETS, load_set, score_all
from .tools import XGBModeTool, full_features, mode_names, train_xgb_mode, transform

N_OBS = STATS.index("n_obs")
LAST = STATS.index("last")
LAC = CANON_VARS.index("Lactate")
SCORED = ["faithful", "no_effect", "wrong_direction"]


def thin(X: np.ndarray, j: int) -> np.ndarray:
    """Keep only the most recent observation of variable j in each window."""
    Xp = X.copy()
    col = Xp[:, :, j]
    obs = ~np.isnan(col)
    L = col.shape[1]
    last = np.where(obs, np.arange(L)[None, :], -1).max(1)
    drop = obs & (np.arange(L)[None, :] != last[:, None])
    col[drop] = np.nan
    return Xp


def count_to_one(tool: XGBModeTool, b: CaseBatch, j: int) -> np.ndarray:
    """Risk with the draw-count feature of variable j set to 1 (only where it was larger), all else unchanged."""
    import xgboost as xgb
    F = full_features(b)
    c = j * len(STATS) + N_OBS
    F[:, c] = np.where(F[:, c] > 1, 1.0, F[:, c])
    return tool.booster.predict(xgb.DMatrix(transform(F, "full"), feature_names=mode_names("full"))).astype(np.float32)


def calib(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    X = np.c_[np.ones_like(lp), lp]
    b = np.zeros(2)
    for _ in range(25):
        q = 1 / (1 + np.exp(-X @ b))
        W = q * (1 - q) + 1e-9
        step = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - q))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return {"brier": float(np.mean((p - y) ** 2)), "mean_predicted": float(p.mean()), "observed_rate": float(y.mean()),
            "calibration_intercept": float(b[0]), "calibration_slope": float(b[1])}


def main():
    cfg = load_config()
    t0 = time.time()
    tab = cfg.out_dir / "tables" / "study"
    td = P.prepare_training(cfg)
    tools = {}
    for mode in ("full", "nomeas"):
        bst = train_xgb_mode(td.F_train, td.y_train, td.F_val, td.y_val, mode, cfg.tool, cfg.seed)
        t = XGBModeTool(bst, mode)
        t.threshold, _ = best_utility_threshold(td.meta_val, t.predict_features(td.F_val))
        tools[mode] = t
    full = tools["full"]
    res = {"note": "EXPLORATORY analyses requested in review, after prereg-v1 (README item 32). Aggregates only.",
           "reference_values": {v: SPEC[v].reference for v in M.LABS}, "datasets": {}}
    k = cfg.verify.k_claims
    mixed_windows = []
    for name in CONFIRM_SETS:
        h, e, _ = load_set(name, cfg)
        al = pd.read_parquet(tab / f"xgb_full__{name}__alerts.parquet")
        idx = pd.Series(np.arange(len(h)), index=pd.MultiIndex.from_arrays([h["enc_id"], h["t"]]))
        rows = idx.reindex(pd.MultiIndex.from_arrays([al["enc_id"], al["t"]])).to_numpy().astype(np.int64)
        b = build_batch(h, rows, cfg.tool.window_hours, ["enc_id", "patient_id", "dataset", "hospital_id", "t", "sepsis_label"])
        eff = compute_effects(full, b, cfg.verify, modes=("ablate", "missing"))
        sc = score_explanation(full.explain(b, k), eff, k)
        a = M.alert_table(sc.cases.join(b.meta), sc.claims(b.meta))
        reproduces = bool(np.array_equal(a["LVF_alert"].to_numpy(), al["LVF_alert"].to_numpy(), equal_nan=True))
        cl = sc.claims(b.meta)
        lab = cl[cl["evidence"].isin(M.LABS)].copy()
        sc_lab = lab[lab["status"].isin(SCORED)].copy()
        # ---- thinning and count tests on every scored lab citation
        sc_lab["d_thin"] = np.nan
        sc_lab["d_count"] = np.nan
        r0 = eff.risk0
        for labname, g in sc_lab.groupby("evidence"):
            j = CANON_VARS.index(labname)
            cases = g["case"].to_numpy()
            sub = b.take(cases)
            r_thin = full.predict(sub.with_X(thin(sub.X, j)))
            r_cnt = count_to_one(full, sub, j)
            sc_lab.loc[g.index, "d_thin"] = r_thin - r0[cases]
            sc_lab.loc[g.index, "d_count"] = r_cnt - r0[cases]
        sc_lab["vf"] = sc_lab["status"] == "faithful"
        sc_lab["thin_lowers"] = sc_lab["d_thin"] <= -sc_lab["thr"]
        sc_lab["count_lowers"] = sc_lab["d_count"] <= -sc_lab["thr"]
        sc_lab["delete_moves"] = sc_lab["d_missing"].abs() >= sc_lab["thr"]

        def summ(df):
            fail = df[~df["vf"]]
            n = len(df)
            return {"n_scored": int(n), "value_faithful": float(df["vf"].mean()) if n else None,
                    "failed_n": int(len(fail)),
                    "failed_thin_lowers": float(fail["thin_lowers"].mean()) if len(fail) >= 10 else None,
                    "failed_count_lowers": float(fail["count_lowers"].mean()) if len(fail) >= 10 else None,
                    "failed_delete_moves": float(fail["delete_moves"].mean()) if len(fail) >= 10 else None,
                    "all_thin_lowers": float(df["thin_lowers"].mean()) if n >= 10 else None,
                    "all_count_lowers": float(df["count_lowers"].mean()) if n >= 10 else None}

        d = {"grouped_reproduces_confirmatory": reproduces,
             "denominators": {"alerts": int(len(a)), "lab_citing_alerts": int(a["lab_citing"].sum()),
                              "lab_citations": int(len(lab)), "lab_citations_scored": int(len(sc_lab)),
                              "lab_citations_normal_value": int((lab["status"] == "normal_value").sum()),
                              "lab_citations_not_measured": int((lab["status"] == "untestable_missing").sum()),
                              "all_citations": int(len(cl)), "all_citations_scored": int(cl["status"].isin(SCORED).sum()),
                              "claim_faithfulness_all_items": float((cl.loc[cl["status"].isin(SCORED), "status"] == "faithful").mean()),
                              "fully_verified_alerts": float((a.loc[a["verdict"].isin(["faithful", "flagged"]), "verdict"] == "faithful").mean())},
             "thin_count_all_labs": summ(sc_lab), "thin_count_lactate": summ(sc_lab[sc_lab["evidence"] == "Lactate"])}
        # ---- fair comparison: per citation, by lab, standardised later
        clus = al["hospital_id"] if name == "eicu" else al["patient_id"]
        sc_lab["cluster"] = clus.to_numpy()[sc_lab["case"].to_numpy()]
        d["per_lab"] = {lb: {"n": int(len(g)), "value_faithful": float(g["vf"].mean())}
                        for lb, g in sc_lab.groupby("evidence") if len(g) >= 10}
        d["_claims"] = sc_lab[["evidence", "vf", "cluster"]]
        d["_alerts"] = (a.loc[a["lab_citing"], "LVF_alert"].to_numpy(float), clus.to_numpy()[a["lab_citing"].to_numpy()])
        # ---- calibration and alerting, with and without measurement features
        risks = score_all(tools, h, cfg.tool.window_hours)
        y = h["sepsis_label"].to_numpy().astype(float)
        d["calibration"] = {m: calib(y, risks[m]) for m in tools}
        d["alerting"] = {m: {kk: v for kk, v in P.performance(tools[m], h, e, cfg.tool.window_hours, risks[m]).items()
                             if kk in ("auroc", "utility", "sensitivity_encounter", "specificity_encounter", "encounters_alerted")}
                         for m in tools}
        if name in ("physionet_a_test", "physionet_b"):
            keep = ~np.isnan(b.X[:, :, LAC]).all(1)
            mixed_windows.append(b.take(np.flatnonzero(keep)))
        res["datasets"][name] = d
        print(f"{name}: reproduces={reproduces} ({time.time() - t0:.0f}s)", flush=True)
        del h, e, risks

    # ---- fair comparison: standardise per-citation rates to a common lab mix
    common = [lb for lb in M.LABS if all(lb in res["datasets"][n]["per_lab"] for n in CONFIRM_SETS)]
    pool = pd.concat([res["datasets"][n]["_claims"] for n in CONFIRM_SETS])
    pool = pool[pool["evidence"].isin(common)]
    w = pool["evidence"].value_counts(normalize=True).reindex(common).to_numpy()
    rng = np.random.default_rng(cfg.seed)
    fair = {"common_labs": common, "weights": dict(zip(common, map(float, w))), "datasets": {}}
    boots = {}
    for n in CONFIRM_SETS:
        c = res["datasets"][n]["_claims"]
        cc = c[c["evidence"].isin(common)]
        rate = lambda df: float(sum(wi * df.loc[df["evidence"] == lb, "vf"].mean() for lb, wi in zip(common, w)))
        codes, uniq = pd.factorize(cc["cluster"])
        groups = [np.flatnonzero(codes == i) for i in range(len(uniq))]
        reps = []
        for _ in range(1000):
            pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            reps.append(rate(cc.iloc[pick]))
        reps = np.array(reps)
        reps = reps[np.isfinite(reps)]
        boots[n] = reps
        av, ac = res["datasets"][n]["_alerts"]
        fair["datasets"][n] = {"per_alert_lvf": float(np.nanmean(av)), "per_citation_all_labs": float(c["vf"].mean()),
                               "n_citations": int(len(c)), "standardised_per_citation": rate(cc),
                               "standardised_ci": [float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))]}
    for n in CONFIRM_SETS[1:]:
        m_ = min(len(boots[n]), len(boots[CONFIRM_SETS[0]]))
        dd = boots[n][:m_] - boots[CONFIRM_SETS[0]][:m_]
        fair["datasets"][n]["standardised_minus_A"] = float(fair["datasets"][n]["standardised_per_citation"]
                                                           - fair["datasets"][CONFIRM_SETS[0]]["standardised_per_citation"])
        fair["datasets"][n]["standardised_minus_A_ci"] = [float(np.quantile(dd, 0.025)), float(np.quantile(dd, 0.975))]
    res["fair"] = fair
    for n in CONFIRM_SETS:
        res["datasets"][n].pop("_claims"); res["datasets"][n].pop("_alerts")

    # ---- stability across the 20 retrains (E4 categories: 0 none, 1 all value-faithful, 2 not)
    stab = {}
    for tn in ("xgb_full", "lr_coef", "gru_ig"):
        stab[tn] = {}
        for n in CONFIRM_SETS:
            p = tab / f"e4__{tn}__{n}__categories.parquet"
            if not p.exists():
                continue
            C = pd.read_parquet(p)
            R = C[[c for c in C.columns if c.startswith("r")]].to_numpy()
            rates = [(R[:, i] == 1).sum() / max(1, (R[:, i] > 0).sum()) for i in range(R.shape[1])]
            flips = (R.max(1) != R.min(1)).mean()
            stab[tn][n] = {"lvf_rate_min": float(min(rates)), "lvf_rate_max": float(max(rates)), "lvf_rate_sd": float(np.std(rates)),
                           "share_alerts_any_flip": float(flips), "n_alerts": int(len(R))}
    res["stability"] = stab

    # ---- harder control: models trained on synthetic outcomes with known value/draws mix
    from ..windows import concat_batches
    Wb = concat_batches(mixed_windows)
    lac_last = full_features(Wb)[:, LAC * len(STATS) + LAST]
    lac_n = full_features(Wb)[:, LAC * len(STATS) + N_OBS]
    Ftr = td.F_train
    g_tr = np.nan_to_num(np.clip(Ftr[:, LAC * len(STATS) + LAST] - 2.0, 0, None))
    h_tr = np.log1p(Ftr[:, LAC * len(STATS) + N_OBS])
    eg, eh = g_tr[g_tr > 0].mean(), h_tr[h_tr > 0].mean()
    hr = np.nan_to_num((Ftr[:, CANON_VARS.index("HR") * len(STATS) + LAST] - 90) / 20)
    Fva = td.F_val
    g_va = np.nan_to_num(np.clip(Fva[:, LAC * len(STATS) + LAST] - 2.0, 0, None))
    h_va = np.log1p(Fva[:, LAC * len(STATS) + N_OBS])
    hr_va = np.nan_to_num((Fva[:, CANON_VARS.index("HR") * len(STATS) + LAST] - 90) / 20)
    mixed = {"design": "y ~ Bernoulli(sigmoid(-3.2 + 0.4*HR_z + 2.5*(r*g/E[g] + (1-r)*h/E[h]))), g = max(0, lactate-2), h = log(1+draws); same rule for training and validation labels",
             "results": {}}
    for r in (0.0, 0.25, 0.5, 0.75, 1.0):
        rng2 = np.random.default_rng(cfg.seed + int(r * 100))
        logit = -3.2 + 0.4 * hr + 2.5 * (r * g_tr / eg + (1 - r) * h_tr / eh)
        y_syn = (rng2.random(len(logit)) < 1 / (1 + np.exp(-logit))).astype(np.float32)
        lv = -3.2 + 0.4 * hr_va + 2.5 * (r * g_va / eg + (1 - r) * h_va / eh)
        y_va = (rng2.random(len(lv)) < 1 / (1 + np.exp(-lv))).astype(np.float32)
        bst = train_xgb_mode(Ftr, y_syn, Fva, y_va, "full", cfg.tool, cfg.seed)
        tm = XGBModeTool(bst, "full")
        eff = compute_effects(tm, Wb, cfg.verify, modes=("ablate", "missing"))
        sc = score_explanation(tm.explain(Wb, k), eff, k)
        cl = sc.claims(Wb.meta)
        lc = cl[(cl["evidence"] == "Lactate") & cl["status"].isin(SCORED)].copy()
        if not len(lc):
            mixed["results"][str(r)] = {"n": 0}
            continue
        r0 = eff.risk0[lc["case"].to_numpy()]
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        dv = lg(r0) - lg(r0 + lc["d_ablate"].to_numpy())
        dm = lg(r0) - lg(r0 + lc["d_missing"].to_numpy())
        share = np.where(np.abs(dm) > 1e-6, np.clip(dv / dm, 0, 1), np.nan)
        cs = lc["case"].to_numpy()
        gt = r * np.nan_to_num(np.clip(lac_last[cs] - 2, 0, None)) / eg
        ht = (1 - r) * np.log1p(lac_n[cs]) / eh
        true_share = np.where(gt + ht > 0, gt / (gt + ht), np.nan)
        ok = np.isfinite(share) & np.isfinite(true_share)
        from scipy.stats import spearmanr
        mixed["results"][str(r)] = {
            "n_lactate_citations": int(len(lc)),
            "value_faithful": float((lc["status"] == "faithful").mean()),
            "measurement_driven_of_failed": float((lc.loc[lc["status"] != "faithful", "d_missing"].abs()
                                                  >= lc.loc[lc["status"] != "faithful", "thr"]).mean()) if (lc["status"] != "faithful").sum() >= 10 else None,
            "estimated_value_share_median": float(np.nanmedian(share)),
            "true_value_share_median": float(np.nanmedian(true_share)),
            "spearman_est_vs_true": float(spearmanr(share[ok], true_share[ok]).statistic) if ok.sum() > 20 and np.nanstd(true_share[ok]) > 0 else None}
        print(f"mixed r={r}: {mixed['results'][str(r)]}", flush=True)
    res["mixed_control"] = mixed
    (cfg.out_dir / "study" / "revision.json").write_text(json.dumps(clean(res), indent=1), encoding="utf-8")
    print(f"wrote outputs/study/revision.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
