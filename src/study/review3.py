"""EXPLORATORY (after prereg-v1): analyses requested in the co-author review of 27 December 2026. Aggregates only.

    python -m glassbox.study.review3 alerts     # points 1a, 1b (real alerts), 1c, 2b, 2c, 4 -> outputs/study/review3_alerts.json
    python -m glassbox.study.review3 retrains   # point 2a: per-lab verdicts over the 20 E4 retrains -> review3_retrains.json
    python -m glassbox.study.review3 mixed      # point 1b: checker and SHAP value shares in the known-mix control -> review3_mixed.json
    python -m glassbox.study.review3 mimic      # point 3: XGBoost trained on MIMIC-IV (shortened records, earlier eras), audited on
                                                #          later MIMIC-IV eras, set B and eICU; label rates by lactate status -> review3_mimic.json

Same model (seed 2026, frozen hyperparameters), same audited alerts as the confirmatory run; every step first checks that
the confirmatory verdicts are reproduced. Cells with fewer than ten citations are suppressed.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import pipeline as P
from ..config import load_config
from ..evaluate.metrics import best_utility_threshold
from ..experiments import clean
from ..schema import CANON_VARS, N_VARS, SPEC
from ..tools.features import STATS
from ..verify.effects import compute_effects
from ..verify.faithfulness import score_explanation
from ..verify.perturb import perturb_var
from ..windows import build_batch, concat_batches
from . import metrics as M
from .run import CONFIRM_SETS, boot_weights, load_set, verify
from ..tools.features import feature_matrix
from ..windows import build_batch_chunked
from .split import split_contrib
from .tools import XGBModeTool, full_features, train_xgb_mode

CFG = load_config()
K = CFG.verify.k_claims
TAB = CFG.out_dir / "tables" / "study"
OUT = CFG.out_dir / "study"
LAC, PH, HCO3 = (CANON_VARS.index(v) for v in ("Lactate", "pH", "HCO3"))
LAB_IDX = [CANON_VARS.index(v) for v in M.LABS]
META = ["enc_id", "patient_id", "dataset", "hospital_id", "t", "sepsis_label"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def q(x, nmin=10):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < nmin:
        return {"n": int(len(x)), "median": None, "q25": None, "q75": None}
    return {"n": int(len(x)), "median": float(np.median(x)), "q25": float(np.quantile(x, 0.25)), "q75": float(np.quantile(x, 0.75))}


def main_tool():
    td = P.prepare_training(CFG)
    bst = train_xgb_mode(td.F_train, td.y_train, td.F_val, td.y_val, "full", CFG.tool, CFG.seed)
    tool = XGBModeTool(bst, "full")
    tool.threshold, _ = best_utility_threshold(td.meta_val, tool.predict_features(td.F_val))
    return tool, td


def alert_batch(name, h):
    al = pd.read_parquet(TAB / f"xgb_full__{name}__alerts.parquet")
    idx = pd.Series(np.arange(len(h)), index=pd.MultiIndex.from_arrays([h["enc_id"], h["t"]]))
    rows = idx.reindex(pd.MultiIndex.from_arrays([al["enc_id"], al["t"]])).to_numpy()
    assert not np.isnan(rows.astype(float)).any(), "alert rows not found"
    return al, build_batch(h, rows.astype(np.int64), CFG.tool.window_hours, META)


def value_share(r0, d_val, d_draw, thr):
    """Value edit over draws edit on the log-odds scale (revision.py), defined only where deleting the draws lowers the
    risk by at least the materiality threshold; otherwise the ratio has no meaning (NaN)."""
    dv, dm = lg(r0) - lg(r0 + d_val), lg(r0) - lg(r0 + d_draw)
    ok = (d_draw <= -thr) & (np.abs(dm) > 1e-6)
    return np.where(ok, np.clip(dv / np.where(ok, dm, 1), 0, 1), np.nan)


def shap_share(v, d):
    v, d = np.clip(v, 0, None), np.clip(d, 0, None)
    return np.where(v + d > 0, v / np.where(v + d > 0, v + d, 1), np.nan)


def latest_abnormal_side(X, j):
    """Side of the most recent abnormal observation of lab j in the window (0 if none)."""
    s = SPEC[CANON_VARS[j]].abnormal_side(X[:, :, j])
    L = s.shape[1]
    last = np.where(s != 0, np.arange(L)[None, :], -1).max(1)
    return np.where(last >= 0, s[np.arange(len(s)), np.maximum(last, 0)], 0)


# ----------------------------------------------------------------------------------------------------- alerts
def alerts():
    tool, _ = main_tool()
    log(f"main model trained, threshold {tool.threshold:.4f}")
    res = {"note": "EXPLORATORY, co-author review 27 Dec 2026, after prereg-v1. Aggregates only; n<10 suppressed.", "datasets": {}}
    rng = np.random.default_rng(CFG.seed)
    for name in CONFIRM_SETS:
        h, _, _ = load_set(name, CFG)
        al, b = alert_batch(name, h)
        eff = compute_effects(tool, b, CFG.verify, modes=("ablate", "missing"), missing_all_observed=True)
        sc = score_explanation(tool.explain(b, K), eff, K)
        cl = sc.claims(b.meta)
        saved = pd.read_parquet(TAB / f"xgb_full__{name}__claims.parquet")
        same = bool(np.array_equal(cl["status"].to_numpy(), saved["status"].to_numpy()))
        lab = cl[cl["evidence"].isin(M.LABS)].copy()
        thr = eff.thr
        d = {"claims_reproduce_confirmatory": same, "n_alerts": int(len(b)), "n_lab_citations": int(len(lab))}

        # ---- point 4: classify every lab citation
        lab["category"] = "not_measured"
        cs, jj = lab["case"].to_numpy(), lab["evidence"].map(CANON_VARS.index).to_numpy()
        draw_ok = eff.d["missing"][cs, jj] <= -thr[cs]
        st = lab["status"].to_numpy()
        tested = np.isin(st, M.SCORED)
        lab.loc[tested & (st == "faithful"), "category"] = "value_supported"
        lab.loc[tested & (st != "faithful") & draw_ok, "category"] = "draws_only"
        lab.loc[tested & (st != "faithful") & ~draw_ok, "category"] = "no_effect"
        norm = st == "normal_value"
        earlier = np.zeros(len(lab), bool)
        for j in np.unique(jj[norm]):
            sel = np.flatnonzero(norm & (jj == j))
            cases = cs[sel]
            side_e = latest_abnormal_side(b.X[cases], j)
            has = side_e != 0
            if has.any():
                sub = b.take(cases[has])
                Xp = perturb_var(sub.X, j, side_e[has], "ablate", scope=eff.scope)
                dv = tool.predict(sub.with_X(Xp)) - eff.risk0[cases[has]]
                earlier[sel[has]] = dv <= -thr[cases[has]]
        lab["earlier_abnormal_present"] = False
        lab.loc[norm & earlier, "category"] = "earlier_value_supported"
        lab.loc[norm & ~earlier & draw_ok, "category"] = "draws_only"
        lab.loc[norm & ~earlier & ~draw_ok, "category"] = "no_effect"
        assert not (norm & ~np.isfinite(eff.d["missing"][cs, jj])).any(), "draws edit missing for a measured lab"
        cats = ["value_supported", "earlier_value_supported", "draws_only", "no_effect", "not_measured"]
        d["categories_all_labs"] = {c: int((lab["category"] == c).sum()) for c in cats}
        d["categories_latest_normal"] = {c: int(((lab["category"] == c) & norm).sum()) for c in cats}
        d["categories_by_lab"] = {lb: {c: int((g["category"] == c).sum()) for c in cats}
                                  for lb, g in lab.groupby("evidence") if len(g) >= 10}

        # ---- point 1a: checker value share for every tested citation
        t = lab[tested].copy()
        t["share"] = value_share(t["risk0"].to_numpy(), t["d_ablate"].to_numpy(), t["d_missing"].to_numpy(), t["thr"].to_numpy())
        d["value_share_by_lab"] = {lb: {**q(g["share"]), "n_tested": int(len(g)), "n_undefined": int(g["share"].isna().sum())}
                                   for lb, g in t.groupby("evidence") if len(g) >= 10}
        d["value_share_all_labs"] = {**q(t["share"]), "n_tested": int(len(t)), "n_undefined": int(t["share"].isna().sum())}

        # ---- point 1b (real alerts): SHAP value share against checker value share, lactate
        SC = split_contrib(tool, b)
        lt = t[t["evidence"] == "Lactate"]
        lcs = lt["case"].to_numpy()
        ss = shap_share(SC[lcs, LAC], SC[lcs, N_VARS + LAC])
        ok = np.isfinite(ss) & np.isfinite(lt["share"].to_numpy())
        d["lactate_shap_vs_checker"] = {
            "n": int(ok.sum()), "checker_share": q(lt["share"]), "shap_share": q(ss),
            "spearman": float(spearmanr(ss[ok], lt["share"].to_numpy()[ok]).statistic) if ok.sum() >= 10 else None,
            "median_abs_diff": float(np.median(np.abs(ss[ok] - lt["share"].to_numpy()[ok]))) if ok.sum() >= 10 else None,
            "checker_fail_shap_value_majority": float(((lt["status"].to_numpy() != "faithful") & (ss > 0.5))[ok].mean()) if ok.sum() >= 10 else None}

        # ---- point 1c: draws edit on a random measured lab that was not cited (baseline)
        cited = {(c, e) for c, e in zip(cs, jj)}
        lab_citing = np.unique(cs)
        picks = []
        for n in lab_citing:
            cand = [j for j in LAB_IDX if np.isfinite(eff.last[n, j]) and (n, j) not in cited]
            if cand:
                j = cand[rng.integers(len(cand))]
                picks.append(eff.d["missing"][n, j] <= -thr[n])
        meas = np.isfinite(eff.d["missing"][cs, jj])
        d["draws_edit_baseline"] = {"random_uncited_measured_lab_pass": float(np.mean(picks)) if len(picks) >= 10 else None,
                                    "n_random": int(len(picks)),
                                    "cited_measured_lab_pass": float(draw_ok[meas].mean()), "n_cited_measured": int(meas.sum())}

        # ---- point 2b: pH and bicarbonate set to normal, then lactate added
        if len(lt) >= 10:
            sub = b.take(lcs)
            X1 = sub.X.copy()
            for j in (PH, HCO3):
                s = eff.side[lcs, j]
                m = s != 0
                if m.any():
                    X1[m] = perturb_var(X1[m], j, s[m], "ablate", scope=eff.scope)
            r1 = tool.predict(sub.with_X(X1))
            r2 = tool.predict(sub.with_X(perturb_var(X1, LAC, eff.side[lcs, LAC], "ablate", scope=eff.scope)))
            added = (r2 - r1) <= -thr[lcs]
            acid = (eff.side[lcs, PH] != 0) | (eff.side[lcs, HCO3] != 0)
            d["lactate_after_ph_hco3"] = {"n": int(len(lt)), "plain_value_edit_pass": float((lt["status"] == "faithful").mean()),
                                          "added_lactate_effect_pass": float(added.mean()),
                                          "n_with_abnormal_ph_or_hco3": int(acid.sum()),
                                          "added_pass_when_ph_or_hco3_abnormal": float(added[acid].mean()) if acid.sum() >= 10 else None,
                                          "plain_pass_when_ph_or_hco3_abnormal": float((lt["status"].to_numpy() == "faithful")[acid].mean()) if acid.sum() >= 10 else None}

            # ---- point 2c: lactate set to values sampled from normal results in the same dataset
            v = h["Lactate"].dropna().to_numpy()
            pool = v[SPEC["Lactate"].abnormal_side(v) == 0]
            side = eff.side[lcs, LAC]
            reps = []
            for _ in range(5):
                Xs = sub.X.copy()
                col = Xs[:, :, LAC]
                keep = ~np.isnan(col) & (SPEC["Lactate"].abnormal_side(col) == side[:, None])
                col[keep] = np.broadcast_to(rng.choice(pool, len(lcs)).astype(np.float32)[:, None], col.shape)[keep]
                reps.append(float(((tool.predict(sub.with_X(Xs)) - eff.risk0[lcs]) <= -thr[lcs]).mean()))
            d["lactate_sampled_normal"] = {"pool_median": float(np.median(pool)), "pool_q25": float(np.quantile(pool, 0.25)),
                                           "pool_q75": float(np.quantile(pool, 0.75)), "pass_by_replicate": reps,
                                           "pass_mean": float(np.mean(reps))}
        res["datasets"][name] = d
        log(f"{name}: reproduces={same} lab citations={len(lab)}")
        del h, b, eff
    (OUT / "review3_alerts.json").write_text(json.dumps(clean(res), indent=1), encoding="utf-8")
    log("wrote outputs/study/review3_alerts.json")


# --------------------------------------------------------------------------------------------------- retrains
def retrains():
    tool, td = main_tool()
    sets = {}
    for name in CONFIRM_SETS:
        h, _, _ = load_set(name, CFG)
        _, b = alert_batch(name, h)
        sets[name] = b.take(np.sort(np.random.default_rng(CFG.seed).choice(len(b), min(len(b), 2000), replace=False)))
        del h
    labs = ["Lactate", "Bilirubin_total", "Creatinine"]
    rates = {n: {lb: [] for lb in labs + ["LVF"]} for n in sets}
    match = {n: [] for n in sets}
    for i in range(CFG.verify.n_retrain_models):
        seed = CFG.seed + 101 + i
        w = boot_weights(td.patient_train, seed)
        keep = w > 0
        bst = train_xgb_mode(td.F_train[keep], td.y_train[keep], td.F_val, td.y_val, "full", CFG.tool, seed, w[keep])
        m = XGBModeTool(bst, "full")
        m.threshold = tool.threshold
        for n, b in sets.items():
            sc = score_explanation(m.explain(b, K), compute_effects(m, b, CFG.verify, modes=("ablate", "missing")), K)
            cl = sc.claims(b.meta)
            a = M.alert_table(sc.cases.join(b.meta), cl)
            ref = pd.read_parquet(TAB / f"e4__xgb_full__{n}__categories.parquet")[f"r{i}"].to_numpy()
            match[n].append(bool(np.array_equal(a["lab_category"].to_numpy(), ref)))
            lc = cl[cl["evidence"].isin(labs) & cl["status"].isin(M.SCORED)]
            for lb in labs:
                g = lc[lc["evidence"] == lb]
                rates[n][lb].append(float((g["status"] == "faithful").mean()) if len(g) >= 10 else np.nan)
            cat = a["lab_category"].to_numpy()
            rates[n]["LVF"].append(float((cat == 1).sum() / max(1, (cat > 0).sum())))
        log(f"retrain {i + 1}")
    res = {"note": "EXPLORATORY, co-author review 27 Dec 2026. Value-faithful share of tested citations per lab over the 20 E4 retrains.",
           "datasets": {n: {"reproduces_e4_categories": all(match[n]),
                            **{lb: {"median": float(np.nanmedian(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
                                    "n_retrains_reported": int(np.isfinite(v).sum()), "n_above_50pct": int((v > 0.5).sum()),
                                    "per_retrain": [None if not np.isfinite(x) else float(x) for x in v]} if np.isfinite(v).any() else None
                               for lb, v in ((lb, np.array(x)) for lb, x in rates[n].items())}}
                        for n in sets}}
    (OUT / "review3_retrains.json").write_text(json.dumps(clean(res), indent=1), encoding="utf-8")
    log("wrote outputs/study/review3_retrains.json")


# ------------------------------------------------------------------------------------------------------ mixed
def mixed():
    tool, td = main_tool()
    wins = []
    for name in ("physionet_a_test", "physionet_b"):
        h, _, _ = load_set(name, CFG)
        _, b = alert_batch(name, h)
        wins.append(b.take(np.flatnonzero(~np.isnan(b.X[:, :, LAC]).all(1))))
        del h
    Wb = concat_batches(wins)
    LAST, N_OBS = STATS.index("last"), STATS.index("n_obs")
    FW = full_features(Wb)
    lac_last, lac_n = FW[:, LAC * len(STATS) + LAST], FW[:, LAC * len(STATS) + N_OBS]
    Ftr, Fva = td.F_train, td.F_val
    g_tr = np.nan_to_num(np.clip(Ftr[:, LAC * len(STATS) + LAST] - 2.0, 0, None))
    h_tr = np.log1p(Ftr[:, LAC * len(STATS) + N_OBS])
    eg, eh = g_tr[g_tr > 0].mean(), h_tr[h_tr > 0].mean()
    hr = np.nan_to_num((Ftr[:, CANON_VARS.index("HR") * len(STATS) + LAST] - 90) / 20)
    g_va = np.nan_to_num(np.clip(Fva[:, LAC * len(STATS) + LAST] - 2.0, 0, None))
    h_va = np.log1p(Fva[:, LAC * len(STATS) + N_OBS])
    hr_va = np.nan_to_num((Fva[:, CANON_VARS.index("HR") * len(STATS) + LAST] - 90) / 20)
    ref = json.loads((OUT / "revision.json").read_text(encoding="utf-8"))["mixed_control"]["results"]
    res = {"note": "EXPLORATORY, co-author review 27 Dec 2026. Known-mix control (revision.py design) with the SHAP value share added.",
           "results": {}}
    for r in (0.0, 0.25, 0.5, 0.75, 1.0):
        rng2 = np.random.default_rng(CFG.seed + int(r * 100))
        logit = -3.2 + 0.4 * hr + 2.5 * (r * g_tr / eg + (1 - r) * h_tr / eh)
        y_syn = (rng2.random(len(logit)) < 1 / (1 + np.exp(-logit))).astype(np.float32)
        lv = -3.2 + 0.4 * hr_va + 2.5 * (r * g_va / eg + (1 - r) * h_va / eh)
        y_va = (rng2.random(len(lv)) < 1 / (1 + np.exp(-lv))).astype(np.float32)
        tm = XGBModeTool(train_xgb_mode(Ftr, y_syn, Fva, y_va, "full", CFG.tool, CFG.seed), "full")
        eff = compute_effects(tm, Wb, CFG.verify, modes=("ablate", "missing"))
        cl = score_explanation(tm.explain(Wb, K), eff, K).claims(Wb.meta)
        lc = cl[(cl["evidence"] == "Lactate") & cl["status"].isin(M.SCORED)]
        cs = lc["case"].to_numpy()
        chk = value_share(eff.risk0[cs], lc["d_ablate"].to_numpy(), lc["d_missing"].to_numpy(), lc["thr"].to_numpy())
        SC = split_contrib(tm, Wb)
        shp = shap_share(SC[cs, LAC], SC[cs, N_VARS + LAC])
        gt = r * np.nan_to_num(np.clip(lac_last[cs] - 2, 0, None)) / eg
        ht = (1 - r) * np.log1p(lac_n[cs]) / eh
        true = np.where(gt + ht > 0, gt / np.where(gt + ht > 0, gt + ht, 1), np.nan)

        def cmp(est):
            ok = np.isfinite(est) & np.isfinite(true)
            sp = spearmanr(est[ok], true[ok]).statistic if ok.sum() > 20 and np.std(true[ok]) > 0 else None
            return {"n": int(ok.sum()), "median": float(np.median(est[ok])), "median_abs_error": float(np.median(np.abs(est[ok] - true[ok]))),
                    "spearman_with_true": None if sp is None else float(sp)}
        okb = np.isfinite(chk) & np.isfinite(shp)
        res["results"][str(r)] = {"n_lactate_citations": int(len(lc)), "reproduces_revision_n": int(len(lc)) == ref[str(r)]["n_lactate_citations"],
                                  "true_share_median": float(np.nanmedian(true)), "checker": cmp(chk), "shap": cmp(shp),
                                  "spearman_checker_vs_shap": float(spearmanr(chk[okb], shp[okb]).statistic) if okb.sum() > 20 else None}
        log(f"mix r={r}: {res['results'][str(r)]}")
    (OUT / "review3_mixed.json").write_text(json.dumps(clean(res), indent=1), encoding="utf-8")
    log("wrote outputs/study/review3_mixed.json")


# ------------------------------------------------------------------------------------------------------ mimic
CUT = 10    # PhysioNet-style record end: hours kept after the first positive hour (label_check.json)


def shorten(h):
    fp = h.loc[h["sepsis_label"] == 1].groupby("enc_id")["t"].min()
    f = h["enc_id"].map(fp).to_numpy(dtype=float)
    return h.loc[~(h["t"].to_numpy() > f + CUT - 1)].reset_index(drop=True)


def label_rates(h):
    """Hourly label rate by the status of the latest lactate / creatinine value in the 24-hour window."""
    out = {}
    for v in ("Lactate", "Creatinine"):
        last = h.groupby("enc_id", sort=False)[v].ffill(limit=CFG.tool.window_hours - 1).to_numpy()
        side = SPEC[v].abnormal_side(last)
        st = np.where(np.isnan(last), "not_measured", np.where(side != 0, "abnormal", "normal"))
        y = h["sepsis_label"].to_numpy()
        out[v] = {s_: {"hours": int((st == s_).sum()), "label_rate": float(y[st == s_].mean()) if (st == s_).sum() >= 10 else None}
                  for s_ in ("not_measured", "normal", "abnormal")}
    return out


def audit(tool, h, e, name):
    perf = P.performance(tool, h, e, CFG.tool.window_hours)
    cases, claims, b, _ = verify(tool, h, P.score_rows(tool, h, CFG.tool.window_hours), CFG, K)
    a = M.alert_table(cases, claims)
    lc = M.lab_claims(claims)
    meta = b.meta
    clus = (meta["hospital_id"] if name == "eicu" else meta["patient_id"]).to_numpy()
    li = a["lab_citing"].to_numpy(bool)
    lac = lc[lc["evidence"] == "Lactate"]
    fail = lac[lac["status"] != "faithful"]
    return {"auroc": perf["auroc"], "utility": perf["utility"], "sensitivity_encounter": perf["sensitivity_encounter"],
            "specificity_encounter": perf["specificity_encounter"], "n_alerts": int(len(a)), "n_lab_citing": int(li.sum()),
            "lvf": M.boot_rate(a.loc[li, "LVF_alert"].to_numpy(float), clus[li], B=2000, seed=CFG.seed),
            "lactate_share_of_tested_lab_citations": float(len(lac) / max(1, len(lc))),
            "lactate_value_faithful": M.boot_rate((lac["status"] == "faithful").to_numpy(float), clus[lac["case"].to_numpy()], B=2000, seed=CFG.seed) if len(lac) >= 10 else None,
            "lactate_failed_draws_edit_lowers": float((fail["d_missing"] <= -fail["thr"]).mean()) if len(fail) >= 10 else None,
            "per_lab_value_faithful": {lb: {"n": int(len(g)), "rate": float((g["status"] == "faithful").mean())}
                                       for lb, g in lc.groupby("evidence") if len(g) >= 10}}


def mimic(n_retrain=0):
    L, ctx = CFG.tool.window_hours, CFG.tool.use_context_features
    orig, _ = main_tool()
    res = {"note": "EXPLORATORY, co-author review 27 Dec 2026. XGBoost (frozen settings) trained on MIMIC-IV with septic records cut "
                   f"{CUT} h after the first positive hour; patients split 70/30; trained on 2008-2016, tested on 2017-2022.",
           "label_rates": {}, "datasets": {}}
    hA, _, _ = load_set("physionet_a_test", CFG)
    res["label_rates"]["physionet_a_test"] = label_rates(hA)
    del hA
    h, e, _ = load_set("mimic_iv", CFG)
    res["label_rates"]["mimic_iv_as_labeled"] = label_rates(h)
    h = shorten(h)
    res["label_rates"]["mimic_iv_shortened"] = label_rates(h)
    eras = sorted(pd.unique(h["era"].astype(str)))
    early, late = eras[:3], eras[3:]
    pats = np.random.default_rng(CFG.seed).permutation(np.array(sorted(h["patient_id"].unique())))
    test_p = set(pats[int(0.7 * len(pats)):])
    dev = pats[:int(0.7 * len(pats))]
    first = h.groupby("enc_id")[["era", "patient_id"]].first()
    early_enc = set(first.index[first["era"].astype(str).isin(early)])
    stays_per_p = first.loc[first.index.isin(early_enc)].groupby("patient_id").size()
    n_tr_target = int(json.loads((OUT / "run_info.json").read_text(encoding="utf-8"))["cohort"]["physionet_a_test"]["onset before hour 6 excluded"] / 0.15 * 0.70)
    tr_p, va_p, n = [], [], 0
    for p_ in dev:
        if p_ not in stays_per_p.index:
            continue
        if n < n_tr_target:
            tr_p.append(p_); n += int(stays_per_p[p_])
        elif len(va_p) < int(len(tr_p) * 0.15 / 0.70):
            va_p.append(p_)
        else:
            break
    part = {}
    for nm, ps in (("train", set(tr_p)), ("val", set(va_p))):
        hh = h[h["patient_id"].isin(ps) & h["enc_id"].isin(early_enc)].reset_index(drop=True)
        F = build_batch_chunked(hh, np.arange(len(hh)), L, lambda b: feature_matrix(b, ctx))
        part[nm] = (F, hh["sepsis_label"].to_numpy().astype(np.float32), hh)
    bst = train_xgb_mode(part["train"][0], part["train"][1], part["val"][0], part["val"][1], "full", CFG.tool, CFG.seed)
    tool = XGBModeTool(bst, "full")
    tool.threshold, _ = best_utility_threshold(part["val"][2], tool.predict_features(part["val"][0]))
    res["training"] = {"train_stays": int(part["train"][2]["enc_id"].nunique()), "train_hours": int(len(part["train"][1])),
                       "train_positive_hours": int(part["train"][1].sum()), "val_stays": int(part["val"][2]["enc_id"].nunique()),
                       "threshold": float(tool.threshold), "best_iteration": int(bst.best_iteration), "train_eras": early, "test_eras": late}
    log(f"MIMIC-trained model: {res['training']}")
    keep_tr = (part["train"][0], part["train"][1], pd.factorize(part["train"][2]["patient_id"])[0], part["val"][0], part["val"][1])
    del part
    ht = h[h["patient_id"].isin(test_p) & ~h["enc_id"].isin(early_enc)].reset_index(drop=True)
    et = e[e["enc_id"].isin(set(ht["enc_id"]))].reset_index(drop=True)
    del h
    sets = [("mimic_iv_later_eras", ht, et), ]
    for nm in ("physionet_b", "eicu"):
        hh, ee2, _ = load_set(nm, CFG)
        if nm == "eicu":
            res["label_rates"]["eicu_as_labeled"] = label_rates(hh)
            hh = shorten(hh)
            res["label_rates"]["eicu_shortened"] = label_rates(hh)
        else:
            res["label_rates"][nm] = label_rates(hh)
        sets.append((nm, hh, ee2))
    for nm, hh, ee2 in sets:
        d = audit(tool, hh, ee2, nm)
        d["original_model_auroc_same_rows"] = P.performance(orig, hh, ee2, L)["auroc"]
        d["n_stays"] = int(hh["enc_id"].nunique())
        res["datasets"][nm] = d
        log(f"{nm}: AUROC {d['auroc']:.3f} (original {d['original_model_auroc_same_rows']:.3f}) LVF {d['lvf']['rate']}")
    if n_retrain:
        Ftr, ytr, pat, Fva, yva = keep_tr
        al = {}
        for nm, hh, ee2 in sets:
            rows = P.first_alert_rows(tool, hh, CFG, P.score_rows(tool, hh, L))
            b = build_batch(hh, rows, L, META)
            al[nm] = b.take(np.sort(np.random.default_rng(CFG.seed).choice(len(b), min(len(b), 2000), replace=False)))
        out = {nm: {"auroc": [], "lvf": [], "lactate": []} for nm, _, _ in sets}
        def score(m, nm, hh):
            b = al[nm]
            cl = score_explanation(m.explain(b, K), compute_effects(m, b, CFG.verify, modes=("ablate", "missing")), K)
            a = M.alert_table(cl.cases.join(b.meta), cl.claims(b.meta)); c = cl.claims(b.meta)
            lc = c[(c["evidence"] == "Lactate") & c["status"].isin(M.SCORED)]
            return (float(a.loc[a["lab_citing"], "LVF_alert"].mean()), float((lc["status"] == "faithful").mean()) if len(lc) >= 10 else np.nan)
        ref = {nm: score(tool, nm, hh) for nm, hh, _ in sets}
        for i in range(n_retrain):
            seed = CFG.seed + 101 + i
            w = boot_weights(pat, seed); k_ = w > 0
            m = XGBModeTool(train_xgb_mode(Ftr[k_], ytr[k_], Fva, yva, "full", CFG.tool, seed, w[k_]), "full")
            m.threshold = tool.threshold
            for nm, hh, ee2 in sets:
                lv, lr = score(m, nm, hh)
                out[nm]["lvf"].append(lv); out[nm]["lactate"].append(lr)
                out[nm]["auroc"].append(float(P.performance(m, hh, ee2, L)["auroc"]))
            log(f"MIMIC retrain {i + 1}")
        res["retrains"] = {nm: {"n_alerts": int(len(al[nm])), "main_model_lvf_same_alerts": ref[nm][0], "main_model_lactate_same_alerts": ref[nm][1],
                                **{k: {"median": float(np.nanmedian(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "values": v}
                                   for k, v in d.items()},
                                "n_lactate_above_50pct": int((np.array(d["lactate"]) > 0.5).sum())} for nm, d in out.items()}
    (OUT / "review3_mimic.json").write_text(json.dumps(clean(res), indent=1), encoding="utf-8")
    log("wrote outputs/study/review3_mimic.json")


if __name__ == "__main__":
    for job in sys.argv[1:] or ["alerts", "retrains", "mixed"]:
        {"alerts": alerts, "retrains": retrains, "mixed": mixed, "mimic": mimic, "mimic_retrains": lambda: mimic(CFG.verify.n_retrain_models)}[job]()
