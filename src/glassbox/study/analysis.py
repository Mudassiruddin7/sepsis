"""Phase 4: pre-registered analysis (preregistration.yaml 'primary_hypothesis', 'secondary_hypotheses', 'sensitivity',
'descriptive_not_tested'). Reads the row-level study tables locally; writes AGGREGATES ONLY (cells with n < 10 suppressed).

    python -m glassbox.study.analysis [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..experiments import clean
from . import metrics as M

MIN = 10
ERA_ORDER = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"]
LABEL = {"physionet_a_test": "PhysioNet A test (internal)", "physionet_a_val": "PhysioNet A validation (dry run)",
         "physionet_b": "PhysioNet B (new hospital)", "mimic_iv": "MIMIC-IV (same hospital, later eras)",
         "mimic_iv_demo": "MIMIC-IV demo (dry run)", "eicu": "eICU (new hospitals; proxy labels)", "eicu_demo": "eICU demo (dry run)"}


def _clusters(a: pd.DataFrame, ds: str) -> np.ndarray:
    return a["hospital_id"].to_numpy() if ds.startswith("eicu") else a["patient_id"].to_numpy()


def _load(tab: Path, tool: str, ds: str, kind: str = "alerts") -> pd.DataFrame | None:
    p = tab / f"{tool}__{ds}__{kind}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _rate(a, col, ds, B, seed):
    r = M.boot_rate(a[col].to_numpy(float), _clusters(a, ds), B, seed)
    if r["n"] < MIN:
        return {"n": r["n"], "rate": None, "ci": [None, None], "suppressed": True}
    return r


def _logit_slope(x: np.ndarray, y: np.ndarray) -> float:
    X = np.c_[np.ones_like(x), x]
    b = np.zeros(2)
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p) + 1e-9
        step = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return float(b[1])


def _slope_boot(x, y, clusters, B, seed) -> dict:
    est = _logit_slope(x, y)
    codes, uniq = pd.factorize(clusters)
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    reps = np.empty(B)
    for b in range(B):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        reps[b] = _logit_slope(x[idx], y[idx])
    return {"slope_log_odds_per_era": est, "ci": [float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))],
            "p": float(min(1.0, 2 * min((reps <= 0).mean(), (reps >= 0).mean()))), "n": int(len(y))}


def _mixed(a: pd.DataFrame) -> dict:
    import statsmodels.api as sm
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = a[a["lab_citing"]][["LVF_alert", "hospital_id"]].rename(columns={"LVF_alert": "y", "hospital_id": "hosp"})
    out = {"n_alerts": int(len(d)), "n_hospitals": int(d["hosp"].nunique())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = BinomialBayesMixedGLM.from_formula("y ~ 1", {"hosp": "0 + C(hosp)"}, d).fit_vb()
        mu, sd = float(m.fe_mean[0]), float(m.fe_sd[0])
        out["mixed_vb"] = {"intercept_logit": mu, "rate_typical_hospital": float(1 / (1 + np.exp(-mu))),
                           "rate_interval95": [float(1 / (1 + np.exp(-(mu - 1.96 * sd)))), float(1 / (1 + np.exp(-(mu + 1.96 * sd))))],
                           "hospital_sd_logit": float(np.exp(m.vcp_mean[0]))}
        g = sm.GEE.from_formula("y ~ 1", groups="hosp", data=d, family=sm.families.Binomial(),
                                cov_struct=sm.cov_struct.Exchangeable()).fit()
        lo, hi = g.conf_int().iloc[0]
        out["gee_exchangeable"] = {"rate": float(1 / (1 + np.exp(-g.params.iloc[0]))),
                                   "ci": [float(1 / (1 + np.exp(-lo))), float(1 / (1 + np.exp(-hi)))],
                                   "within_hospital_correlation": float(g.cov_struct.dep_params)}
    return out


def analyse(dry: bool = False, B: int = 2000) -> dict:
    cfg = load_config()
    seed = cfg.seed
    sd = cfg.out_dir / ("study_dryrun" if dry else "study")
    tab = cfg.out_dir / "tables" / ("study_dryrun" if dry else "study")
    info = json.loads((sd / "run_info.json").read_text(encoding="utf-8"))
    sets = list(info["cohort"])
    A = sets[0]
    B_ = "physionet_b" if "physionet_b" in sets else None
    MI = next((s for s in sets if s.startswith("mimic")), None)
    EI = next((s for s in sets if s.startswith("eicu")), None)
    tools = ["xgb_full", "xgb_nomeas", "xgb_measonly", "lr_coef", "gru_ig", "sirs", "organ_rule"]
    al = {(t, d): _load(tab, t, d) for t in tools for d in sets}
    out: dict = {"mode": info["mode"], "B": B, "seed": seed, "datasets": {d: LABEL.get(d, d) for d in sets}}
    tdir = sd / "tables"
    tdir.mkdir(exist_ok=True)

    # ---- E1/E2/E3 headline table: faithfulness next to accuracy ----------------------------------------
    rows = []
    for t in tools:
        for d in sets:
            a = al[(t, d)]
            acc = info["accuracy"].get(d, {}).get(t, {})
            if a is None:
                continue
            lvf = _rate(a[a["lab_citing"]], "LVF_alert", d, B, seed)
            t1 = _rate(a[a["top1_scored"]], "top1_verified", d, B, seed)
            rows.append({"tool": t, "dataset": LABEL.get(d, d), "n_alerts": len(a), "n_lab_citing": int(a["lab_citing"].sum()),
                         "lvf_rate": lvf["rate"], "lvf_ci_lo": lvf["ci"][0], "lvf_ci_hi": lvf["ci"][1],
                         "top1_rate": t1["rate"], "top1_ci_lo": t1["ci"][0], "top1_ci_hi": t1["ci"][1],
                         "auroc": acc.get("auroc"), "auprc": acc.get("auprc"), "norm_utility": acc.get("utility"),
                         "enc_sensitivity": acc.get("sensitivity_encounter"), "enc_specificity": acc.get("specificity_encounter")})
    e1 = pd.DataFrame(rows)
    e1.to_csv(tdir / "E1_by_dataset.csv", index=False)
    out["E1_table"] = rows

    def lvf(t, d, sub=None):
        a = al[(t, d)]
        a = a[a["lab_citing"]] if sub is None else a[a["lab_citing"] & sub(a)]
        return a["LVF_alert"].to_numpy(float), _clusters(a, d)

    def top1(t, d):
        a = al[(t, d)]
        a = a[a["top1_scored"]]
        return a["top1_verified"].to_numpy(float), _clusters(a, d)

    # ---- H1 (primary) and S2 ------------------------------------------------------------------------------
    h1 = {}
    for ext in (B_, EI):
        if ext and al[("xgb_full", ext)] is not None:
            h1[ext] = M.boot_diff(*lvf("xgb_full", ext), *lvf("xgb_full", A), B=B, seed=seed)
    sup = len(h1) == 2 and all(v["ci"][1] is not None and v["ci"][1] < 0 for v in h1.values())
    out["H1"] = {"contrasts_external_minus_A": h1, "supported": bool(sup),
                 "rule": "supported only if both upper 95% CI bounds < 0 (intersection-union)"}
    out["S2_top1"] = {ext: M.boot_diff(*top1("xgb_full", ext), *top1("xgb_full", A), B=B, seed=seed)
                      for ext in (B_, EI) if ext and al[("xgb_full", ext)] is not None}

    # ---- per-lab value-faithful and measurement-driven shares ----------------------------------------
    ev = []
    for t in ("xgb_full", "xgb_nomeas", "lr_coef", "gru_ig"):
        for d in sets:
            lc = _load(tab, t, d, "labclaims")
            if lc is None:
                continue
            for lab, g in lc.groupby("evidence"):
                n = len(g)
                nv = int((g["lab_class"] == "value_faithful").sum())
                fail = g[g["lab_class"] != "value_faithful"]
                ev.append({"tool": t, "dataset": LABEL.get(d, d), "lab": lab, "n_scored_claims": n if n >= MIN else None,
                           "value_faithful_rate": nv / n if n >= MIN else None,
                           "measurement_driven_share_of_failed": float((fail["lab_class"] == "measurement_driven").mean()) if len(fail) >= MIN else None})
    pd.DataFrame(ev).to_csv(tdir / "E1_by_evidence.csv", index=False)
    out["by_lab"] = ev

    # ---- MIMIC-IV: same hospital, later eras (H2, S3) --------------------------------------------------
    holm_p = {}
    if MI and al[("xgb_full", MI)] is not None:
        a = al[("xgb_full", MI)]
        a = a[a["lab_citing"]]
        era_rows = []
        for i, era in enumerate(ERA_ORDER):
            g = a[a["era"] == era]
            r = _rate(g, "LVF_alert", MI, B, seed) if len(g) else {"n": 0, "rate": None, "ci": [None, None]}
            accr = info.get("accuracy_by_era", {}).get(MI, {}).get(era, {}).get("xgb_full", {})
            era_rows.append({"era": era, "n_lab_citing": r["n"] if r["n"] >= MIN else None, "lvf_rate": r["rate"],
                             "ci_lo": r["ci"][0], "ci_hi": r["ci"][1], "auroc": accr.get("auroc")})
        pd.DataFrame(era_rows).to_csv(tdir / "E1_mimic_same_hospital_eras.csv", index=False)
        out["mimic_eras"] = era_rows
        x = a["era"].map({e: i for i, e in enumerate(ERA_ORDER)})
        ok = x.notna().to_numpy()
        if ok.sum() >= MIN and len(np.unique(x[ok])) > 1:
            out["H2"] = _slope_boot(x[ok].to_numpy(float), a["LVF_alert"].to_numpy(float)[ok], a["patient_id"].to_numpy()[ok], B, seed)
            holm_p["H2"] = out["H2"]["p"]
        late = lvf("xgb_full", MI, lambda z: z["era"] == "2020 - 2022")
        if len(late[0]) >= MIN:
            out["S3_mimic_2020_2022_minus_A"] = M.boot_diff(*late, *lvf("xgb_full", A), B=B, seed=seed)

    # ---- eICU hospitals --------------------------------------------------------------------------------
    if EI and al[("xgb_full", EI)] is not None:
        a = al[("xgb_full", EI)]
        per = a[a["lab_citing"]].groupby("hospital_id")["LVF_alert"].agg(["size", "mean"])
        big = per[per["size"] >= MIN]
        out["eicu_hospitals"] = {"n_hospitals_with_lab_citing_alerts": int(len(per)), "n_hospitals_ge10": int(len(big)),
                                 "rate_quantiles_ge10": {q: float(big["mean"].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(big) else None}
        big.rename(columns={"size": "n_lab_citing", "mean": "lvf_rate"}).reset_index(drop=True).to_csv(tdir / "E1_eicu_hospitals_ge10.csv", index=False)
        try:
            out["eicu_models"] = _mixed(a)
        except Exception as ex:   # report the failure, never the data
            out["eicu_models"] = {"status": f"failed: {type(ex).__name__}"}

    # ---- H3, H4 (mechanism) ----------------------------------------------------------------------------
    if al[("xgb_nomeas", A)] is not None:
        out["H3"] = M.boot_diff(*lvf("xgb_nomeas", A), *lvf("xgb_full", A), B=B, seed=seed)
        holm_p["H3"] = out["H3"]["p"]
    if EI and al[("xgb_nomeas", EI)] is not None:
        out["H4"] = M.did_boot({"f_ext": lvf("xgb_full", EI), "f_int": lvf("xgb_full", A),
                                "n_ext": lvf("xgb_nomeas", EI), "n_int": lvf("xgb_nomeas", A)}, B=B, seed=seed)
        holm_p["H4"] = out["H4"]["p"]

    # ---- H5 (robustness: retrain agreement) -------------------------------------------------------------
    pa, pe = tab / f"e4__xgb_full__{A}__categories.parquet", tab / f"e4__xgb_full__{EI}__categories.parquet" if EI else None
    if pe is not None and pa.exists() and pe.exists():
        ca, ce = pd.read_parquet(pa), pd.read_parquet(pe)
        rc = [c for c in ca.columns if c.startswith("r")]
        ka, ra = M.kappa_boot(ca[rc].to_numpy(), ca["patient_id"].to_numpy(), 3, B=500, seed=seed)
        ke, re_ = M.kappa_boot(ce[rc].to_numpy(), ce["hospital_id"].to_numpy(), 3, B=500, seed=seed + 1)
        d = re_ - ra
        out["H5"] = {"kappa_A": ka, "kappa_eicu": ke, "diff": ke - ka, "ci": [float(np.nanquantile(d, 0.025)), float(np.nanquantile(d, 0.975))],
                     "p": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), "B": 500}
        holm_p["H5"] = out["H5"]["p"]
    out["holm"] = {"raw_p": holm_p, "adjusted_p": M.holm(holm_p) if holm_p else {},
                   "direction_ok": {"H2": (out.get("H2", {}).get("slope_log_odds_per_era") or 0) < 0,
                                    "H3": (out.get("H3", {}).get("diff") or 0) > 0,
                                    "H4": (out.get("H4", {}).get("did") or 0) < 0,
                                    "H5": (out.get("H5", {}).get("diff") or 0) < 0}}
    out["holm"]["supported"] = {h: bool(out["holm"]["adjusted_p"].get(h, 1) < 0.05 and out["holm"]["direction_ok"][h]) for h in holm_p}

    # ---- correct vs false alerts (faithful is not correct), primary labels and S1 --------------------------
    tf = []
    for t in ("xgb_full", "xgb_nomeas"):
        for d in sets:
            a = al[(t, d)]
            if a is None:
                continue
            for lab_col, rule in (("sepsis_label", "primary"), ("sepsis_label_v1", "S1_v1")):
                if lab_col not in a:
                    continue
                for v, nm in ((1, "true_alert"), (0, "false_or_early_alert")):
                    g = a[a["lab_citing"] & (a[lab_col] == v)]
                    tf.append({"tool": t, "dataset": LABEL.get(d, d), "labels": rule, "alerts": nm,
                               "n": len(g) if len(g) >= MIN else None, "lvf_rate": float(g["LVF_alert"].mean()) if len(g) >= MIN else None})
    pd.DataFrame(tf).to_csv(tdir / "correct_vs_false_alerts.csv", index=False)
    out["correct_vs_false"] = tf

    # ---- diagnosticity control ---------------------------------------------------------------------------
    dg = {}
    for d in sets:
        mo, nm = _load(tab, "xgb_measonly", d, "labclaims"), _load(tab, "xgb_nomeas", d, "labclaims")
        if mo is None or nm is None or len(mo) < MIN or len(nm) < MIN:
            continue
        s_mo = float((mo["lab_class"] == "measurement_driven").mean())
        s_nm = float((nm["lab_class"] == "value_faithful").mean())
        dg[d] = {"measonly_classified_measurement_driven": s_mo, "nomeas_classified_value_faithful": s_nm,
                 "diagnosticity_balanced": (s_mo + s_nm) / 2, "chance": 0.5, "n_claims": [int(len(mo)), int(len(nm))]}
    out["diagnosticity"] = dg

    # ---- carried over from the run: accuracy cost, S1 accuracy, E4, controls, S4 ---------------------------
    for k in ("accuracy_cost_nomeas", "accuracy_S1", "cohort", "cohort_S1", "e4", "controls", "threshold_curve", "train"):
        out[k] = info.get(k)
    out = clean(out)
    (sd / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"analysis written: {sd / 'analysis.json'} and {tdir}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    analyse(dry=a.dry_run, B=a.B)
