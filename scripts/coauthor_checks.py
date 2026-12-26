"""EXPLORATORY (after prereg-v1): numbers added in the December 2026 co-author review. Aggregates only.

    python scripts/coauthor_checks.py lactate    # deletion test, CIs and draws-edit direction for lactate; lab-mix-adjusted eras
    python scripts/coauthor_checks.py variables  # set A test vs MIMIC-IV 2008-2010: hours measured and median per variable
    python scripts/coauthor_checks.py retrains   # value-only model over the 20 E4 retrains, paired gain over the full model

Writes outputs/study/lactate_edits.json, var_compare.json and nomeas_retrains.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from glassbox.config import load_config
from glassbox.schema import CANON_VARS
from glassbox.study import metrics as M
from glassbox.study.run import CONFIRM_SETS, boot_weights, fit_tools, load_set, prepare, score_all, set_thresholds, verify
from glassbox.verify.effects import compute_effects
from glassbox.verify.faithfulness import score_explanation

CFG = load_config()
TAB = CFG.out_dir / "tables" / "study"
OUT = CFG.out_dir / "study"


def lactate() -> dict:
    out = {}
    for n in CONFIRM_SETS:
        c = pd.read_parquet(TAB / f"xgb_full__{n}__labclaims.parquet")
        a = pd.read_parquet(TAB / f"xgb_full__{n}__alerts.parquet")
        lac = c[c["evidence"] == "Lactate"]
        clus = (a["hospital_id"] if n == "eicu" else a["patient_id"]).to_numpy()[lac["case"].to_numpy()]
        fail = lac[lac["status"] != "faithful"]
        out[n] = {"value_faithful": M.boot_rate((lac["status"] == "faithful").to_numpy(float), clus, B=2000, seed=CFG.seed),
                  "deletion_test_accepts": float((lac["d_missing"] <= -lac["thr"]).mean()), "n_failed": int(len(fail)),
                  "failed_draws_edit_changes": float((fail["d_missing"].abs() >= fail["thr"]).mean()),
                  "failed_draws_edit_lowers": float((fail["d_missing"] <= -fail["thr"]).mean()),
                  "failed_draws_edit_raises": float((fail["d_missing"] >= fail["thr"]).mean())}
    w = json.loads((OUT / "revision.json").read_text(encoding="utf-8"))["fair"]["weights"]
    c = pd.read_parquet(TAB / "xgb_full__mimic_iv__labclaims.parquet")
    c = c[c["evidence"].isin(w)].assign(vf=lambda d: (d["status"] == "faithful").astype(float))
    out["mimic_eras_lab_mix_adjusted"] = {}
    for era, g in c.groupby("era"):
        per = g.groupby("evidence")["vf"].agg(["mean", "size"])
        if all(lb in per.index and per.loc[lb, "size"] >= 10 for lb in w):
            out["mimic_eras_lab_mix_adjusted"][str(era)] = float(sum(w[lb] * per.loc[lb, "mean"] for lb in w))
    return out


def variables() -> dict:
    def summ(h):
        d = {"n_stays": int(h["enc_id"].nunique()), "n_hours": int(len(h)), "pos_hour_share": float(h["sepsis_label"].mean())}
        for v in CANON_VARS:
            x = h[v].to_numpy(float)
            ok = ~np.isnan(x)
            d[v] = {"measured": float(ok.mean()), "median": float(np.median(x[ok])) if ok.sum() >= 10 else None}
        return d
    h, _, _ = load_set("physionet_a_test", CFG)
    out = {"A_test": summ(h)}
    h, _, _ = load_set("mimic_iv", CFG)
    out["MIMIC_2008_2010"] = summ(h[h["era"].astype(str).str.startswith("2008")])
    out["MIMIC_all"] = summ(h)
    return out


def retrains() -> dict:
    k, A = CFG.verify.k_claims, "physionet_a_test"
    tr = prepare(CFG)
    tools, info = fit_tools(tr, CFG, CFG.seed, ["xgb_nomeas"])
    set_thresholds(tools, tr, info)
    base = tools["xgb_nomeas"]
    h, _, _ = load_set(A, CFG)
    _, _, b, _ = verify(base, h, score_all({"n": base}, h, CFG.tool.window_hours)["n"], CFG, k)
    b = b.take(np.sort(np.random.default_rng(CFG.seed).choice(len(b), min(len(b), 2000), replace=False)))
    nom = []
    for i in range(CFG.verify.n_retrain_models):
        seed = CFG.seed + 101 + i
        m = fit_tools(tr, CFG, seed, ["xgb_nomeas"], weight=boot_weights(tr.pat, seed))[0]["xgb_nomeas"]
        m.threshold = base.threshold
        sc = score_explanation(m.explain(b, k), compute_effects(m, b, CFG.verify, modes=("ablate", "missing")), k)
        cat = M.alert_table(sc.cases.join(b.meta), sc.claims(b.meta))["lab_category"].to_numpy()
        nom.append(float((cat == 1).sum() / max(1, (cat > 0).sum())))
    C = pd.read_parquet(TAB / f"e4__xgb_full__{A}__categories.parquet")
    R = C[[f"r{i}" for i in range(len(nom))]].to_numpy()
    full = [float((R[:, i] == 1).sum() / max(1, (R[:, i] > 0).sum())) for i in range(len(nom))]
    g = np.array(nom) - np.array(full)
    return {"value_only_rates": nom, "full_rates": full, "gain_mean": float(g.mean()), "gain_min": float(g.min()),
            "gain_max": float(g.max()), "value_only_min": min(nom), "value_only_max": max(nom)}


if __name__ == "__main__":
    jobs = {"lactate": (lactate, "lactate_edits.json"), "variables": (variables, "var_compare.json"), "retrains": (retrains, "nomeas_retrains.json")}
    for name in sys.argv[1:] or jobs:
        fn, fname = jobs[name]
        (OUT / fname).write_text(json.dumps(fn(), indent=1), encoding="utf-8")
        print("wrote", OUT / fname)
