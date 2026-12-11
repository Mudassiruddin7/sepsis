"""Exploratory checks requested by the co-author (December 2026, after prereg-v1). Aggregates only.

1. How hourly labels end in each dataset: septic-hour versus septic-stay rates, hours labeled positive per septic stay,
   and hours from the first positive label to the end of the record.
2. Sensitivity: MIMIC-IV and eICU septic records cut the way PhysioNet records end (at the PhysioNet median number of
   hours after the first positive label); AUROC, utility, encounter sensitivity and lab-value faithful alerts recomputed.
3. AUROC of the 20 E4 bootstrap retrains of xgb_full on every dataset (same seeds and weights as study/run.py).
4. Lactate share of tested lab citations (denominator check).

    python -m glassbox.study.label_check     -> outputs/study/label_check.json
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .. import pipeline as P
from ..evaluate.metrics import discrimination
from ..frozen import load_frozen_config
from .run import CONFIRM_SETS, boot_weights, fit_tools, load_set, prepare, score_all, set_thresholds


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def q(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "q25": float(np.quantile(x, 0.25)), "q75": float(np.quantile(x, 0.75)),
            "mean": float(np.mean(x)), "n": int(len(x))}


def label_shape(h: pd.DataFrame, e: pd.DataFrame) -> tuple[dict, pd.Series]:
    sep = e.set_index("enc_id")["sepsis"].astype(bool)
    g = h.groupby("enc_id", sort=False)
    last_t = g["t"].max()
    n_rows = g.size()
    pos = h[h["sepsis_label"] == 1].groupby("enc_id")["t"]
    first_pos = pos.min()
    n_pos = pos.size()
    se = sep[sep].index.intersection(first_pos.index)
    after = (last_t.reindex(se) - first_pos.reindex(se) + 1)
    out = {
        "stays": int(len(e)), "septic_stays": int(sep.sum()), "septic_stay_rate": float(sep.mean()),
        "hours": int(len(h)), "positive_hours": int(h["sepsis_label"].sum()), "positive_hour_rate": float(h["sepsis_label"].mean()),
        "ratio_hour_to_stay_rate": float(h["sepsis_label"].mean() / sep.mean()),
        "positive_hours_per_septic_stay": q(n_pos.reindex(se)),
        "hours_from_first_positive_to_record_end": q(after),
        "record_hours_septic": q(n_rows.reindex(sep[sep].index)), "record_hours_nonseptic": q(n_rows.reindex(sep[~sep].index)),
        "septic_with_no_positive_row": int(sep.sum() - len(se)),
    }
    return out, first_pos


def main():
    cfg = load_frozen_config()
    L = cfg.tool.window_hours
    tab = cfg.out_dir / "tables" / "study"
    ref = json.loads((cfg.out_dir / "study" / "run_info.json").read_text(encoding="utf-8"))["accuracy"]
    log("training the main model and the 20 E4 retrains (frozen protocol)")
    tr = prepare(cfg)
    tools, info = fit_tools(tr, cfg, cfg.seed, ["xgb_full"])
    set_thresholds(tools, tr, info)
    main_tool = tools["xgb_full"]
    retr = {}
    for i in range(cfg.verify.n_retrain_models):
        seed = cfg.seed + 101 + i
        mt, _ = fit_tools(tr, cfg, seed, ["xgb_full"], weight=boot_weights(tr.pat, seed))
        retr[f"r{i}"] = mt["xgb_full"]
    log(f"trained {len(retr)} retrains")
    res = {"note": "EXPLORATORY, requested in co-author review after prereg-v1. Aggregates only.", "datasets": {}}
    cut = None
    pn_after = []
    for name in CONFIRM_SETS:
        t0 = time.time()
        h, e, _ = load_set(name, cfg)
        shape, first_pos = label_shape(h, e)
        risks = score_all({"main": main_tool, **retr}, h, L)
        perf = P.performance(main_tool, h, e, L, risks["main"])
        assert abs(perf["auroc"] - ref[name]["xgb_full"]["auroc"]) < 1e-6, (name, perf["auroc"], ref[name]["xgb_full"]["auroc"])
        y = h["sepsis_label"].to_numpy()
        au = np.array([discrimination(y, risks[k])["auroc"] for k in retr])
        d = {"labels": shape, "main": perf,
             "retrain_auroc": {"min": float(au.min()), "max": float(au.max()), "mean": float(au.mean()), "sd": float(au.std(ddof=1))}}
        if name.startswith("physionet"):
            sep = e.set_index("enc_id")["sepsis"].astype(bool)
            se = sep[sep].index.intersection(first_pos.index)
            last_t = h.groupby("enc_id")["t"].max()
            pn_after.append((last_t.reindex(se) - first_pos.reindex(se) + 1).to_numpy())
        else:
            if cut is None:
                cut = int(round(float(np.median(np.concatenate(pn_after)))))
                res["physionet_cut_hours_after_first_positive"] = cut
            fp = h["enc_id"].map(first_pos).to_numpy(dtype=float)       # NaN for stays never labeled positive
            keep = ~(h["t"].to_numpy() > fp + cut - 1)                    # septic rows beyond the PhysioNet-style end dropped
            hk = h.loc[keep].reset_index(drop=True)
            pk = P.performance(main_tool, hk, e, L, risks["main"][keep])
            a = pd.read_parquet(tab / f"xgb_full__{name}__alerts.parquet")
            afp = a["enc_id"].map(first_pos).to_numpy(dtype=float)
            ak = a[~(a["t"].to_numpy() > afp + cut - 1)]
            lc_all, lc_k = a[a["lab_citing"].astype(bool)], ak[ak["lab_citing"].astype(bool)]
            d["truncated_like_physionet"] = {
                "hours_kept": int(keep.sum()), "hours_dropped": int((~keep).sum()), "positive_hour_rate": float(hk["sepsis_label"].mean()),
                "auroc": pk["auroc"], "utility": pk["utility"], "sensitivity_encounter": pk["sensitivity_encounter"],
                "specificity_encounter": pk["specificity_encounter"],
                "lab_citing_alerts": int(len(lc_k)), "lvf_rate": float(lc_k["LVF_alert"].mean()),
                "lvf_rate_all_alerts": float(lc_all["LVF_alert"].mean()),
                "retrain_auroc_truncated": None}
            ak2 = np.array([discrimination(hk["sepsis_label"].to_numpy(), risks[k][keep])["auroc"] for k in retr])
            d["truncated_like_physionet"]["retrain_auroc_truncated"] = {"min": float(ak2.min()), "max": float(ak2.max())}
        c = pd.read_parquet(tab / f"xgb_full__{name}__labclaims.parquet")
        d["lactate_share_of_tested_lab_citations"] = {"lactate": int((c["evidence"] == "Lactate").sum()), "tested": int(len(c)),
                                                      "share": float((c["evidence"] == "Lactate").mean())}
        res["datasets"][name] = d
        log(f"{name}: done ({time.time() - t0:.0f}s) auroc {perf['auroc']:.4f}; retrains {au.min():.3f}-{au.max():.3f}")
        del h, e, risks
    (cfg.out_dir / "study" / "label_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log("wrote outputs/study/label_check.json")


if __name__ == "__main__":
    main()
