"""Pre-registered experiments E1-E4 (preregistration.yaml).

    python -m glassbox.study.run --dry-run      # PhysioNet A validation patients + the two demos; prints counts/timings only
    python -m glassbox.study.run                # confirmatory: refuses to start unless preregistration.yaml matches its lock

Row-level outputs (per alert, per claim) -> outputs/tables/study/ (git-ignored, never printed).
Aggregates -> outputs/study/run_info.json.  Analysis (Phase 4) is glassbox.study.analysis.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import pipeline as P
from ..config import load_config
from ..data.eicu import load_eicu
from ..data.mimic_iv import load_mimic_iv
from ..data.registry import load_cached
from ..evaluate.metrics import best_utility_threshold, discrimination
from ..experiments import clean
from ..tools.rules import SepsisOrganRule, SIRSTool
from ..verify.controls import explanation_source_contrast, known_answer_controls
from ..verify.effects import compute_effects
from ..verify.faithfulness import score_explanation
from ..verify.robustness import dose_response
from ..windows import CaseBatch, build_batch, check_hourly, concat_batches
from . import metrics as M
from .cohort import apply_cohort, select_labels
from .tools import (GRUTool, LRTool, XGBModeTool, full_features, train_gru, train_lr, train_xgb_mode)

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "preregistration.yaml"
LOCK = ROOT / "configs" / "prereg.lock.json"
META_COLS = ["enc_id", "patient_id", "dataset", "hospital_id", "t", "sepsis_label", "sepsis_label_v1", "era"]
CONFIRM_SETS = ["physionet_a_test", "physionet_b", "mimic_iv", "eicu"]
DRY_SETS = ["physionet_a_val", "mimic_iv_demo", "eicu_demo"]
E4_TOOLS = ["xgb_full", "lr_coef", "gru_ig"]
THR_SCALES = {"0.0125": 0.25, "0.025": 0.5, "0.05": 1.0, "0.10": 2.0, "0.20": 4.0}


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def prereg_lock_ok() -> tuple[bool, str]:
    if not LOCK.exists():
        return False, "configs/prereg.lock.json missing: preregistration not frozen"
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    h = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    return (h == lock.get("sha256")), f"preregistration sha256 {h[:12]} vs lock {lock.get('sha256', '')[:12]}"


# ------------------------------------------------------------------------------------------------- data
def load_set(name: str, cfg, rule: str = "primary"):
    """(hourly, enc, cohort steps) after label selection and the cohort rules."""
    if name in ("physionet_a_test", "physionet_a_val"):
        h, e = load_cached("physionet_a", cfg)
        part = "test" if name.endswith("test") else "val"
        h, e = P._subset(h, e, P.split_physionet_a(e, cfg)[part])
        key = "physionet_a"
    elif name == "mimic_iv_demo":
        h, e = load_mimic_iv(cfg.path("mimic_iv_demo"), cfg.sepsis3)
        key = "mimic_iv"
    elif name == "eicu_demo":
        h, e = load_eicu(cfg.path("eicu_demo"), cfg.sepsis3)
        key = "eicu"
    else:
        h, e = load_cached(name, cfg)
        key = name
    h, e = select_labels(h, e, key, rule)
    h, e, steps = apply_cohort(h, e, key)
    h = h.assign(era=h["enc_id"].map(e.set_index("enc_id")["era"]) if "era" in e else "NA")
    check_hourly(h)
    return h, e, steps


# ------------------------------------------------------------------------------------------------ tools
@dc.dataclass
class Train:
    F_tr: np.ndarray
    y_tr: np.ndarray
    pat: np.ndarray
    F_va: np.ndarray
    y_va: np.ndarray
    meta_va: pd.DataFrame
    X_tr: np.ndarray
    S_tr: np.ndarray
    X_va: np.ndarray
    S_va: np.ndarray


def prepare(cfg) -> Train:
    td = P.prepare_training(cfg)
    hA, eA = load_cached("physionet_a", cfg)
    sp = P.split_physionet_a(eA, cfg)
    raw = {}
    for part in ("train", "val"):
        h, _ = P._subset(hA, eA, sp[part])
        b = build_batch(h, np.arange(len(h)), cfg.tool.window_hours)
        raw[part] = (b.X, b.S)
    return Train(td.F_train, td.y_train, td.patient_train, td.F_val, td.y_val, td.meta_val, *raw["train"], *raw["val"])


def boot_weights(pat: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(pat.max()) + 1
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float32)[pat]


def fit_tools(tr: Train, cfg, seed: int, which, weight=None, gru_epochs: int = 6) -> tuple[dict, dict]:
    tools, info = {}, {}
    keep = slice(None) if weight is None else (weight > 0)
    w = None if weight is None else weight[keep]
    F, y = tr.F_tr[keep], tr.y_tr[keep]
    for mode in ("full", "nomeas", "measonly"):
        if f"xgb_{mode}" in which:
            t0 = time.time()
            bst = train_xgb_mode(F, y, tr.F_va, tr.y_va, mode, cfg.tool, seed, w)
            tools[f"xgb_{mode}"] = XGBModeTool(bst, mode)
            info[f"xgb_{mode}"] = {"best_iteration": int(bst.best_iteration), "fit_s": round(time.time() - t0, 1)}
    if "lr_coef" in which:
        t0 = time.time()
        tools["lr_coef"] = LRTool(**train_lr(F, y, cfg.tool.window_hours, seed, w))
        info["lr_coef"] = {"fit_s": round(time.time() - t0, 1)}
    if "gru_ig" in which:
        t0 = time.time()
        net, mu, sd, smu, ssd, ep = train_gru(tr.X_tr[keep], tr.S_tr[keep], y, tr.X_va, tr.S_va, tr.y_va, seed, w, epochs=gru_epochs)
        tools["gru_ig"] = GRUTool(net, mu, sd, smu, ssd)
        info["gru_ig"] = {"best_epoch": ep, "fit_s": round(time.time() - t0, 1)}
    return tools, info


def set_thresholds(tools: dict, tr: Train, info: dict) -> None:
    for n, t in tools.items():
        if hasattr(t, "predict_features"):
            r = t.predict_features(tr.F_va)
        else:
            r = t.predict(CaseBatch(tr.X_va, tr.S_va, tr.meta_va))
        thr, u = best_utility_threshold(tr.meta_va, r)
        t.threshold = float(thr)
        info.setdefault(n, {}).update({"threshold": float(thr), "val_norm_utility": float(u)})


# ------------------------------------------------------------------------------------------- scoring
def score_all(tools: dict, h: pd.DataFrame, L: int, chunk: int = 60_000) -> dict:
    out = {n: [] for n in tools}
    rows = np.arange(len(h))
    for s in range(0, len(rows), chunk):
        b = build_batch(h, rows[s:s + chunk], L)
        F = full_features(b)
        for n, t in tools.items():
            out[n].append(t.predict_features(F) if hasattr(t, "predict_features") else t.predict(b))
    return {n: np.concatenate(v) if v else np.zeros(0, np.float32) for n, v in out.items()}


def accuracy(tool, h, e, risk, L) -> dict:
    return P.performance(tool, h, e, L, risk)


def verify(tool, h: pd.DataFrame, risk: np.ndarray, cfg, k: int, rows=None, modes=("ablate", "worsen", "missing"),
           scales: dict | None = None):
    rows = P.first_alert_rows(tool, h, cfg, risk) if rows is None else rows
    if len(rows) == 0:
        return None, None, None, {}
    b = build_batch(h, rows, cfg.tool.window_hours, [c for c in META_COLS if c in h.columns])
    eff = compute_effects(tool, b, cfg.verify, modes=modes)
    ex = tool.explain(b, k)
    sc = score_explanation(ex, eff, k)
    claims = sc.claims(b.meta)
    cases = sc.cases.join(b.meta)
    extra = {}
    for lab, s in (scales or {}).items():
        sc2 = score_explanation(ex, eff, k, thr_scale=s)
        a2 = M.alert_table(sc2.cases.join(b.meta), sc2.claims(b.meta))
        extra[lab] = {"lvf_rate": float(a2["LVF_alert"].mean()) if a2["lab_citing"].any() else None,
                      "n_lab_citing": int(a2["lab_citing"].sum()),
                      "top1_rate": float(a2["top1_verified"].mean()) if a2["top1_scored"].any() else None}
    return cases, claims, b, extra


# ------------------------------------------------------------------------------------------------- main
def run(dry: bool = False, n_retrain: int | None = None) -> dict:
    if not dry:
        ok, msg = prereg_lock_ok()
        if not ok:
            raise SystemExit(f"refusing confirmatory run: {msg}")
        from ..frozen import load_frozen_config
        cfg = load_frozen_config()          # the frozen protocol, never the working defaults
    else:
        cfg = load_config()
    sets = DRY_SETS if dry else CONFIRM_SETS
    n_retrain = n_retrain if n_retrain is not None else (2 if dry else cfg.verify.n_retrain_models)
    if dry:
        cfg.verify.max_cases_per_dataset = 300
    L, k = cfg.tool.window_hours, cfg.verify.k_claims
    out_dir = cfg.out_dir / ("study_dryrun" if dry else "study")
    tab = cfg.out_dir / "tables" / ("study_dryrun" if dry else "study")
    out_dir.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    res = {"mode": "dry_run" if dry else "confirmatory", "prereg_lock": prereg_lock_ok()[1], "seed": cfg.seed,
           "config": clean(dc.asdict(cfg)), "cohort": {}, "cohort_S1": {}, "train": {}, "accuracy": {}, "accuracy_S1": {},
           "accuracy_by_era": {}, "threshold_curve": {}, "controls": {}, "timings": {}, "e4": {}}
    t_all = time.time()
    log("preparing training data (PhysioNet A train/val patients)")
    tr = prepare(cfg)
    main_names = ["xgb_full", "xgb_nomeas", "xgb_measonly", "lr_coef", "gru_ig"]
    tools, info = fit_tools(tr, cfg, cfg.seed, main_names)
    set_thresholds(tools, tr, info)
    res["train"] = {"n_train_rows": int(len(tr.y_tr)), "n_train_positive": int(tr.y_tr.sum()), "n_val_rows": int(len(tr.y_va)), **info}
    log("trained: " + ", ".join(f"{n} thr={info[n]['threshold']:.4f} ({info[n].get('fit_s', 0)}s)" for n in tools))
    rules = {"sirs": SIRSTool(), "organ_rule": SepsisOrganRule()}
    e4_sets: dict[str, dict[str, CaseBatch]] = {t: {} for t in E4_TOOLS}
    pools = {"xgb_full": [], "xgb_nomeas": []}
    for name in sets:
        t0 = time.time()
        h, e, steps = load_set(name, cfg)
        res["cohort"][name] = steps
        log(f"{name}: {steps['all stays']} stays -> {len(e)} after cohort rules, {len(h)} hourly rows")
        risks = score_all({**tools, **rules}, h, L)
        res["accuracy"][name] = {n: accuracy(t, h, e, risks[n], L) for n, t in {**tools, **rules}.items()}
        clus = h["hospital_id"].to_numpy() if name.startswith("eicu") else h["patient_id"].to_numpy()
        res.setdefault("accuracy_cost_nomeas", {})[name] = M.auroc_paired_boot(
            h["sepsis_label"].to_numpy(), risks["xgb_nomeas"], risks["xgb_full"], clus, B=200, seed=cfg.seed)
        if name.startswith("mimic_iv"):
            eras = h["era"].to_numpy()
            res["accuracy_by_era"][name] = {}
            for era in sorted(pd.unique(eras)):
                m = eras == era
                ne = int(e.loc[e["era"] == era].shape[0])
                if ne < 10:                     # suppress cells with n < 10
                    continue
                res["accuracy_by_era"][name][str(era)] = {
                    n: {**discrimination(h["sepsis_label"].to_numpy()[m], risks[n][m]), "n_stays": ne} for n in ("xgb_full", "xgb_nomeas")}
        for n, t in {**tools, **rules}.items():
            kk = int(getattr(t, "k_claims", None) or k)
            cases, claims, b, extra = verify(t, h, risks[n], cfg, kk, scales=THR_SCALES if n in ("xgb_full", "xgb_nomeas") else None)
            if cases is None:
                continue
            alerts = M.alert_table(cases, claims)
            alerts.to_parquet(tab / f"{n}__{name}__alerts.parquet")
            lc = M.lab_claims(claims)
            lc["era"] = cases["era"].to_numpy()[lc["case"].to_numpy()] if "era" in cases else "NA"
            lc.to_parquet(tab / f"{n}__{name}__labclaims.parquet")
            claims.to_parquet(tab / f"{n}__{name}__claims.parquet")
            if extra:
                res["threshold_curve"].setdefault(n, {})[name] = extra
            if n in E4_TOOLS:
                e4_sets[n][name] = b.take(np.sort(np.random.default_rng(cfg.seed).choice(len(b), min(len(b), 2000), replace=False)))
            if n in pools:
                pools[n].append(b.take(np.sort(np.random.default_rng(cfg.seed + 1).choice(len(b), min(len(b), 500), replace=False))))
            if n == "xgb_full":
                sub = b.take(np.sort(np.random.default_rng(cfg.seed + 2).choice(len(b), min(len(b), 1000), replace=False)))
                res["controls"].setdefault("sources", {})[name] = explanation_source_contrast(t, sub, cfg.verify, k, seed=cfg.seed)
            log(f"  {n:12s} {name:16s} alerts={len(cases)} ({time.time() - t0:.0f}s)")
        # S1: v1 labels (pre-registered sensitivity): cohort and accuracy of xgb_full / xgb_nomeas
        if not name.startswith("physionet"):
            h1, e1, s1 = load_set(name, cfg, rule="v1")
            res["cohort_S1"][name] = s1
            r1 = score_all({n: tools[n] for n in ("xgb_full", "xgb_nomeas")}, h1, L)
            res["accuracy_S1"][name] = {n: accuracy(tools[n], h1, e1, r1[n], L) for n in r1}
            del h1, e1, r1
        res["timings"][name] = round(time.time() - t0, 1)
        del h, e, risks
    # ---- controls on pooled alert samples ---------------------------------------------------------------
    log("controls: known-answer model edits, dose-response")
    pool_full = concat_batches(pools["xgb_full"]) if pools["xgb_full"] else None
    if pool_full is not None:
        res["controls"]["known_answer"] = known_answer_controls(tools["xgb_full"], pool_full, cfg.verify, k)
        res["controls"]["dose_response"] = {"xgb_full": dose_response(tools["xgb_full"], pool_full, cfg.verify, k)}
    if pools["xgb_nomeas"]:
        res["controls"]["dose_response"]["xgb_nomeas"] = dose_response(tools["xgb_nomeas"], concat_batches(pools["xgb_nomeas"]), cfg.verify, k)
    # ---- E4: bootstrap retrains re-verifying fixed alert sets --------------------------------------------
    for tn in E4_TOOLS:
        t0 = time.time()
        cats = {n: [] for n in e4_sets[tn]}
        face = {n: [] for n in e4_sets[tn]}
        for i in range(n_retrain):
            seed = cfg.seed + 101 + i
            w = boot_weights(tr.pat, seed)
            mt, _ = fit_tools(tr, cfg, seed, [tn], weight=w, gru_epochs=4)
            m = mt[tn]
            m.threshold = tools[tn].threshold
            for n, b in e4_sets[tn].items():
                eff = compute_effects(m, b, cfg.verify, modes=("ablate", "missing"))
                sc = score_explanation(m.explain(b, k), eff, k)
                a = M.alert_table(sc.cases.join(b.meta), sc.claims(b.meta))
                cats[n].append(a["lab_category"].to_numpy())
                face[n].append(a["face_score"].to_numpy())
            log(f"  E4 {tn} retrain {i + 1}/{n_retrain} ({time.time() - t0:.0f}s)")
        for n, b in e4_sets[tn].items():
            C = np.stack(cats[n], axis=1)
            Fm = np.stack(face[n], axis=1)
            pd.DataFrame(C, columns=[f"r{i}" for i in range(C.shape[1])]).assign(
                patient_id=b.meta["patient_id"].to_numpy(), hospital_id=b.meta["hospital_id"].to_numpy()
            ).to_parquet(tab / f"e4__{tn}__{n}__categories.parquet")
            ok = np.isfinite(Fm).all(1)
            res["e4"].setdefault(tn, {})[n] = {"n_alerts": int(len(C)), "fleiss_kappa_lab_category": M.fleiss_kappa(C, 3),
                                               "icc21_face_score": M.icc_2_1(Fm[ok]) if ok.sum() >= 10 else None,
                                               "n_alerts_icc": int(ok.sum())}
        res["timings"][f"e4_{tn}"] = round(time.time() - t0, 1)
    res["elapsed_s"] = round(time.time() - t_all, 1)
    res = clean(res)
    (out_dir / "run_info.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"done in {res['elapsed_s']}s -> {out_dir / 'run_info.json'}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-retrain", type=int, default=None)
    a = ap.parse_args()
    run(dry=a.dry_run, n_retrain=a.n_retrain)
