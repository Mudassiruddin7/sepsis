"""Run every experiment of the study and collect the results in one JSON document (``outputs/results.json``).

    performance         AUROC / AUPRC / normalised Challenge utility of every tool on every dataset
    verification        the core test (proposal Sec. 3.3): change the evidence each explanation cites, re-run, score
    explanation sources the tool's own explanation vs a plausible "story" vs random evidence (same model, same cases)
    controls            known-answer model edits: does the verifier notice an explanation that is unfaithful by construction?
    robustness          retraining stability, protocol sensitivity, dose-response
    generalisation      does the verified rate hold across hospitals / health systems?  (proposal Sec. 3.4)
"""
from __future__ import annotations

import dataclasses as dc
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from . import pipeline as P
from .config import Config
from .data.registry import DATASETS, EXCLUDED
from .tools.base import Tool
from .tools.rules import SepsisOrganRule, SIRSTool
from .verify.controls import explanation_source_contrast, known_answer_controls
from .verify.effects import compute_effects, joint_ablation
from .verify.faithfulness import SCORED, STATUS_NAMES, score_explanation, summarize
from .verify.robustness import dose_response, protocol_sensitivity, retraining_stability
from .verify.stats import cluster_bootstrap_ci, homogeneity_test, wilson
from .windows import CaseBatch, build_batch, concat_batches

TOOL_LABEL = {"xgb_shap": "ML risk model + SHAP explanation", "sirs": "SIRS rule (>=2 of 4 criteria)",
              "organ_rule": "Sepsis-3 organ-dysfunction rule (>=2 of 6 markers)"}


def clean(o):
    """Make nested results JSON-safe (numpy scalars, NaN/inf -> null)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, Path):
        return str(o)
    return o


def k_for(tool: Tool, cfg: Config) -> int:
    return int(getattr(tool, "k_claims", None) or cfg.verify.k_claims)


# --------------------------------------------------------------------------------------- one verification block
def _rate_table(claims: pd.DataFrame, by: str) -> list[dict]:
    sc = claims[claims["status"].isin([STATUS_NAMES[c] for c in SCORED])]
    rows = []
    for key, g in claims.groupby(by):
        s = sc[sc[by] == key]
        ne = s[s["status"] == "no_effect"]
        n = len(s)
        lo, hi = wilson(int((s["status"] == "faithful").sum()), n)
        rows.append({by: key, "n_claims": int(len(g)), "n_scored": int(n),
                     "verified_rate": float((s["status"] == "faithful").mean()) if n else None,
                     "verified_ci": [lo, hi], "no_effect_rate": float((s["status"] == "no_effect").mean()) if n else None,
                     "wrong_direction_rate": float((s["status"] == "wrong_direction").mean()) if n else None,
                     "measurement_reliance_of_no_effect": float((ne["d_missing"].abs() >= ne["thr"]).mean()) if len(ne) and ne["d_missing"].notna().any() else None,
                     "share_normal_value": float((g["status"] == "normal_value").mean()),
                     "share_untestable": float(g["status"].isin(["untestable_missing", "untestable_context"]).mean())})
    return sorted(rows, key=lambda r: -r["n_claims"])


def verify_block(tool: Tool, name: str, hourly: pd.DataFrame, enc: pd.DataFrame, cfg: Config, risk: np.ndarray,
                 tables_dir: Path | None = None) -> tuple[dict, CaseBatch | None]:
    L, k = cfg.tool.window_hours, k_for(tool, cfg)
    rows = P.first_alert_rows(tool, hourly, cfg, risk)
    if len(rows) == 0:
        return {"n_cases": 0}, None
    b = build_batch(hourly, rows, L)
    eff = compute_effects(tool, b, cfg.verify)
    ex = tool.explain(b, k)
    sc = score_explanation(ex, eff, k, joint_ablation(tool, b, ex, eff, k))
    claims = sc.claims(b.meta)
    cases = sc.cases.join(b.meta[["enc_id", "patient_id", "hospital_id", "t", "sepsis_label"]])
    out = summarize(cases, claims)
    out["k"] = k
    out["alert_threshold"] = float(tool.threshold)

    # decision-level view: would the alert stop if the top cited testable evidence were normalised?
    first = claims[claims["status"].isin([STATUS_NAMES[c] for c in SCORED])].groupby("case").head(1)
    out["alert_flip_rate_top1"] = float(((first["risk0"] + first["d_ablate"]) < tool.threshold).mean()) if len(first) else None
    out["claim_status_counts"] = claims["status"].value_counts().to_dict()
    out["by_evidence"] = _rate_table(claims, "evidence")
    out["by_system"] = _rate_table(claims[claims["system"] != "Context"], "system")

    # explanation faithfulness for true vs false alerts (is unfaithfulness just inaccuracy?)
    tpfp = {}
    for lab, nm in ((1, "true_alert"), (0, "false_or_early_alert")):
        g = cases[(cases["sepsis_label"] == lab) & cases["verdict"].isin(["faithful", "flagged"])]
        n, f = len(g), int((g["verdict"] == "faithful").sum())
        tpfp[nm] = {"n": n, "faithful_rate": f / n if n else None, "ci": list(wilson(f, n)),
                    "top1_verified_rate": float((g["top1_status"] == 0).sum() / max(1, g["top1_status"].isin(SCORED).sum()))}
    out["true_vs_false_alerts"] = tpfp

    # across hospitals (eICU has many)
    sc_cases = cases[cases["verdict"].isin(["faithful", "flagged"])]
    if sc_cases["hospital_id"].nunique() > 1:
        ind = (sc_cases["verdict"] == "faithful").astype(float).to_numpy()
        lo, hi = cluster_bootstrap_ci(ind, sc_cases["hospital_id"].to_numpy(), B=cfg.report.n_boot, seed=cfg.seed)
        per = sc_cases.groupby("hospital_id")["verdict"].agg(n="size", rate=lambda s: (s == "faithful").mean())
        big = per[per["n"] >= 10]
        out["hospitals"] = {"n_hospitals_with_cases": int(len(per)), "n_hospitals_ge10_cases": int(len(big)),
                            "cluster_bootstrap_ci": [lo, hi],
                            "rate_range_ge10": [float(big["rate"].min()), float(big["rate"].max())] if len(big) else None,
                            "rate_median_ge10": float(big["rate"].median()) if len(big) else None}
    if tables_dir is not None:
        tables_dir.mkdir(parents=True, exist_ok=True)
        cases.to_parquet(tables_dir / f"{tool.name}__{name}__cases.parquet")
        claims.to_parquet(tables_dir / f"{tool.name}__{name}__claims.parquet")
    return out, b


def _sample(b: CaseBatch, n: int, seed: int) -> CaseBatch:
    if len(b) <= n:
        return b
    return b.take(np.sort(np.random.default_rng(seed).choice(len(b), n, replace=False)))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def manifest(cfg: Config) -> dict:
    import sklearn
    import xgboost

    files = {}
    for key in ("mimic_iv", "eicu"):
        p = cfg.path(key)
        if p.is_file():
            files[key] = {"path": p.name, "bytes": p.stat().st_size, "sha256": _sha256(p)}
    pn = cfg.path("physionet2019")
    for s in ("A", "B"):
        d = pn / f"training_set{s}"
        if d.exists():
            fl = list(d.glob("*.psv"))
            files[f"physionet_set{s}"] = {"n_files": len(fl), "bytes": int(sum(f.stat().st_size for f in fl))}
    return {"glassbox": __version__, "python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
            "seed": cfg.seed, "config": clean(dc.asdict(cfg)), "data_files": files,
            "generated": time.strftime("%Y-%m-%d %H:%M:%S")}


# ------------------------------------------------------------------------------------------------- everything
def run_all(cfg: Config, retrain: bool = False, skip_robustness: bool = False) -> dict:
    t_start = time.time()
    L = cfg.tool.window_hours
    out_dir = cfg.out_dir
    tables = out_dir / "tables"
    log = P.log

    log("loading datasets")
    sets = P.load_eval_sets(cfg)
    xgb, train_info = P.get_xgb_tool(cfg, retrain=retrain)
    tools: dict[str, Tool] = {"xgb_shap": xgb, "sirs": SIRSTool(), "organ_rule": SepsisOrganRule()}

    res: dict = {"manifest": manifest(cfg), "frozen": cfg.frozen, "train_info": train_info, "datasets": {}, "registry": {}, "excluded": EXCLUDED,
                 "tools": {k: {"label": TOOL_LABEL[k], "alert_threshold": float(t.threshold)} for k, t in tools.items()},
                 "performance": {}, "verification": {}, "sources": {}, "controls": {}, "robustness": {}, "generalisation": {}}
    for k, info in DATASETS.items():
        res["registry"][k] = dc.asdict(info)
    for name, (h, e) in sets.items():
        res["datasets"][name] = {**P.describe_set(h, e), "label": P.SET_LABEL[name]}

    risks: dict[tuple[str, str], np.ndarray] = {}
    batches: dict[str, dict[str, CaseBatch]] = {t: {} for t in tools}
    for tname, tool in tools.items():
        res["performance"][tname], res["verification"][tname] = {}, {}
        for name, (h, e) in sets.items():
            t0 = time.time()
            risk = P.score_rows(tool, h, L)
            risks[(tname, name)] = risk
            res["performance"][tname][name] = P.performance(tool, h, e, L, risk)
            block, b = verify_block(tool, name, h, e, cfg, risk, tables)
            res["verification"][tname][name] = block
            if b is not None:
                batches[tname][name] = b
            log(f"{tname:10s} {name:17s} cases={block.get('n_cases', 0):5d} "
                f"top1_verified={block.get('top1_faithful_rate') or float('nan'):.3f} "
                f"all_verified={block.get('case_faithful_rate') or float('nan'):.3f}  ({time.time() - t0:.1f}s)")

    # ---- explanation sources on the ML tool (same model, same cases) ------------------------------------
    log("explanation-source contrast (native vs textbook story vs random)")
    for name, b in batches["xgb_shap"].items():
        res["sources"][name] = explanation_source_contrast(xgb, b, cfg.verify, cfg.verify.k_claims, seed=cfg.seed)

    # ---- known-answer controls, robustness, sensitivity on a pooled sample of cases -----------------------
    pools = {t: concat_batches([_sample(b, 1000, cfg.seed + i) for i, b in enumerate(bs.values())]) for t, bs in batches.items() if bs}
    log("known-answer controls (model edits)")
    for tname, tool in tools.items():
        res["controls"][tname] = known_answer_controls(tool, pools[tname], cfg.verify, k_for(tool, cfg))
    log("protocol sensitivity and dose-response")
    res["robustness"]["protocol_sensitivity"] = protocol_sensitivity(xgb, pools["xgb_shap"], cfg.verify, cfg.verify.k_claims)
    res["robustness"]["dose_response"] = dose_response(xgb, pools["xgb_shap"], cfg.verify, cfg.verify.k_claims)
    res["robustness"]["dose_response_rules"] = {t: dose_response(tools[t], pools[t], cfg.verify, k_for(tools[t], cfg))
                                                for t in ("sirs", "organ_rule")}
    if not skip_robustness:
        log(f"retraining stability: {cfg.verify.n_retrain_models} bootstrap-retrained models")
        td = P.prepare_training(cfg)
        models, perf = [], []
        h_a, e_a = sets["physionet_a_test"]
        for i in range(cfg.verify.n_retrain_models):
            m = P.fit_xgb_tool(td, cfg, cfg.seed + 101 + i, bootstrap=True, name=f"xgb_boot{i}")
            m.threshold = xgb.threshold
            models.append(m)
            perf.append(P.performance(m, h_a, e_a, L)["auroc"])
        rs = retraining_stability(models, pools["xgb_shap"], cfg.verify, cfg.verify.k_claims)
        rs["auroc_physionet_a_test_per_model"] = perf
        res["robustness"]["retraining"] = rs

    # ---- generalisation across data sources (ML tool) --------------------------------------------------------
    v = res["verification"]["xgb_shap"]
    names = [n for n in sets if v[n].get("n_scored_cases")]
    for metric, keyn in (("all_top3", "case_faithful_rate"), ("top1", "top1_faithful_rate")):
        succ, tot = [], []
        for n in names:
            if metric == "all_top3":
                tot.append(v[n]["n_scored_cases"])
                succ.append(round(v[n]["case_faithful_rate"] * v[n]["n_scored_cases"]))
            else:
                cs = pd.read_parquet(tables / f"xgb_shap__{n}__cases.parquet")
                t1 = cs[cs["top1_status"].isin(SCORED)]
                tot.append(len(t1))
                succ.append(int((t1["top1_status"] == 0).sum()))
        res["generalisation"][metric] = {"datasets": names, "successes": succ, "totals": tot,
                                         **homogeneity_test(succ, tot)}
    res["generalisation"]["performance_vs_verified"] = {
        n: {"auroc": res["performance"]["xgb_shap"][n]["auroc"], "utility": res["performance"]["xgb_shap"][n]["utility"],
            "top1_verified": v[n].get("top1_faithful_rate")} for n in names}

    res["elapsed_seconds"] = round(time.time() - t_start, 1)
    res = clean(res)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log(f"results written to {out_dir / 'results.json'}  ({res['elapsed_seconds']}s)")
    return res
