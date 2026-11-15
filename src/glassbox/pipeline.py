"""Data preparation, tool training, performance evaluation and case selection shared by all experiments."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .data.registry import load_cached
from .evaluate.metrics import best_utility_threshold, discrimination, utility_from_frame
from .tools.base import Tool
from .tools.features import feature_matrix
from .tools.xgb_tool import XGBTool, train_booster
from .windows import build_batch, build_batch_chunked, check_hourly

EVAL_SETS = ["physionet_a_test", "physionet_b", "mimic_iv", "eicu"]
SET_LABEL = {"physionet_a_test": "PhysioNet A (BIDMC), held-out patients", "physionet_b": "PhysioNet B (Emory)",
             "mimic_iv": "MIMIC-IV demo (BIDMC)", "eicu": "eICU-CRD demo (186 hospitals)"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------- data
def split_physionet_a(enc_a: pd.DataFrame, cfg: Config) -> dict[str, set]:
    """Deterministic patient-level train / validation / test split of PhysioNet set A."""
    rng = np.random.default_rng(cfg.seed)
    ids = np.array(sorted(enc_a["patient_id"].unique()))
    perm = rng.permutation(ids)
    n_tr, n_va = int(len(ids) * cfg.tool.train_frac), int(len(ids) * cfg.tool.val_frac)
    return {"train": set(perm[:n_tr]), "val": set(perm[n_tr:n_tr + n_va]), "test": set(perm[n_tr + n_va:])}


def _subset(hourly: pd.DataFrame, enc: pd.DataFrame, patients: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = hourly[hourly["patient_id"].isin(patients)].reset_index(drop=True)
    e = enc[enc["patient_id"].isin(patients)].reset_index(drop=True)
    return h, e


def load_eval_sets(cfg: Config, names=EVAL_SETS) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """name -> (hourly, enc).  PhysioNet A is restricted to the held-out test patients (never seen in training)."""
    out = {}
    for name in names:
        if name == "physionet_a_test":
            h, e = load_cached("physionet_a", cfg)
            h, e = _subset(h, e, split_physionet_a(e, cfg)["test"])
        else:
            h, e = load_cached(name, cfg)
        check_hourly(h)
        out[name] = (h, e)
    return out


def describe_set(hourly: pd.DataFrame, enc: pd.DataFrame) -> dict:
    sep = enc[enc["sepsis"].astype(bool)]
    return {"n_encounters": int(len(enc)), "n_patients": int(enc["patient_id"].nunique()), "n_hospitals": int(enc["hospital_id"].nunique()),
            "n_icu_hours": int(len(hourly)), "n_sepsis": int(len(sep)), "sepsis_prevalence": float(enc["sepsis"].astype(bool).mean()),
            "sepsis_at_admission_share": float((sep["first_label_hour"] <= 0).mean()) if len(sep) else float("nan"),
            "label_positive_hour_share": float(hourly["sepsis_label"].mean()),
            "median_age": float(np.nanmedian(enc["Age"])) if "Age" in enc else float("nan")}


# ------------------------------------------------------------------------------------------- training
@dataclass
class TrainingData:
    F_train: np.ndarray
    y_train: np.ndarray
    patient_train: np.ndarray        # integer patient code per training row (for bootstrap weights)
    F_val: np.ndarray
    y_val: np.ndarray
    meta_val: pd.DataFrame


def prepare_training(cfg: Config) -> TrainingData:
    hA, eA = load_cached("physionet_a", cfg)
    sp = split_physionet_a(eA, cfg)
    L, ctx = cfg.tool.window_hours, cfg.tool.use_context_features
    out = {}
    for part in ("train", "val"):
        h, _ = _subset(hA, eA, sp[part])
        check_hourly(h)
        rows = np.arange(len(h))
        if part == "train" and cfg.tool.neg_subsample < 1.0:
            rng = np.random.default_rng(cfg.seed)
            keep = (h["sepsis_label"].to_numpy() == 1) | (rng.random(len(h)) < cfg.tool.neg_subsample)
            rows = rows[keep]
        F = build_batch_chunked(h, rows, L, lambda b: feature_matrix(b, ctx))
        out[part] = (F, h["sepsis_label"].to_numpy()[rows].astype(np.float32), h.iloc[rows].reset_index(drop=True))
    codes = pd.factorize(out["train"][2]["patient_id"])[0]
    return TrainingData(out["train"][0], out["train"][1], codes, out["val"][0], out["val"][1], out["val"][2])


def fit_xgb_tool(td: TrainingData, cfg: Config, seed: int, bootstrap: bool = False, name: str = "xgb_shap") -> XGBTool:
    """Train one tool; ``bootstrap=True`` resamples *patients* with replacement (via row weights) for the robustness study."""
    w = None
    if bootstrap:
        rng = np.random.default_rng(seed)
        n_pat = int(td.patient_train.max()) + 1
        mult = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat).astype(np.float32)
        w = mult[td.patient_train]
        keep = w > 0
        F, y, w = td.F_train[keep], td.y_train[keep], w[keep]
    else:
        F, y = td.F_train, td.y_train
    booster = train_booster(F, y, td.F_val, td.y_val, cfg.tool, seed, cfg.tool.use_context_features, sample_weight=w)
    tool = XGBTool(booster, cfg.tool.use_context_features, threshold=0.05, name=name)
    return tool


def choose_threshold(tool: XGBTool, td: TrainingData) -> tuple[float, float]:
    """Alert threshold = maximiser of the normalised Challenge utility on the validation patients (then frozen)."""
    import xgboost as xgb
    from .tools.features import feature_names
    dm = xgb.DMatrix(td.F_val, feature_names=feature_names(tool.use_context))
    risk = tool.booster.predict(dm)
    return best_utility_threshold(td.meta_val, risk)


def get_xgb_tool(cfg: Config, retrain: bool = False) -> tuple[XGBTool, dict]:
    d = cfg.out_dir / "models"
    if not retrain and (d / "xgb_shap.json").exists():
        tool = XGBTool.load(d)
        return tool, tool.info
    log("preparing training features (PhysioNet set A, train/val patients)")
    td = prepare_training(cfg)
    log(f"training XGBoost on {len(td.y_train):,} rows ({int(td.y_train.sum()):,} positive)")
    tool = fit_xgb_tool(td, cfg, cfg.seed)
    thr, u = choose_threshold(tool, td)
    tool.threshold = thr
    info = {"threshold": thr, "val_utility": u, "n_train_rows": int(len(td.y_train)), "n_train_positive_rows": int(td.y_train.sum()),
            "n_val_rows": int(len(td.y_val)), "best_iteration": int(tool.booster.best_iteration), "seed": cfg.seed,
            "features": int(td.F_train.shape[1])}
    tool.info = info
    tool.save(d)
    log(f"trained: best_iter={info['best_iteration']} threshold={thr:.4f} val normalised utility={u:.3f}")
    return tool, info


# ---------------------------------------------------------------------------------------- performance
def score_rows(tool: Tool, hourly: pd.DataFrame, L: int) -> np.ndarray:
    return build_batch_chunked(hourly, np.arange(len(hourly)), L, tool.predict)


def performance(tool: Tool, hourly: pd.DataFrame, enc: pd.DataFrame, L: int, risk: np.ndarray | None = None) -> dict:
    risk = score_rows(tool, hourly, L) if risk is None else risk
    y = hourly["sepsis_label"].to_numpy()
    out = discrimination(y, risk)
    out["utility"] = utility_from_frame(hourly[["enc_id", "sepsis_label"]], risk, tool.threshold)
    alert = risk >= tool.threshold
    by_enc = pd.Series(alert).groupby(hourly["enc_id"].to_numpy(), sort=False).any()
    out["encounters_alerted"] = float(by_enc.mean())
    sep = enc.set_index("enc_id")["sepsis"].astype(bool).reindex(by_enc.index)
    out["sensitivity_encounter"] = float(by_enc[sep].mean()) if sep.any() else float("nan")
    out["specificity_encounter"] = float(1 - by_enc[~sep].mean()) if (~sep).any() else float("nan")
    return out


# ------------------------------------------------------------------------------------ case selection
def first_alert_rows(tool: Tool, hourly: pd.DataFrame, cfg: Config, risk: np.ndarray, seed: int = 0) -> np.ndarray:
    """Row index of the first alert (after the minimum look-back) of every encounter that ever alerts - the moment the
    clinician would first read the tool's explanation.  Capped at ``max_cases_per_dataset`` encounters (random)."""
    v = cfg.verify
    t = hourly["t"].to_numpy()
    elig = (risk >= tool.threshold) & (t >= v.min_hours_before_alert)
    rows = np.flatnonzero(elig)
    if v.first_alert_only:
        enc = hourly["enc_id"].to_numpy()[rows]
        first = np.r_[True, enc[1:] != enc[:-1]]
        rows = rows[first]
    if v.max_cases_per_dataset and len(rows) > v.max_cases_per_dataset:
        rng = np.random.default_rng(cfg.seed + seed)
        rows = np.sort(rng.choice(rows, v.max_cases_per_dataset, replace=False))
    return rows
