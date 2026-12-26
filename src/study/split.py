"""EXPLORATORY (after prereg-v1, README item 30): split explanations.

The pre-registered explanation reports each lab as one item that adds up value features (last, min, max, mean) and
measurement features (count, hours since last draw). Here the SAME model's TreeSHAP contributions are split into two
items per variable, "<lab> value" and "<lab> draws", and the top 3 are re-cited. Each item is tested with its matching
edit: a value item must lower the risk when the value is normalised (value edit); a draws item must lower the risk when
the draws are removed (measurement edit). Same model (seed 2026, frozen hyperparameters), same audited alerts.

    python -m glassbox.study.split          # writes outputs/study/split_explanations.json (aggregates only)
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
from ..schema import CANON_VARS, N_TESTABLE, N_VARS, STATIC_VARS
from ..tools.features import STATS
from ..verify.effects import compute_effects
from ..windows import build_batch
from . import metrics as M
from .run import CONFIRM_SETS, load_set
from .tools import XGBModeTool, full_features, train_xgb_mode, transform, mode_names

VAL_S = [STATS.index(s) for s in ("last", "min", "max", "mean")]
MEAS_S = [STATS.index(s) for s in ("hrs_since", "n_obs")]
LAB_IDX = [CANON_VARS.index(v) for v in M.LABS]


def split_contrib(tool: XGBModeTool, b) -> np.ndarray:
    """(N, 2*V + static): [value items | draws items | context], TreeSHAP log-odds contributions."""
    import xgboost as xgb

    F = transform(full_features(b), "full")
    c = tool.booster.predict(xgb.DMatrix(F, feature_names=mode_names("full")), pred_contribs=True)[:, :-1]
    per = c[:, :N_VARS * len(STATS)].reshape(len(b), N_VARS, len(STATS))
    return np.concatenate([per[:, :, VAL_S].sum(2), per[:, :, MEAS_S].sum(2), c[:, N_VARS * len(STATS):]], axis=1)


def verdicts(attr: np.ndarray, eff, k: int = 3) -> pd.DataFrame:
    """One row per cited lab item: kind (value/draws), lab, testable, faithful (matching edit), grouped-style value test."""
    a = np.where(np.isfinite(attr), attr, 0.0)
    order = np.argsort(-a, axis=1, kind="stable")[:, :k]
    w = np.take_along_axis(a, order, axis=1)
    rows = []
    obs = ~np.isnan(eff.last)
    for n in range(len(a)):
        for r in range(k):
            if w[n, r] <= 0:
                continue
            i = int(order[n, r])
            if i >= 2 * N_VARS:
                continue
            kind, j = ("value", i) if i < N_VARS else ("draws", i - N_VARS)
            if j not in LAB_IDX or j >= N_TESTABLE:
                continue
            thr = eff.thr[n]
            if kind == "value":
                testable = bool(obs[n, j] and eff.side[n, j] != 0)
                ok = bool(testable and eff.d["ablate"][n, j] <= -thr)
            else:
                testable = bool(obs[n, j] and np.isfinite(eff.d["missing"][n, j]))   # draws edit computed for this lab
                ok = bool(testable and eff.d["missing"][n, j] <= -thr)
            rows.append((n, CANON_VARS[j], kind, testable, ok))
    return pd.DataFrame(rows, columns=["case", "lab", "kind", "testable", "faithful"])


def main():
    cfg = load_config()
    t0 = time.time()
    td = P.prepare_training(cfg)
    bst = train_xgb_mode(td.F_train, td.y_train, td.F_val, td.y_val, "full", cfg.tool, cfg.seed)
    tool = XGBModeTool(bst, "full")
    tool.threshold, _ = best_utility_threshold(td.meta_val, tool.predict_features(td.F_val))
    del td
    tab = cfg.out_dir / "tables" / "study"
    res = {"note": "EXPLORATORY, after prereg-v1 (README item 30). Same model and alerts as the confirmatory run.",
           "threshold": float(tool.threshold), "datasets": {}}
    for name in CONFIRM_SETS:
        h, e, _ = load_set(name, cfg)
        al = pd.read_parquet(tab / f"xgb_full__{name}__alerts.parquet")[["enc_id", "t", "patient_id", "hospital_id", "LVF_alert", "lab_citing"]]
        idx = pd.Series(np.arange(len(h)), index=pd.MultiIndex.from_arrays([h["enc_id"], h["t"]]))
        rows = idx.reindex(pd.MultiIndex.from_arrays([al["enc_id"], al["t"]])).to_numpy()
        assert not np.isnan(rows.astype(float)).any(), "alert rows not found"
        b = build_batch(h, rows.astype(np.int64), cfg.tool.window_hours)
        eff = compute_effects(tool, b, cfg.verify, modes=("ablate", "missing"), missing_all_observed=True)
        # sanity check: grouped explanation reproduces the confirmatory per-alert verdicts
        from ..verify.faithfulness import score_explanation
        sc = score_explanation(tool.explain(b, cfg.verify.k_claims), eff, cfg.verify.k_claims)
        g = M.alert_table(sc.cases.join(b.meta), sc.claims(b.meta))
        same = bool(np.array_equal(g["LVF_alert"].to_numpy(), al["LVF_alert"].to_numpy(), equal_nan=True))
        v = verdicts(split_contrib(tool, b), eff, cfg.verify.k_claims)
        vt = v[v["testable"]]
        per_alert = vt.groupby("case")["faithful"].all()
        clus = al["hospital_id"].to_numpy() if name == "eicu" else al["patient_id"].to_numpy()
        split_lvf = M.boot_rate(per_alert.to_numpy(float), clus[per_alert.index.to_numpy()], B=2000, seed=cfg.seed)
        grouped = M.boot_rate(al.loc[al["lab_citing"], "LVF_alert"].to_numpy(float), clus[al["lab_citing"].to_numpy()], B=2000, seed=cfg.seed)
        lac = vt[vt["lab"] == "Lactate"]
        d = {"n_alerts": int(len(al)), "grouped_reproduces_confirmatory": same,
             "grouped_lvf": grouped, "split_lvf": split_lvf, "n_lab_citing_split": int(len(per_alert)),
             "share_lab_items_that_are_draws": float((vt["kind"] == "draws").mean()) if len(vt) else None,
             "value_items_faithful": float(vt.loc[vt["kind"] == "value", "faithful"].mean()) if (vt["kind"] == "value").any() else None,
             "draws_items_faithful": float(vt.loc[vt["kind"] == "draws", "faithful"].mean()) if (vt["kind"] == "draws").any() else None,
             "n_draws_items_tested": int((vt["kind"] == "draws").sum()), "n_draws_items_cited": int((v["kind"] == "draws").sum()),
             "lactate": {"n_items": int(len(lac)), "share_draws": float((lac["kind"] == "draws").mean()) if len(lac) >= 10 else None,
                         "value_items_faithful": float(lac.loc[lac["kind"] == "value", "faithful"].mean()) if (lac["kind"] == "value").sum() >= 10 else None,
                         "draws_items_faithful": float(lac.loc[lac["kind"] == "draws", "faithful"].mean()) if (lac["kind"] == "draws").sum() >= 10 else None}}
        res["datasets"][name] = d
        print(name, json.dumps({k: d[k] for k in ("grouped_reproduces_confirmatory", "share_lab_items_that_are_draws")}),
              f"grouped {d['grouped_lvf']['rate']:.3f} split {d['split_lvf']['rate']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        del h, e, b, eff
    (cfg.out_dir / "study" / "split_explanations.json").write_text(json.dumps(clean(res), indent=1), encoding="utf-8")
    print("wrote outputs/study/split_explanations.json")


if __name__ == "__main__":
    main()
