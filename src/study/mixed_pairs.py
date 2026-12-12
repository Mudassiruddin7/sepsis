"""Per-citation pairs for the mixed known-proportion control (same models and windows as study/revision.py).
Writes outputs/tables/study/mixed_control_pairs.parquet (git-ignored; synthetic-label models on real windows) and
outputs/study/mixed_control_table.json (aggregates for the paper).

    python -m glassbox.study.mixed_pairs
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import pipeline as P
from ..config import load_config
from ..schema import CANON_VARS
from ..tools.features import STATS
from ..verify.effects import compute_effects
from ..verify.faithfulness import score_explanation
from ..windows import build_batch, concat_batches
from .run import load_set
from .tools import XGBModeTool, full_features, train_xgb_mode

LAC, LAST, NOBS = CANON_VARS.index("Lactate"), STATS.index("last"), STATS.index("n_obs")
SCORED = ["faithful", "no_effect", "wrong_direction"]


def main():
    cfg = load_config()
    td = P.prepare_training(cfg)
    tab = cfg.out_dir / "tables" / "study"
    wins = []
    for name in ("physionet_a_test", "physionet_b"):
        h, e, _ = load_set(name, cfg)
        al = pd.read_parquet(tab / f"xgb_full__{name}__alerts.parquet")
        idx = pd.Series(np.arange(len(h)), index=pd.MultiIndex.from_arrays([h["enc_id"], h["t"]]))
        rows = idx.reindex(pd.MultiIndex.from_arrays([al["enc_id"], al["t"]])).to_numpy().astype(np.int64)
        b = build_batch(h, rows, cfg.tool.window_hours, ["enc_id", "patient_id", "dataset", "hospital_id", "t", "sepsis_label"])
        wins.append(b.take(np.flatnonzero(~np.isnan(b.X[:, :, LAC]).all(1))))
    Wb = concat_batches(wins)
    Fw = full_features(Wb)
    lac_last, lac_n = Fw[:, LAC * len(STATS) + LAST], Fw[:, LAC * len(STATS) + NOBS]
    Ftr, Fva = td.F_train, td.F_val
    col = lambda F, v, s: F[:, CANON_VARS.index(v) * len(STATS) + STATS.index(s)]
    g_tr = np.nan_to_num(np.clip(col(Ftr, "Lactate", "last") - 2.0, 0, None)); h_tr = np.log1p(col(Ftr, "Lactate", "n_obs"))
    g_va = np.nan_to_num(np.clip(col(Fva, "Lactate", "last") - 2.0, 0, None)); h_va = np.log1p(col(Fva, "Lactate", "n_obs"))
    hr_tr = np.nan_to_num((col(Ftr, "HR", "last") - 90) / 20); hr_va = np.nan_to_num((col(Fva, "HR", "last") - 90) / 20)
    eg, eh = g_tr[g_tr > 0].mean(), h_tr[h_tr > 0].mean()
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    pairs, table = [], []
    for r in (0.0, 0.25, 0.5, 0.75, 1.0):
        rng = np.random.default_rng(cfg.seed + int(r * 100))
        lt = -3.2 + 0.4 * hr_tr + 2.5 * (r * g_tr / eg + (1 - r) * h_tr / eh)
        y_tr = (rng.random(len(lt)) < 1 / (1 + np.exp(-lt))).astype(np.float32)
        lv = -3.2 + 0.4 * hr_va + 2.5 * (r * g_va / eg + (1 - r) * h_va / eh)
        y_va = (rng.random(len(lv)) < 1 / (1 + np.exp(-lv))).astype(np.float32)
        tm = XGBModeTool(train_xgb_mode(Ftr, y_tr, Fva, y_va, "full", cfg.tool, cfg.seed), "full")
        eff = compute_effects(tm, Wb, cfg.verify, modes=("ablate", "missing"))
        sc = score_explanation(tm.explain(Wb, cfg.verify.k_claims), eff, cfg.verify.k_claims)
        cl = sc.claims(Wb.meta)
        lc = cl[(cl["evidence"] == "Lactate") & cl["status"].isin(SCORED)]
        cs = lc["case"].to_numpy()
        r0 = eff.risk0[cs]
        dv, dm = lg(r0) - lg(r0 + lc["d_ablate"].to_numpy()), lg(r0) - lg(r0 + lc["d_missing"].to_numpy())
        est = np.where(np.abs(dm) > 1e-6, np.clip(dv / dm, 0, 1), np.nan)
        gt = r * np.nan_to_num(np.clip(lac_last[cs] - 2, 0, None)) / eg
        ht = (1 - r) * np.log1p(lac_n[cs]) / eh
        true = np.where(gt + ht > 0, gt / (gt + ht), np.nan)
        ok = np.isfinite(est) & np.isfinite(true)
        pairs.append(pd.DataFrame({"mix": r, "true_share": true[ok], "est_share": est[ok],
                                   "value_faithful": (lc["status"].to_numpy() == "faithful")[ok]}))
        rho = spearmanr(est[ok], true[ok]).statistic if ok.sum() > 20 and np.nanstd(true[ok]) > 0 else None
        table.append({"mix_value_share": r, "n": int(ok.sum()), "positive_rate_train": float(y_tr.mean()),
                      "value_faithful": float((lc["status"] == "faithful").mean()),
                      "true_median": float(np.nanmedian(true[ok])), "est_median": float(np.nanmedian(est[ok])),
                      "est_iqr": [float(np.nanquantile(est[ok], 0.25)), float(np.nanquantile(est[ok], 0.75))],
                      "mean_abs_error": float(np.nanmean(np.abs(est[ok] - true[ok]))),
                      "spearman": None if rho is None else float(rho)})
        print(table[-1], flush=True)
    pd.concat(pairs).to_parquet(tab / "mixed_control_pairs.parquet")
    (cfg.out_dir / "study" / "mixed_control_table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
