"""Exploratory (co-author review, December 2026): AUROC of the main model by MIMIC-IV era, as labeled and with septic
records cut the way PhysioNet records end (10 h after the first positive label; see study/label_check.py). Aggregates only,
eras with fewer than ten stays suppressed.

    python -m glassbox.study.era_check     -> outputs/study/era_check.json
"""
from __future__ import annotations

import json

import numpy as np

from ..evaluate.metrics import discrimination
from ..frozen import load_frozen_config
from .run import fit_tools, load_set, prepare, score_all, set_thresholds


def main():
    cfg = load_frozen_config()
    cut = json.loads((cfg.out_dir / "study" / "label_check.json").read_text(encoding="utf-8"))["physionet_cut_hours_after_first_positive"]
    tr = prepare(cfg)
    tools, info = fit_tools(tr, cfg, cfg.seed, ["xgb_full", "xgb_nomeas"])
    set_thresholds(tools, tr, info)
    out = {"note": "EXPLORATORY, co-author review after prereg-v1. Aggregates only.", "cut_hours": cut, "eras": {}, "nomeas_truncated": {}}
    for name in ("mimic_iv", "eicu"):
        h, e, _ = load_set(name, cfg)
        r = score_all(tools, h, cfg.tool.window_hours)
        first_pos = h[h["sepsis_label"] == 1].groupby("enc_id")["t"].min()
        fp = h["enc_id"].map(first_pos).to_numpy(dtype=float)
        keep = ~(h["t"].to_numpy() > fp + cut - 1)
        y = h["sepsis_label"].to_numpy()
        out["nomeas_truncated"][name] = {
            m: {"as_labeled": discrimination(y, r[m])["auroc"], "truncated": discrimination(y[keep], r[m][keep])["auroc"]}
            for m in ("xgb_full", "xgb_nomeas")}
        if name == "mimic_iv":
            eras = h["era"].to_numpy()
            for era in sorted(set(eras)):
                m = eras == era
                ne = int((e["era"] == era).sum())
                if ne < 10:
                    continue
                out["eras"][str(era)] = {"stays": ne,
                                         "auroc_as_labeled": discrimination(y[m], r["xgb_full"][m])["auroc"],
                                         "auroc_truncated": discrimination(y[m & keep], r["xgb_full"][m & keep])["auroc"]}
        del h, e, r
    (cfg.out_dir / "study" / "era_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
