"""The 'model built for this study': gradient-boosted trees on 24 h window features, explained with TreeSHAP.

XGBoost computes exact TreeSHAP values itself (``pred_contribs=True``), so no extra dependency is needed.  SHAP is
reported per *evidence item*: the contributions of all summary features derived from one variable (last value, min,
max, mean, hours since last measurement, number of measurements) are summed - the way a clinician-facing "why" panel
would show "lactate", not "lactate__max".  That deliberately keeps *value* and *measurement-pattern* contributions
together so the verifier can test whether the value really is what mattered.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import xgboost as xgb

from ..config import ToolCfg
from ..windows import CaseBatch
from .base import Tool
from .features import evidence_map, feature_matrix, feature_names


class XGBTool(Tool):
    def __init__(self, booster: xgb.Booster, use_context: bool = True, threshold: float = 0.05, name: str = "xgb_shap",
                 info: dict | None = None):
        self.booster = booster
        self.info = info or {}
        self.use_context = use_context
        self.threshold = threshold
        self.name = name
        self._M = evidence_map(use_context)

    def _dm(self, batch: CaseBatch) -> xgb.DMatrix:
        return xgb.DMatrix(feature_matrix(batch, self.use_context), feature_names=feature_names(self.use_context))

    def predict(self, batch: CaseBatch) -> np.ndarray:
        if len(batch) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.booster.predict(self._dm(batch)).astype(np.float32)

    def attribution(self, batch: CaseBatch) -> np.ndarray:
        """Per-evidence TreeSHAP contribution to the log-odds of sepsis (positive = pushes the risk up)."""
        contrib = self.booster.predict(self._dm(batch), pred_contribs=True)[:, :-1]     # drop the bias column
        return (contrib @ self._M).astype(np.float32)

    # ------------------------------------------------------------------------------------------ persistence
    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(directory / f"{self.name}.json"))
        (directory / f"{self.name}.meta.json").write_text(json.dumps(
            {"threshold": self.threshold, "use_context": self.use_context, "name": self.name, "info": self.info}), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, name: str = "xgb_shap") -> "XGBTool":
        directory = Path(directory)
        meta = json.loads((directory / f"{name}.meta.json").read_text(encoding="utf-8"))
        b = xgb.Booster()
        b.load_model(str(directory / f"{name}.json"))
        return cls(b, meta["use_context"], meta["threshold"], meta["name"], meta.get("info", {}))


def train_booster(Ftr: np.ndarray, ytr: np.ndarray, Fva: np.ndarray, yva: np.ndarray, cfg: ToolCfg, seed: int,
                  use_context: bool, sample_weight: np.ndarray | None = None) -> xgb.Booster:
    names = feature_names(use_context)
    dtr = xgb.DMatrix(Ftr, label=ytr, weight=sample_weight, feature_names=names)
    dva = xgb.DMatrix(Fva, label=yva, feature_names=names)
    params = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device=cfg.device,
                  max_depth=cfg.max_depth, eta=cfg.learning_rate, subsample=0.8, colsample_bytree=0.6,
                  min_child_weight=5, reg_lambda=1.0, seed=seed, nthread=os.cpu_count() or 4)
    return xgb.train(params, dtr, num_boost_round=cfg.n_estimators, evals=[(dva, "val")],
                     early_stopping_rounds=30, verbose_eval=False)
