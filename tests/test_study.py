"""Known-answer tests for the pre-registered study code (synthetic data only)."""
import numpy as np
import pandas as pd

from glassbox.config import Sepsis3Cfg
from glassbox.data.sepsis3 import ricu_onset, sepsis_onset
from glassbox.study import metrics as M
from glassbox.study.tools import N_STATS, REF_ALL, mode_columns, transform
from glassbox.schema import N_VARS, STATIC_VARS


def test_ricu_rule_uses_first_window_and_increase_over_running_minimum():
    cfg = Sepsis3Cfg()
    sofa = np.array([3, 3, 3, 3, 3, 3], float)            # chronically 3: absolute rule fires, increase rule does not
    assert np.isnan(ricu_onset([2.0], sofa, cfg)[0]) and not np.isnan(sepsis_onset([2.0], sofa, cfg)[0])
    sofa = np.array([0, 0, 1, 2, 2, 2], float)            # rises by 2 at hour 3
    assert ricu_onset([5.0], sofa, cfg)[0] == 3.0
    assert np.isnan(ricu_onset([], sofa, cfg)[0])
    late = np.zeros(200); late[150:] = 4                  # second episode at 150 h is ignored (first window only)
    assert np.isnan(ricu_onset([10.0, 150.0], late, cfg)[0]) and not np.isnan(sepsis_onset([10.0, 150.0], late, cfg)[0])


def test_feature_modes_hide_measurement_in_nomeas():
    F = np.full((2, N_VARS * N_STATS + len(STATIC_VARS)), np.nan, np.float32)
    F[:, N_VARS * N_STATS:] = 1.0
    nm = transform(F, "nomeas")
    assert not np.isnan(nm).any()                         # missingness invisible
    assert np.allclose(nm[0, :4], REF_ALL[0])             # imputed with the reference value
    assert len(mode_columns("measonly")) == N_VARS * 2 + len(STATIC_VARS)


def test_lvf_alert_definition():
    cases = pd.DataFrame({"top1_status": [0, 1, 0], "face_score": [1, 0, 1]})
    claims = pd.DataFrame({"case": [0, 0, 1, 1, 2], "evidence": ["Lactate", "HR", "Lactate", "Bilirubin_total", "HR"],
                           "status": ["faithful", "no_effect", "faithful", "no_effect", "faithful"],
                           "d_missing": [0.0, 0.0, 0.0, -0.5, 0.0], "thr": [0.1] * 5})
    a = M.alert_table(cases, claims)
    assert a["LVF_alert"].tolist()[:2] == [1.0, 0.0] and np.isnan(a["LVF_alert"].iloc[2])   # alert 2 cites no lab
    assert a["lab_category"].tolist() == [1, 2, 0]
    assert M.lab_claims(claims)["lab_class"].tolist() == ["value_faithful", "value_faithful", "measurement_driven"]


def test_statistics_known_answers():
    assert M.fleiss_kappa(np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]]), 3) == 1.0
    Y = np.array([[1, 1], [2, 2], [3, 3]], float)
    assert abs(M.icc_2_1(Y) - 1.0) < 1e-12
    adj = M.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06
    v = np.r_[np.ones(500), np.zeros(500)]
    d = M.boot_diff(v, np.arange(1000), np.zeros(1000), np.arange(1000), B=200)
    assert d["diff"] == 0.5 and d["ci"][0] > 0.4 and d["p"] < 0.01


def test_weighted_auroc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000).astype(float)
    r = np.round(rng.random(3000) + 0.3 * y, 1)          # heavy ties
    u, inv = np.unique(r, return_inverse=True)
    assert abs(M._wauroc(y, inv, len(u), np.ones(3000)) - roc_auc_score(y, r)) < 1e-12
    out = M.auroc_paired_boot(y, r, r, np.arange(3000), B=20)
    assert out["diff"] == 0 and out["ci"] == [0.0, 0.0]
