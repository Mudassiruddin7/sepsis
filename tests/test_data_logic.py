"""Unit tests for the dataset-independent logic: windows, SOFA, Sepsis-3 timing, Challenge utility."""
import numpy as np
import pandas as pd
import pytest

from glassbox.config import Sepsis3Cfg
from glassbox.data import sepsis3 as s3
from glassbox.data.sofa import cv_points, resp_points, sofa_hourly
from glassbox.evaluate.metrics import normalized_utility, patient_utility
from glassbox.schema import CANON_VARS, STATIC_VARS, V_INDEX
from glassbox.windows import build_batch, check_hourly


# ------------------------------------------------------------------------------------------ windows
def _toy_hourly():
    rows = []
    for enc, T in (("a", 5), ("b", 3)):
        for t in range(T):
            r = {"enc_id": enc, "patient_id": enc, "dataset": "toy", "hospital_id": "h", "t": t, "sepsis_label": 0}
            r.update({v: np.nan for v in CANON_VARS})
            r.update({v: 0.0 for v in STATIC_VARS})
            r["HR"] = 100.0 + t + (1000 if enc == "b" else 0)
            rows.append(r)
    return pd.DataFrame(rows)


def test_window_padding_and_encounter_boundary():
    h = _toy_hourly()
    check_hourly(h)
    b = build_batch(h, np.array([3, 5]), L=4)          # row 3 = a@t3 ; row 5 = b@t0
    hr = V_INDEX["HR"]
    assert list(b.X[0, :, hr]) == [100, 101, 102, 103]  # full window inside encounter a
    assert np.isnan(b.X[1, :3, hr]).all() and b.X[1, 3, hr] == 1100  # nothing from encounter a leaks into b's window


def test_check_hourly_rejects_gaps():
    h = _toy_hourly().drop(index=2).reset_index(drop=True)
    with pytest.raises(ValueError):
        check_hourly(h)


# ---------------------------------------------------------------------------------------------- SOFA
def test_sofa_points():
    assert list(resp_points([350, 250, 150, 90], [1, 1, 1, 1], [0, 0, 1, 1])) == [1, 2, 3, 4]
    assert list(resp_points([150], [1], [0])) == [2]                      # no ventilator -> capped at 2
    assert list(cv_points([65, 80, 80, 80], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0.05, 0.2])) == [1, 0, 3, 4]
    assert cv_points([90], [3], [0], [0], [0])[0] == 2                     # dopamine <= 5 -> 2


def test_sofa_hourly_uses_trailing_24h_worst_and_missing_is_normal():
    n = 30
    comp = pd.DataFrame({"enc_id": ["x"] * n, "t": range(n)})
    comp["platelets"] = np.nan
    comp.loc[2, "platelets"] = 40.0                                        # SOFA coag 3 at hour 2
    comp["creatinine"] = np.nan
    out = sofa_hourly(comp)
    assert out["sofa"].iloc[0] == 0 and out["sofa"].iloc[2] == 3
    assert out["sofa"].iloc[25] == 3 and out["sofa"].iloc[26] == 0          # persists 24 h, then drops


# ------------------------------------------------------------------------------------------ Sepsis-3
CFG = Sepsis3Cfg()


def test_suspicion_timing_rules():
    assert s3.suspicion_times([10], [30], CFG) == [10]          # antibiotic first, culture 20 h later (<= 24)
    assert s3.suspicion_times([10], [40], CFG) == []            # culture 30 h later (> 24)
    assert s3.suspicion_times([80], [10], CFG) == [10]          # culture first, antibiotic 70 h later (<= 72)
    assert s3.suspicion_times([100], [10], CFG) == []           # 90 h later (> 72)
    assert s3.suspicion_times([12, 5], None, CFG, require_culture=False) == [5]


def test_sepsis_onset_window_and_min_rule():
    sofa = np.zeros(60)
    sofa[20:] = 3
    onset, susp, s = s3.sepsis_onset([30.0], sofa, CFG)          # SOFA>=2 from h20, inside [6, 42]
    assert (onset, susp, s) == (20.0, 30.0, 3.0)                 # t_sepsis = min(t_suspicion, t_SOFA)
    onset, *_ = s3.sepsis_onset([10.0], sofa, CFG)               # window [-14, 22] -> SOFA>=2 first at 20 > suspicion
    assert onset == 10.0
    assert np.isnan(s3.sepsis_onset([50.0], np.zeros(60), CFG)[0])   # no organ dysfunction -> not Sepsis-3
    assert np.isnan(s3.sepsis_onset([5.0], sofa, CFG)[0])        # SOFA rises at 20, window ends at 17


def test_hourly_labels_six_hours_before_onset():
    grid = pd.DataFrame({"enc_id": ["a"] * 10 + ["b"] * 3, "t": list(range(10)) + list(range(3))})
    y = s3.hourly_labels(grid, pd.Series({"a": 8.0, "b": np.nan}), before=6)
    assert list(y[:10]) == [0, 0, 1, 1, 1, 1, 1, 1, 1, 1] and y[10:].sum() == 0


# ---------------------------------------------------------------------------------------------- utility
def test_challenge_utility_values():
    labels = np.zeros(40, dtype=int)
    labels[20:] = 1                                     # first label at 20 -> t_sepsis = 26; window [t_sepsis-12, t_sepsis+3]
    # Every hour is scored on its own: TP rewards fall linearly from 1 (t=20) to 0 (t=29) -> alerting all of 20..29 gives 5.0
    p = np.zeros(40, dtype=bool)
    p[20:30] = True
    assert patient_utility(labels, p) == pytest.approx(5.0)
    # a lone alert at t=20 earns 1.0 but each of the 9 missed hours 21..29 costs (2/9)*k  ->  1 - 10 = -9
    p1 = np.zeros(40, dtype=bool)
    p1[20] = True
    assert patient_utility(labels, p1) == pytest.approx(-9.0)
    # 12 h early earns nothing (reward 0); missed hours still cost
    p2 = np.zeros(40, dtype=bool)
    p2[14] = True
    assert patient_utility(labels, p2) == pytest.approx(-10.0)
    assert patient_utility(labels, np.zeros(40)) == pytest.approx(-10.0)      # doing nothing on a septic patient
    assert patient_utility(np.zeros(40), np.ones(40)) == pytest.approx(-0.05 * 40)   # false alarms


def test_normalised_utility_bounds():
    labels = np.zeros(60, dtype=int)
    labels[30:] = 1
    healthy = np.zeros(60, dtype=int)
    best = np.zeros(60, dtype=bool)
    t_sepsis = 36
    best[t_sepsis - 12: t_sepsis + 4] = True
    groups_best = [(labels, best), (healthy, np.zeros(60, dtype=bool))]
    groups_none = [(labels, np.zeros(60, dtype=bool)), (healthy, np.zeros(60, dtype=bool))]
    assert normalized_utility(groups_best) == pytest.approx(1.0)
    assert normalized_utility(groups_none) == pytest.approx(0.0)
