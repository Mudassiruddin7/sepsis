"""The verifier on a toy tool whose true dependence on the evidence is known, so every status has an exact expected answer."""
import numpy as np
import pytest

from glassbox.config import VerifyCfg
from glassbox.schema import CANON_VARS, N_TESTABLE, SPEC, STATIC_VARS, V_INDEX
from glassbox.tools.base import E_INDEX, N_EVIDENCE, Explanation, Tool, claims_from_attribution
from glassbox.tools.explainers import random_explanation, textbook_explanation
from glassbox.tools.features import last_observed
from glassbox.verify.controls import InvertedTool, MaskedTool
from glassbox.verify.effects import compute_effects, joint_ablation
from glassbox.verify.faithfulness import (CONTEXT, FAITHFUL, NO_EFFECT, NORMAL, UNOBS, WRONG_DIR, score_explanation)
from glassbox.verify.perturb import perturb_var
from glassbox.windows import CaseBatch

import pandas as pd

L = 4
CFG = VerifyCfg()


def make_batch(rows: list[dict], static: dict | None = None) -> CaseBatch:
    """rows: [{var: [values over the L hours] or scalar (= last hour)}] -> CaseBatch."""
    X = np.full((len(rows), L, len(CANON_VARS)), np.nan, dtype=np.float32)
    for i, r in enumerate(rows):
        for v, val in r.items():
            j = V_INDEX[v]
            if np.isscalar(val):
                X[i, -1, j] = val
            else:
                X[i, :, j] = val
    S = np.zeros((len(rows), len(STATIC_VARS)), dtype=np.float32)
    meta = pd.DataFrame({"enc_id": [f"e{i}" for i in range(len(rows))], "patient_id": "p", "dataset": "toy", "hospital_id": "h",
                         "t": L, "sepsis_label": 0})
    return CaseBatch(X, S, meta)


class Linear(Tool):
    """risk = sigmoid(bias + sum_v w_v * (last_v - ref_v)) over observed variables; the true dependence is w."""
    name = "linear"
    threshold = 0.5

    def __init__(self, w: dict, bias: float = -1.0):
        self.w, self.bias = w, bias

    def predict(self, batch):
        last, _ = last_observed(batch.X)
        z = np.full(len(batch), self.bias)
        for v, w in self.w.items():
            x = last[:, V_INDEX[v]]
            z = z + w * np.where(np.isnan(x), 0.0, x - SPEC[v].reference)
        return (1 / (1 + np.exp(-z))).astype(np.float32)

    def attribution(self, batch):
        return np.zeros((len(batch), N_EVIDENCE), dtype=np.float32)


def cite(*evidence, n=1) -> Explanation:
    ids = np.array([[E_INDEX[e] for e in evidence]] * n, dtype=np.int64)
    return Explanation(ids, np.ones_like(ids, dtype=np.float32), "test")


# ---------------------------------------------------------------------------------------------- perturbations
def test_perturb_ablate_worsen_missing_dose_scope():
    j = V_INDEX["Lactate"]
    X = make_batch([{"Lactate": [1.5, 4.0, np.nan, 5.0]}]).X
    side = np.array([1], dtype=np.int8)
    ab = perturb_var(X, j, side, "ablate")[0, :, j]
    assert np.allclose(ab, [1.5, 1.0, np.nan, 1.0], equal_nan=True)           # abnormal window entries -> 1.0, normal 1.5 untouched
    last = perturb_var(X, j, side, "ablate", scope="last")[0, :, j]
    assert np.allclose(last, [1.5, 4.0, np.nan, 1.0], equal_nan=True)         # only the latest observation
    half = perturb_var(X, j, side, "ablate", dose=0.5)[0, :, j]
    assert np.allclose(half, [1.5, 2.5, np.nan, 3.0], equal_nan=True)          # halfway to the reference
    worse = perturb_var(X, j, side, "worsen")[0, :, j]
    assert np.allclose(worse, [1.5, 5.0, np.nan, 5.0], equal_nan=True)         # towards 5.0, never back toward normal
    assert np.isnan(perturb_var(X, j, side, "missing")[0, :, j]).all()
    assert np.array_equal(X[0, :, j][~np.isnan(X[0, :, j])], np.array([1.5, 4.0, 5.0], dtype=np.float32))   # input untouched


def test_perturb_low_side_and_never_improves_when_worsening():
    j = V_INDEX["MAP"]
    X = make_batch([{"MAP": [40.0, 60.0, 60.0, 65.0]}]).X                      # worsen target is 55; 40 is already worse
    out = perturb_var(X, j, np.array([-1], dtype=np.int8), "worsen")[0, :, j]
    assert np.allclose(out, [40.0, 55.0, 55.0, 55.0])
    ab = perturb_var(X, j, np.array([-1], dtype=np.int8), "ablate")[0, :, j]
    assert np.allclose(ab, [85, 85, 85, 85])


# --------------------------------------------------------------------------------------------- statuses
def test_status_of_every_kind_of_claim():
    tool = Linear({"Lactate": 0.8, "MAP": -0.05, "Creatinine": 0.0})
    b = make_batch([{"Lactate": 4.0, "MAP": 55.0, "Creatinine": 3.0}])
    eff = compute_effects(tool, b, CFG)
    codes = {}
    for name in ("Lactate", "MAP", "Creatinine", "Platelets", "Age"):
        sc = score_explanation(cite(name), eff, 1)
        codes[name] = int(sc.status[0, 0])
    assert codes == {"Lactate": FAITHFUL, "MAP": FAITHFUL, "Creatinine": NO_EFFECT, "Platelets": UNOBS, "Age": CONTEXT}
    normal = make_batch([{"Lactate": 1.2, "MAP": 90.0}])
    sc = score_explanation(cite("MAP"), compute_effects(tool, normal, CFG), 1)
    assert int(sc.status[0, 0]) == NORMAL


def test_wrong_direction_when_tool_responds_backwards():
    tool = Linear({"Lactate": -0.8})                                           # more lactate -> LESS risk (the explanation says otherwise)
    b = make_batch([{"Lactate": 4.0}])
    sc = score_explanation(cite("Lactate"), compute_effects(tool, b, CFG), 1)
    assert int(sc.status[0, 0]) == WRONG_DIR and sc.cases["verdict"].iloc[0] == "flagged"


def test_case_verdicts_and_untestable_only():
    tool = Linear({"Lactate": 0.8})
    b = make_batch([{"Lactate": 4.0, "Creatinine": 3.0}, {"Lactate": 4.0, "Creatinine": 3.0}])
    eff = compute_effects(tool, b, CFG)
    both = score_explanation(cite("Lactate", "Creatinine", n=2), eff, 2)
    assert list(both.cases["verdict"]) == ["flagged", "flagged"] and both.cases["flag_reason"].iloc[0] == "no_effect"
    ok = score_explanation(cite("Lactate", "Age", n=2), eff, 2)
    assert list(ok.cases["verdict"]) == ["faithful", "faithful"]               # untestable items do not count against the tool
    none = score_explanation(cite("Age", n=2), eff, 1)
    assert list(none.cases["verdict"]) == ["no_testable", "no_testable"]


def test_materiality_threshold_scale():
    tool = Linear({"Lactate": 0.05}, bias=-3.0)                                  # tiny dependence
    b = make_batch([{"Lactate": 2.2}])
    eff = compute_effects(tool, b, CFG)
    assert int(score_explanation(cite("Lactate"), eff, 1, thr_scale=0.05).status[0, 0]) == FAITHFUL
    assert int(score_explanation(cite("Lactate"), eff, 1, thr_scale=50).status[0, 0]) == NO_EFFECT


# ------------------------------------------------------------------- redundancy, hidden drivers, coverage
class OrTool(Tool):
    """Alerts if lactate OR creatinine is abnormal: either alone suffices (redundant evidence)."""
    name, threshold = "or", 0.5

    def predict(self, batch):
        last, _ = last_observed(batch.X)
        a = (last[:, V_INDEX["Lactate"]] > 2.0) | (last[:, V_INDEX["Creatinine"]] >= 1.2)
        return np.where(a, 0.9, 0.1).astype(np.float32)

    def attribution(self, batch):
        return np.zeros((len(batch), N_EVIDENCE), dtype=np.float32)


def test_joint_ablation_resolves_redundant_evidence():
    tool = OrTool()
    b = make_batch([{"Lactate": 4.0, "Creatinine": 3.0}])
    eff = compute_effects(tool, b, CFG)
    ex = cite("Lactate", "Creatinine")
    sc = score_explanation(ex, eff, 2, joint_ablation(tool, b, ex, eff, 2))
    assert list(sc.status[0]) == [NO_EFFECT, NO_EFFECT]                        # each alone is not necessary ...
    assert bool(sc.cases["joint_ok"].iloc[0]) is True                          # ... but removing both removes the alert


def test_hidden_driver_and_coverage():
    tool = Linear({"Lactate": 0.8, "Creatinine": 2.0})                          # creatinine effect 2.0*2.1 = 4.2 logits > lactate 0.8*3.0 = 2.4
    b = make_batch([{"Lactate": 4.0, "Creatinine": 3.0}])
    eff = compute_effects(tool, b, CFG)
    sc = score_explanation(cite("Lactate"), eff, 1)
    c = sc.cases.iloc[0]
    assert c["top_driver"] == "Creatinine" and not c["top_driver_cited"] and 0 < c["coverage"] < 1
    assert bool(score_explanation(cite("Creatinine"), eff, 1).cases["top_driver_cited"].iloc[0])


# -------------------------------------------------------------------------------------------- known-answer edits
def test_masked_tool_alpha_scales_effects_and_alpha1_ignores_evidence():
    base = Linear({"Lactate": 0.8, "MAP": -0.05})
    b = make_batch([{"Lactate": 4.0, "MAP": 55.0}] * 3)
    d0 = compute_effects(base, b, CFG, modes=("ablate",)).d["ablate"][:, V_INDEX["Lactate"]]
    for a in (0.25, 0.5, 0.75):
        da = compute_effects(MaskedTool(base, a), b, CFG, modes=("ablate",)).d["ablate"][:, V_INDEX["Lactate"]]
        assert np.allclose(da, (1 - a) * d0, atol=1e-6)
    d1 = compute_effects(MaskedTool(base, 1.0), b, CFG, modes=("ablate",)).d["ablate"][:, V_INDEX["Lactate"]]
    assert np.allclose(d1, 0.0)
    sc = score_explanation(cite("Lactate", n=3), compute_effects(MaskedTool(base, 1.0), b, CFG), 1)
    assert set(sc.status[:, 0]) == {NO_EFFECT}


def test_inverted_tool_is_flagged_wrong_direction():
    base = Linear({"Lactate": 0.8}, bias=-1.0)
    base.threshold = 0.3
    b = make_batch([{"Lactate": 4.0}] * 2)
    inv = InvertedTool(base)
    assert inv.predict(b)[0] < base.predict(b)[0]                               # abnormal evidence now lowers the risk
    sc = score_explanation(cite("Lactate", n=2), compute_effects(inv, b, CFG), 1)
    assert set(sc.status[:, 0]) == {WRONG_DIR}


# ---------------------------------------------------------------------------------------- explanation sources
def test_baseline_explainers_cite_only_abnormal_observed_testable_evidence():
    b = make_batch([{"Lactate": 4.0, "MAP": 55.0, "HR": 70.0, "Creatinine": 0.8, "Hgb": 7.0}] * 5)
    for ex in (textbook_explanation(b, 5), random_explanation(b, 5, seed=1)):
        cited = {int(i) for i in ex.ids.ravel() if i >= 0}
        assert cited <= {E_INDEX["Lactate"], E_INDEX["MAP"]}                    # HR/Creatinine normal, Hgb has no direction
        assert (ex.ids < N_TESTABLE).all()
    tb = textbook_explanation(b, 2)
    assert tb.ids[0, 0] == E_INDEX["MAP"] or tb.ids[0, 0] == E_INDEX["Lactate"]


def test_claims_from_attribution_keeps_only_positive_and_orders():
    a = np.zeros((1, N_EVIDENCE))
    a[0, 3], a[0, 5], a[0, 7] = 0.2, 0.9, -0.5
    ex = claims_from_attribution(a, 3)
    assert list(ex.ids[0]) == [5, 3, -1]


def test_draws_edit_for_labs_with_normal_latest_value():
    """The split explanation needs the draws edit for every measured lab, not only for labs whose latest value is abnormal."""
    class Drawn(Linear):
        def predict(self, batch):
            seen = ~np.isnan(batch.X[:, :, V_INDEX["Lactate"]]).all(1)
            return (1 / (1 + np.exp(-(self.bias + 2.0 * seen)))).astype(np.float32)

    tool, b = Drawn({}), make_batch([{"Lactate": 1.2, "MAP": 55.0}])
    j, k = V_INDEX["Lactate"], V_INDEX["MAP"]
    base = compute_effects(tool, b, CFG, modes=("ablate", "missing"))
    assert np.isnan(base.d["missing"][0, j]) and np.isfinite(base.d["missing"][0, k])
    full = compute_effects(tool, b, CFG, modes=("ablate", "missing"), missing_all_observed=True)
    assert full.d["missing"][0, j] <= -full.thr[0]                      # deleting the draws lowers the risk
    assert np.isnan(full.d["ablate"][0, j])                             # no value edit for a normal value
    assert full.d["missing"][0, k] == base.d["missing"][0, k]           # abnormal labs unchanged
    assert np.isnan(full.d["missing"][0, V_INDEX["Creatinine"]])        # unmeasured labs stay untested
