"""Statistics helpers, dataset registry, the PhysioNet parser, feature/attribution plumbing, and (if the data is present) the real loaders."""
import numpy as np
import pandas as pd
import pytest

from glassbox.config import Config, ToolCfg, load_config
from glassbox.data import registry
from glassbox.data.physionet2019 import load_set
from glassbox.schema import CANON_VARS, STATIC_VARS, V_INDEX
from glassbox.tools.base import N_EVIDENCE
from glassbox.tools.features import evidence_map, feature_matrix, feature_names, window_features
from glassbox.tools.rules import SepsisOrganRule, SIRSTool
from glassbox.tools.xgb_tool import XGBTool, train_booster
from glassbox.verify.robustness import fleiss_kappa
from glassbox.verify.stats import auroc_two_samples, cluster_bootstrap_ci, diagnosticity, homogeneity_test, wilson
from glassbox.windows import CaseBatch


# ------------------------------------------------------------------------------------------------- statistics
def test_wilson_and_diagnosticity_and_auroc():
    lo, hi = wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.404, 0.596), abs=1e-3)
    assert np.isnan(wilson(0, 0)[0])
    assert diagnosticity([1, 1, 0], [0, 1, 1]) == pytest.approx((1 + 0.5 + 0) / 3)      # ties count half
    assert diagnosticity([0.5] * 4, [0.5] * 4) == 0.5                                     # uninformative metric = 0.5
    assert auroc_two_samples([3, 4, 5], [1, 2, 3]) == pytest.approx(8.5 / 9)          # 8 wins + 1 tie (half) of 9 pairs
    assert auroc_two_samples([2, 3], [0, 1]) == 1.0 and auroc_two_samples([0, 1], [2, 3]) == 0.0


def test_fleiss_kappa_and_homogeneity_and_cluster_bootstrap():
    perfect = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1]])
    assert fleiss_kappa(perfect, 2) == pytest.approx(1.0)
    assert homogeneity_test([50, 50], [100, 100])["p"] == pytest.approx(1.0)
    assert homogeneity_test([90, 10], [100, 100])["p"] < 1e-6
    vals = np.r_[np.ones(50), np.zeros(50)]
    lo, hi = cluster_bootstrap_ci(vals, np.repeat(np.arange(20), 5), B=300, seed=1)
    assert lo < 0.5 < hi


# -------------------------------------------------------------------------------------------------- registry
def test_registry_uses_only_the_three_paper_datasets_and_excludes_amsterdam():
    assert set(registry.DATASETS) == {"physionet_a", "physionet_b", "mimic_iv", "eicu"}
    assert "amsterdamumcdb" in registry.EXCLUDED
    with pytest.raises(KeyError):
        registry.load_cached("amsterdamumcdb", Config())
    for d in registry.DATASETS.values():
        assert d.evidence, f"{d.key} must record the paper evidence that justifies using it"


def test_config_loads_and_resolves_paths_relative_to_project():
    cfg = load_config()
    assert cfg.path("physionet2019").name == "training"
    assert cfg.verify.min_effect_abs < 0.005            # floor must stay far below the ~0.03 alert scale
    assert cfg.tool.neg_subsample == 1.0                 # calibrated risk scores


# --------------------------------------------------------------------------------------- PhysioNet parser
HEADER = ("HR|O2Sat|Temp|SBP|MAP|DBP|Resp|EtCO2|BaseExcess|HCO3|FiO2|pH|PaCO2|SaO2|AST|BUN|Alkalinephos|Calcium|Chloride|Creatinine|"
          "Bilirubin_direct|Glucose|Lactate|Magnesium|Phosphate|Potassium|Bilirubin_total|TroponinI|Hct|Hgb|PTT|WBC|Fibrinogen|Platelets|"
          "Age|Gender|Unit1|Unit2|HospAdmTime|ICULOS|SepsisLabel")


def _psv(rows):
    cols = HEADER.split("|")
    lines = [HEADER]
    for r in rows:
        lines.append("|".join(str(r.get(c, "NaN")) for c in cols))
    return "\n".join(lines) + "\n"


def test_physionet_parser(tmp_path):
    (tmp_path / "p000001.psv").write_text(_psv([{"HR": 80, "Age": 60, "Gender": 1, "HospAdmTime": -3, "ICULOS": 1, "SepsisLabel": 0},
                                                 {"HR": 90, "Lactate": 2.5, "Age": 60, "Gender": 1, "HospAdmTime": -3, "ICULOS": 2, "SepsisLabel": 1}]))
    (tmp_path / "p000002.psv").write_text(_psv([{"HR": 70, "Age": 30, "Gender": 0, "HospAdmTime": -1, "ICULOS": 5, "SepsisLabel": 0}]))
    h, e = load_set(tmp_path, "A")
    assert len(h) == 3 and list(e["n_hours"]) == [2, 1]
    assert list(h["t"]) == [0, 1, 0] and list(h["ICULOS"]) == [1, 2, 5]                # t = record index, ICULOS kept as a feature
    assert h["Lactate"].notna().sum() == 1 and e.set_index("enc_id").loc["physionet_a:p000001", "first_label_hour"] == 1
    assert bool(e["sepsis"].iloc[0]) and not bool(e["sepsis"].iloc[1])
    assert h["enc_id"].iloc[0] == "physionet_a:p000001" and (h["hospital_id"] == "BIDMC").all()


# ------------------------------------------------------------------------------------------------- rules
def _batch(X_last: dict) -> CaseBatch:
    X = np.full((1, 4, len(CANON_VARS)), np.nan, dtype=np.float32)
    for v, x in X_last.items():
        X[0, -1, V_INDEX[v]] = x
    return CaseBatch(X, np.zeros((1, len(STATIC_VARS)), dtype=np.float32), pd.DataFrame({"enc_id": ["x"]}))


def test_rule_tools_fire_on_the_documented_criteria():
    sirs, organ = SIRSTool(), SepsisOrganRule()
    assert bool(sirs.alerts(_batch({"HR": 100, "Resp": 24}))[0])                    # 2 of 4 criteria
    assert not bool(sirs.alerts(_batch({"HR": 100}))[0])                             # only 1
    assert bool(sirs.alerts(_batch({"Temp": 39.0, "WBC": 3.0}))[0])                  # temperature + leukopenia
    assert bool(organ.alerts(_batch({"MAP": 60, "Lactate": 3.0}))[0])
    assert not bool(organ.alerts(_batch({"MAP": 60, "Creatinine": 1.5}))[0])         # creatinine needs >= 2.0
    a = sirs.attribution(_batch({"HR": 100, "Resp": 24, "Temp": 37.0}))
    assert a[0, V_INDEX["HR"]] > 0 and a[0, V_INDEX["Resp"]] > 0 and a[0, V_INDEX["Temp"]] == 0


# ------------------------------------------------------------------------------ features + SHAP additivity
def test_window_features_and_evidence_map():
    X = np.full((1, 4, len(CANON_VARS)), np.nan, dtype=np.float32)
    X[0, :, V_INDEX["HR"]] = [np.nan, 80, np.nan, 100]
    F = window_features(X).reshape(1, len(CANON_VARS), 6)[0, V_INDEX["HR"]]          # last, hrs_since, min, max, mean, n_obs
    assert list(F) == [100, 0, 80, 100, 90, 2]
    M = evidence_map(True)
    assert M.shape == (len(feature_names(True)), N_EVIDENCE) and (M.sum(axis=1) == 1).all()


def test_treeshap_evidence_attribution_adds_up_to_the_model_output():
    rng = np.random.default_rng(0)
    n = 400
    X = np.full((n, 6, len(CANON_VARS)), np.nan, dtype=np.float32)
    lac = rng.normal(2, 1.2, n).clip(0.3, 12)
    X[:, :, V_INDEX["Lactate"]] = np.where(rng.random((n, 6)) < 0.5, lac[:, None], np.nan)
    X[:, :, V_INDEX["HR"]] = rng.normal(85, 15, (n, 6))
    S = np.zeros((n, len(STATIC_VARS)), dtype=np.float32)
    S[:, 0] = rng.integers(30, 90, n)
    b = CaseBatch(X, S, pd.DataFrame({"enc_id": [f"e{i}" for i in range(n)]}))
    y = (lac + rng.normal(0, 1, n) > 3).astype(np.float32)
    F = feature_matrix(b, True)
    booster = train_booster(F, y, F, y, ToolCfg(n_estimators=30, max_depth=3), seed=0, use_context=True)
    tool = XGBTool(booster, True, 0.3)
    A = tool.attribution(b)
    import xgboost as xgb
    dm = xgb.DMatrix(F, feature_names=feature_names(True))
    contrib = booster.predict(dm, pred_contribs=True)
    margin = booster.predict(dm, output_margin=True)
    assert A.shape == (n, N_EVIDENCE)
    assert np.allclose(A.sum(axis=1) + contrib[:, -1], margin, atol=1e-3)               # per-evidence SHAP + bias = log-odds
    assert np.abs(A[:, V_INDEX["Lactate"]]).mean() > np.abs(A[:, V_INDEX["HR"]]).mean()   # lactate is what the label depends on
    assert 0 <= tool.predict(b).min() and tool.predict(b).max() <= 1


# ------------------------------------------------------------------------- real loaders (skipped if absent)
_CFG = load_config()
MIMIC = _CFG.path("mimic_iv_demo")
EICU = _CFG.path("eicu_demo")


@pytest.mark.skipif(not MIMIC.exists(), reason="MIMIC-IV demo zip not present")
def test_mimic_iv_demo_loader():
    from glassbox.data.mimic_iv import load_mimic_iv

    h, e = load_mimic_iv(MIMIC)
    assert len(e) == 140 and e["patient_id"].nunique() == 100                            # the demo has 100 patients / 140 ICU stays
    assert 20 <= int(e["sepsis"].sum()) <= 60                                             # Sepsis-3 prevalence in the plausible ICU range
    assert h["Lactate"].dropna().between(0.2, 25).all() and 55 < h["HR"].median() < 110    # canonical units
    assert (h.groupby("enc_id")["t"].apply(lambda t: (t.diff().dropna() == 1).all())).all()


@pytest.mark.skipif(not EICU.exists(), reason="eICU demo zip not present")
def test_eicu_demo_loader():
    from glassbox.data.eicu import load_eicu

    h, e = load_eicu(EICU)
    assert len(e) == 2508 and e["hospital_id"].nunique() == 186                          # 2,520 stays minus 12 with unit discharge at minute 0 (zero-length)
    assert 100 <= int(e["sepsis"].sum()) <= 600
    assert h["Temp"].dropna().between(32, 42).all() and h["Lactate"].dropna().median() < 3
