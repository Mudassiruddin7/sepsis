"""Integration smoke tests on synthetic data: the whole verification block, including the multi-hospital branch, and report rendering."""
import json

import numpy as np
import pandas as pd
import pytest

from glassbox import pipeline as P
from glassbox.config import Config, load_config
from glassbox.experiments import clean, verify_block
from glassbox.schema import CANON_VARS, SPEC, STATIC_VARS
from glassbox.tools.rules import SepsisOrganRule, SIRSTool
from glassbox.windows import check_hourly


def synthetic_hourly(n_enc: int = 90, hours: int = 30, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_enc):
        sick = rng.random() < 0.4
        for t in range(hours):
            r = {"enc_id": f"toy:{i}", "patient_id": f"toy:{i // 2}", "dataset": "toy", "hospital_id": f"h{i % 3}", "t": t,
                 "sepsis_label": int(sick and t >= 15)}
            for v in CANON_VARS:
                r[v] = np.nan
            r["HR"] = rng.normal(105 if sick else 80, 8)
            r["Resp"] = rng.normal(26 if sick else 16, 3)
            r["MAP"] = rng.normal(62 if sick else 85, 6)
            if t % 6 == 0:
                r["Lactate"] = rng.normal(3.5 if sick else 1.0, 0.5)
                r["WBC"] = rng.normal(15 if sick else 8, 2)
            r.update({"Age": 60.0, "Gender": 1.0, "HospAdmTime": -5.0, "ICULOS": t + 1.0})
            rows.append(r)
    h = pd.DataFrame(rows)
    for c in CANON_VARS:
        h[c] = h[c].astype("float32")
    enc = h.groupby("enc_id").agg(patient_id=("patient_id", "first"), hospital_id=("hospital_id", "first")).reset_index()
    return h, enc


@pytest.mark.parametrize("tool_cls", [SIRSTool, SepsisOrganRule])
def test_verify_block_on_synthetic_multi_hospital_data(tool_cls, tmp_path):
    cfg = Config()
    cfg.report.n_boot = 50
    h, enc = synthetic_hourly()
    check_hourly(h)
    tool = tool_cls()
    risk = P.score_rows(tool, h, cfg.tool.window_hours)
    block, batch = verify_block(tool, "toy", h, enc, cfg, risk, tmp_path)
    assert batch is not None and block["n_cases"] > 10
    assert block["case_faithful_rate"] == pytest.approx(1.0)                   # rule explanations are faithful by construction
    assert "hospitals" in block and block["hospitals"]["n_hospitals_with_cases"] == 3
    assert {"by_evidence", "by_system", "true_vs_false_alerts", "claim_status_counts"} <= set(block)
    assert (tmp_path / f"{tool.name}__toy__cases.parquet").exists()
    json.dumps(clean(block))                                                    # everything must be JSON-serialisable


def test_config_has_every_field_the_pipeline_reads():
    cfg = Config()
    for path in ["report.n_boot", "verify.min_effect_abs", "verify.min_effect_rel", "verify.k_claims", "verify.scope", "verify.n_retrain_models",
                 "verify.max_cases_per_dataset", "verify.first_alert_only", "verify.min_hours_before_alert", "verify.dose_fractions",
                 "tool.window_hours", "tool.train_frac", "tool.val_frac", "tool.neg_subsample", "tool.use_context_features", "tool.device",
                 "sepsis3.eicu_infection_rule", "sepsis3.abx_routes", "report.tool_name", "report.intended_use", "seed"]:
        obj = cfg
        for part in path.split("."):
            assert hasattr(obj, part), f"config is missing {path}"
            obj = getattr(obj, part)


def test_report_builds_from_real_results_if_present(tmp_path):
    cfg = load_config()
    p = cfg.out_dir / "results.json"
    if not p.exists():
        pytest.skip("run `python -m glassbox run` first")
    from glassbox.report.document import build_document
    from glassbox.report.render import to_html, _md_blocks

    res = json.loads(p.read_text(encoding="utf-8"))
    doc = build_document(res, cfg)
    flat = json.dumps(doc)
    assert any(b["type"] == "callout" and "intended use" in b["text"] and "does not determine regulatory status" in b["text"] for b in doc)
    assert "device function" in flat and "Example 11" in flat                                # the guidance's alert branch is still stated ...
    assert "evaluated as a time-critical alert" not in flat                                   # ... but never assumed for this tool (corrected claim)
    assert "5. Explanations written by an LLM" in flat and "7. Reproducibility" in flat
    md = _md_blocks(doc, {f: f"figures/{f}_light.png" for f in ("headline", "sources", "evidence", "validity", "threshold")})
    assert "AmsterdamUMCdb" in md and "stable property" in md
    html = to_html(doc, {f: {"light": b"x", "dark": b"y"} for f in ("headline", "sources", "evidence", "validity", "threshold")}, "t", "s")
    assert html.count("<figure>") == 5 and "prefers-color-scheme: dark" in html
