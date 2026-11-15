"""Transcription checker, narrator plumbing (with fakes: no network), frozen-config lock, and data-egress guard."""
import dataclasses as dc
import json
from types import SimpleNamespace

import pytest

from glassbox.config import Config, LLMCfg, TranscriptionCfg, load_config
from glassbox.frozen import FROZEN_YAML, LOCK, FrozenConfigError, freeze, load_frozen_config, verify
from glassbox.frozen import checker_sha256 as checker_sha256_frozen
from glassbox.llm import controls, narrate
from glassbox.llm.run import checker_sha256 as checker_sha256_run
from glassbox.llm.run import open_access
from glassbox.llm.transcription import check, parse

CFG = TranscriptionCfg()


def item(name, phrase, value, unit, kind="clinical", sex=None):
    return {"name": name, "phrase": phrase, "value": value, "unit": unit, "kind": kind, "sex": sex}


FACTS = {"risk_pct": 3.4, "threshold_pct": 2.7, "items": [item("Lactate", "lactate", 4.2, "mmol/L"), item("HR", "heart rate", 112, "bpm"),
                                                           item("ICULOS", "time in the ICU", 40, "hours", "context")]}
FACTS2 = {"risk_pct": 12.0, "threshold_pct": 2.7, "items": [
    item("pH", "pH", 7.31, ""), item("FiO2", "FiO2", 60, "%"), item("Age", "age", 63, "years", "context"),
    item("Creatinine", "creatinine", None, "mg/dL"), item("Gender", "sex", None, "", "context", "male")]}


# ------------------------------------------------------------------------------------- checker on templates
@pytest.mark.parametrize("facts", [FACTS, FACTS2])
@pytest.mark.parametrize("style", CFG.template_styles)
def test_faithful_templates_pass(facts, style):
    r = check(controls.render(facts, style), facts)
    assert r["pass"], (style, r)


def test_every_corruption_is_flagged_for_the_right_reason():
    val = controls.validate_checker([FACTS, FACTS2], CFG)
    assert val["specificity"]["overall"] == 1.0
    for kind, s in val["sensitivity"].items():
        if s["n"]:
            assert s["rate_right_reason"] == 1.0, (kind, s)
    assert val["gate_ok"]


# ------------------------------------------------------------- free-form text the templates never produce
@pytest.mark.parametrize("text,expected", [
    ("The model puts sepsis risk at 3.4%, above the 2.7% alert threshold, driven by a lactate of 4.2 mmol/L, a heart rate of 112 bpm "
     "and 40 hours in the ICU.", set()),
    ("A lactate of 4.2 mmol/L (the strongest factor) and a heart rate of 112 bpm raised the risk; so did the 40 hours already spent in "
     "the ICU. Risk is 3.4% versus a threshold of 2.7%.", set()),
    ("Lactate of 4.2 mmol/L was reassuring, while heart rate 112 bpm raised the risk. Time in the ICU of 40 hours also did. Risk 3.4%.",
     {"polarity_error"}),
    ("Lactate 4.2 mmol/L and heart rate 112 bpm raised the risk, along with a fever of 39 C.", {"unsupported_evidence"}),
    ("A lactate of 4 mmol/L and heart rate of 112 bpm raised the risk.", {"value_mismatch"}),
    ("Lactate of 4.2 mg/dL and heart rate of 112 bpm raised the risk.", {"unit_mismatch"}),
    ("Heart rate of 112 bpm and 40 hours in the ICU raised the risk.", {"top1_omitted"}),
    ("Lactate 4.2 mmol/L and heart rate 112 bpm raised the sepsis risk of 5%, suggesting pneumonia.", {"risk_mismatch", "unsupported_claim"}),
    ("Lactate 4.2 mmol/L and heart rate 112 bpm raised the risk. You should start antibiotics.", {"advice_added"}),
])
def test_free_form_phrasing(text, expected):
    assert set(check(text, FACTS)["errors"]) == expected, text


def test_naming_an_item_without_its_value_is_reported_but_not_a_failure():
    r = check("Lactate and heart rate of 112 bpm raised the risk. Risk was 3.4%.", FACTS)
    assert r["pass"] and r["value_omitted"] == ["Lactate"] and r["omitted"] == ["ICULOS"]


def test_decimals_do_not_split_sentences_and_unit_tokens_are_not_numbers():
    ms = parse("White blood cell count of 15.2 x10^3/uL raised the risk. Heart rate of 112 bpm did too.")
    assert [(m.var, m.value) for m in ms] == [("WBC", 15.2), ("HR", 112.0)]


def test_require_top1_can_be_switched_off():
    text = "Heart rate of 112 bpm and 40 hours in the ICU raised the risk."
    assert not check(text, FACTS)["pass"] and check(text, FACTS, require_top1=False)["pass"]


# ----------------------------- real outputs of the two free local narrators (smoke test on synthetic facts, 2026-10-06)
# Judged by hand.  The first version of the checker got 5 of these 8 wrong: 3 false alarms (faithful notes flagged) and 2 real polarity
# errors reported under the wrong reason.  Defects fixed: list markers ("3.") and labelled risk percentages read as item values;
# descriptive "the model considers" read as advice; "has not raised" missed as a polarity error.
_S1 = {"risk_pct": 3.4, "threshold_pct": 2.7, "items": FACTS["items"]}
_S2 = {"risk_pct": 12.0, "threshold_pct": 2.7, "items": [item("pH", "pH", 7.31, ""), item("FiO2", "FiO2", 60, "%"), item("Age", "age", 63, "years", "context")]}
_S3 = {"risk_pct": 5.1, "threshold_pct": 2.7, "items": [item("Temp", "temperature", 38.9, "C"), item("WBC", "white blood cell count", 15.2, "x10^3/uL"),
                                                       item("Resp", "respiratory rate", 28, "breaths/min")]}
_S4 = {"risk_pct": 2.9, "threshold_pct": 2.7, "items": [item("Creatinine", "creatinine", None, "mg/dL"), item("Gender", "sex", None, "", "context", "male"),
                                                       item("MAP", "mean arterial pressure", 61, "mmHg")]}
REAL = [
    (_S1, "The sepsis alert fired because the lactate level of 4.2 mmol/L and heart rate of 112 bpm, along with a time in the ICU of 40 hours, all raised the risk above the threshold of 2.7%.", set()),
    (_S2, "The sepsis alert fired because the patient's pH (7.31) and FiO2 (60%) were elevated, along with the patient's age (63 years). These factors, along with the elevated risk score, have raised the sepsis risk to 12.0%, which has exceeded the alert threshold of 2.7%.", set()),
    (_S3, "The sepsis alert fired because the temperature (38.9 C) and white blood cell count (15.2 x10^3/uL) both exceeded the model's threshold of 2.7%, indicating a higher risk of sepsis. The respiratory rate of 28 breaths/min also suggests an increased risk, though it is not as high as the temperature and white blood cell count.", set()),
    (_S4, "The sepsis alert fired because the creatinine level was not measured in the last 24 hours, the patient's sex is male, and the mean arterial pressure is 61 mmHg, all of which are factors that the model considers to be significant in raising the sepsis risk.", set()),
    (_S1, "1. Lactate: The model has raised the risk for sepsis by 3.4% (2.7%) based on the fact that lactate concentration is 4.2 mmol/L.\n\n2. Heart rate: The model has also raised the risk for sepsis by 3.4% (2.7%) based on the fact that heart rate is 112 bpm.\n\n3. Time in the ICU: The model has not raised the risk for sepsis based on the fact that the patient's time in the ICU is 40 hours.", {"polarity_error"}),
    (_S2, "1. pH: The model indicates that a pH of 7.31 is a significant factor in sepsis risk, as it is associated with a higher risk of sepsis.\n\n2. FiO2: The model also indicates that a FiO2 of 60% is a significant factor in sepsis risk, as it is associated with a higher risk of sepsis.\n\n3. Age: The model does not mention any other factors that may contribute to sepsis risk, but it does indicate that age is a significant factor in sepsis risk, as it is associated with a higher risk of sepsis.", set()),
    (_S3, "1. Temperature: The model has raised the risk for sepsis by 5.1% (alert threshold: 2.7%) for a temperature of 38.9 C.\n\n2. White blood cell count: The model has also raised the risk for sepsis by 5.1% (alert threshold: 2.7%) for a white blood cell count of 15.2 x10^3/uL.\n\n3. Respiratory rate: The model has not raised the risk for sepsis for a respiratory rate of 28 breaths/min.", {"polarity_error"}),
    (_S4, "1. Creatinine: Not measured in the last 24 hours\nThe risk model for sepsis in this patient is 2.9%, which is higher than the alert threshold of 2.7%. The most important item that raised the risk is the fact that the patient's creatinine level was not measured in the last 24 hours.\n\n2. Sex: Male\nThe risk model for sepsis in this patient is 2.9%, which is higher than the alert threshold of 2.7%. The most important item that raised the risk is the fact that the patient is male.", set()),
]


@pytest.mark.parametrize("facts,text,expected", REAL)
def test_real_local_llm_outputs(facts, text, expected):
    assert set(check(text, facts)["errors"]) == expected, text


@pytest.mark.parametrize("text,expected", [
    ("1. Lactate 4.2 mmol/L\n2. Heart rate 112 bpm\n3. Time in the ICU 40 hours\nThese raised the risk to 3.4% (threshold 2.7%).", set()),
    ("- **Lactate**: 4.2 mmol/L\n- **Heart rate**: 112 bpm raised the risk.", set()),
    ("Lactate raised the sepsis risk to 3.4% (alert threshold: 2.7%); lactate was 4.2 mmol/L and heart rate was 112 bpm.", set()),
    ("Lactate raised the sepsis risk to 3.4%, from 4.2 mmol/L, and heart rate of 112 bpm did too.", set()),
    ("The model considers lactate of 4.2 mmol/L and heart rate of 112 bpm significant, considering the 3.4% risk.", set()),
    ("The model does not consider age. Lactate 4.2 mmol/L and heart rate 112 bpm raised the risk.", {"unsupported_evidence"}),   # age is not cited; "consider" is not advice
    ("Lactate 4.2 mmol/L and heart rate 112 bpm raised the risk. Consider starting antibiotics.", {"advice_added"}),
    ("Lactate 4.2 mmol/L and heart rate 112 bpm raised the risk. Clinicians should consider a fluid bolus.", {"advice_added"}),
    ("Lactate 4.2 mmol/L raised the risk, but heart rate of 112 bpm did not contribute.", {"polarity_error"}),
    ("Lactate 4.2 mmol/L raised the risk, but heart rate of 112 bpm hasn't raised it.", {"polarity_error"}),
    ("Lactate of 4.2 mmol/L and heart rate of 112 bpm raised it; the risk of 3.4% is below the 2.7% threshold, so no alert.", set()),
])
def test_layout_risk_numbers_and_wording_are_not_misread(text, expected):
    assert set(check(text, FACTS)["errors"]) == expected, text


# ------------------------------------------------------------------------- narrator plumbing with fakes
def resp(text="OK", stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop, model="claude-test", id="msg_1",
                           _request_id="req_1", usage=SimpleNamespace(input_tokens=10, output_tokens=5))


class Client:
    def __init__(self, behaviour):
        self.calls, self.behaviour = [], behaviour
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        out = self.behaviour(kw) if callable(self.behaviour) else self.behaviour
        if isinstance(out, Exception):
            raise out
        return out


class HTTPError(Exception):
    def __init__(self, code, msg="boom"):
        super().__init__(msg)
        self.status_code = code


LLM = LLMCfg()


def test_probe_reports_missing_invalid_and_ok_credentials_without_leaking_keys():
    p = narrate.probe("claude-opus-5-5", LLM, lambda: Client(TypeError("Could not resolve authentication method. Expected either api_key or auth_token")))
    assert p["status"] == "credentials_missing"
    p = narrate.probe("claude-opus-5-5", LLM, lambda: Client(HTTPError(401, "invalid x-api-key sk-ant-api03-SECRET_abc123")))
    assert p["status"] == "credentials_invalid" and "SECRET" not in json.dumps(p)
    assert narrate.probe("claude-opus-5-5", LLM, lambda: Client(HTTPError(404)))["status"] == "model_not_available"
    ok = narrate.probe("claude-opus-5-5", LLM, lambda: Client(resp("OK")))
    assert ok["status"] == "ok" and ok["request_id"] == "req_1" and ok["model_returned"] == "claude-test"


def test_request_shape_depends_on_model_family():
    opus = narrate._request_kwargs("claude-opus-5-5", LLM, "s", "u", 100)
    assert opus["output_config"] == {"effort": "low"} and "temperature" not in opus      # sampling params are rejected on 5.x models
    haiku = narrate._request_kwargs("claude-haiku-4-5", LLM, "s", "u", 100)
    assert haiku["temperature"] == 0 and "output_config" not in haiku
    assert "forbid" not in narrate.SYSTEM.lower() and "ONLY those facts" in narrate.SYSTEM


def test_narrator_caches_records_refusals_and_does_not_cache_errors(tmp_path):
    c = Client(resp("Lactate of 4.2 mmol/L raised the risk."))
    n = narrate.Narrator(LLM, tmp_path / "c.jsonl", lambda: c)
    a, b = n.narrate_one("m", FACTS), n.narrate_one("m", FACTS)
    assert a["outcome"] == "ok" and not a["from_cache"] and b["from_cache"] and len(c.calls) == 1
    assert (tmp_path / "c.jsonl").read_text().count("\n") == 1
    again = narrate.Narrator(LLM, tmp_path / "c.jsonl", lambda: Client(HTTPError(500)))       # a fresh process reuses the audit cache
    assert again.narrate_one("m", FACTS)["from_cache"]
    assert again.first_call_ts() == a["ts"]
    r = narrate.Narrator(LLM, tmp_path / "r.jsonl", lambda: Client(resp("", "refusal"))).narrate_one("m", FACTS)
    assert r["outcome"] == "refused"
    e = narrate.Narrator(LLM, tmp_path / "e.jsonl", lambda: Client(HTTPError(429)))
    assert e.narrate_one("m", FACTS)["outcome"] == "error" and not (tmp_path / "e.jsonl").exists()
    t = narrate.Narrator(LLM, tmp_path / "t.jsonl", lambda: Client(resp("cut off", "max_tokens"))).narrate_one("m", FACTS)
    assert t["outcome"] == "truncated"


def test_prompt_contains_only_evidence_values_no_identifiers():
    up = narrate.user_prompt(FACTS2)
    assert "pH = 7.31" in up and "FiO2 = 60 %" in up and "creatinine: not measured" in up and "sex = male" in up
    assert "enc" not in up.lower() and "mimic" not in up.lower() and "eicu" not in up.lower()


# ------------------------------------------------------------ free local narrator (fake backend: no model is loaded)
class FakeBackend:
    name = "local_hf"

    def __init__(self, stop="end_turn", fail=None):
        self.calls, self.stop, self.fail = [], stop, fail

    def generate_batch(self, model_id, system, users):
        self.calls.append(list(users))
        if self.fail:
            raise self.fail
        return [{"text": f"Lactate of 4.2 mmol/L raised the risk ({i}).", "stop_reason": self.stop, "request_id": None, "model_returned": model_id,
                 "usage": {"input_tokens": 9, "output_tokens": 7}} for i, _ in enumerate(users)]


def test_local_narrator_batches_caches_and_keys_on_every_generation_setting(tmp_path):
    be = FakeBackend()
    n = narrate.Narrator(LLM, tmp_path / "c.jsonl", backend=be)
    a = n.narrate_many("m", [FACTS, FACTS2])
    assert [r["outcome"] for r in a] == ["ok", "ok"] and not any(r["from_cache"] for r in a) and len(be.calls) == 1 and len(be.calls[0]) == 2
    b = n.narrate_many("m", [FACTS, FACTS2])
    assert all(r["from_cache"] for r in b) and len(be.calls) == 1                       # no model call for cached prompts
    assert (tmp_path / "c.jsonl").read_text().count("\n") == 2 and n.first_call_ts() == a[0]["ts"]
    other = narrate.Narrator(dc.replace(LLM, max_new_tokens=50), tmp_path / "c.jsonl", backend=be)
    assert not other.narrate_many("m", [FACTS])[0]["from_cache"]                          # a changed setting never reuses old text
    assert n.narrate_one("m", FACTS)["from_cache"] and a[0]["backend"] == "local_hf"


def test_local_narrator_records_truncation_and_failures_and_does_not_cache_failures(tmp_path):
    t = narrate.Narrator(LLM, tmp_path / "t.jsonl", backend=FakeBackend(stop="max_tokens")).narrate_many("m", [FACTS])[0]
    assert t["outcome"] == "truncated"
    for exc, code in ((MemoryError("not enough memory"), "out_of_memory"), (RuntimeError("CUDA out of memory"), "out_of_memory"),
                      (ImportError("no torch"), "not_installed"), (ValueError("odd"), "error_ValueError")):
        p = tmp_path / f"{code}.jsonl"
        r = narrate.Narrator(LLM, p, backend=FakeBackend(fail=exc)).narrate_many("m", [FACTS])[0]
        assert r["outcome"] == "error" and r["error"] == code and not p.exists()


def test_local_probe_reports_ok_and_each_failure_reason():
    be = narrate.LocalHFBackend(LLM)
    be.generate_batch = lambda model_id, system, users: [{"text": "OK."}]
    ok = be.probe("m")
    assert ok["status"] == "ok" and ok["reply"] == "OK." and ok["backend"] == "local_hf"
    for exc, code in ((OSError("not a valid model identifier"), "model_unavailable"), (ImportError("torch"), "not_installed"),
                      (RuntimeError("DefaultCPUAllocator: not enough memory / out of memory"), "out_of_memory")):
        def boom(model_id, system, users, exc=exc):
            raise exc
        be.generate_batch = boom
        assert be.probe("m")["status"] == code


# ------------------------------------------------- descriptive scans of notes that passed (real Qwen sentences, 2026-10-06)
@pytest.mark.parametrize("text,normal,thr,effect", [
    ("The sepsis alert fired because the FiO2 level of 50% and lactate level of 2.0 mmol/L both exceeded the model's threshold of 2.7%.", False, True, False),
    ("The sepsis alert fired because the patient's temperature (38.4 C) and respiratory rate (26 breaths/min) are above the model's threshold, "
     "while FiO2 (50%) is within the normal range.", True, True, False),
    ("The heart rate (109 bpm) and FiO2 (60%) all raised the risk above the threshold of 2.7%.", False, False, False),            # correct usage
    ("The model's threshold for sepsis is 2.7%, and the current risk is 3.3%, which exceeds the threshold.", False, False, False),  # the risk exceeds it: correct
    ("These factors collectively raise the sepsis risk above the alert threshold of 2.7%.", False, False, False),
    ("Total bilirubin is within normal limits, while lactate (2.9 mmol/L) raised the risk.", True, False, False),
    ("1. Systolic blood pressure: The model has raised the risk for sepsis by 2.8% (alert threshold: 2.7%) for every 10 mmHg increase in systolic blood pressure.",
     False, False, True),
    ("Time in the ICU raised the risk for sepsis by 4.6% for every 55 hours spent in the ICU.", False, False, True),
])
def test_uncovered_slip_scan(text, normal, thr, effect):
    from glassbox.llm.audit import scan
    s = scan(text, {"risk_pct": 3.3})
    assert (s["normal_range_claim"], s["threshold_on_item"], s["invented_effect"]) == (normal, thr, effect), text


def test_uncovered_slips_do_not_change_the_verdict_and_count_only_passing_notes():
    from glassbox.llm.audit import summarize
    slip = "Lactate 4.2 mmol/L and heart rate 112 bpm both exceeded the model's threshold of 2.7%. Risk 3.4%."
    assert check(slip, FACTS)["pass"]                                    # the eight rules cannot see this: that is why the scan exists
    recs = [{"outcome": "ok", "text": slip, "check": check(slip, FACTS)},
            {"outcome": "ok", "text": slip + " Consider antibiotics.", "check": check(slip + " Consider antibiotics.", FACTS)},   # failed: not counted
            {"outcome": "truncated", "text": slip, "check": {}}]
    s = summarize(recs, [FACTS] * 3)
    assert s == {"n_passing": 1, "normal_range_claim": 0, "threshold_on_item": 1, "invented_effect": 0, "either": 1}


# ------------------------------------------------------------------------------- report section 5 (no model needed)
def test_report_section_5_not_run_and_two_local_narrators():
    from glassbox.llm.run import _summarize
    from glassbox.report.document import _llm_section

    cfg = Config()
    base = {"checker_validation": controls.validate_checker([FACTS, FACTS2], CFG), "checker_gate_ok": True,
            "sources": {"mimic_iv": {"narrated": True, "leaves_this_machine": False}}}
    not_run = {"status": "not_run", "reason": "probe failed for m: not_installed", "backend": "local_hf", "models": {},
               "probes": {"m": {"status": "not_installed", "checked_at": "t0", "model": "m"}}}
    text = json.dumps(_llm_section({**base, "live": not_run}, cfg), default=str)
    assert "NOT run" in text and "ANTHROPIC" not in text and "Hugging Face" in text and "no claim is made" in text

    good, bad = "Lactate of 4.2 mmol/L raised the risk.", "Lactate of 9 mmol/L raised the risk."
    recs = [{"outcome": "ok", "text": good, "check": check(good, FACTS)}, {"outcome": "ok", "text": bad, "check": check(bad, FACTS)},
            {"outcome": "truncated", "text": "...", "check": {}}]
    s = _summarize(recs, ["faithful", "flagged", "faithful"])
    res = {"per_source": {"mimic_iv": s}, "pooled": s, "model_returned": ["x"],
           "examples": {"passed": [{"text": good, "errors": []}], "failed": [{"text": bad + "\n2. next", "errors": ["value_mismatch"]}]}}
    probes = {m: {"status": "ok", "checked_at": "t1", "model": m, "parameters_millions": 1544, "revision": "989aa7980e4c", "device": "cpu"} for m in ("m1", "m2")}
    live = {"status": "ran", "reason": "", "backend": "local_hf", "models": {"m1": res, "m2": res}, "probes": probes}
    ran = {**base, "live": live, "prereg_integrity": {"config_status": "frozen", "frozen_at": "t0", "first_llm_output_at": "t2",
                                                       "frozen_before_first_output": True, "checker_unchanged_since_freeze": True}}
    text = json.dumps(_llm_section(ran, cfg), default=str)
    assert text.count("5.3 Both checks") == 1 and "`m1`" in text and "`m2`" in text and "value_mismatch" in text
    assert "nothing was sent over a network" in text and "989aa798" in text and "checker code unchanged since the freeze: True" in text


# ---------------------------------------------------------------------------------------- egress guard
def test_credentialed_sources_are_not_sent_unless_explicitly_allowed(tmp_path):
    cfg = Config()
    cfg.paths.mimic_iv, cfg.paths.eicu = cfg.paths.mimic_iv_demo, cfg.paths.eicu_demo
    assert open_access("physionet_b", cfg)[0] and open_access("mimic_iv", cfg)[0] and open_access("eicu", cfg)[0]   # demo zips
    cfg.paths.mimic_iv = str(tmp_path)                                    # a folder = the full credentialed release
    assert open_access("mimic_iv", cfg)[0] is False
    cfg.llm.allow_credentialed_data = True
    assert open_access("mimic_iv", cfg)[0] is True


# ------------------------------------------------------------------------------------------- frozen lock
def test_freeze_verify_and_tamper_detection(tmp_path):
    y, lk = tmp_path / "frozen.yaml", tmp_path / "frozen.lock.json"
    y.write_text("seed: 1\n", encoding="utf-8")
    assert verify(y, lk)["status"] == "missing"
    lock = freeze("test", yaml_path=y, lock_path=lk)
    assert verify(y, lk)["ok"] and lock["frozen_at"].endswith("+00:00")
    with pytest.raises(FrozenConfigError):
        freeze("again", yaml_path=y, lock_path=lk)
    y.write_text("seed: 2\n", encoding="utf-8")                          # nudge a threshold after freezing
    assert verify(y, lk)["status"] == "modified"
    with pytest.raises(FrozenConfigError):
        load_frozen_config(y, lk)


def _protocol(cfg):
    d = dc.asdict(cfg)
    for k in ("root", "frozen", "paths"):
        d.pop(k)
    return json.loads(json.dumps(d, default=list))


def test_frozen_yaml_equals_the_protocol_in_code():
    """If a default changes in code, this fails: freeze deliberately (and log it in the README) rather than drift silently."""
    assert _protocol(load_config(FROZEN_YAML)) == _protocol(load_config())


@pytest.mark.skipif(not LOCK.exists(), reason="protocol not frozen yet")
def test_repository_lock_matches_frozen_yaml():
    cfg = load_frozen_config()
    assert cfg.frozen["status"] == "frozen" and cfg.report.intended_use == "unspecified"
    assert cfg.llm.backend == "local_hf" and cfg.llm.models == ("Qwen/Qwen2.5-1.5B-Instruct", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    assert all(len(cfg.llm.revisions.get(m, "")) == 40 for m in cfg.llm.models)           # every narrator is pinned to one exact commit
    assert cfg.transcription.checker_min_sensitivity == 0.95
    assert cfg.frozen["checker_sha256"] == checker_sha256_run(), "checker code changed after the freeze: re-freeze deliberately and log it in the README"


def test_checker_hash_agrees_between_lock_writer_and_run_report():
    assert checker_sha256_frozen() == checker_sha256_run()


def test_forced_refreeze_keeps_the_chain_of_custody(tmp_path):
    y, lk = tmp_path / "frozen.yaml", tmp_path / "frozen.lock.json"
    y.write_text("seed: 1\n", encoding="utf-8")
    first = freeze("v1", yaml_path=y, lock_path=lk)
    y.write_text("seed: 2\n", encoding="utf-8")
    second = freeze("v2", force=True, yaml_path=y, lock_path=lk)
    assert second["supersedes"]["sha256"] == first["sha256"] and second["supersedes"]["frozen_at"] == first["frozen_at"]
    assert second["checker_sha256"] == checker_sha256_run() and verify(y, lk)["supersedes"]["note"] == "v1"


def test_unicode_typography_is_normalised_before_checking():
    f = {"risk_pct": 3.4, "threshold_pct": 2.7, "items": [item("O2Sat", "oxygen saturation", 88, "%"), item("WBC", "white blood cell count", 15.2, "x10^3/uL"),
                                                          item("FiO2", "FiO2", 60, "%")]}
    txt = "SpO₂ of 88 % and a WBC of 15.2 ×10³/µL with FiO₂ of 60 % raised the risk (3.4%, threshold 2.7%)."
    assert check(txt, f)["pass"], check(txt, f)
    assert "value_mismatch" in check(txt.replace("88", "92"), f)["errors"]
