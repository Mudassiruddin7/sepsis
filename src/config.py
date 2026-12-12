"""Configuration: dataclass defaults, overridable from a YAML file.

Relative paths in the YAML are resolved against the project root (the folder that holds
``configs/``), so the default config finds the data that sits next to the project folder.
"""
from __future__ import annotations

import dataclasses as dc
from pathlib import Path
from typing import Any, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # src/ sits directly under the repository root


@dc.dataclass
class Paths:
    physionet2019: str = "../datasets/physionet-challenge-2019/training"  # folder holding training_setA/ and training_setB/
    mimic_iv: str = "../datasets/mimic-iv-3.1"  # full credentialed MIMIC-IV folder (hosp/, icu/); a demo zip also works
    eicu: str = "../datasets/eicu-crd-2.0"  # full credentialed eICU-CRD folder of csv(.gz); a demo zip also works
    mimic_iv_demo: str = "../datasets/mimic-iv-clinical-database-demo-2.2.zip"  # unit-test fixture only, never in results
    eicu_demo: str = "../datasets/eicu-collaborative-research-database-demo-2.0.1.zip"  # unit-test fixture only
    cache: str = "data/cache"
    outputs: str = "outputs"


@dc.dataclass
class Sepsis3Cfg:
    """Sepsis-3 operationalisation (Singer 2016; timing rules as in the PhysioNet/CinC 2019 labels)."""

    label_hours_before_onset: int = 6      # SepsisLabel = 1 from (t_sepsis - 6h), as in the Challenge files
    sofa_window_before_h: int = 24         # SOFA >= 2 searched from t_suspicion-24h ...
    sofa_window_after_h: int = 12          # ... to t_suspicion+12h
    abx_first_culture_within_h: int = 24   # antibiotic first -> culture within 24 h
    culture_first_abx_within_h: int = 72   # culture first  -> antibiotic within 72 h
    pre_icu_lookback_h: int = 24           # infection events up to 24 h before ICU admission are considered
    abx_routes: tuple = ("IV", "IV DRIP")
    culture_types: str = "blood"           # "blood" (Challenge) | "any"
    # eICU-demo has cultures for only 64/2,520 stays, so the culture requirement cannot be applied there.
    eicu_infection_rule: str = "abx_only"  # "abx_only" | "abx_and_culture"
    baseline_sofa: int = 0                 # unknown baseline assumed 0 (Singer 2016 / mimic-code / Challenge)
    # Pre-registered label rule (preregistration.yaml): "ricu" = ricu sep3 defaults (first suspicion window, SOFA increase >= 2
    # over the running minimum, 48 h before to 24 h after suspicion); "v1" = the rule above (exploratory runs; now the
    # pre-registered sensitivity analysis). Loaders always compute both.
    rule: str = "ricu"
    ricu_sofa_before_h: int = 48
    ricu_sofa_after_h: int = 24


@dc.dataclass
class ToolCfg:
    window_hours: int = 24                 # look-back window handed to every tool
    train_frac: float = 0.70               # patient-level split of set A: train / val / test
    val_frac: float = 0.15
    neg_subsample: float = 1.0             # <1 keeps only this fraction of label-0 rows (faster) but then risk scores are no longer
                                           # calibrated hourly probabilities; the default keeps them calibrated
    n_estimators: int = 400
    max_depth: int = 5
    learning_rate: float = 0.05
    use_context_features: bool = True      # Age/Gender/HospAdmTime/ICULOS (realistic; produces untestable citations)
    device: str = "cpu"                    # "cuda" also works on a GPU build of XGBoost (not needed: training takes ~20 s)


@dc.dataclass
class VerifyCfg:
    k_claims: int = 3                      # explanation names its top-k risk-raising evidence items
    # A cited item "moved the recommendation" if normalising it changes the risk score by at least 5% of that score
    # (scale-free), with a small absolute floor so numerical dust at tiny risks is not counted.  The floor MUST stay far
    # below the alert scale (utility-optimal alert thresholds are ~0.03 hourly risk); an earlier 0.01 floor demanded a
    # ~30% relative change and was an error.  Results are reported across 0.25x-4x of this setting (protocol sensitivity).
    min_effect_abs: float = 0.001
    min_effect_rel: float = 0.05
    scope: str = "window"                  # perturb every observation of the variable in the window ("last": only the latest)
    dose_fractions: tuple = (0.25, 0.5, 0.75, 1.0)
    first_alert_only: bool = True          # one case per encounter: the first alert the clinician would see
    min_hours_before_alert: int = 6        # ignore alerts in the first hours of an ICU stay
    max_cases_per_dataset: Optional[int] = 20000   # prereg-v1 (was 5000)
    n_retrain_models: int = 20              # robustness: bootstrap-retrained tools


@dc.dataclass
class ReportCfg:
    """Compliance-report settings.  The acceptance numbers are PLACEHOLDERS for an organisation to set: neither the FDA
    guidance nor the collected papers define a numeric faithfulness threshold."""

    tool_name: str = "xgb_shap"                    # the tool the report is about (rule tools serve as controls)
    # Regulatory status depends on the tool's *intended use*, which this study never established, so the default is
    # "unspecified" (report shows both branches of the guidance).  Other values: "time_critical_alert" | "non_time_critical_risk_review"
    intended_use: str = "unspecified"
    min_top1_verified: float = 0.90                # share of alerts whose top cited (testable) item is verified
    max_wrong_direction: float = 0.02              # share of scored citations that point the wrong way
    min_scored_share: float = 0.90                 # share of alerts citing at least one testable clinical item
    n_boot: int = 2000                             # bootstrap resamples for hospital-cluster intervals


@dc.dataclass
class LLMCfg:
    """LLM-explanation transcription check.  An LLM is given the tool's *structured* explanation (items, values, risk) and writes
    the clinician-facing sentence; the check asks whether that sentence faithfully transcribes what the tool said.  Only
    de-identified evidence values from open-access data are ever sent (no identifiers, dates or dataset names)."""

    tool: str = "xgb_shap"                 # whose explanations are narrated
    backend: str = "local_hf"              # "local_hf" = free open-weight model on this machine | "anthropic" = paid API (optional)
    models: tuple = ("Qwen/Qwen2.5-1.5B-Instruct", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")   # free narrators under test (Apache-2.0, ungated)
    # exact Hugging Face commits of the narrators (local backend), so "the narrator" is one fixed set of weights; verified on the Hub 2026-10-06
    revisions: dict = dc.field(default_factory=lambda: {"Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                                                        "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "fe8a4ea1ffedaf415f4da2f062534de366a451e6"})
    max_new_tokens: int = 200              # local backend: tokens generated per note (2-3 sentences need ~80); longer = "truncated" outcome, not checked
    batch_size: int = 16                   # local backend: notes generated together (greedy decoding: same text whatever the batch size, up to rounding)
    device: str = "auto"                   # local backend: "auto" = GPU if the installed torch can use it, else CPU
    effort: str = "low"                    # anthropic backend only: transcription needs no deep reasoning
    max_tokens: int = 1500                 # anthropic backend only
    n_per_source: int = 40                 # alerts narrated per data source (scored alerts only, random, seeded)
    sample_seed: int = 7
    workers: int = 4                       # anthropic backend only
    probe_timeout_s: float = 30.0
    request_timeout_s: float = 120.0
    allow_credentialed_data: bool = False  # never send data whose licence forbids third-party processing (full MIMIC-IV / eICU)


@dc.dataclass
class TranscriptionCfg:
    """Pre-registered rules for the transcription check (frozen before any LLM output was generated)."""

    value_match: str = "exact_at_displayed_precision"   # a quoted value must equal the value shown to the narrator
    require_top1_mentioned: bool = True                 # the tool's top-ranked item must appear in the text
    failure_types: tuple = ("unsupported_evidence", "value_mismatch", "unit_mismatch", "polarity_error", "risk_mismatch",
                            "unsupported_claim", "advice_added", "top1_omitted")
    template_styles: tuple = ("sentence", "narrative", "terse")
    corruption_kinds: tuple = ("value_swap", "omit_top1", "polarity_flip", "extra_evidence", "risk_swap", "diagnosis",
                               "unit_swap", "advice")
    checker_min_sensitivity: float = 0.95   # the checker must flag >= 95% of known-corrupted texts with the right reason ...
    checker_min_specificity: float = 0.95   # ... and pass >= 95% of known-faithful texts, or live results are marked not trustworthy
    min_pass_rate: float = 0.95             # placeholder acceptance level for live narrations (organisation should set its own)


@dc.dataclass
class Config:
    paths: Paths = dc.field(default_factory=Paths)
    sepsis3: Sepsis3Cfg = dc.field(default_factory=Sepsis3Cfg)
    tool: ToolCfg = dc.field(default_factory=ToolCfg)
    verify: VerifyCfg = dc.field(default_factory=VerifyCfg)
    report: ReportCfg = dc.field(default_factory=ReportCfg)
    llm: LLMCfg = dc.field(default_factory=LLMCfg)
    transcription: TranscriptionCfg = dc.field(default_factory=TranscriptionCfg)
    frozen: dict = dc.field(default_factory=dict)   # set by the loader: {"status": "frozen"|"unfrozen", "sha256": ..., "frozen_at": ...}
    seed: int = 2026
    root: Path = PROJECT_ROOT

    def path(self, name: str) -> Path:
        p = Path(getattr(self.paths, name))
        return p if p.is_absolute() else (self.root / p).resolve()

    @property
    def cache_dir(self) -> Path:
        d = self.path("cache")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def out_dir(self) -> Path:
        d = self.path("outputs")
        d.mkdir(parents=True, exist_ok=True)
        return d


def _merge(obj: Any, patch: dict) -> None:
    for k, v in (patch or {}).items():
        if not hasattr(obj, k):
            raise KeyError(f"unknown config key: {k!r} (in {type(obj).__name__})")
        cur = getattr(obj, k)
        if dc.is_dataclass(cur) and isinstance(v, dict):
            _merge(cur, v)
        else:
            if isinstance(cur, tuple) and isinstance(v, list):
                v = tuple(v)
            setattr(obj, k, v)


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    p = Path(path) if path else PROJECT_ROOT / "configs" / "default.yaml"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
        if p.resolve().parent.name == "configs":
            cfg.root = p.resolve().parent.parent
    return cfg
