"""Which datasets this codebase uses, and why.

Selection rule (set by the project owner): use only datasets that (1) the owner has access to and
(2) have recently been used in the papers collected for the project.  The ``evidence`` strings below
were read out of those papers (see ``README.md``); AmsterdamUMCdb appears in the research proposal but in
none of the collected papers and is not on disk, so it is deliberately *not* registered.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from ..config import Config


@dataclass(frozen=True)
class DatasetInfo:
    key: str
    title: str
    hospital_system: str
    country: str
    access: str
    role: str
    evidence: tuple[str, ...] = field(default_factory=tuple)


DATASETS: dict[str, DatasetInfo] = {
    "physionet_a": DatasetInfo(
        "physionet_a", "PhysioNet/CinC Challenge 2019 - training set A", "Beth Israel Deaconess Medical Center (Boston)", "USA",
        "open (CC BY 4.0)", "tool development (train / validate / internal test) and verification",
        ("npj Digit. Med. 2025 review (41746_2025_Article_1587): 65 of 91 sepsis real-time prediction studies (2017-2023) used the "
         "PhysioNet/CinC Challenge data; 53 (58.2%) took part in the Challenge",
         "BMC Med. Inform. Decis. Mak. 2026 XAI review (s12911-026-03344-0): 'Emory University Hospital' cohort (the review does not say it is Challenge set B) is one of the "
         "central datasets of 43 sepsis/ICU XAI studies from 2020-2025")),
    "physionet_b": DatasetInfo(
        "physionet_b", "PhysioNet/CinC Challenge 2019 - training set B", "Emory University Hospital (Atlanta)", "USA",
        "open (CC BY 4.0)", "held-out hospital system (tool trained on set A only)",
        ("same as set A; set B is the second Challenge hospital, i.e. an external hospital for a tool trained on A "
         "(the Challenge's third, hidden hospital system is not public)",)),
    "mimic_iv": DatasetInfo(
        "mimic_iv", "MIMIC-IV clinical database", "Beth Israel Deaconess Medical Center (Boston)", "USA",
        "demo: open (ODbL); full release: credentialed PhysioNet access", "Sepsis-3 test-set construction and protocol development (step 1)",
        ("BMC 2026 XAI review: 'datasets such as MIMIC-IV and hospital-specific records ... have been central to developing and validating "
         "these models'; MIMIC-IV heads its stated aim ('MIMIC-IV, Emory University Hospital, UCSD, and Ruijin Hospital') and MIMIC-III/IV heads its abstract",
         "npj Digit. Med. 2025 review: 11 of the 91 sepsis-model studies used MIMIC",
         "Nature Medicine 2026 (MedHELM, s41591-025-04151-2): several benchmarks are built from MIMIC-IV",
         "Healthcare 2025 meta-analysis (healthcare-13-02154), ref. 100: a 2025 preprint trains on MIMIC-IV and validates on eICU")),
    "eicu": DatasetInfo(
        "eicu", "eICU Collaborative Research Database", "186 hospitals in the demo (200+ in the full release)", "USA",
        "demo: open (ODbL); full release: credentialed PhysioNet access", "multi-hospital generalisation (step 6)",
        ("npj Digit. Med. 2025 review: eICU is one of the three public databases used by the reviewed sepsis-model studies (2 of 91 studies; "
         "PhysioNet/CinC 65, MIMIC 11) - the least used of the three, kept because it is the only multi-hospital source you hold",
         "Healthcare 2025 meta-analysis ref. 100: a 2025 preprint trains on MIMIC-IV 'with validation from eICU Database'")),
}

EXCLUDED: dict[str, str] = {
    "amsterdamumcdb": (
        "Named in the research proposal (Sec. 3.4/4) but (a) absent from every collected paper - the npj Digit. Med. 2025 review found "
        "only ONE of 91 sepsis-prediction studies that used cross-national data - and (b) not on disk / no access on record. "
        "Consequently no cross-country claim is made; generalisation is across hospitals, health systems and eras within the USA."),
}


def loader_for(key: str, cfg: Config) -> Callable[[], tuple[pd.DataFrame, pd.DataFrame]]:
    from . import eicu, mimic_iv, physionet2019

    if key in ("physionet_a", "physionet_b"):
        sid = "A" if key.endswith("a") else "B"
        return lambda: physionet2019.load_set(cfg.path("physionet2019") / f"training_set{sid}", sid)
    if key == "mimic_iv":
        return lambda: mimic_iv.load_mimic_iv(cfg.path("mimic_iv"), cfg.sepsis3)
    if key == "eicu":
        return lambda: eicu.load_eicu(cfg.path("eicu"), cfg.sepsis3)
    raise KeyError(f"{key!r} is not a registered dataset (registered: {list(DATASETS)})")


def availability(cfg: Config) -> dict[str, bool]:
    paths = {"physionet_a": cfg.path("physionet2019") / "training_setA", "physionet_b": cfg.path("physionet2019") / "training_setB",
             "mimic_iv": cfg.path("mimic_iv"), "eicu": cfg.path("eicu")}
    return {k: Path(p).exists() for k, p in paths.items()}


LOADER_VERSION = "2026-11-15c"   # bump whenever a loader's output changes, so no stale cache is ever reused


def cache_fingerprint(key: str, cfg: Config) -> str:
    """Short hash of what determines a cached frame: dataset key, resolved source path, Sepsis-3 settings, loader version.
    Pointing a key at another release (demo vs full) or changing the label rule can never reuse an old cache."""
    import dataclasses
    import hashlib
    import json

    src = {"physionet_a": "physionet2019", "physionet_b": "physionet2019"}.get(key, key)
    blob = json.dumps({"key": key, "path": str(cfg.path(src).resolve()), "sepsis3": dataclasses.asdict(cfg.sepsis3),
                       "loader": LOADER_VERSION}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:10]


def load_cached(key: str, cfg: Config, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(hourly, enc) for one dataset, building and caching parquet files on first use."""
    if key not in DATASETS:
        raise KeyError(f"{key!r} is not a registered dataset; excluded: {list(EXCLUDED)}")
    fp = cache_fingerprint(key, cfg)
    hp, ep = cfg.cache_dir / f"{key}_{fp}_hourly.parquet", cfg.cache_dir / f"{key}_{fp}_enc.parquet"
    if hp.exists() and ep.exists() and not refresh:
        return pd.read_parquet(hp), pd.read_parquet(ep)
    hourly, enc = loader_for(key, cfg)()
    hourly.to_parquet(hp)
    enc.to_parquet(ep)
    return hourly, enc
