"""Phase 0 preflight: dataset manifest, demo-overlap check, cache build, label audit.

Privacy (PhysioNet credentialed DUA): this script prints and writes AGGREGATES ONLY. No patient rows, identifiers,
timestamps or free text leave the process. Any stratified cell with fewer than MIN_CELL stays is suppressed.
Errors are reported as exception type + code location only (exception messages can echo data values).

    python scripts/phase0_preflight.py manifest      # data/MANIFEST.json
    python scripts/phase0_preflight.py overlap       # outputs/phase0/demo_overlap.json
    python scripts/phase0_preflight.py build         # builds the parquet caches (long on the full releases)
    python scripts/phase0_preflight.py audit         # outputs/phase0/label_audit.json
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import threading
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from glassbox.config import load_config  # noqa: E402

MIN_CELL = 10
OUT = ROOT / "outputs" / "phase0"
SALT = b"glassbox-phase0-overlap"   # fixed salt: hashed ids are only compared inside this process, never stored


def _safe_main(fn):
    try:
        fn()
    except Exception as e:  # report type and location only, never the message
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)]
        print(f"FAILED: {type(e).__name__} at {' > '.join(frames[-4:])}")
        sys.exit(1)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _schema_hash(cols) -> str:
    return hashlib.sha256("|".join(c.strip().lower() for c in cols).encode()).hexdigest()[:16]


def _table_stats(path_str: str) -> dict:
    """Row count (CSV-aware, so quoted newlines are not miscounted), column count, schema hash, sha256."""
    p = Path(path_str)
    comp = "gzip" if p.name.endswith(".gz") else None
    head = pd.read_csv(p, compression=comp, nrows=0)
    rows = 0
    for ch in pd.read_csv(p, compression=comp, usecols=[0], chunksize=5_000_000, low_memory=False):
        rows += len(ch)
    return {"file": p.name, "bytes": p.stat().st_size, "sha256": _sha256(p), "rows": int(rows),
            "n_columns": len(head.columns), "schema_hash": _schema_hash(head.columns)}


def _physionet_stats(folder: Path) -> dict:
    files = sorted(folder.glob("*.psv"))
    rows, headers = 0, set()
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh:
            data = fh.read()
        h.update(f.name.encode() + hashlib.sha256(data).digest())
        lines = data.splitlines()
        headers.add(lines[0].decode().strip())
        rows += len(lines) - 1
    return {"files": len(files), "rows": rows, "distinct_headers": len(headers),
            "schema_hash": _schema_hash(next(iter(headers)).split("|")) if headers else None,
            "content_sha256_of_file_hashes": h.hexdigest()}


def _zip_stats(path: Path) -> dict:
    out = {"file": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path), "tables": {}}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if not (n.endswith(".csv.gz") or n.endswith(".csv")):
                continue
            with z.open(n) as f:
                raw = gzip.open(f) if n.endswith(".gz") else f
                df_iter = pd.read_csv(raw, chunksize=1_000_000, low_memory=False, usecols=[0])
                rows = sum(len(c) for c in df_iter)
            with z.open(n) as f:
                raw = gzip.open(f) if n.endswith(".gz") else f
                cols = pd.read_csv(raw, nrows=0).columns
            out["tables"]["/".join(n.split("/")[-2:])] = {"rows": int(rows), "schema_hash": _schema_hash(cols)}
    return out


def _physionet_sums(folder: Path) -> dict:
    sums = {}
    f = folder / "SHA256SUMS.txt"
    if f.exists():
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                sums[parts[1].lstrip("*").lstrip("./")] = parts[0].lower()
    return sums


def cmd_manifest():
    cfg = load_config()
    man = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "privacy": "file-level metadata and counts only; no rows",
           "datasets": {}}
    pn = cfg.path("physionet2019")
    for key, sub in (("physionet_a", "training_setA"), ("physionet_b", "training_setB")):
        d = pn / sub
        man["datasets"][key] = {"path": str(d), "present": d.exists(), **(_physionet_stats(d) if d.exists() else {})}
        print(f"{key}: present={d.exists()}")
    jobs = {}
    for key in ("mimic_iv", "eicu"):
        d = cfg.path(key)
        if not d.exists() or not d.is_dir():
            man["datasets"][key] = {"path": str(d), "present": False}
            print(f"{key}: MISSING at configured path -> its experiments will be skipped")
            continue
        files = sorted(p for p in d.rglob("*.csv.gz"))
        jobs[key] = (d, files)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as ex:
        futs = {(k, p): ex.submit(_table_stats, str(p)) for k, (d, files) in jobs.items() for p in files}
        for key, (d, files) in jobs.items():
            sums = _physionet_sums(d)
            tables = {}
            for p in files:
                rel = p.relative_to(d).as_posix()
                st = futs[(key, p)].result()
                st["sha256_matches_physionet"] = (sums.get(rel) == st["sha256"]) if sums else None
                tables[rel] = st
            man["datasets"][key] = {"path": str(d), "present": True, "tables": tables,
                                    "all_sha256_match": all(t["sha256_matches_physionet"] for t in tables.values())}
            print(f"{key}: {len(tables)} tables, sha256 all match PhysioNet: {man['datasets'][key]['all_sha256_match']}")
    for key in ("mimic_iv_demo", "eicu_demo"):
        p = cfg.path(key)
        man["datasets"][key] = {"path": str(p), "present": p.exists(), "role": "unit-test fixture only",
                                **(_zip_stats(p) if p.exists() else {})}
    for key in ("hirid", "amsterdamumcdb"):
        man["datasets"][key] = {"present": False, "role": "not available; stub inactive; no cross-country claim"}
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    for k, v in man["datasets"].items():
        if v.get("tables") and k in ("mimic_iv", "eicu"):
            print(f"  {k} rows: " + ", ".join(f"{t.split('/')[-1].split('.')[0]}={s['rows']:,}" for t, s in v["tables"].items()))
    print("wrote data/MANIFEST.json")


# ------------------------------------------------------------------------------------------------ overlap
def _hashed(series: pd.Series) -> set:
    return {hashlib.sha256(SALT + str(x).encode()).hexdigest() for x in series.dropna().unique()}


def cmd_overlap():
    from glassbox.data.sources import TableSource

    cfg = load_config()
    res = {}
    pairs = {"mimic_iv": [("hosp/patients", "subject_id", "patients"), ("icu/icustays", "stay_id", "icu_stays")],
             "eicu": [("patient", "uniquepid", "patients"), ("patient", "patientunitstayid", "icu_stays")]}
    for key, specs in pairs.items():
        demo, full = cfg.path(f"{key}_demo"), cfg.path(key)
        if not (demo.exists() and full.exists()):
            res[key] = {"status": "skipped: demo or full release missing"}
            continue
        sd, sf = TableSource(demo), TableSource(full)
        r = {}
        for table, col, label in specs:
            a = _hashed(sd.read(table, usecols=[col])[col])
            b = _hashed(sf.read(table, usecols=[col])[col])
            r[label] = {"demo_n": len(a), "full_n": len(b), "demo_also_in_full": len(a & b),
                        "demo_not_in_full": len(a - b)}
        res[key] = r
        print(key, json.dumps(r))
    res["policy"] = ("Demos are unit-test fixtures only and never enter any reported result, so no patient is counted twice. "
                     "Overlap is computed on salted SHA-256 hashes of ids inside this process; neither ids nor hashes are stored.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "demo_overlap.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote outputs/phase0/demo_overlap.json")


# -------------------------------------------------------------------------------------------------- build
class _PeakMem:
    def __init__(self):
        import psutil

        self.p, self.peak, self._stop = psutil.Process(), 0, False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.5)

    def stop(self) -> float:
        self._stop = True
        return self.peak / 2**30


def cmd_build():
    from glassbox.data import registry

    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sys.argv[2:] or ["physionet_a", "physionet_b", "mimic_iv", "eicu"]
    log = {}
    avail = registry.availability(cfg)
    for key in keys:
        if not avail.get(key):
            log[key] = {"status": "MISSING: skipped"}
            print(f"{key}: MISSING, skipped")
            continue
        t0, pm = time.time(), _PeakMem()
        try:
            h, e = registry.load_cached(key, cfg)
            log[key] = {"status": "ok", "fingerprint": registry.cache_fingerprint(key, cfg), "hourly_rows": int(len(h)),
                        "stays": int(len(e)), "minutes": round((time.time() - t0) / 60, 1), "peak_rss_gb": round(pm.stop(), 1)}
        except Exception as ex:
            frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(ex.__traceback__)]
            log[key] = {"status": f"FAILED: {type(ex).__name__} at {' > '.join(frames[-4:])}",
                        "minutes": round((time.time() - t0) / 60, 1), "peak_rss_gb": round(pm.stop(), 1)}
        print(key, json.dumps(log[key]), flush=True)
        (OUT / "build_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


# -------------------------------------------------------------------------------------------------- audit
def _wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - w, 4), round(c + w, 4)]


def _q(x: pd.Series) -> dict | None:
    x = x.dropna()
    if len(x) < MIN_CELL:
        return None
    qs = np.percentile(x, [10, 25, 50, 75, 90])
    return {f"p{p}": round(float(v), 1) for p, v in zip((10, 25, 50, 75, 90), qs)}


def _summ(e: pd.DataFrame, h: pd.DataFrame | None, onset: pd.Series) -> dict:
    n, k = len(e), int(e["sepsis"].sum())
    out = {"stays": n, "patients": int(e["patient_id"].nunique()), "septic_stays": k,
           "prevalence_stays": round(k / n, 4) if n else None, "prevalence_ci95": _wilson(k, n),
           "septic_patients_share": round(float(e.groupby("patient_id")["sepsis"].max().mean()), 4),
           "icu_hours_q": _q(e["n_hours"].astype(float)), "onset_hour_q": _q(onset[e["sepsis"].astype(bool)])}
    on = onset[e["sepsis"].astype(bool)].dropna()
    if len(on) >= MIN_CELL:
        out["onset_share_by_hour"] = {f"<= {b} h": round(float((on <= b).mean()), 3) for b in (0, 6, 12, 24, 48)}
    if "suspected_infection" in e:
        out["suspected_infection_share"] = round(float(e["suspected_infection"].mean()), 4)
    if h is not None:
        out["hourly_label_prevalence"] = round(float(h["sepsis_label"].mean()), 4)
    return out


def _rockenschaub_like(e: pd.DataFrame, hp: Path, onset: pd.Series, key: str) -> dict:
    """Prevalence under the cohort rules of Rockenschaub et al., Crit Care Med 2024 (PMC11469625, Table 1 notes):
    adult; >= 6 ICU hours; measurements in >= 4 hourly bins; no > 12 consecutive hours without any measurement;
    stays with onset before ICU hour 6 excluded; follow-up 7 days (later onsets counted negative); for eICU,
    hospitals with no sepsis case excluded. Our measurement set is the 20 canonical variables, not theirs."""
    from glassbox.schema import CANON_VARS

    h = pd.read_parquet(hp, columns=["enc_id", "t", *CANON_VARS])
    h = h.assign(any_meas=h[CANON_VARS].notna().any(axis=1))[["enc_id", "t", "any_meas"]]
    m = h[h["any_meas"]]
    g = m.groupby("enc_id")["t"]
    bins = g.size()
    first, last = g.min(), g.max()
    inner = (m.sort_values(["enc_id", "t"]).groupby("enc_id")["t"].diff() - 1).groupby(m["enc_id"]).max()
    nh = e.set_index("enc_id")["n_hours"]
    maxgap = pd.concat([first, (nh.reindex(last.index) - 1 - last), inner.reindex(first.index).fillna(0)], axis=1).max(axis=1)
    x = e.set_index("enc_id").assign(onset=onset.to_numpy())
    steps = {"all stays": len(x)}
    x = x[x["Age"] >= 18]; steps["adult"] = len(x)
    x = x[x["n_hours"] >= 6]; steps[">= 6 ICU hours"] = len(x)
    x = x[bins.reindex(x.index).fillna(0) >= 4]; steps[">= 4 measured hourly bins"] = len(x)
    x = x[maxgap.reindex(x.index).fillna(np.inf) <= 12]; steps["no gap > 12 h"] = len(x)
    sep = x["sepsis"].astype(bool)
    x = x[~(sep & (x["onset"] < 6))]; steps["onset before hour 6 excluded"] = len(x)
    pos = x["sepsis"].astype(bool) & (x["onset"] <= 168)
    if key == "eicu":
        keep_h = pos.groupby(x["hospital_id"]).any()
        x = x[x["hospital_id"].map(keep_h)]; pos = pos[x.index]
        steps["hospitals with >= 1 case"] = len(x)
    k, n = int(pos.sum()), len(x)
    return {"cohort_steps": steps, "septic_stays": k, "prevalence": round(k / n, 4) if n else None, "ci95": _wilson(k, n),
            "early_onset_share_of_all_septic": round(float((onset[e["sepsis"].astype(bool)] < 6).mean()), 3)}


def cmd_audit():
    from glassbox.data import registry
    from glassbox.data.sources import TableSource

    cfg = load_config()
    res = {"min_cell": MIN_CELL, "datasets": {}}
    for key in ("physionet_a", "physionet_b", "mimic_iv", "eicu"):
        fp = registry.cache_fingerprint(key, cfg)
        ep, hp = cfg.cache_dir / f"{key}_{fp}_enc.parquet", cfg.cache_dir / f"{key}_{fp}_hourly.parquet"
        if not ep.exists():
            res["datasets"][key] = {"status": "cache missing: run build first"}
            continue
        e = pd.read_parquet(ep)
        h = pd.read_parquet(hp, columns=["sepsis_label"])
        if key.startswith("physionet"):
            # Challenge files: label = 1 from 6 h before onset, so onset = first labelled hour + 6
            # (a stay labelled from hour 0 has onset <= 6 h, exact time unknown).
            onset = e["first_label_hour"].astype(float) + 6
            r = _summ(e, h, onset)
            r["labelled_from_hour_0_share_of_septic"] = round(float((e.loc[e["sepsis"].astype(bool), "first_label_hour"] == 0).mean()), 3)
        else:
            r = _summ(e, h, e["onset_hour"].astype(float))
            r["rockenschaub_comparable"] = _rockenschaub_like(e, hp, e["onset_hour"].astype(float), key)
        if key == "mimic_iv" and "era" in e:
            r["by_era"] = {}
            for era, g in e.groupby("era"):
                r["by_era"][era] = _summ(g, None, g["onset_hour"].astype(float)) if len(g) >= MIN_CELL else "suppressed (n<10)"
        if key == "eicu":
            per = e.groupby("hospital_id").agg(n=("sepsis", "size"), k=("sepsis", "sum"))
            big = per[per["n"] >= MIN_CELL]
            prev = big["k"] / big["n"]
            r["hospitals"] = {"total": int(len(per)), "with_n_ge_10": int(len(big)), "suppressed_lt_10": int((per["n"] < MIN_CELL).sum()),
                              "with_n_ge_100": int((per["n"] >= 100).sum()),
                              "prevalence_across_hospitals_q": _q(prev * 100) and {k: round(v / 100, 4) for k, v in _q(prev * 100).items()}}
            src = TableSource(cfg.path("eicu"))
            if src.has("microlab"):
                ml = src.read("microlab", usecols=["patientunitstayid", "culturesite"])
                stay_ids = set(e["enc_id"].str.split(":").str[-1].astype(int))
                any_c = set(ml["patientunitstayid"]) & stay_ids
                blood = set(ml.loc[ml["culturesite"].astype(str).str.contains("blood", case=False), "patientunitstayid"]) & stay_ids
                r["culture_coverage"] = {"stays_with_any_culture": round(len(any_c) / len(e), 4),
                                         "stays_with_blood_culture": round(len(blood) / len(e), 4),
                                         "hospitals_with_any_culture_row": int(e.loc[e["enc_id"].str.split(":").str[-1].astype(int).isin(any_c), "hospital_id"].nunique())}
        r["label_rule"] = {"physionet_a": "Challenge SepsisLabel (Sepsis-3, as distributed)",
                           "physionet_b": "Challenge SepsisLabel (Sepsis-3, as distributed)",
                           "mimic_iv": "rebuilt Sepsis-3: IV antibiotic + blood culture in Sepsis-3 windows, SOFA >= 2",
                           "eicu": f"rebuilt Sepsis-3, infection rule = {cfg.sepsis3.eicu_infection_rule}"}[key]
        res["datasets"][key] = r
        print(key, json.dumps({k: r[k] for k in ("stays", "septic_stays", "prevalence_stays", "onset_hour_q") if k in r}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "label_audit.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("wrote outputs/phase0/label_audit.json")


def cmd_sensitivity():
    """Explain the MIMIC-IV / eICU prevalence gap to Rockenschaub et al. 2024 (built with ricu).
    ricu's Sepsis-3 needs a SOFA *increase* >= 2 over the running minimum (delta_cummin); ours needs SOFA >= 2 with
    baseline 0. Recomputed from cached hourly SOFA with the stay's qualifying suspicion time (a lower bound for the
    delta rule: delta-positive implies absolute-positive at the same suspicion time; later suspicion times are not cached)."""
    from glassbox.data import registry

    cfg = load_config()
    res = {}
    for key in ("mimic_iv", "eicu"):
        fp = registry.cache_fingerprint(key, cfg)
        ep, hp = cfg.cache_dir / f"{key}_{fp}_enc.parquet", cfg.cache_dir / f"{key}_{fp}_hourly.parquet"
        e = pd.read_parquet(ep)
        h = pd.read_parquet(hp, columns=["enc_id", "t", "sofa"]).sort_values(["enc_id", "t"]).reset_index(drop=True)
        h["d"] = h["sofa"] - h.groupby("enc_id")["sofa"].cummin()
        # ricu-style SOFA: worst value over the previous 24 h, then increase over its running minimum
        h["sofa24"] = h.groupby("enc_id")["sofa"].rolling(24, min_periods=1).max().reset_index(level=0, drop=True)
        h["d24"] = h["sofa24"] - h.groupby("enc_id")["sofa24"].cummin()
        s = e.set_index("enc_id")["suspicion_hour"].dropna()

        def onset_for(col: str, use_min: bool = True) -> pd.Series:
            x = h[h["enc_id"].isin(s.index)].assign(s=lambda z: z["enc_id"].map(s))
            lo = np.ceil(x["s"] - cfg.sepsis3.sofa_window_before_h).clip(lower=0)
            x = x[(x["t"] >= lo) & (x["t"] <= np.floor(x["s"] + cfg.sepsis3.sofa_window_after_h)) & (x[col] >= 2)]
            t_sofa = x.groupby("enc_id")["t"].min()
            on = pd.Series(np.nan, index=e["enc_id"])
            on.loc[t_sofa.index] = (np.minimum(s.reindex(t_sofa.index).to_numpy(), t_sofa.to_numpy()) if use_min
                                    else t_sofa.to_numpy())
            return on

        on = onset_for("d")
        e2 = e.assign(sepsis=on.notna().to_numpy())
        r = {"delta_rule_raw_prevalence": round(float(e2["sepsis"].mean()), 4),
             "delta_rule_comparable": _rockenschaub_like(e2, hp, pd.Series(on.to_numpy()), key)}
        old = (e["era"] != "2020 - 2022").to_numpy() if key == "mimic_iv" else np.ones(len(e), bool)
        for name, col, use_min in (("delta24_rule", "d24", True), ("delta24_rule_onset_at_sofa", "d24", False)):
            o = onset_for(col, use_min)
            e3 = e.assign(sepsis=o.notna().to_numpy())
            r[name + "_comparable" + ("_2008_2019" if key == "mimic_iv" else "")] = _rockenschaub_like(
                e3[old].reset_index(drop=True), hp, pd.Series(o.to_numpy()[old]), key)
        if key == "mimic_iv":
            old = e2["era"] != "2020 - 2022"
            r["delta_rule_comparable_2008_2019"] = _rockenschaub_like(e2[old].reset_index(drop=True), hp,
                                                                      pd.Series(on.to_numpy()[old.to_numpy()]), key)
            r["absolute_rule_comparable_2008_2019"] = _rockenschaub_like(e[old].reset_index(drop=True), hp,
                                                                         e.loc[old, "onset_hour"].astype(float).reset_index(drop=True), key)
        res[key] = r
        print(key, json.dumps({k: (v["prevalence"], v["cohort_steps"]) if isinstance(v, dict) else v for k, v in r.items()}))
    (OUT / "label_sensitivity.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote outputs/phase0/label_sensitivity.json")


def cmd_ricu():
    """Re-label with ricu's verified sep3 defaults (eth-mds.github.io/ricu reference pages, read 2026-11-15):
    si_window = "first" (only the first suspected-infection window), delta_fun = delta_cummin, sofa_thresh = 2,
    si_lwr = 48 h, si_upr = 24 h; susp_inf: abx_win 24 h, samp_win 72 h, SI time = earlier of the two (same as ours).
    Culture scope (blood vs any specimen) is varied as a sensitivity: ricu's sampling concept was not verified."""
    import dataclasses

    from glassbox.data import eicu as eicu_mod
    from glassbox.data import mimic_iv as mimic_mod
    from glassbox.data import registry
    from glassbox.data import sepsis3 as s3
    from glassbox.data.sources import TableSource

    cfg = load_config()
    res = {}

    def relabel(e, sofa_by, events, require_culture):
        on = np.full(len(e), np.nan)
        for i, eid in enumerate(e["enc_id"]):
            abx, cult = events.get(eid, ([], []))
            susp = s3.suspicion_times(abx, cult, cfg.sepsis3, require_culture=require_culture)[:1]   # first SI only
            sv = sofa_by.get(eid)
            if not susp or sv is None:
                continue
            d = sv - np.minimum.accumulate(sv)
            s = susp[0]
            lo, hi = max(0, int(np.ceil(s - 48))), min(len(sv) - 1, int(np.floor(s + 24)))
            idx = np.flatnonzero(d[lo:hi + 1] >= 2) if hi >= lo else []
            if len(idx):
                on[i] = min(s, lo + int(idx[0]))
        return on

    for key in ("mimic_iv", "eicu"):
        fp = registry.cache_fingerprint(key, cfg)
        ep, hp = cfg.cache_dir / f"{key}_{fp}_enc.parquet", cfg.cache_dir / f"{key}_{fp}_hourly.parquet"
        e = pd.read_parquet(ep)
        h = pd.read_parquet(hp, columns=["enc_id", "t", "sofa"]).sort_values(["enc_id", "t"])
        sofa_by = {k: v.to_numpy(dtype=float) for k, v in h.groupby("enc_id", sort=False)["sofa"]}
        del h
        src = TableSource(cfg.path(key))
        r = {}
        if key == "mimic_iv":
            stays = mimic_mod._stays(src)
            old = (e["era"] != "2020 - 2022").to_numpy()
            for scope in ("blood", "any"):
                c = dataclasses.replace(cfg.sepsis3, culture_types=scope)
                ev = mimic_mod._infection_events(src, stays, c)
                on = relabel(e, sofa_by, ev, True)
                e2 = e.assign(sepsis=np.isfinite(on))
                r[f"ricu_defaults_culture_{scope}_2008_2019"] = _rockenschaub_like(
                    e2[old].reset_index(drop=True), hp, pd.Series(on[old]), key)
        else:
            stays = eicu_mod._stays(src)
            ev = eicu_mod._infection_events(src, stays, eicu_mod._Lookup(stays), cfg.sepsis3)
            on = relabel(e, sofa_by, ev, False)
            r["ricu_defaults_abx_only"] = _rockenschaub_like(e.assign(sepsis=np.isfinite(on)), hp, pd.Series(on), key)
        res[key] = r
        print(key, json.dumps({k: (v["prevalence"], v["septic_stays"], list(v["cohort_steps"].values())[-1]) for k, v in r.items()}))
    (OUT / "label_ricu.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote outputs/phase0/label_ricu.json")


if __name__ == "__main__":
    cmd = {"manifest": cmd_manifest, "overlap": cmd_overlap, "build": cmd_build, "audit": cmd_audit,
           "sensitivity": cmd_sensitivity, "ricu": cmd_ricu}[sys.argv[1]]
    _safe_main(cmd)
