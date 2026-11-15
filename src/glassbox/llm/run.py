"""Run the LLM-explanation transcription check and write ``outputs/llm_check.json`` (+ ``llm_check_flags.jsonl``).

Order of work, all under the frozen config:
  1. sample scored alerts per data source and build the tool's structured facts (same model, same alerts as the computational check);
  2. validate the checker offline with known-correct and known-corrupted texts (no API needed);
  3. probe credentials with a real request; only if that succeeds, narrate, check, and cross-tabulate with the computational verdict.
If step 3's probe fails the live result is "not_run" with the reason; no text is ever simulated.
"""
from __future__ import annotations

import dataclasses as dc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import pipeline as P
from ..config import Config
from ..experiments import clean
from ..verify.stats import wilson
from ..windows import build_batch
from . import audit, controls, narrate, transcription
from .facts import build_facts


def checker_sha256() -> str:
    h = hashlib.sha256()
    for m in (transcription, controls):
        h.update(Path(m.__file__).read_bytes())
    return h.hexdigest()


def open_access(ds: str, cfg: Config) -> tuple[bool, str]:
    """May this source's de-identified values be sent to an external API?  Open data only, unless explicitly allowed."""
    if ds in ("physionet_a_test", "physionet_b"):
        return True, ""
    p = cfg.path("mimic_iv" if ds == "mimic_iv" else "eicu")
    if p.is_file() and p.suffix.lower() == ".zip" and "demo" in p.name.lower():
        return True, ""
    if cfg.llm.allow_credentialed_data:
        return True, ""
    return False, "not an open demo release: credentialed data is not sent to an external API (llm.allow_credentialed_data = false)"


def collect(cfg: Config) -> dict[str, dict]:
    """Per source: sampled scored alerts, the tool's facts, and the computational verdict of each alert."""
    tool, _ = P.get_xgb_tool(cfg)
    k = cfg.verify.k_claims
    sets = P.load_eval_sets(cfg)
    out = {}
    for ds, (h, _e) in sets.items():
        path = cfg.out_dir / "tables" / f"{cfg.llm.tool}__{ds}__cases.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `python -m glassbox run` first")
        cases = pd.read_parquet(path)
        scored = cases[cases["verdict"].isin(["faithful", "flagged"])]
        samp = scored.sample(n=min(cfg.llm.n_per_source, len(scored)), random_state=cfg.llm.sample_seed).sort_index()
        idx = pd.MultiIndex.from_frame(h[["enc_id", "t"]]).get_indexer(list(zip(samp["enc_id"], samp["t"].astype(int))))
        if (idx < 0).any():
            raise RuntimeError(f"{ds}: sampled alerts not found in the hourly table")
        batch = build_batch(h, idx, cfg.tool.window_hours)
        risk = tool.predict(batch)
        if not np.allclose(risk, samp["risk0"].to_numpy(), atol=1e-5):
            raise RuntimeError(f"{ds}: recomputed risk differs from the stored computational run; rerun `python -m glassbox run`")
        out[ds] = {"facts": build_facts(tool, batch, k), "comp": samp["verdict"].tolist()}
    return out


def _summarize(records: list[dict], comp: list[str]) -> dict:
    ok = [(r, c) for r, c in zip(records, comp) if r["outcome"] == "ok"]
    n_ok = len(ok)
    n_pass = sum(r["check"]["pass"] for r, _ in ok)
    fails: dict[str, int] = {}
    for r, _ in ok:
        for kind in r["check"]["errors"]:
            fails[kind] = fails.get(kind, 0) + 1
    lo, hi = wilson(n_pass, n_ok)
    cross = {c: {"tx_pass": 0, "tx_fail": 0} for c in ("faithful", "flagged")}
    for r, c in ok:
        cross[c]["tx_pass" if r["check"]["pass"] else "tx_fail"] += 1
    both = cross["faithful"]["tx_pass"]
    outcomes: dict[str, int] = {}
    for r in records:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    usage = {"input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) for r in records if not r.get("from_cache")),
             "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) for r in records if not r.get("from_cache")),
             "n_from_cache": sum(bool(r.get("from_cache")) for r in records)}
    return {"n_attempted": len(records), "n_ok": n_ok, "outcomes": outcomes, "transcription_pass_rate": n_pass / n_ok if n_ok else None,
            "transcription_pass_ci": [lo, hi], "failure_counts": fails,
            "value_omitted_rate": float(np.mean([bool(r["check"]["value_omitted"]) for r, _ in ok])) if ok else None,
            "any_item_omitted_rate": float(np.mean([bool(r["check"]["omitted"]) for r, _ in ok])) if ok else None,
            "cross_tab": cross, "end_to_end_faithful_rate": both / n_ok if n_ok else None, "usage": usage}


def run_llm_check(cfg: Config, live: bool = True, client_factory=None) -> dict:
    log = P.log
    data = collect(cfg)
    local = cfg.llm.backend == "local_hf"
    allowed = {ds: ((True, "") if local else open_access(ds, cfg)) for ds in data}    # a local model sends nothing anywhere
    res: dict = {"generated": narrate.now_utc(), "checker_sha256": checker_sha256(), "frozen": cfg.frozen,
                 "config": clean({"llm": dc.asdict(cfg.llm), "transcription": dc.asdict(cfg.transcription)}),
                 "sources": {ds: {"n_sampled": len(d["facts"]), "narrated": allowed[ds][0], "reason_not_narrated": allowed[ds][1],
                                  "leaves_this_machine": allowed[ds][0] and not local}
                             for ds, d in data.items()}}
    all_facts = [f for d in data.values() for f in d["facts"]]
    log(f"checker validation on {len(all_facts)} alerts x {len(cfg.transcription.template_styles)} styles x "
        f"{len(cfg.transcription.corruption_kinds)} corruptions")
    res["checker_validation"] = controls.validate_checker(all_facts, cfg.transcription)
    res["live"] = {"status": "not_run", "reason": "live run disabled (--no-live)", "models": {}, "backend": cfg.llm.backend}
    flags = []
    if live:
        cache = cfg.out_dir / "llm_cache" / "narrations.jsonl"
        backend = narrate.LocalHFBackend(cfg.llm) if local else None
        narrator = narrate.Narrator(cfg.llm, cache, client_factory, backend)
        for model in cfg.llm.models:
            pr = backend.probe(model) if local else narrate.probe(model, cfg.llm, client_factory)
            log(f"{'local-model' if local else 'credential'} probe for {model}: {pr['status']}")
            res["live"].setdefault("probes", {})[model] = pr
            if pr["status"] != "ok":
                res["live"].setdefault("failed", {})[model] = pr["status"]
                if not res["live"]["models"]:
                    res["live"].update(status="not_run", reason=f"probe failed for {model}: {pr['status']}")
                continue
            per_source, pooled_records, pooled_comp, pooled_facts = {}, [], [], []
            for ds, d in data.items():
                if not allowed[ds][0]:
                    continue
                recs = narrator.narrate_many(model, d["facts"])
                for r, f in zip(recs, d["facts"]):
                    r["check"] = transcription.check(r["text"], f, cfg.transcription.require_top1_mentioned) if r["outcome"] == "ok" else {}
                    if r["outcome"] == "ok" and not r["check"]["pass"]:
                        flags.append({"model": model, "source": ds, "text": r["text"], "errors": r["check"]["errors"], "facts": f})
                per_source[ds] = _summarize(recs, d["comp"])
                pooled_records += recs
                pooled_comp += d["comp"]
                pooled_facts += d["facts"]
                log(f"  {model} {ds}: ok={per_source[ds]['n_ok']}/{per_source[ds]['n_attempted']} "
                    f"transcription pass={per_source[ds]['transcription_pass_rate']}")
            ex: dict = {"passed": [], "failed": []}                     # first of each kind in sampling order (not selected by hand)
            for r in pooled_records:
                if r["outcome"] == "ok":
                    k = "passed" if r["check"]["pass"] else "failed"
                    if len(ex[k]) < (2 if k == "passed" else 3):
                        ex[k].append({"text": r["text"], "errors": sorted(r["check"]["errors"])})
            res["live"]["models"][model] = {"per_source": per_source, "pooled": _summarize(pooled_records, pooled_comp), "examples": ex,
                                            "uncovered_slips": audit.summarize(pooled_records, pooled_facts),       # descriptive, post-hoc, no verdict
                                            "model_returned": sorted({r.get("model_returned") for r in pooled_records if r.get("model_returned")})}
            res["live"].update(status="ran", reason="")
        first = narrator.first_call_ts()
        fz = (cfg.frozen or {}).get("frozen_at")
        locked = (cfg.frozen or {}).get("checker_sha256")
        res["prereg_integrity"] = {"frozen_at": fz, "first_llm_output_at": first,
                                   "frozen_before_first_output": (fz <= first) if (fz and first) else None,
                                   "checker_unchanged_since_freeze": (locked == res["checker_sha256"]) if locked else None,
                                   "config_status": (cfg.frozen or {}).get("status", "unfrozen")}
    res["checker_gate_ok"] = res["checker_validation"]["gate_ok"]
    audit_file = cfg.out_dir / "llm_flag_audit.json"            # hand audit of the flagged notes (written once, after reading them)
    if live and audit_file.exists():
        a = json.loads(audit_file.read_text(encoding="utf-8"))
        same = a.get("checker_sha256") == res["checker_sha256"] and a.get("n_flagged") == len(flags)
        res["flag_audit"] = a if same else {"stale": True, "reason": "the checker or the flagged notes changed since the audit was written"}
    path = cfg.out_dir / "llm_check.json"
    path.write_text(json.dumps(clean(res), indent=2), encoding="utf-8")
    (cfg.out_dir / "llm_check_flags.jsonl").write_text("".join(json.dumps(clean(f)) + "\n" for f in flags), encoding="utf-8")
    log(f"wrote {path}  (live status: {res['live']['status']})")
    return res
