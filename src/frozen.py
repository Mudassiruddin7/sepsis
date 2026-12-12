"""Frozen protocol thresholds: ``configs/frozen.yaml`` plus a lock file holding its SHA-256 and the time it was frozen.

``load_frozen_config`` refuses to run if the YAML no longer matches the lock, so a threshold cannot be nudged after the
fact without leaving a trace (the hash changes; ``freeze --force`` records a new one and the README log must name the change).

What "frozen" means here (stated in the lock, the report and the README):
  * transcription-check thresholds, narrator model and sample size: PRE-REGISTERED, i.e. fixed before any LLM output existed;
  * computational-check thresholds: FROZEN at the values already used in the 2026-09-30 report.  They were set before the first
    run, but three were corrected after results were seen (logged in README), so they are not pre-registered in the strict sense;
  * this is self-attested (local hash + timestamp), not an external registry entry.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import PROJECT_ROOT, Config, load_config

FROZEN_YAML = PROJECT_ROOT / "configs" / "frozen.yaml"
LOCK = PROJECT_ROOT / "configs" / "frozen.lock.json"

SCOPE = ("transcription-check thresholds, narrator models (exact revisions), generation settings and sample size: fixed before any LLM output on "
         "patient-derived facts existed (a smoke test of the two narrators on four synthetic cases preceded this freeze and is logged in the README). "
         "Computational-check thresholds: frozen at the values used in the 2026-09-30 report (not strictly pre-registered; "
         "three post-hoc corrections are logged in the README). Self-attested local hash and timestamp, not an external registry.")


def checker_sha256() -> str:
    """Hash of the checker's code (rules + known-answer controls); same value as ``llm.run.checker_sha256`` (a test asserts it)."""
    h = hashlib.sha256()
    for name in ("transcription.py", "controls.py"):
        h.update((Path(__file__).parent / "llm" / name).read_bytes())
    return h.hexdigest()


class FrozenConfigError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(note: str = "", force: bool = False, yaml_path: Path = FROZEN_YAML, lock_path: Path = LOCK) -> dict:
    if Path(lock_path).exists() and not force:
        raise FrozenConfigError(f"{lock_path.name} already exists; the protocol is frozen. Use --force only for a deliberate change, "
                                "and log it by name in the README.")
    lock = {"file": Path(yaml_path).name, "sha256": sha256_file(yaml_path),
            "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "glassbox_version": __version__, "checker_sha256": checker_sha256(), "scope": SCOPE, "note": note}
    if Path(lock_path).exists():                    # a forced re-freeze keeps the chain of custody: what it replaced, and when that was frozen
        old = json.loads(Path(lock_path).read_text(encoding="utf-8"))
        lock["supersedes"] = {k: old.get(k) for k in ("sha256", "frozen_at", "note", "checker_sha256", "supersedes")}
    Path(lock_path).write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


def verify(yaml_path: Path = FROZEN_YAML, lock_path: Path = LOCK) -> dict:
    """{"status": "frozen"|"modified"|"missing", "ok": bool, ...}"""
    if not Path(lock_path).exists() or not Path(yaml_path).exists():
        return {"status": "missing", "ok": False, "reason": "frozen.yaml or frozen.lock.json not found"}
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    now = sha256_file(yaml_path)
    ok = now == lock["sha256"]
    return {"status": "frozen" if ok else "modified", "ok": ok, "sha256": now, "expected_sha256": lock["sha256"],
            "frozen_at": lock["frozen_at"], "scope": lock.get("scope", ""), "note": lock.get("note", ""),
            "checker_sha256": lock.get("checker_sha256"), "supersedes": lock.get("supersedes")}


def load_frozen_config(yaml_path: Path = FROZEN_YAML, lock_path: Path = LOCK) -> Config:
    info = verify(yaml_path, lock_path)
    if not info["ok"]:
        raise FrozenConfigError(
            f"frozen config check failed: {info['status']} ({info.get('reason', 'hash differs from the lock')}). Restore the file, or re-freeze "
            "with `python -m glassbox freeze --force` and log the change by name in the README. Use --unfrozen for exploratory runs.")
    cfg = load_config(yaml_path)
    cfg.frozen = {k: info[k] for k in ("status", "sha256", "frozen_at", "scope", "note", "checker_sha256", "supersedes")}
    return cfg
