"""Phase 6: cache-cleared full re-run and comparison with the reported numbers.

1. copy outputs/study/{run_info,analysis}.json to outputs/study_reference/ (aggregates only)
2. delete every parquet cache in data/cache/
3. rebuild caches, re-run the confirmatory study, re-run the analysis
4. compare every numeric value (timings excluded) and write outputs/study/rerun_check.json
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SKIP = ("timings", "elapsed_s", "fit_s", "minutes", "peak_rss_gb", "prereg_lock", "generated")


def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if any(s in str(k) for s in SKIP):
                continue
            yield from flat(v, f"{p}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, o


def compare(a: dict, b: dict) -> dict:
    fa, fb = dict(flat(a)), dict(flat(b))
    diff = []
    for k in sorted(set(fa) | set(fb)):
        x, y = fa.get(k), fb.get(k)
        if isinstance(x, float) and isinstance(y, float):
            if abs(x - y) > 1e-9 * max(1.0, abs(x)):
                diff.append((k, x, y))
        elif x != y:
            diff.append((k, x, y))
    return {"n_values": len(fa), "n_different": len(diff), "first_differences": [list(d) for d in diff[:25]]}


def run(cmd):
    env = {**os.environ, "PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    print(f"{' '.join(cmd[2:4])}: exit {r.returncode} ({time.time() - t0:.0f}s)", flush=True)
    if r.returncode:
        print("FAILED (stderr not printed: may contain data values)", flush=True)
        sys.exit(1)


def main():
    ref = OUT / "study_reference"
    ref.mkdir(exist_ok=True)
    for f in ("run_info.json", "analysis.json"):
        shutil.copy2(OUT / "study" / f, ref / f)
    for p in (ROOT / "data" / "cache").glob("*.parquet"):
        p.unlink()
    print("caches deleted", flush=True)
    run([sys.executable, "scripts/phase0_preflight.py", "build", "physionet_a", "physionet_b", "mimic_iv", "eicu"])
    run([sys.executable, "-m", "glassbox.study.run"])
    run([sys.executable, "-m", "glassbox.study.analysis"])
    res = {f: compare(json.loads((ref / f).read_text(encoding="utf-8")), json.loads((OUT / "study" / f).read_text(encoding="utf-8")))
           for f in ("run_info.json", "analysis.json")}
    res["identical"] = all(v["n_different"] == 0 for v in res.values() if isinstance(v, dict))
    (OUT / "study" / "rerun_check.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("rerun check:", json.dumps({k: (v["n_values"], v["n_different"]) if isinstance(v, dict) else v for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    main()
