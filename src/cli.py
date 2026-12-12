"""Command line: ``python -m glassbox <command>``.

    datasets       show the registered datasets, why each is used, what is excluded, and what is on disk
    prepare        convert every dataset to the canonical hourly table (cached as parquet)
    train          train the ML tool on PhysioNet set A and freeze its alert threshold
    run            every experiment -> outputs/results.json (+ per-alert tables)
    llm-check      LLM-explanation transcription check -> outputs/llm_check.json (credentials are verified at run time)
    report         results.json (+ llm_check.json) -> outputs/compliance_report.html / .md / figures
    all            prepare + train + run + llm-check + report
    freeze         lock configs/frozen.yaml (SHA-256 + timestamp); verify-frozen checks it

Run commands use the frozen protocol (configs/frozen.yaml) and refuse to start if it was edited after freezing; ``--unfrozen`` runs
the working defaults and stamps the outputs as exploratory.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .config import Config, load_config

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Verify glass-box explanations of sepsis alerts.")
CONFIG = typer.Option(None, "--config", "-c", help="Custom YAML config (always treated as unfrozen)")
UNFROZEN = typer.Option(False, "--unfrozen", help="Use the working defaults instead of the frozen protocol (outputs are stamped exploratory)")


def _load(config: Optional[Path], unfrozen: bool) -> Config:
    if config:
        cfg = load_config(config)
        cfg.frozen = {"status": "unfrozen", "reason": f"custom config {config}"}
        return cfg
    if unfrozen:
        cfg = load_config()
        cfg.frozen = {"status": "unfrozen", "reason": "working defaults (exploratory)"}
        return cfg
    from .frozen import FrozenConfigError, load_frozen_config

    try:
        return load_frozen_config()
    except FrozenConfigError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2)


@app.command()
def datasets(config: Optional[Path] = CONFIG):
    """Registered datasets, the evidence for using each, exclusions, and availability on disk."""
    from .data.registry import DATASETS, EXCLUDED, availability

    cfg = load_config(config)
    avail = availability(cfg)
    for k, d in DATASETS.items():
        typer.echo(f"\n{d.title}  [{k}]  on disk: {'yes' if avail[k] else 'NO'}")
        typer.echo(f"  {d.hospital_system}, {d.country}; access: {d.access}\n  role: {d.role}")
        for e in d.evidence:
            typer.echo(f"  - {e}")
    typer.echo("\nExcluded:")
    for k, why in EXCLUDED.items():
        typer.echo(f"  {k}: {why}")


@app.command()
def prepare(refresh: bool = typer.Option(False, help="Rebuild even if a cache exists"), config: Optional[Path] = CONFIG,
            unfrozen: bool = UNFROZEN):
    """Build the canonical hourly table for every dataset (cached under data/cache)."""
    from .data.registry import DATASETS, load_cached
    from .pipeline import describe_set, log

    cfg = _load(config, unfrozen)
    for k in DATASETS:
        h, e = load_cached(k, cfg, refresh=refresh)
        d = describe_set(h, e)
        log(f"{k:12s} patients={d['n_patients']:6,} stays={d['n_encounters']:6,} hospitals={d['n_hospitals']:4} hours={d['n_icu_hours']:9,} "
            f"sepsis={100 * d['sepsis_prevalence']:.1f}%")


@app.command()
def train(retrain: bool = typer.Option(False, help="Retrain even if a saved model exists"), config: Optional[Path] = CONFIG,
          unfrozen: bool = UNFROZEN):
    """Train the ML tool on PhysioNet set A (train split) and freeze the alert threshold."""
    from .pipeline import get_xgb_tool

    cfg = _load(config, unfrozen)
    tool, info = get_xgb_tool(cfg, retrain=retrain)
    typer.echo(f"model in {cfg.out_dir / 'models'}; alert threshold {tool.threshold:.4f}; {info}")


@app.command()
def run(retrain: bool = False, skip_robustness: bool = typer.Option(False, help="Skip the bootstrap-retraining study (faster)"),
        config: Optional[Path] = CONFIG, unfrozen: bool = UNFROZEN):
    """Run every experiment and write outputs/results.json."""
    from .experiments import run_all

    run_all(_load(config, unfrozen), retrain=retrain, skip_robustness=skip_robustness)


@app.command("llm-check")
def llm_check(live: bool = typer.Option(True, "--live/--no-live", help="Probe credentials and, if they work, narrate with the LLM"),
              config: Optional[Path] = CONFIG, unfrozen: bool = UNFROZEN):
    """LLM-explanation transcription check (needs `run` first). Credentials are verified with a real request, never assumed."""
    from .llm.run import run_llm_check

    run_llm_check(_load(config, unfrozen), live=live)


@app.command()
def report(config: Optional[Path] = CONFIG, unfrozen: bool = UNFROZEN):
    """Render outputs/results.json (+ llm_check.json if present) as the compliance report (HTML + Markdown + figures)."""
    from .pipeline import log
    from .report.render import load_results, write_report

    cfg = _load(config, unfrozen)
    paths = write_report(load_results(cfg), cfg)
    log(f"report: {paths['html']}")
    log(f"        {paths['md']}")


@app.command("all")
def all_(retrain: bool = False, skip_robustness: bool = False, live: bool = typer.Option(True, "--live/--no-live"),
         config: Optional[Path] = CONFIG, unfrozen: bool = UNFROZEN):
    """prepare + train + run + llm-check + report."""
    from .data.registry import DATASETS, load_cached
    from .experiments import run_all
    from .llm.run import run_llm_check
    from .report.render import load_results, write_report

    cfg = _load(config, unfrozen)
    for k in DATASETS:
        load_cached(k, cfg)
    run_all(cfg, retrain=retrain, skip_robustness=skip_robustness)
    run_llm_check(cfg, live=live)
    write_report(load_results(cfg), cfg)


@app.command("freeze")
def freeze_cmd(note: str = typer.Option("", help="Why (shown in the lock file)"),
               force: bool = typer.Option(False, help="Overwrite an existing lock - a deliberate protocol change; log it in the README")):
    """Lock configs/frozen.yaml: record its SHA-256 and the time."""
    from .frozen import FrozenConfigError, freeze

    try:
        lock = freeze(note, force=force)
    except FrozenConfigError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2)
    typer.echo(f"frozen at {lock['frozen_at']}  sha256={lock['sha256']}")


@app.command("verify-frozen")
def verify_frozen():
    """Check that configs/frozen.yaml still matches its lock."""
    from .frozen import verify

    info = verify()
    typer.echo(f"{info['status']}  sha256={info.get('sha256')}  frozen_at={info.get('frozen_at')}")
    raise typer.Exit(0 if info["ok"] else 1)


if __name__ == "__main__":
    app()
