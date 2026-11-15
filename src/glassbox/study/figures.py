"""Study figures (light and dark), drawn from outputs/study/analysis.json only (aggregates). Palette and anatomy follow
report/charts.py (validated: blue/orange pass all six checks on both surfaces; aqua needs direct labels on light)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..report.charts import THEMES, _fig, _png  # noqa: E402

TOOL_LABEL = {"xgb_full": "with measurement features", "xgb_nomeas": "without measurement features"}
ORDER = ["PhysioNet A test (internal)", "PhysioNet B (new hospital)", "MIMIC-IV (same hospital, later eras)",
         "eICU (new hospitals; proxy labels)"]


def _rows(an, tool):
    return {r["dataset"]: r for r in an["E1_table"] if r["tool"] == tool}


def fig_lvf(an: dict, th) -> bytes:
    full, nm = _rows(an, "xgb_full"), _rows(an, "xgb_nomeas")
    ds = [d for d in ORDER if d in full] or list(full)
    fig, ax = _fig(th, 6.4, 0.62 * len(ds) + 1.0)
    for k, (tool, rows, col) in enumerate((("xgb_full", full, th.cat[0]), ("xgb_nomeas", nm, th.cat[1]))):
        for i, d in enumerate(ds):
            r = rows.get(d)
            if not r or r.get("lvf_rate") is None:
                continue
            y = i + (-0.14 if k == 0 else 0.14)
            ax.plot([r["lvf_ci_lo"], r["lvf_ci_hi"]], [y, y], color=col, lw=2, solid_capstyle="round", zorder=3)
            ax.plot([r["lvf_rate"]], [y], marker="o", ms=7, color=col, mec=th.surface, mew=1.5, zorder=4,
                    label=TOOL_LABEL[tool] if i == 0 else None)
    labels = []
    for d in ds:
        a1, a0 = (full.get(d) or {}).get("auroc"), (nm.get(d) or {}).get("auroc")
        labels.append(f"{d}\nAUROC {a1:.3f} / {a0:.3f}" if a1 is not None and a0 is not None else d)
    ax.set_yticks(range(len(ds)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.03)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.grid(True, color=th.grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Lab-citing alerts whose cited labs are all true to their value (95% CI)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
    return _png(fig)


def fig_eras(an: dict, th) -> bytes:
    rows = [r for r in an.get("mimic_eras", []) if r.get("lvf_rate") is not None]
    fig, ax = _fig(th, 5.6, 2.8)
    if rows:
        x = np.arange(len(rows))
        y = [r["lvf_rate"] for r in rows]
        ax.vlines(x, [r["ci_lo"] for r in rows], [r["ci_hi"] for r in rows], color=th.cat[0], lw=2, zorder=3)
        ax.plot(x, y, color=th.cat[0], lw=2, marker="o", ms=7, mec=th.surface, mew=1.5, zorder=4)
        ax.set_xticks(x, [f"{r['era']}\nn={r['n_lab_citing']}" for r in rows])
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=th.grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("Lab-value faithful (95% CI)")
    ax.set_title("MIMIC-IV: same hospital as the training data, later eras", loc="left", fontsize=9, color=th.ink)
    return _png(fig)


def fig_hospitals(an: dict, th, rates: np.ndarray) -> bytes:
    fig, ax = _fig(th, 5.6, 2.6)
    if len(rates):
        bins = np.linspace(0, 1, 21)
        cnt, edges = np.histogram(rates, bins=bins)
        w = edges[1] - edges[0]
        ax.bar(edges[:-1] + w / 2, cnt, width=w * 0.86, color=th.cat[0], zorder=3)
    ax.yaxis.grid(True, color=th.grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Lab-value faithful rate per eICU hospital (hospitals with >= 10 lab-citing alerts)")
    ax.set_ylabel("Hospitals")
    return _png(fig)


def fig_threshold(an: dict, th) -> bytes:
    tc = (an.get("threshold_curve") or {}).get("xgb_full", {})
    keys = [("physionet_a_test", "PhysioNet A test"), ("physionet_b", "PhysioNet B"), ("eicu", "eICU (proxy)")]
    fig, ax = _fig(th, 5.6, 2.8)
    for (k, lab), col in zip(keys, th.cat):
        cur = tc.get(k)
        if not cur:
            continue
        xs = sorted(cur, key=float)
        ys = [cur[s]["lvf_rate"] for s in xs]
        ax.plot([float(s) for s in xs], ys, color=col, lw=2, marker="o", ms=6, mec=th.surface, mew=1.2, zorder=4, label=lab)
        if k == "eicu":   # aqua needs a direct label; A and B nearly coincide, so the legend names them
            ax.annotate(lab, (float(xs[-1]), ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=th.ink2)
    ax.axvline(0.05, color=th.axis, lw=1, ls=(0, (3, 3)))
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([0.0125, 0.025, 0.05, 0.1, 0.2], ["1.25%", "2.5%", "5% (frozen)", "10%", "20%"])
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=th.grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Materiality threshold (relative change in risk)")
    ax.set_ylabel("Lab-value faithful")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    return _png(fig)


def render(an: dict, hospital_rates: np.ndarray, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for name, fn in (("lvf_by_dataset", lambda t: fig_lvf(an, t)), ("mimic_eras", lambda t: fig_eras(an, t)),
                     ("eicu_hospitals", lambda t: fig_hospitals(an, t, hospital_rates)), ("threshold", lambda t: fig_threshold(an, t))):
        for tn, th in THEMES.items():
            (out / f"{name}_{tn}.png").write_bytes(fn(th))
            made.append(f"{name}_{tn}.png")
    plt.close("all")
    return made
