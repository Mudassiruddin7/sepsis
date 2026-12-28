"""Figure for the co-author review of 27 Dec 2026: what every lab citation reflects, by lab and dataset (aggregates only).
    python scripts/make_review3_figure.py   ->  outputs/study/figures/fig6_citations.{pdf,svg} and _hires.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "study" / "figures"
D = json.loads((ROOT / "outputs" / "study" / "review3_alerts.json").read_text(encoding="utf-8"))["datasets"]
INK, INK2, MUTED, GRID = "#16181d", "#3b3f47", "#80848c", "#e3e5e9"
plt.rcParams.update({"font.family": "Calibri", "font.size": 9, "svg.fonttype": "none", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
SETS = ["physionet_a_test", "physionet_b", "mimic_iv", "eicu"]
TITLES = ["Training hospital", "New hospital", "MIMIC-IV", "eICU"]
CATS = [("value_supported", "Value lowers risk", "#2f6fd0"), ("earlier_value_supported", "Earlier abnormal value", "#9dbcf0"),
        ("draws_only", "Only removing draws lowers risk", "#d4572a"), ("no_effect", "Neither edit", "#3b3f47"),
        ("not_measured", "Not measured in window", "#c9ccd2")]
LABS = [("Lactate", "Lactate"), ("Bilirubin_total", "Bilirubin"), ("Creatinine", "Creatinine"), ("BUN", "Urea nitrogen"),
        ("WBC", "White cell count"), ("Platelets", "Platelets"), ("Glucose", "Glucose"), ("pH", "pH"), ("PaCO2", "PaCO$_2$"),
        ("HCO3", "Bicarbonate")]
rows = [("ALL", "All labs")] + LABS

fig, axes = plt.subplots(1, 4, figsize=(5.15, 3.0), sharey=True, gridspec_kw={"wspace": 0.22})
for ax, s, title in zip(axes, SETS, TITLES):
    for yi, (key, _) in enumerate(rows):
        c = D[s]["categories_all_labs"] if key == "ALL" else D[s]["categories_by_lab"].get(key)
        n = sum(c.values()) if c else 0
        if n < 10:
            ax.text(1, yi, "n<10", va="center", ha="left", fontsize=7.5, color=MUTED)
            continue
        left = 0.0
        for k, _, col in CATS:
            w = 100 * c[k] / n
            ax.barh(yi, w, left=left, height=0.74, color=col, edgecolor="white", lw=0.4)
            left += w
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100"], fontsize=7.5)
    ax.set_title(title, fontsize=8, weight="bold", loc="left")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=7.8)
axes[0].invert_yaxis()
axes[0].get_yticklabels()[0].set_fontweight("bold")
handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in CATS]
fig.legend(handles, [lab for _, lab, _ in CATS], loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0),
           handlelength=1.1, columnspacing=1.0)
fig.supxlabel("Share of lab citations (%)", fontsize=7.8, y=0.185)
fig.subplots_adjust(bottom=0.29)
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "svg"):
    fig.savefig(OUT / f"fig6_citations.{ext}", bbox_inches="tight", pad_inches=0.04)
fig.savefig(OUT / "fig6_citations_hires.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
print("wrote", OUT / "fig6_citations.pdf")
