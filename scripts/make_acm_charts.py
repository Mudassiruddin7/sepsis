"""Data charts for the revised ACM paper (vector PDF + SVG + 600-dpi PNG), from aggregates only:
outputs/study/analysis.json, outputs/study/revision.json and the E4 retrain verdict tables (aggregated per retrain).

    python scripts/make_acm_charts.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "study" / "figures"
A = json.loads((ROOT / "outputs" / "study" / "analysis.json").read_text(encoding="utf-8"))
R = json.loads((ROOT / "outputs" / "study" / "revision.json").read_text(encoding="utf-8"))
TAB = ROOT / "outputs" / "tables" / "study"
BLUE, ORANGE, AQUA, PURPLE = "#2f6fd0", "#d4572a", "#1a9b70", "#7b62c9"
INK, INK2, MUTED, GRID = "#16181d", "#3b3f47", "#80848c", "#e3e5e9"
plt.rcParams.update({"font.family": "Calibri", "font.size": 9, "svg.fonttype": "none", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
SETS = ["physionet_a_test", "physionet_b", "mimic_iv", "eicu"]
NAMES = ["Training hospital\n(PhysioNet A)", "New hospital\n(PhysioNet B)", "Same hospital, later\nyears (MIMIC-IV)", "119 new hospitals\n(eICU)"]


def style(ax, grid="x"):
    for s in ("top", "right", "left" if grid == "x" else "bottom"):
        ax.spines[s].set_visible(False)
    (ax.xaxis if grid == "x" else ax.yaxis).grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{name}_hires.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig_fair():
    full = {r["dataset"]: r for r in A["E1_table"] if r["tool"] == "xgb_full"}
    lab = {"physionet_a_test": "PhysioNet A test (internal)", "physionet_b": "PhysioNet B (new hospital)",
           "mimic_iv": "MIMIC-IV (same hospital, later eras)", "eicu": "eICU (new hospitals; proxy labels)"}
    fair = R["fair"]["datasets"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.16})
    y = np.arange(4)
    au = [full[lab[s]]["auroc"] for s in SETS]
    lc_path = ROOT / "outputs" / "study" / "label_check.json"
    cut = {}
    if lc_path.exists():                       # exploratory: septic records cut the way PhysioNet records end
        lcd = json.loads(lc_path.read_text(encoding="utf-8"))["datasets"]
        cut = {s: lcd[s]["truncated_like_physionet"]["auroc"] for s in SETS if "truncated_like_physionet" in lcd.get(s, {})}
    for yi, s_ in zip(y, SETS):
        if s_ in cut:
            a1.plot([cut[s_], au[yi]], [yi, yi], color=GRID, lw=3, zorder=1)
            a1.plot(cut[s_], yi, "o", ms=8, mfc="white", mec=INK2, mew=1.5, zorder=3)
            a1.text(cut[s_] - 0.026, yi, f"{cut[s_]:.3f}", va="center", ha="right", fontsize=8, color=MUTED)
    a1.plot(au, y, "o", color=INK2, ms=8, mec="white", mew=1.3, zorder=4)
    for yi, v in zip(y, au):
        a1.text(v + 0.016, yi, f"{v:.3f}", va="center", fontsize=8.5)
    if cut:
        a1.plot([], [], "o", color=INK2, label="as labeled")
        a1.plot([], [], "o", mfc="white", mec=INK2, mew=1.5, label="septic records cut as in PhysioNet")
        a1.legend(loc="upper center", bbox_to_anchor=(0.4, -0.22), ncol=1, frameon=False, fontsize=7.6)
    a1.set_xlim(0.47, 0.93)
    a1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    a1.set_ylim(3.6, -0.6)
    a1.set_yticks(y, NAMES, fontsize=8.5)
    a1.set_xlabel("AUROC (hourly)")
    a1.set_title("(a) Accuracy falls at new hospitals", loc="left", fontsize=9.5, weight="bold")
    raw = [fair[s]["per_citation_all_labs"] for s in SETS]
    adj = [fair[s]["standardised_per_citation"] for s in SETS]
    lo = [fair[s]["standardised_ci"][0] for s in SETS]
    hi = [fair[s]["standardised_ci"][1] for s in SETS]
    for yi, r0, r1, l, h in zip(y, raw, adj, lo, hi):
        a2.plot([r0, r1], [yi, yi], color=GRID, lw=3, zorder=1)
        a2.plot([l, h], [yi, yi], color=BLUE, lw=2.2, solid_capstyle="round", zorder=2)
        a2.plot(r0, yi, "o", ms=8, mfc="white", mec=MUTED, mew=1.6, zorder=3)
        a2.plot(r1, yi, "o", ms=8, color=BLUE, mec="white", mew=1.3, zorder=4)
        if r0 <= r1:   # observed left of adjusted: observed label on the left, adjusted label on the right
            a2.text(r0 - 0.016, yi, f"{100 * r0:.1f}%", va="center", ha="right", fontsize=7.6, color=MUTED)
            a2.text(max(h, r1) + 0.006, yi, f"{100 * r1:.1f}%", va="center", fontsize=8.2, color=BLUE, weight="bold")
        else:          # observed right of adjusted: mirror the labels
            a2.text(r0 + 0.016, yi, f"{100 * r0:.1f}%", va="center", fontsize=7.6, color=MUTED)
            a2.text(min(l, r1) - 0.006, yi, f"{100 * r1:.1f}%", va="center", ha="right", fontsize=8.2, color=BLUE, weight="bold")
    a2.plot([], [], "o", mfc="white", mec=MUTED, mew=1.6, label="as observed")
    a2.plot([], [], "o", color=BLUE, label="same lab mix everywhere (95% CI)")
    a2.set_xlim(0.6, 0.95)
    a2.set_ylim(3.6, -0.6)
    a2.set_yticks(y, [""] * 4)
    a2.set_xlabel("Lab citations that are value-faithful")
    a2.set_title("(b) Value-faithful citations by dataset", loc="left", fontsize=9.5, weight="bold")
    a2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False, fontsize=8)
    for ax in (a1, a2):
        style(ax, "x")
    save(fig, "fig3_fair")


def fig_checks():
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"wspace": 0.42})
    er = A["mimic_eras"]
    x = np.arange(len(er))
    a1.fill_between(x, [r["ci_lo"] for r in er], [r["ci_hi"] for r in er], color="#d5e3f8", lw=0)
    a1.plot(x, [r["lvf_rate"] for r in er], color=BLUE, lw=2, marker="o", ms=5.5, mec="white", mew=1)
    for xi, r in zip(x, er):
        a1.text(xi, r["ci_hi"] + 0.008, f"{100 * r['lvf_rate']:.0f}%", ha="center", fontsize=7.5)
    a1.set_xticks(x, [r["era"][:4] + "\n" + r["era"][-4:] for r in er], fontsize=7)
    a1.set_xlim(-0.4, len(er) - 0.6)
    a1.set_ylim(0.62, 0.81)
    a1.set_ylabel("Value-faithful alerts")
    a1.set_title("(a) Same hospital, later years", loc="left", fontsize=9.5, weight="bold")
    style(a1, "y")
    pairs = pd.read_parquet(TAB / "mixed_control_pairs.parquet")
    mixc = {0.0: "#9aa0a8", 0.25: ORANGE, 0.5: PURPLE, 0.75: BLUE, 1.0: AQUA}
    a2.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=1)
    for m, g in pairs.groupby("mix"):
        a2.scatter(g["true_share"], g["est_share"], s=3, color=mixc[m], alpha=0.25, edgecolor="none", zorder=2)
    tbl = json.loads((ROOT / "outputs" / "study" / "mixed_control_table.json").read_text(encoding="utf-8"))
    for row in tbl:
        m = row["mix_value_share"]
        lo, hi = row["est_iqr"]
        a2.plot([row["true_median"]] * 2, [lo, hi], color=mixc[m], lw=2.4, zorder=3)
        a2.plot(row["true_median"], row["est_median"], "o", ms=6.5, color=mixc[m], mec="white", mew=1.1, zorder=4)
        a2.plot([], [], "o", ms=5, color=mixc[m], mec="white", mew=0.8,
                label=f"{int(m * 100)}% value: {row['est_median']:.2f}")
    a2.legend(loc="upper left", fontsize=6.6, frameon=False, handlelength=0.9, handletextpad=0.3,
              labelspacing=0.25, borderaxespad=0.2)
    a2.set_xlim(-0.05, 1.08)
    a2.set_ylim(-0.05, 1.08)
    a2.set_xlabel("True share of the value, per citation")
    a2.set_ylabel("Share estimated by the checker")
    a2.set_title("(b) Checker tracks known mixes", loc="left", fontsize=9.5, weight="bold")
    style(a2, "y")
    cols = [BLUE, ORANGE, PURPLE, AQUA]
    short = ["Phys. A", "Phys. B", "MIMIC", "eICU"]
    conf = {r["dataset"]: r["lvf_rate"] for r in A["E1_table"] if r["tool"] == "xgb_full"}
    confv = [conf[n] for n in ("PhysioNet A test (internal)", "PhysioNet B (new hospital)",
                               "MIMIC-IV (same hospital, later eras)", "eICU (new hospitals; proxy labels)")]
    for i, s in enumerate(SETS):
        C = pd.read_parquet(TAB / f"e4__xgb_full__{s}__categories.parquet")
        Rm = C[[c for c in C.columns if c.startswith("r")]].to_numpy()
        rates = [(Rm[:, j] == 1).sum() / max(1, (Rm[:, j] > 0).sum()) for j in range(Rm.shape[1])]
        jit = (np.random.default_rng(i).random(len(rates)) - 0.5) * 0.28
        a3.scatter(np.full(len(rates), i) + jit, rates, s=13, color=cols[i], alpha=0.75, edgecolor="none")
        a3.plot([i - 0.25, i + 0.25], [confv[i]] * 2, color=INK, lw=1.6, label="reported model" if i == 0 else None)
    a3.set_xticks(range(4), short, fontsize=7)
    a3.set_ylim(0.38, 0.95)
    a3.legend(loc="lower right", frameon=False, fontsize=7.5)
    a3.set_ylabel("Value-faithful alerts")
    a3.set_title("(c) 20 retrains disagree", loc="left", fontsize=9.5, weight="bold")
    style(a3, "y")
    save(fig, "fig5_checks")


def fig_labs():
    labs = ["Lactate", "Bilirubin_total", "Glucose", "Platelets", "PaCO2", "HCO3", "Creatinine", "WBC", "BUN"]
    names = {"Bilirubin_total": "Bilirubin", "HCO3": "Bicarbonate", "WBC": "White cells", "PaCO2": "PaCO$_2$"}
    dsl = ["PhysioNet A test (internal)", "PhysioNet B (new hospital)", "MIMIC-IV (same hospital, later eras)", "eICU (new hospitals; proxy labels)"]
    cols = ["PhysioNet A", "PhysioNet B", "MIMIC-IV", "eICU"]
    ev = {(e["tool"], e["dataset"], e["lab"]): e["value_faithful_rate"] for e in A["by_lab"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.05})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#fbe3d8", "#f6f6f2", "#cde2fb", "#3987e5", "#184f95"])
    for ax, tool, title in ((axes[0], "xgb_full", "(a) With measurement features"), (axes[1], "xgb_nomeas", "(b) Without measurement features")):
        M = np.array([[ev.get((tool, d, l)) if ev.get((tool, d, l)) is not None else np.nan for d in dsl] for l in labs], float)
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(labs)):
            for j in range(len(dsl)):
                v = M[i, j]
                t = "n<10" if np.isnan(v) else f"{100 * v:.0f}%"
                ax.text(j, i, t, ha="center", va="center", fontsize=7.4 if not np.isnan(v) else 6.2,
                        color=("white" if (not np.isnan(v) and v > 0.8) else (MUTED if np.isnan(v) else INK)),
                        weight="bold" if (not np.isnan(v) and labs[i] in ("Lactate", "Bilirubin_total")) else "normal")
        ax.set_xticks(range(len(cols)), cols, fontsize=7.6)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(labs)), [names.get(l, l) for l in labs] if tool == "xgb_full" else [""] * len(labs), fontsize=8)
        ax.set_title(title, fontsize=9, weight="bold", pad=18, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, len(dsl)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labs)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
    save(fig, "fig4_labs")


if __name__ == "__main__":
    fig_fair()
    fig_labs()
    fig_checks()
    print(sorted(p.name for p in OUT.glob("fig[35]_*")))
