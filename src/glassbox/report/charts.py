"""Report figures (matplotlib), built with the data-viz method: validated categorical slots, one-hue sequential ramp,
ink tokens for all text, hairline solid grids, thin marks with rounded data-ends, legend + direct labels, light and dark.

Colour slots (validated with the method's ``validate_palette.js``, all-pairs, light and dark):
    slot 1 blue / slot 2 orange / slot 3 aqua.  Aqua sits at 2.74:1 on the light surface, so every mark that uses it is
    direct-labelled and every figure has a table twin in the report (the method's "relief rule").
Colour follows the entity: blue = the tool's own explanation / the ML tool, orange = the second arm, aqua = the third.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

DPI = 200
S = DPI / 96.0                      # CSS px -> image px


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    ink2: str
    muted: str
    grid: str
    axis: str
    cat: tuple
    seq: tuple                      # low -> high magnitude, blue ramp


_RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")   # steps 100,200,300,400,500,600,700
LIGHT = Theme("light", "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7",
              ("#2a78d6", "#eb6834", "#1baf7a"), _RAMP)
DARK = Theme("dark", "#1a1a19", "#ffffff", "#c3c2b7", "#898781", "#2c2c2a", "#383835",
             ("#3987e5", "#d95926", "#199e70"), _RAMP[::-1])   # on a dark surface "more" reads as lighter
THEMES = {"light": LIGHT, "dark": DARK}

DATASET_ORDER = ["physionet_a_test", "physionet_b", "mimic_iv", "eicu"]
DATASET_SHORT = {"physionet_a_test": "PhysioNet A\n(held-out patients)", "physionet_b": "PhysioNet B\n(other hospital)",
                 "mimic_iv": "MIMIC-IV demo", "eicu": "eICU demo\n(186 hospitals)"}


def _font() -> str:
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "Inter", "Helvetica Neue", "Arial"):
        if name in have:
            return name
    return "DejaVu Sans"


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def seq_color(v: float, theme: Theme) -> str:
    """Map v in [0, 1] onto the one-hue ramp (linear interpolation between the ramp steps)."""
    ramp = np.stack([_hex_to_rgb(c) for c in theme.seq])
    pos = np.clip(v, 0, 1) * (len(ramp) - 1)
    i = int(np.floor(pos))
    j = min(i + 1, len(ramp) - 1)
    rgb = ramp[i] + (ramp[j] - ramp[i]) * (pos - i)
    return "#" + "".join(f"{int(round(c)):02x}" for c in rgb)


def _lum(hex_color: str) -> float:
    c = _hex_to_rgb(hex_color) / 255.0
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def _text_on(hex_color: str, theme: Theme) -> str:
    dark_ink, light_ink = "#0b0b0b", "#ffffff"
    L = _lum(hex_color)
    return dark_ink if (L + 0.05) / (_lum(dark_ink) + 0.05) >= (_lum(light_ink) + 0.05) / (L + 0.05) else light_ink


def _fig(theme: Theme, w_in: float, h_in: float):
    plt.rcParams.update({"font.family": _font(), "font.size": 8.6, "text.color": theme.ink2, "axes.labelcolor": theme.ink2,
                         "xtick.color": theme.muted, "ytick.color": theme.muted, "axes.edgecolor": theme.axis,
                         "figure.facecolor": theme.surface, "axes.facecolor": theme.surface, "savefig.facecolor": theme.surface})
    fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=DPI)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=6)
    return fig, ax


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return buf.getvalue()


def _px(ax, axis: str) -> float:
    """Image pixels per data unit along x or y (after limits are final)."""
    ax.figure.canvas.draw()
    p0, p1 = ax.transData.transform((0, 0)), ax.transData.transform((1, 1))
    return abs((p1[0] - p0[0]) if axis == "x" else (p1[1] - p0[1]))


def _hbar(ax, y: float, value: float, thick_px: float, color: str, r_css: float = 4.0):
    """Horizontal bar anchored square at the baseline (x=0) with a rounded data-end."""
    if value <= 0:
        return
    px_x, px_y = _px(ax, "x"), _px(ax, "y")
    r_px = r_css * S
    rx, ry, h = r_px / px_x, r_px / px_y, thick_px / px_y
    box = FancyBboxPatch((-2 * rx, y - h / 2), value + 2 * rx, h, boxstyle=f"round,pad=0,rounding_size={rx}",
                         mutation_aspect=ry / rx, fc=color, ec="none", lw=0, zorder=3)
    clip = Rectangle((0, y - h), value + 1, 2 * h, transform=ax.transData)
    box.set_clip_path(clip)
    ax.add_patch(box)


def _legend(ax, theme: Theme, labels: list[str], colors: list[str], loc_y: float = 1.05, x0: float = 0.0):
    """Legend above the plot: a colour swatch beside ink-coloured text (text never wears the series colour)."""
    fig = ax.figure
    fig.canvas.draw()
    x = x0
    for lab, col in zip(labels, colors):
        ax.plot([x + 0.006], [loc_y], marker="o", ms=6.5, color=col, mec=theme.surface, mew=1.2, transform=ax.transAxes,
                clip_on=False, ls="none")
        t = ax.text(x + 0.02, loc_y, lab, transform=ax.transAxes, va="center", ha="left", color=theme.ink2, fontsize=8.4)
        bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
        x = bb.x1 + 0.04


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%"


# ---------------------------------------------------------------------------------------------------- figures
def fig_headline(res: dict, theme: Theme, tool: str = "xgb_shap") -> bytes:
    """Verified share of alerts by data source: top cited item, and all top-3 cited items."""
    v = res["verification"][tool]
    names = [n for n in DATASET_ORDER if v.get(n, {}).get("n_scored_cases")]
    fig, ax = _fig(theme, 7.2, 0.62 * len(names) + 1.5)
    n = len(names)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([DATASET_SHORT[k] for k in names], color=theme.ink2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=theme.grid, lw=0.8, zorder=0)
    ax.axhline(n - 0.5, color=theme.axis, lw=0.8)
    series = [("top1_faithful_rate", "top1_faithful_ci", "Top cited item verified", theme.cat[0]),
              ("case_faithful_rate", "case_faithful_ci", "All top-3 cited items verified", theme.cat[1])]
    thick, gap = 11 * S, 2 * S
    off = (thick + gap) / 2 / _px(ax, "y")
    for i, k in enumerate(names):
        for j, (rk, ck, lab, col) in enumerate(series):
            y = i + (j - 0.5) * 2 * off
            _hbar(ax, y, v[k][rk], thick, col)
            lo, hi = v[k][ck]
            cap = thick / 2.6 / _px(ax, "y")
            ax.plot([lo, hi], [y, y], color=theme.ink, lw=0.9, zorder=4, solid_capstyle="butt")
            ax.plot([lo, lo], [y - cap, y + cap], color=theme.ink, lw=0.9, zorder=4)
            ax.plot([hi, hi], [y - cap, y + cap], color=theme.ink, lw=0.9, zorder=4)
            ax.text(min(hi, 0.985) + 0.012, y, f"{_pct(v[k][rk])}", va="center", ha="left", color=theme.ink, fontsize=8.6, zorder=5,
                    fontweight="semibold")
    _legend(ax, theme, [s[2] for s in series], [s[3] for s in series], loc_y=1.06)
    ax.set_xlabel("Share of alerts (whiskers: 95% Wilson interval)", color=theme.muted, labelpad=8)
    return _png(fig)


def fig_sources(res: dict, theme: Theme, tool: str = "xgb_shap") -> bytes:
    """Same model, same alerts: the tool's own explanation vs a plausible story vs random abnormal evidence."""
    s = res["sources"]
    names = [n for n in DATASET_ORDER if n in s]
    fig, ax = _fig(theme, 7.2, 0.95 * len(names) + 1.5)
    n = len(names)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([DATASET_SHORT[k] for k in names], color=theme.ink2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=theme.grid, lw=0.8, zorder=0)
    ax.axhline(n - 0.5, color=theme.axis, lw=0.8)
    arms = [("native", "Tool's own explanation (SHAP)", theme.cat[0]), ("textbook", "Plausible textbook story", theme.cat[1]),
            ("random", "Random abnormal evidence", theme.cat[2])]
    thick, gap = 11 * S, 2 * S
    step = (thick + gap) / _px(ax, "y")
    for i, k in enumerate(names):
        for j, (key, lab, col) in enumerate(arms):
            y = i + (j - 1) * step
            val = s[k][key]["case_faithful_rate"]
            _hbar(ax, y, val, thick, col)
            ax.text(val + 0.012, y, _pct(val), va="center", ha="left", color=theme.ink, fontsize=8.6, zorder=5, fontweight="semibold")
    _legend(ax, theme, [a[1] for a in arms], [a[2] for a in arms], loc_y=1.05)
    ax.set_xlabel("Share of alerts whose top-3 cited items were all verified", color=theme.muted, labelpad=8)
    return _png(fig)


def fig_evidence_heatmap(res: dict, theme: Theme, tool: str = "xgb_shap", min_pooled: int = 60) -> bytes:
    """Verified rate by cited evidence type x data source (one-hue sequential; number in every cell = its own table)."""
    v = res["verification"][tool]
    names = [n for n in DATASET_ORDER if v.get(n, {}).get("n_scored_cases")]
    rows: dict[str, dict] = {}
    for n in names:
        for r in v[n]["by_evidence"]:
            d = rows.setdefault(r["evidence"], {"pooled_n": 0, "pooled_ok": 0.0})
            d[n] = (r["verified_rate"], r["n_scored"])
            d["pooled_n"] += r["n_scored"]
            d["pooled_ok"] += (r["verified_rate"] or 0) * r["n_scored"]
    ev = [e for e, d in rows.items() if d["pooled_n"] >= min_pooled]
    ev.sort(key=lambda e: rows[e]["pooled_ok"] / rows[e]["pooled_n"])
    H, W = len(ev), len(names)
    fig, ax = _fig(theme, 7.2, 0.3 * H + 1.4)
    ax.set_xlim(-0.5, W + 0.9)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_xticks(range(W))
    ax.set_xticklabels([DATASET_SHORT[n].replace("\n", " ") if False else DATASET_SHORT[n] for n in names], color=theme.ink2, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(H))
    ax.set_yticklabels([e.replace("_total", "") for e in ev], color=theme.ink2)
    gap = 1.0 * S / max(_px(ax, "x"), 1)
    for i, e in enumerate(ev):
        for j, n in enumerate(names):
            cell = rows[e].get(n)
            if not cell or cell[1] < 10 or cell[0] is None:
                ax.text(j, i, "–", ha="center", va="center", color=theme.muted, fontsize=8.6)
                continue
            col = seq_color(cell[0], theme)
            ax.add_patch(Rectangle((j - 0.5 + 0.03, i - 0.5 + 0.06), 0.94, 0.88, fc=col, ec="none", lw=0, zorder=2))
            ax.text(j, i, f"{100 * cell[0]:.0f}", ha="center", va="center", color=_text_on(col, theme), fontsize=8.4, zorder=4)
        ax.text(W - 0.35, i, f"{rows[e]['pooled_n']:,}", ha="left", va="center", color=theme.muted, fontsize=8.2)
    ax.text(W - 0.35, -0.95, "citations\nscored", ha="left", va="bottom", color=theme.muted, fontsize=7.6)
    ax.tick_params(axis="x", pad=8)
    cax = ax.inset_axes([0.0, -0.075, 0.42, 0.022])
    grad = np.linspace(0, 1, 256)
    from matplotlib.colors import ListedColormap
    cax.imshow(grad[None, :], aspect="auto", cmap=ListedColormap([seq_color(v, theme) for v in grad]), extent=(0, 1, 0, 1))
    cax.set_yticks([])
    cax.set_xticks([0, 0.5, 1])
    cax.set_xticklabels(["0%", "50%", "100%"], fontsize=7.6, color=theme.muted)
    cax.tick_params(length=0, pad=2)
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_title("verified share of testable citations", fontsize=7.6, color=theme.muted, loc="left", pad=3)
    return _png(fig)


def _line_end_marker(ax, x, y, col, theme):
    ax.plot([x], [y], marker="o", ms=6.5, color=col, mec=theme.surface, mew=1.2, ls="none", clip_on=False, zorder=5)


def fig_dose_response(res: dict, theme: Theme) -> bytes:
    """Verifier validity: as a tool is edited to ignore the evidence, the verified share must fall (known answer)."""
    c = res["controls"]
    alphas = sorted(float(a) for a in c["xgb_shap"]["masked"])
    curve = lambda t: [c[t]["masked"][f"{a:g}"]["claim_faithful_rate"] for a in alphas]
    ml, s1, s2 = curve("xgb_shap"), curve("sirs"), curve("organ_rule")
    arms = [("ML risk model", theme.cat[0], ml, -0.075)]
    if np.allclose(s1, s2):                                    # the two rules trace exactly the same curve
        arms.append(("SIRS and organ-dysfunction rules (identical curves)", theme.cat[1], s1, 0.045))
    else:
        arms += [("SIRS rule", theme.cat[1], s1, 0.045), ("Organ-dysfunction rule", theme.cat[2], s2, -0.075)]
    fig, ax = _fig(theme, 7.2, 3.7)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.04, 1.13)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0\n(untouched)", "0.25", "0.5", "0.75", "1\n(ignores evidence)"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=theme.grid, lw=0.8, zorder=0)
    ax.axhline(0, color=theme.axis, lw=0.8)
    for name, col, ys, dy in arms:
        ax.plot(alphas, ys, color=col, lw=1.5, marker="o", ms=6.5, mec=theme.surface, mew=1.2, zorder=4, clip_on=False)
        ax.text(0.012, ys[0] + dy, name, va="center", ha="left", color=theme.ink2, fontsize=8.4)
    _legend(ax, theme, [a[0] for a in arms], [a[1] for a in arms], loc_y=1.075)
    ax.set_xlabel("Edit strength: how much of the tool's dependence on the cited evidence was removed", color=theme.muted, labelpad=8)
    ax.set_ylabel("Cited items still verified", color=theme.muted, labelpad=8)
    return _png(fig)


def fig_threshold(res: dict, theme: Theme) -> bytes:
    """Protocol sensitivity: verified share vs the materiality threshold, for the tool's own explanation and two baselines."""
    ts = res["robustness"]["protocol_sensitivity"]["threshold_scale"]
    scales = sorted(float(k) for k in ts["native"])
    arms = [("native", "Tool's own explanation (SHAP)", theme.cat[0], 0.055), ("textbook", "Plausible textbook story", theme.cat[1], 0.05),
            ("random", "Random abnormal evidence", theme.cat[2], -0.10)]
    fig, ax = _fig(theme, 7.2, 3.7)
    ax.set_xscale("log")
    ax.set_xlim(0.075, 6.2)
    ax.set_ylim(-0.04, 1.1)
    ax.set_xticks(scales)
    ax.set_xticklabels([f"{s:g}×" for s in scales])
    ax.minorticks_off()
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=theme.grid, lw=0.8, zorder=0)
    ax.axhline(0, color=theme.axis, lw=0.8)
    ax.axvline(1.0, color=theme.axis, lw=1.0, zorder=1)
    ax.text(1.0, 1.05, "protocol default (5% relative change)", ha="center", va="bottom", color=theme.muted, fontsize=7.8)
    for key, lab, col, dy in arms:
        ys = [ts[key][f"{s:g}"] for s in scales]
        ax.plot(scales, ys, color=col, lw=1.5, marker="o", ms=6.5, mec=theme.surface, mew=1.2, zorder=4)
        ax.text(scales[0] * 1.03, ys[0] + dy, lab, ha="left", va="center", color=theme.ink2, fontsize=8.4)
        ax.text(scales[-1] * 1.12, ys[-1], _pct(ys[-1]), va="center", ha="left", color=theme.ink, fontsize=8.6, fontweight="semibold")
    _legend(ax, theme, [a[1] for a in arms], [a[2] for a in arms], loc_y=1.075)
    ax.set_xlabel("Materiality threshold, as a multiple of the protocol default (larger = stricter about what counts as \"moved\")",
                  color=theme.muted, labelpad=8)
    ax.set_ylabel("Alerts with all top-3 cited items verified", color=theme.muted, labelpad=8)
    return _png(fig)


FIGURES = {"headline": fig_headline, "sources": fig_sources, "evidence": fig_evidence_heatmap,
           "validity": fig_dose_response, "threshold": fig_threshold}


def render_all(res: dict) -> dict[str, dict[str, bytes]]:
    """{figure name: {"light": png, "dark": png}}"""
    return {name: {t: fn(res, THEMES[t]) for t in ("light", "dark")} for name, fn in FIGURES.items()}
