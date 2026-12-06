"""Explanatory diagrams for the ACM paper and slides, drawn as vector SVG with Tabler icons (MIT, paper/acm/icons).
Exports SVG, vector PDF (for LaTeX) and 3840-px PNG (4K, for slides) via headless Edge.

    python scripts/make_acm_diagrams.py
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ICONS = ROOT / "paper" / "acm" / "icons"
OUT = ROOT / "paper" / "acm" / "figures"
EXE = next(p for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                       r"C:\Program Files\Google\Chrome\Application\chrome.exe") if Path(p).exists())
F = "Calibri, 'Segoe UI', Arial, sans-serif"
INK, INK2, MUTED, LINE = "#16181d", "#3b3f47", "#80848c", "#d9dce1"
BLUE, BLUE_L, ORANGE, ORANGE_L, GREEN, GREEN_L, GOLD_L = "#1f63c6", "#e9f1fc", "#c4491b", "#fdf0ea", "#1d7a4a", "#e8f5ee", "#fff6e2"


def icon(name: str, x: float, y: float, size: float, color: str, sw: float = 1.7) -> str:
    body = (ICONS / f"{name}.svg").read_text(encoding="utf-8")
    inner = "".join(p for p in re.findall(r"<(?:path|circle|rect|line|polyline)[^>]*/>", body) if 'stroke="none"' not in p)
    s = size / 24
    return (f'<g transform="translate({x},{y}) scale({s})" fill="none" stroke="{color}" stroke-width="{sw}" '
            f'stroke-linecap="round" stroke-linejoin="round">{inner}</g>')


def text(x, y, s, size=22, color=INK, weight=400, anchor="start", italic=False):
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x}" y="{y}" font-family="{F}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}"{st}>{s}</text>')


def lines(x, y, rows, size=21, color=INK2, lh=1.32, anchor="start", weight=400):
    return "".join(text(x, y + i * size * lh, r, size, color, weight, anchor) for i, r in enumerate(rows))


def card(x, y, w, h, fill="#f6f7f9", stroke=LINE, r=14, sw=1.4):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def arrow(x0, y0, x1, y1, color="#9aa0a8", w=2.6):
    return (f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{w}" marker-end="url(#ah)"/>')


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            '<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" fill="#9aa0a8"/></marker></defs>'
            f'<rect width="{w}" height="{h}" fill="white"/>{body}</svg>')


def step(n, x, y, label, color=INK):
    return (f'<circle cx="{x + 15}" cy="{y - 8}" r="15" fill="{color}"/>' + text(x + 15, y - 1, str(n), 19, "white", 700, "middle")
            + text(x + 40, y, label, 25, INK, 700))


# ------------------------------------------------------------------ Figure 1: how the verifier works
def fig_verifier():
    W, H = 1400, 600
    b = []
    # 1 patient data
    b.append(card(16, 20, 318, 500))
    b.append(step(1, 34, 64, "Patient data"))
    b.append(icon("user-heart", 36, 88, 52, BLUE))
    b.append(icon("test-pipe", 98, 88, 52, BLUE))
    b.append(lines(170, 112, ["24 hours before", "the alert"], 19, MUTED))
    ox, oy, cw, ch = 56, 190, 250, 210
    b.append(f'<rect x="{ox}" y="{oy + ch - 92}" width="{cw}" height="62" fill="{GREEN_L}"/>')
    b.append(text(ox + 8, oy + ch - 40, "normal range", 17, GREEN))
    b.append(f'<line x1="{ox}" y1="{oy + ch}" x2="{ox + cw}" y2="{oy + ch}" stroke="{LINE}" stroke-width="1.5"/>')
    pts = [(0.06, 1.4), (0.38, 2.2), (0.66, 2.9), (0.94, 3.1)]
    xy = [(ox + px * cw, oy + ch - v / 3.8 * ch) for px, v in pts]
    b.append('<polyline points="' + " ".join(f"{a:.1f},{c:.1f}" for a, c in xy) + f'" fill="none" stroke="{BLUE}" stroke-width="3.2"/>')
    for (a, c), (_, v) in zip(xy, pts):
        b.append(f'<circle cx="{a:.1f}" cy="{c:.1f}" r="8" fill="{BLUE}" stroke="white" stroke-width="2.5"/>')
    b.append(text(xy[-1][0], xy[-1][1] - 18, "3.1", 19, BLUE, 700, "middle"))
    b.append(lines(36, 446, ["Lactate drawn 4 times,", "latest 3.1 mmol/L (high)"], 20, INK2))
    b.append(arrow(338, 270, 372, 270))
    # 2 alert and reason
    b.append(card(378, 20, 300, 500))
    b.append(step(2, 396, 64, "Alert and its reason"))
    b.append(icon("bell-ringing", 398, 88, 52, ORANGE))
    b.append(text(464, 112, "Sepsis risk", 19, MUTED))
    b.append(text(464, 140, "31%", 34, ORANGE, 700))
    b.append(text(398, 196, "The tool says why:", 20, INK2))
    for i, (lab, val, hi) in enumerate((("1  Lactate", "3.1", True), ("2  Heart rate", "118", False), ("3  Resp. rate", "26", False))):
        yy = 214 + i * 64
        b.append(card(398, yy, 260, 50, BLUE if hi else BLUE_L, "none", 10))
        b.append(text(414, yy + 33, lab, 22, "white" if hi else INK, 700))
        b.append(text(642, yy + 33, val, 21, "white" if hi else INK2, 400, "end"))
    b.append(lines(398, 446, ["A clinician reads this as:", "\u201cthe lactate level is high\u201d"], 20, INK2))
    b.append(arrow(682, 210, 716, 150))
    b.append(arrow(682, 330, 716, 390))
    # 3 two tests
    b.append(step(3, 724, 40, "Two tests on the cited lab"))
    b.append(card(722, 64, 368, 214, ORANGE_L, "#f1c5b1"))
    b.append(icon("adjustments-horizontal", 740, 82, 44, ORANGE))
    b.append(text(796, 104, "Test A \u00b7 fix the value", 23, INK, 700))
    b.append(lines(796, 136, ["lactate set to normal (1.0),", "draws kept"], 19, INK2))
    b.append(text(742, 214, "risk 31% \u2192 30%", 25, INK, 700))
    b.append(icon("circle-x", 742, 228, 34, ORANGE, 2))
    b.append(text(784, 252, "the level barely moved the risk", 19, ORANGE, 700))
    b.append(card(722, 300, 368, 220, BLUE_L, "#b9d3f4"))
    b.append(icon("eraser", 740, 318, 44, BLUE))
    b.append(text(796, 340, "Test B \u00b7 remove the draws", 23, INK, 700))
    b.append(lines(796, 372, ["lactate never measured,", "everything else unchanged"], 19, INK2))
    b.append(text(742, 452, "risk 31% \u2192 19%", 25, INK, 700))
    b.append(icon("circle-check", 742, 466, 34, BLUE, 2))
    b.append(text(784, 490, "the alert followed the draws", 19, BLUE, 700))
    b.append(arrow(1094, 170, 1128, 250))
    b.append(arrow(1094, 410, 1128, 330))
    # 4 verdict
    b.append(card(1134, 20, 250, 500, GOLD_L, "#efd391"))
    b.append(step(4, 1152, 64, "Verdict"))
    b.append(icon("zoom-check", 1152, 88, 52, INK))
    b.append(lines(1152, 186, ["Label shown:"], 19, MUTED))
    b.append(text(1152, 216, "Lactate", 25, INK, 700))
    b.append(lines(1152, 264, ["Model responded to:"], 19, MUTED))
    b.append(text(1152, 294, "lactate being drawn", 23, BLUE, 700))
    b.append(f'<line x1="1152" y1="330" x2="1364" y2="330" stroke="#efd391" stroke-width="1.5"/>')
    b.append(lines(1152, 368, ["Draw-driven", "citation"], 27, ORANGE, 1.12, weight=700))
    b.append(lines(1152, 448, ["one label bundled", "value and draws"], 18, INK2))
    b.append(text(16, 566, "Illustrative case. Across four datasets, lactate citations were value-faithful in 20\u201342% of alerts;"
                  " in 98\u201399% of the rest, removing the draws moved the risk.", 19, MUTED))
    return svg(W, H, "".join(b)), W, H


# ------------------------------------------------------------------ Figure 2: study design
def fig_pipeline():
    W, H = 1400, 560
    b = []
    b.append(card(16, 16, 1368, 44, "#f3f4f6", "none", 10))
    b.append(icon("lock", 30, 24, 28, INK2))
    b.append(text(68, 46, "Hypotheses, thresholds, cohorts and analysis frozen and checksum-locked (git tag prereg-v1) before any test data was opened",
                  19, INK2))
    # train
    b.append(text(26, 104, "TRAIN AT ONE HOSPITAL", 18, MUTED, 700))
    b.append(card(16, 116, 300, 420))
    b.append(icon("building-hospital", 40, 136, 70, BLUE))
    b.append(lines(124, 160, ["Beth Israel", "Deaconess, Boston"], 21, INK, weight=700))
    b.append(lines(40, 240, ["PhysioNet 2019, set A", "554,389 patient-hours"], 19, INK2))
    b.append(f'<line x1="40" y1="300" x2="292" y2="300" stroke="{LINE}" stroke-width="1.4"/>')
    b.append(icon("brain", 40, 318, 60, INK2))
    b.append(lines(112, 342, ["5 models"], 22, INK, weight=700))
    b.append(lines(40, 410, ["XGBoost (3 feature sets),", "logistic regression, GRU,", "with SHAP, coefficients or", "integrated gradients"], 18, INK2))
    # test settings
    b.append(text(380, 104, "TEST UNCHANGED IN THREE SETTINGS", 18, MUTED, 700))
    sets = [("New hospital", ["Emory University, Atlanta", "PhysioNet set B \u00b7 19,649 stays"], 1),
            ("119 new hospitals", ["across the United States", "eICU-CRD \u00b7 114,367 stays"], 3),
            ("Same hospital, later years", ["2008\u20132022 in 5 eras", "MIMIC-IV \u00b7 79,068 stays"], 1)]
    for i, (t, rows, k) in enumerate(sets):
        y = 116 + i * 144
        b.append(card(370, y, 450, 128))
        for j in range(k):
            b.append(icon("building-hospital", 386 + j * 26, y + 26 + (j % 2) * 12, 56 if k == 1 else 36, BLUE if i < 2 else INK2))
        b.append(text(500, y + 46, t, 23, INK, 700))
        b.append(lines(500, y + 78, rows, 18, INK2))
        b.append(arrow(320, 326, 364, y + 64))
    # verify chain
    b.append(text(886, 104, "AUDIT EVERY FIRST ALERT", 18, MUTED, 700))
    chain = [("bell-ringing", ORANGE, "45,246 alerts", ["first alert per stay,", "primary model"]),
             ("zoom-check", INK, "Verifier", ["value test + draws test", "on each cited lab"]),
             ("chart-line", GREEN, "Analysis", ["H1\u2013H5, 2,000 bootstraps,", "20 retrains, controls"])]
    for i, (ic, col, t, rows) in enumerate(chain):
        y = 116 + i * 144
        fill = GOLD_L if t == "Verifier" else "#f6f7f9"
        b.append(card(876, y, 508, 128, fill, "#efd391" if t == "Verifier" else LINE))
        b.append(icon(ic, 900, y + 30, 64, col))
        b.append(text(992, y + 54, t, 25, INK, 700))
        b.append(lines(992, y + 88, rows, 18, INK2))
        if i < 2:
            b.append(arrow(1130, y + 130, 1130, y + 142))
    for i in range(3):
        b.append(arrow(824, 180 + i * 144, 870, 180))
    return svg(W, H, "".join(b)), W, H


def export(name, s, w, h):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.svg").write_text(s, encoding="utf-8")
    page = (f'<!doctype html><html><head><meta charset="utf-8"><style>@page{{size:{w}px {h}px;margin:0}}'
            f'html,body{{margin:0;padding:0;background:#fff}}</style></head><body>{s}</body></html>')
    hp = OUT / f"_{name}.html"
    hp.write_text(page, encoding="utf-8")
    uri = hp.resolve().as_uri()
    subprocess.run([EXE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT / (name + '.pdf')}", uri],
                   check=True, capture_output=True, timeout=120)
    scale = 3840 / w
    subprocess.run([EXE, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={w},{h}",
                    f"--force-device-scale-factor={scale}", f"--screenshot={OUT / (name + '_4k.png')}", uri],
                   check=True, capture_output=True, timeout=120)
    hp.unlink()


if __name__ == "__main__":
    for nm, fn in (("fig1_verifier", fig_verifier), ("fig2_design", fig_pipeline)):
        s, w, h = fn()
        export(nm, s, w, h)
    print(sorted(p.name for p in OUT.iterdir()))
