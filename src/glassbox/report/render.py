"""Render the report document to a self-contained HTML page (light/dark) and to Markdown, and write both to disk."""
from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

from ..config import Config
from . import charts
from .document import build_document

CSS = """
:root{--surface:#fcfcfb;--page:#f9f9f7;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;
--accent:#2a78d6;--info-bg:#eaf2fc;--warn-bg:#fdf0e9;--warn-line:#eb6834;--info-line:#2a78d6;color-scheme:light}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])){--surface:#1a1a19;--page:#0d0d0d;--ink:#ffffff;--ink2:#c3c2b7;
--muted:#898781;--grid:#2c2c2a;--axis:#383835;--accent:#3987e5;--info-bg:#15263a;--warn-bg:#3a2216;--warn-line:#d95926;--info-line:#3987e5;color-scheme:dark}}
:root[data-theme="dark"]{--surface:#1a1a19;--page:#0d0d0d;--ink:#ffffff;--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;
--accent:#3987e5;--info-bg:#15263a;--warn-bg:#3a2216;--warn-line:#d95926;--info-line:#3987e5;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:880px;margin:0 auto;padding:32px 16px 72px;background:var(--surface);min-height:100vh}
h1{font-size:26px;line-height:1.25;margin:0 0 6px}h2{font-size:20px;margin:40px 0 8px;padding-top:8px;border-top:1px solid var(--grid)}
h3{font-size:16px;margin:26px 0 6px}p,li{color:var(--ink2)}li{margin:5px 0}strong{color:var(--ink)}
.sub{color:var(--muted);margin:0 0 20px;font-size:13px}
code{background:var(--grid);padding:1px 5px;border-radius:4px;font-size:.92em}
figure{margin:14px 0 6px}figure img{width:100%;height:auto;display:block}
figcaption,.note,.caption{color:var(--muted);font-size:12.5px;margin-top:6px}
.callout{border-left:3px solid var(--info-line);background:var(--info-bg);padding:12px 16px;border-radius:4px;margin:16px 0}
.callout.warn{border-left-color:var(--warn-line);background:var(--warn-bg)}.callout .t{font-weight:600;color:var(--ink);margin-bottom:2px}
.callout p{margin:4px 0;color:var(--ink2)}
.tw{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:6px 10px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
th{color:var(--ink);font-weight:600;border-bottom:1px solid var(--axis)}td{color:var(--ink2)}td:first-child{color:var(--ink)}
details{margin:8px 0}summary{cursor:pointer;color:var(--accent);font-size:13.5px}
@media print{body{background:#fff}main{max-width:none;padding:0}details{display:block}details>*{display:block}}
@media (max-width:600px){main{padding:20px 16px 56px}h1{font-size:22px}}
"""


def _inline(text: str) -> str:
    t = html.escape(text, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<em>\1</em>", t)
    return t


def _b64(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _html_blocks(blocks: list[dict], figs: dict) -> str:
    out = []
    for b in blocks:
        t = b["type"]
        if t in ("h2", "h3"):
            out.append(f"<{t}>{_inline(b['text'])}</{t}>")
        elif t == "p":
            out.append(f"<p>{_inline(b['text'])}</p>")
        elif t == "ul":
            out.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in b["items"]) + "</ul>")
        elif t == "table":
            head = "".join(f"<th>{_inline(str(h))}</th>" for h in b["header"])
            rows = "".join("<tr>" + "".join(f"<td>{_inline(str(c))}</td>" for c in r) + "</tr>" for r in b["rows"])
            note = f'<div class="note">{_inline(b["note"])}</div>' if b.get("note") else ""
            out.append(f'<div class="tw"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>{note}</div>')
        elif t == "figure":
            f = figs[b["name"]]
            out.append(f'<figure><picture><source media="(prefers-color-scheme: dark)" srcset="{_b64(f["dark"])}">'
                       f'<img src="{_b64(f["light"])}" alt="{html.escape(b["alt"])}"></picture>'
                       f'<figcaption>{_inline(b["caption"])}</figcaption></figure>')
        elif t == "callout":
            out.append(f'<div class="callout {"warn" if b["kind"] == "warn" else ""}"><div class="t">{_inline(b["title"])}</div>'
                       f'<p>{_inline(b["text"])}</p></div>')
        elif t == "details":
            out.append(f"<details><summary>{_inline(b['summary'])}</summary>{_html_blocks(b['blocks'], figs)}</details>")
    return "\n".join(out)


def to_html(doc: list[dict], figs: dict, title: str, subtitle: str) -> str:
    body = _html_blocks(doc, figs)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main><h1>{html.escape(title)}</h1>"
            f'<p class="sub">{html.escape(subtitle)}</p>{body}</main></body></html>')


def _md_table(b: dict) -> str:
    esc = lambda c: str(c).replace("|", "\\|")
    lines = ["| " + " | ".join(esc(h) for h in b["header"]) + " |", "|" + "|".join("---" for _ in b["header"]) + "|"]
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in b["rows"]]
    if b.get("note"):
        lines.append(f"\n*{b['note']}*")
    return "\n".join(lines)


def _md_blocks(blocks: list[dict], fig_paths: dict) -> str:
    out = []
    for b in blocks:
        t = b["type"]
        if t == "h2":
            out.append(f"## {b['text']}")
        elif t == "h3":
            out.append(f"### {b['text']}")
        elif t == "p":
            out.append(b["text"])
        elif t == "ul":
            out.append("\n".join(f"- {i}" for i in b["items"]))
        elif t == "table":
            out.append(_md_table(b))
        elif t == "figure":
            out.append(f"![{b['alt']}]({fig_paths[b['name']]})\n\n*{b['caption']}*")
        elif t == "callout":
            out.append(f"> **{b['title']}**\n>\n> {b['text']}")
        elif t == "details":
            out.append(f"**{b['summary']}**\n\n{_md_blocks(b['blocks'], fig_paths)}")
    return "\n\n".join(out)


def write_report(res: dict, cfg: Config) -> dict[str, Path]:
    out = cfg.out_dir
    fdir = out / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    figs = charts.render_all(res)
    paths = {}
    for name, v in figs.items():
        for theme, png in v.items():
            p = fdir / f"{name}_{theme}.png"
            p.write_bytes(png)
        paths[name] = f"figures/{name}_light.png"
    llm_path = out / "llm_check.json"
    llm = json.loads(llm_path.read_text(encoding="utf-8")) if llm_path.exists() else None
    doc = build_document(res, cfg, llm)
    tl = res["tools"][cfg.report.tool_name]["label"]
    title = "Explanation-faithfulness report: sepsis alerts"
    sub = f"Tool under test: {tl} · generated {res['manifest']['generated']} · glassbox {res['manifest']['glassbox']}"
    (out / "compliance_report.html").write_text(to_html(doc, figs, title, sub), encoding="utf-8")
    (out / "compliance_report.md").write_text(f"# {title}\n\n*{sub}*\n\n{_md_blocks(doc, paths)}\n", encoding="utf-8")
    return {"html": out / "compliance_report.html", "md": out / "compliance_report.md", "figures": fdir}


def load_results(cfg: Config) -> dict:
    p = cfg.out_dir / "results.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run `python -m glassbox run` first")
    return json.loads(p.read_text(encoding="utf-8"))
