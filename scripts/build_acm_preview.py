"""Local preview of paper/acm/main.tex in ACM sigconf style (no LaTeX engine needed): converts the restricted LaTeX
subset used in main.tex to HTML, numbers citations from references.bib, prints with headless Edge.
The authoritative build is pdfLaTeX on Overleaf with the official acmart class.

    python scripts/build_acm_preview.py      -> paper/acm/paper.pdf
"""
from __future__ import annotations

import base64
import html as H
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACM = ROOT / "paper" / "acm"
EXE = next(p for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                       r"C:\Program Files\Google\Chrome\Application\chrome.exe") if Path(p).exists())

CSS = """
@page { size: letter; margin: 0.75in 0.75in 0.8in 0.75in; }
body { font-family: Cambria, 'Times New Roman', serif; font-size: 8.9pt; line-height: 1.24; color: #000; margin: 0; }
.title { font-family: Calibri, 'Segoe UI', sans-serif; font-size: 15.5pt; font-weight: 700; text-align: center; margin: 0 0 12pt 0; }
.authors { display: flex; justify-content: center; gap: 0.9in; margin-bottom: 12pt; text-align: center; }
.au .n { font-family: Calibri, sans-serif; font-size: 11pt; } .au .a { font-size: 9pt; } .au .e { font-size: 8.5pt; font-family: Consolas, monospace; }
.teaser { margin: 0 0 10pt 0; } .teaser img { width: 100%; }
.cols { column-count: 2; column-gap: 0.33in; }
.wide { column-span: all; margin: 4pt 0 10pt 0; break-inside: avoid; }
h1.sec { font-family: Calibri, sans-serif; font-size: 9.6pt; font-weight: 700; text-transform: uppercase; margin: 10pt 0 3pt 0; break-after: avoid; }
h2.sub { font-family: Calibri, sans-serif; font-size: 9.3pt; font-weight: 700; margin: 7pt 0 2pt 0; break-after: avoid; }
p { margin: 0 0 3pt 0; text-indent: 1em; text-align: justify; hyphens: auto; }
p.first, .abs p { text-indent: 0; }
.abs p.link { text-align: left; margin-top: 3pt; }
.abs h1.sec { margin-top: 0; }
.ccs { font-size: 8.4pt; margin: 4pt 0; text-indent: 0; }
ul { margin: 2pt 0 4pt 0; padding-left: 14pt; } li { margin-bottom: 2pt; text-align: justify; }
figure { margin: 0; } figure img { width: 100%; display: block; }
.cap { font-size: 8.3pt; line-height: 1.22; margin-top: 3pt; text-align: justify; }
.cap b { font-family: Calibri, sans-serif; }
table { border-collapse: collapse; width: 100%; font-size: 7.6pt; line-height: 1.18; font-family: Calibri, sans-serif; }
.tcap { font-size: 8.3pt; margin-bottom: 3pt; text-align: justify; }
td, th { padding: 1.8pt 4pt; text-align: left; vertical-align: top; }
tr.top td { border-top: 1pt solid #000; font-weight: 700; border-bottom: 0.5pt solid #000; }
tr.last td { border-bottom: 1pt solid #000; }
td.r { text-align: right; }
.tbl1 { margin: 6pt 0 8pt 0; break-inside: avoid; }
.refs { font-size: 7.4pt; line-height: 1.22; }
.refs p { text-indent: -1.6em; padding-left: 1.6em; margin: 0 0 1.5pt 0; text-align: left; }
"""


def braces(s: str, i: int) -> tuple[str, int]:
    """Content of the {...} group starting at s[i] == '{'; returns (content, index after the group)."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces")


def cmd_args(s: str, name: str):
    """Yield (start, end, arg) for every \\name{arg} in s."""
    for m in re.finditer(r"\\" + name + r"\{", s):
        arg, end = braces(s, m.end() - 1)
        yield m.start(), end, arg


class Doc:
    def __init__(self, tex: str, bib: str):
        self.tex = tex
        self.bib = self.parse_bib(bib)
        self.cites: list[str] = []
        self.labels: dict[str, str] = {}

    @staticmethod
    def parse_bib(bib: str) -> dict:
        out = {}
        for m in re.finditer(r"@(\w+)\{([^,]+),", bib):
            body, _ = braces(bib, bib.index("{", m.start()))
            fields = {}
            for f in re.finditer(r"(\w+)\s*=\s*\{", body):
                val, _ = braces(body, f.end() - 1)
                fields[f.group(1).lower()] = val
            out[m.group(2).strip()] = (m.group(1).lower(), fields)
        return out

    def math(self, m: str) -> str:
        rep = [(r"\tau", "τ"), (r"\geq", "≥"), (r"\leq", "≤"), (r"\max", "max"), (r"\kappa", "κ"), (r"\Delta", "Δ"),
               (r"\rightarrow", "→"), (r"\cdot", "·"), (r"\,", "&thinsp;"), (r"\_", "_"), (r"\rho", "ρ"), (r"\mu", "μ")]
        for a, b in rep:
            m = m.replace(a, b)
        m = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", m)
        m = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", m)
        m = re.sub(r"\^(\w)", r"<sup>\1</sup>", m)
        m = re.sub(r"_(\w)", r"<sub>\1</sub>", m)
        m = re.sub(r"(?<![\w>])-", "−", m)
        m = re.sub(r"([A-Za-z])(?=[\(\)])", r"<i>\1</i>", m) if "f(" in m or "V_" in m else m
        return m

    def inline(self, s: str) -> str:
        s = s.replace("``", "“").replace("''", "”").replace("---", "—").replace("--", "–")
        s = s.replace(r"\%", "%").replace(r"\&", "&amp;").replace(r"\_", "_").replace("~", "&nbsp;").replace(r"\ ", " ")
        s = re.sub(r"\$([^$]+)\$", lambda m: self.math(m.group(1)), s)
        for name, tag in (("textbf", "b"), ("emph", "i")):
            while True:
                hit = next(cmd_args(s, name), None)
                if not hit:
                    break
                a, b, arg = hit
                s = s[:a] + f"<{tag}>{arg}</{tag}>" + s[b:]
        def cite(m):
            nums = []
            for k in m.group(1).split(","):
                k = k.strip()
                if k not in self.cites:
                    self.cites.append(k)
                nums.append(self.cites.index(k) + 1)
            return "[" + ", ".join(str(n) for n in sorted(nums)) + "]"
        s = re.sub(r"\\cite\{([^}]*)\}", cite, s)
        s = re.sub(r"\\url\{([^}]*)\}", r'<a href="\1">\1</a>', s)
        s = re.sub(r"\\ref\{([^}]*)\}", lambda m: self.labels.get(m.group(1), "?"), s)
        s = s.replace(r"\\", "<br>").replace(r"\quad", "&emsp;")
        return s

    def fig_src(self, path: str) -> str:
        p = ACM / path.replace(".pdf", ".svg")
        return "data:image/svg+xml;base64," + base64.b64encode(p.read_bytes()).decode()

    def build(self) -> str:
        t = self.tex
        # number figures and tables in order of appearance
        nf = nt = 0
        for m in re.finditer(r"\\begin\{(teaserfigure|figure\*?|table\*?)\}(.*?)\\end\{\1\}", t, re.S):
            lab = re.search(r"\\label\{([^}]*)\}", m.group(2))
            if m.group(1).startswith("table"):
                nt += 1
                n = nt
            else:
                nf += 1
                n = nf
            if lab:
                self.labels[lab.group(1)] = str(n)
        title = next(cmd_args(t, "title"))[2]
        authors = []
        for blk in re.finditer(r"\\author\{([^}]*)\}\s*\\affiliation\{%(.*?)\}\s*\\email\{([^}]*)\}", t, re.S):
            inst = re.search(r"\\institution\{([^}]*)\}", blk.group(2)).group(1)
            city = re.search(r"\\city\{([^}]*)\}", blk.group(2)).group(1)
            ctry = re.search(r"\\country\{([^}]*)\}", blk.group(2)).group(1)
            authors.append((blk.group(1), inst, f"{city}, {ctry}", blk.group(3)))
        abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S).group(1).strip()
        ccs = [a for _, _, a in cmd_args(t, "ccsdesc\\[\\d+\\]")] if False else re.findall(r"\\ccsdesc\[\d+\]\{([^}]*)\}", t)
        kw = next(cmd_args(t, "keywords"))[2]
        teaser = re.search(r"\\begin\{teaserfigure\}(.*?)\\end\{teaserfigure\}", t, re.S).group(1)
        body = t.split(r"\maketitle", 1)[1].split(r"\bibliographystyle", 1)[0]
        out = [f'<div class="title">{self.inline(title)}</div><div class="authors">']
        for n, i, c, e in authors:
            out.append(f'<div class="au"><div class="n">{n}</div><div class="a">{i}</div><div class="a">{c}</div><div class="e">{e}</div></div>')
        out.append("</div>")
        out.append(self.figure(teaser, "teaser"))
        out.append('<div class="cols"><div class="abs"><h1 class="sec">Abstract</h1>'
                   + "".join(f'<p class="first{" link" if chr(92) + "url" in pp else ""}">{self.inline(pp.strip())}</p>' for pp in re.split(r"\n\s*\n", abstract) if pp.strip())
                   +                    f'<p class="ccs"><b>CCS Concepts:</b> ' + "; ".join("• " + c.replace("~", " → ") for c in ccs) + "</p>"
                   f'<p class="ccs"><b>Keywords:</b> {kw}</p></div>')
        out.append(self.body(body))
        app = t.split(r"\appendix", 1)[1].split(r"\end{document}", 1)[0] if r"\appendix" in t else ""
        out.append('<h1 class="sec">References</h1><div class="refs">' + self.references() + "</div>")
        if app:
            out.append(self.body(app, letters=True))
        out.append("</div>")
        return f'<!doctype html><html><head><meta charset="utf-8"><title>{H.escape(title)}</title><style>{CSS}</style></head><body>{"".join(out)}</body></html>'

    def figure(self, block: str, kind: str) -> str:
        path = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]*)\}", block).group(1)
        cap = braces(block, block.index(r"\caption{") + len(r"\caption"))[0]
        lab = re.search(r"\\label\{([^}]*)\}", block)
        n = self.labels.get(lab.group(1), "") if lab else ""
        cls = "teaser" if kind == "teaser" else ("wide" if kind == "wide" else "tbl1")
        return (f'<figure class="{cls}"><img src="{self.fig_src(path)}"><div class="cap"><b>Figure {n}:</b> '
                f'{self.inline(cap)}</div></figure>')

    def table(self, block: str, wide: bool) -> str:
        cap = braces(block, block.index(r"\caption{") + len(r"\caption"))[0]
        n = self.labels.get(re.search(r"\\label\{([^}]*)\}", block).group(1), "")
        spec = re.search(r"\\begin\{tabular\}\{([^}]*)\}", block).group(1)
        inner = block.split(r"\begin{tabular}{" + spec + "}", 1)[1].split(r"\end{tabular}", 1)[0]
        inner = inner.replace(r"\toprule", "").replace(r"\bottomrule", "")
        head, rows = inner.split(r"\midrule")
        def cells(line):
            return [c.strip() for c in re.split(r"(?<!\\)&", line)]
        hdr = [c for c in head.strip().rstrip("\\").split(r"\\") if c.strip()][0]
        lines = [r for r in rows.split(r"\\") if r.strip()]
        al = [c for c in spec if c in "lrc"]
        h = ['<tr class="top">' + "".join(f"<td>{self.inline(c)}</td>" for c in cells(hdr)) + "</tr>"]
        for k, r in enumerate(lines):
            cls = ' class="last"' if k == len(lines) - 1 else ""
            mc = re.match(r"\s*\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}\s*$", r.strip(), re.S)
            if mc:
                h.append(f'<tr{cls}><td colspan="{mc.group(1)}">{self.inline(mc.group(2))}</td></tr>')
                continue
            h.append(f"<tr{cls}>" + "".join(f'<td class="{"r" if j < len(al) and al[j] == "r" else ""}">{self.inline(c)}</td>'
                                             for j, c in enumerate(cells(r))) + "</tr>")
        return (f'<div class="{"wide" if wide else "tbl1"}"><div class="tcap"><b>Table {n}:</b> {self.inline(cap)}</div>'
                f'<table>{"".join(h)}</table></div>')

    def body(self, b: str, letters: bool = False) -> str:
        blocks = []
        def stash(html):
            blocks.append(html)
            return f"\n\n@@BLOCK{len(blocks) - 1}@@\n\n"
        b = re.sub(r"\\begin\{figure\*\}.*?\\end\{figure\*\}", lambda m: stash(self.figure(m.group(0), "wide")), b, flags=re.S)
        b = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", lambda m: stash(self.figure(m.group(0), "col")), b, flags=re.S)
        b = re.sub(r"\\begin\{table\*\}.*?\\end\{table\*\}", lambda m: stash(self.table(m.group(0), True)), b, flags=re.S)
        b = re.sub(r"\\begin\{table\}.*?\\end\{table\}", lambda m: stash(self.table(m.group(0), False)), b, flags=re.S)
        b = re.sub(r"\\begin\{itemize\}(.*?)\\end\{itemize\}",
                   lambda m: stash("<ul>" + "".join(f"<li>{self.inline(x.strip())}</li>" for x in m.group(1).split(r"\item") if x.strip()) + "</ul>"),
                   b, flags=re.S)
        sec = sub = 0
        out = []
        for para in re.split(r"\n\s*\n", b):
            p = para.strip()
            if not p:
                continue
            mb = re.fullmatch(r"@@BLOCK(\d+)@@", p)
            if mb:
                out.append(blocks[int(mb.group(1))])
                continue
            m = re.match(r"\\section\*\{([^}]*)\}\s*(.*)", p, re.S)
            if m:
                out.append(f'<h1 class="sec">{self.inline(m.group(1))}</h1>')
                p = m.group(2).strip()
                if not p:
                    continue
            m = re.match(r"\\section\{([^}]*)\}\s*(.*)", p, re.S)
            if m:
                sec += 1
                sub = 0
                num = chr(64 + sec) if letters else str(sec)
                out.append(f'<h1 class="sec">{num} {self.inline(m.group(1))}</h1>')
                p = m.group(2).strip()
                if not p:
                    continue
            m = re.match(r"\\subsection\{([^}]*)\}\s*(.*)", p, re.S)
            if m:
                sub += 1
                out.append(f'<h2 class="sub">{sec}.{sub} {self.inline(m.group(1))}</h2>')
                p = m.group(2).strip()
                if not p:
                    continue
            m = re.match(r"\\paragraph\{([^}]*)\}\s*(.*)", p, re.S)
            if m:
                out.append(f'<p class="first"><b>{self.inline(m.group(1))}</b> {self.inline(m.group(2).strip())}</p>')
                continue
            parts = re.split(r"(@@BLOCK\d+@@)", p)
            for part in parts:
                mb = re.fullmatch(r"@@BLOCK(\d+)@@", part.strip())
                if mb:
                    out.append(blocks[int(mb.group(1))])
                elif part.strip():
                    out.append(f"<p>{self.inline(part.strip())}</p>")
        return "".join(out)

    @staticmethod
    def detex(t: str) -> str:
        t = re.sub(r"\{\\v\{(\w)\}\}", lambda m: {"c": "č", "s": "š", "z": "ž"}.get(m.group(1), m.group(1)), t)
        t = t.replace("\\&", "&").replace("``", "“").replace("''", "”").replace("--", "–")
        return t.replace("{", "").replace("}", "")

    def authors(self, a: str) -> str:
        """'Last, F. and Last2, G. and others' -> 'F. Last, G. Last2, et al.' (ACM style)."""
        names, etal = [], False
        for part in [p.strip() for p in self.detex(a).split(" and ")]:
            if part == "others":
                etal = True
                continue
            if "," in part:
                last, first = [x.strip() for x in part.split(",", 1)]
                names.append(f"{first} {last}")
            else:
                names.append(part)
        if etal:
            return ", ".join(names) + ", et al."
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    def references(self) -> str:
        res = []
        for i, k in enumerate(self.cites, 1):
            typ, f = self.bib[k]
            auth = self.authors(f.get("author", ""))
            title = self.detex(f.get("title", ""))
            venue = f.get("journal") or f.get("booktitle") or f.get("howpublished", "")
            venue = self.detex(re.sub(r"\\url\{([^}]*)\}", r"\1", venue))
            bits = [f"{auth}{'' if auth.endswith('.') else '.'} {f.get('year', '')}. {title}. <i>{venue}</i>"]
            if f.get("volume"):
                bits.append(f" {f['volume']}" + (f", {f['number']}" if f.get("number") else ""))
            if f.get("pages"):
                bits.append(f", {f['pages'].replace('--', '–')}")
            bits.append(".")
            if f.get("doi"):
                bits.append(f" https://doi.org/{f['doi']}")
            if f.get("note"):
                bits.append(f" ({f['note']})")
            res.append(f"<p>[{i}] {self.inline(''.join(bits))}</p>")
        return "".join(res)


def main():
    tex = (ACM / "main.tex").read_text(encoding="utf-8")
    tex = re.sub(r"\\Description\{[^{}]*\}", "", tex)                       # alt text: PDF accessibility only
    tex = re.sub(r"\\begin\{tabularx\}\{[^}]*\}\{([^}]*)\}", lambda m: "\\begin{tabular}{" + re.sub(r"@\{\}", "", m.group(1)).replace("Y", "l") + "}", tex)
    tex = tex.replace("\\end{tabularx}", "\\end{tabular}").replace("\\allowbreak ", "")
    tex = re.sub(r"\\(begin|end)\{adjustbox\}(\{[^}]*\})?\n?", "", tex)
    tex = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}\n?", "", tex).replace("\\begin{table}[H]", "\\begin{table}[h]")
    d = Doc(tex, (ACM / "references.bib").read_text(encoding="utf-8"))
    html = d.build()
    hp = ACM / "preview.html"
    hp.write_text(html, encoding="utf-8")
    pdf = ACM / "paper.pdf"
    subprocess.run([EXE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", hp.resolve().as_uri()],
                   check=True, capture_output=True, timeout=240)
    import fitz
    print(f"wrote {pdf} ({fitz.open(pdf).page_count} pages, {len(d.cites)} references cited)")
    missing = [k for k in d.cites if k not in d.bib]
    unused = [k for k in d.bib if k not in d.cites]
    print("missing bib keys:", missing, "| unused:", unused)


if __name__ == "__main__":
    main()
