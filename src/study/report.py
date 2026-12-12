"""Section 8 of the compliance report (md + html): the pre-registered confirmatory study, built from
outputs/study/analysis.json (aggregates only). Idempotent: the section between the markers is replaced on every run.

    python -m glassbox.study.report
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from .figures import render

START, END = "<!-- prereg-v1 study: start -->", "<!-- prereg-v1 study: end -->"
HYP = {"H1": "LVF lower at new hospitals (PhysioNet B and eICU) than on PhysioNet A test (primary; both CIs must exclude 0)",
       "H2": "LVF declines across MIMIC-IV eras (same hospital, later eras)",
       "H3": "LVF higher without measurement features (PhysioNet A test)",
       "H4": "Transport drop A test -> eICU smaller without measurement features",
       "H5": "Retrain agreement (Fleiss kappa) lower on eICU than on A test"}
TOOLS = {"xgb_full": "XGBoost + TreeSHAP, with measurement features", "xgb_nomeas": "XGBoost + TreeSHAP, without measurement features",
         "xgb_measonly": "XGBoost, measurement features only (control)", "lr_coef": "Logistic regression + coefficients",
         "gru_ig": "GRU + integrated gradients", "sirs": "SIRS rule (positive control)", "organ_rule": "Sepsis-3 organ rule (positive control)"}


def _p(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:.{d}f}%"


def _f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def _ci(lo, hi, pct=True):
    if lo is None or hi is None:
        return ""
    return f" ({_p(lo)} to {_p(hi)})" if pct else f" ({_f(lo)} to {_f(hi)})"


def _table(head: list[str], rows: list[list[str]]) -> tuple[str, str]:
    md = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(r) + " |\n" for r in rows)
    ht = "<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>"
    return md, ht


def build(an: dict, lock: dict, figdir: Path) -> tuple[str, str]:
    md, ht = [], []

    def para(text):
        md.append(text + "\n")
        ht.append(f"<p>{html.escape(text)}</p>")

    def head(text, lvl=3):
        md.append("#" * lvl + " " + text + "\n")
        ht.append(f"<h{lvl}>{html.escape(text)}</h{lvl}>")

    def tab(h, r):
        a, b = _table(h, r)
        md.append(a)
        ht.append(b)

    def fig(name, alt):
        md.append(f"![{alt}](study/figures/{name}_light.png)\n")
        lt = base64.b64encode((figdir / f"{name}_light.png").read_bytes()).decode()
        dk = base64.b64encode((figdir / f"{name}_dark.png").read_bytes()).decode()
        ht.append(f'<picture><source media="(prefers-color-scheme: dark)" srcset="data:image/png;base64,{dk}">'
                  f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{lt}" style="max-width:100%"></picture>')

    head("8. Confirmatory study: lab-value faithfulness under transport (pre-registered)", 2)
    para(f"Pre-registration preregistration.yaml frozen {lock.get('frozen_at', '?')} (SHA-256 {lock.get('sha256', '?')[:12]}, git tag "
         f"prereg-v1) before any model was applied to full MIMIC-IV 3.1 or eICU-CRD 2.0. Sections 1-7 above are the earlier "
         "exploratory run (demos, v1 labels) and are not confirmatory.")
    para("Question: when an alert's explanation cites a lab, is the alert driven by the lab's value, and does that change at new "
         "hospitals (PhysioNet B, eICU) and in later eras of the same hospital (MIMIC-IV)? An alert counts as lab-value faithful "
         "(LVF) if setting every cited abnormal lab to its normal reference value lowers the risk by at least the frozen "
         "materiality threshold. The verifier does not use labels; the label rule (ricu primary, v1 as sensitivity S1) only "
         "affects accuracy, the cohort and the correct-versus-false alert comparison. eICU results are proxy-based "
         "(antibiotic-only suspicion of infection). MIMIC-IV is the same hospital as the training data.")

    head("8.1 Hypotheses")
    rows = []
    h1 = an.get("H1", {})
    for ext, v in (h1.get("contrasts_external_minus_A") or {}).items():
        rows.append([f"H1: {an['datasets'].get(ext, ext)} minus A test", _p(v.get("diff")) + _ci(*v.get("ci", [None, None])),
                     _f(v.get("p")), "-", ""])
    rows.append(["H1 overall", "", "", "", "supported" if h1.get("supported") else "not supported"])
    adj, sup = an.get("holm", {}).get("adjusted_p", {}), an.get("holm", {}).get("supported", {})
    for h, key, pct in (("H2", "slope_log_odds_per_era", False), ("H3", "diff", True), ("H4", "did", True), ("H5", "diff", False)):
        v = an.get(h)
        if not v:
            rows.append([h, "not computed", "", "", ""])
            continue
        est = (_p(v[key]) + _ci(*v["ci"])) if pct else (_f(v[key]) + _ci(*v["ci"], pct=False))
        rows.append([h, est, _f(v.get("p")), _f(adj.get(h)), "supported" if sup.get(h) else "not supported"])
    tab(["Hypothesis", "Estimate (95% CI)", "p", "Holm p", "Verdict"], rows)
    para("; ".join(f"{k}: {t}" for k, t in HYP.items()) + ".")

    head("8.2 Faithfulness next to accuracy")
    rows = []
    for r in an.get("E1_table", []):
        rows.append([TOOLS.get(r["tool"], r["tool"]), r["dataset"], str(r["n_alerts"]), str(r["n_lab_citing"]),
                     _p(r["lvf_rate"]) + _ci(r["lvf_ci_lo"], r["lvf_ci_hi"]), _p(r["top1_rate"]) + _ci(r["top1_ci_lo"], r["top1_ci_hi"]),
                     _f(r["auroc"]), _f(r["norm_utility"])])
    tab(["Tool", "Dataset", "Alerts", "Lab-citing", "LVF (95% CI)", "Top-1 verified (95% CI)", "AUROC", "Norm. utility"], rows)
    fig("lvf_by_dataset", "Lab-value faithful share by dataset, with and without measurement features")
    ac = an.get("accuracy_cost_nomeas") or {}
    if ac:
        para("Accuracy cost of removing measurement features (hourly AUROC, without minus with; paired cluster bootstrap): " +
             "; ".join(f"{an['datasets'].get(k, k)} {_f(v['diff'])}{_ci(*v['ci'], pct=False)}" for k, v in ac.items()) + ".")

    if an.get("mimic_eras"):
        head("8.3 MIMIC-IV: same hospital, later eras")
        tab(["Era", "Lab-citing alerts", "LVF (95% CI)", "AUROC"],
            [[r["era"], str(r["n_lab_citing"] or "<10"), _p(r["lvf_rate"]) + _ci(r["ci_lo"], r["ci_hi"]), _f(r["auroc"])] for r in an["mimic_eras"]])
        s3 = an.get("S3_mimic_2020_2022_minus_A")
        if s3:
            para(f"S3: 2020-2022 (the only era that cannot contain PhysioNet A patients) minus A test: {_p(s3['diff'])}{_ci(*s3['ci'])}.")
        fig("mimic_eras", "Lab-value faithful share by MIMIC-IV era")

    eh, em = an.get("eicu_hospitals"), an.get("eicu_models", {})
    if eh:
        head("8.4 eICU hospitals (proxy labels)")
        q = eh.get("rate_quantiles_ge10") or {}
        para(f"{eh['n_hospitals_ge10']} hospitals had at least 10 lab-citing alerts; their LVF rates: 10th percentile {_p(q.get('0.1'))}, "
             f"median {_p(q.get('0.5'))}, 90th percentile {_p(q.get('0.9'))}.")
        mv, gee = em.get("mixed_vb"), em.get("gee_exchangeable")
        if mv and gee:
            para(f"Mixed-effects logistic (hospital random intercept, variational Bayes): typical-hospital LVF {_p(mv['rate_typical_hospital'])}"
                 f"{_ci(*mv['rate_interval95'])}, between-hospital SD {_f(mv['hospital_sd_logit'], 2)} on the log-odds scale. "
                 f"GEE (exchangeable): {_p(gee['rate'])}{_ci(*gee['ci'])}.")
        fig("eicu_hospitals", "Distribution of lab-value faithful rates across eICU hospitals")

    head("8.5 Robustness and controls")
    e4 = an.get("e4") or {}
    rows = [[TOOLS.get(t, t), an["datasets"].get(d, d), str(v["n_alerts"]), _f(v.get("fleiss_kappa_lab_category")), _f(v.get("icc21_face_score"))]
            for t, dd in e4.items() for d, v in dd.items()]
    if rows:
        tab(["Tool", "Dataset", "Alerts re-verified", "Fleiss kappa (3-category lab verdict, 20 retrains)", "ICC(2,1) face score"], rows)
    dg = an.get("diagnosticity") or {}
    if dg:
        para("Diagnosticity control (chance 50%): " + "; ".join(
            f"{an['datasets'].get(d, d)} {_p(v['diagnosticity_balanced'])} (measurement-only model classified measurement-driven "
            f"{_p(v['measonly_classified_measurement_driven'])}; value-only model classified value-faithful {_p(v['nomeas_classified_value_faithful'])})"
            for d, v in dg.items()) + ".")
    ka = (an.get("controls") or {}).get("known_answer") or {}
    if ka:
        para("Known-answer model edits on pooled alerts: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                                       for k, v in list(ka.items())[:6]})[:600])
    fig("threshold", "Lab-value faithful share across materiality thresholds")

    head("8.6 Limitations")
    for t in ("All data are from US hospitals; no cross-country claim is made (HiRID and AmsterdamUMCdb were not available).",
              "eICU labels use an antibiotic-only proxy for suspected infection (cultures exist for 1.46% of stays); its 0.7-point prevalence gap to Rockenschaub et al. was not investigated.",
              "MIMIC-IV is the same hospital as the training data (PhysioNet A); set A's collection years are not documented, so set A patients may also appear in MIMIC-IV eras up to 2017-2019.",
              "Three tool families were tested (gradient-boosted trees, logistic regression, a GRU); other model classes may behave differently.",
              "The Epic Sepsis Model and Sepsis ImmunoScore are proprietary and were not tested.",
              "One-variable edits can create clinically inconsistent inputs; verdicts describe the tool's behaviour, not causal effects in patients.",
              "Faithful is not correct: accuracy is reported next to every faithfulness number.",
              "Regulatory context: under the January 2026 FDA CDS guidance, software intended for a critical, time-sensitive task such as a sepsis alert does not meet Criterion 4 (Criterion 4(a), p. 14; alarm software for sepsis is a device function, Example 11, p. 23); a passing result here is a transparency measure, not a route to exemption from device review."):
        md.append(f"- {t}\n")
        ht.append(f"<li>{html.escape(t)}</li>")
    return "\n".join(md), "".join(ht)


def write(dry: bool = False) -> None:
    cfg = load_config()
    sd = cfg.out_dir / ("study_dryrun" if dry else "study")
    an = json.loads((sd / "analysis.json").read_text(encoding="utf-8"))
    lock_p = Path(__file__).resolve().parents[2] / "configs" / "prereg.lock.json"
    lock = json.loads(lock_p.read_text(encoding="utf-8")) if lock_p.exists() else {}
    hp = sd / "tables" / "E1_eicu_hospitals_ge10.csv"
    rates = pd.read_csv(hp)["lvf_rate"].to_numpy() if hp.exists() and hp.stat().st_size > 20 else np.array([])
    render(an, rates, sd / "figures")
    md, ht = build(an, lock, sd / "figures")
    if dry:
        (sd / "section8_preview.md").write_text(md, encoding="utf-8")
        print("dry run: wrote", sd / "section8_preview.md")
        return
    mp, hpth = cfg.out_dir / "compliance_report.md", cfg.out_dir / "compliance_report.html"
    m = mp.read_text(encoding="utf-8")
    m = (m.split(START)[0].rstrip() + "\n\n" + START + "\n" + md + "\n" + END + "\n" + (m.split(END)[1] if END in m else ""))
    mp.write_text(m, encoding="utf-8")
    h = hpth.read_text(encoding="utf-8")
    block = START + "<section>" + ht.replace("<li>", "<ul><li>", 1) + "</ul></section>" + END
    if START in h:
        h = h.split(START)[0] + block + h.split(END)[1]
    else:
        h = h.replace("</main></body></html>", block + "</main></body></html>")
    hpth.write_text(h, encoding="utf-8")
    print("compliance report updated (section 8)")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    write(ap.parse_args().dry_run)
