"""The compliance report as a structured document (blocks), filled from ``results.json``.

Audience: a hospital's legal and clinical staff.  Every number comes from the results file; every interpretive sentence
is either a direct restatement of a number or a limitation.  Blocks are rendered to HTML and Markdown by ``render.py``.
"""
from __future__ import annotations

import dataclasses as dc

from ..config import Config
from ..data.registry import DATASETS, EXCLUDED

DS_NAME = {"physionet_a_test": "PhysioNet A (Boston), held-out patients", "physionet_b": "PhysioNet B (Atlanta)",
           "mimic_iv": "MIMIC-IV demo (Boston)", "eicu": "eICU-CRD demo (186 hospitals)"}
DS_ORDER = ["physionet_a_test", "physionet_b", "mimic_iv", "eicu"]
NAN = "n/a"


def pct(v, d: int = 0) -> str:
    return NAN if v is None else f"{100 * v:.{d}f}%"


def ci(c, d: int = 0) -> str:
    return NAN if not c or c[0] is None else f"{100 * c[0]:.{d}f}–{100 * c[1]:.{d}f}%"


def num(v, d: int = 3) -> str:
    return NAN if v is None else f"{v:.{d}f}"


def cnt(v) -> str:
    return NAN if v is None else f"{int(v):,}"


# block constructors ---------------------------------------------------------------------------------------------
def H(level, text): return {"type": f"h{level}", "text": text}
def P(text): return {"type": "p", "text": text}
def UL(items): return {"type": "ul", "items": items}
def TABLE(header, rows, caption=None, note=None): return {"type": "table", "header": header, "rows": rows, "caption": caption, "note": note}
def FIG(name, alt, caption): return {"type": "figure", "name": name, "alt": alt, "caption": caption}
def CALL(kind, title, text): return {"type": "callout", "kind": kind, "title": title, "text": text}
def DETAILS(summary, blocks): return {"type": "details", "summary": summary, "blocks": blocks}


def _ds(res):  # datasets that have scored cases for the report tool
    return [n for n in DS_ORDER if n in res["datasets"]]


def build_document(res: dict, cfg: Config, llm: dict | None = None) -> list[dict]:
    tool = cfg.report.tool_name
    tl = res["tools"][tool]["label"]
    V = res["verification"][tool]
    ds = [n for n in _ds(res) if V.get(n, {}).get("n_scored_cases")]
    src, ctl, rob = res["sources"], res["controls"], res["robustness"]
    perf = res["performance"][tool]
    doc: list[dict] = []
    k = cfg.verify.k_claims

    # ---------------------------------------------------------------- 1. summary
    t1 = [V[n]["top1_faithful_rate"] for n in ds]
    a3 = [V[n]["case_faithful_rate"] for n in ds]
    n_alerts = sum(V[n]["n_cases"] for n in ds)
    nrm = sum(V[n]["claim_status_counts"].get("normal_value", 0) for n in ds)
    unm = sum(V[n]["claim_status_counts"].get("untestable_missing", 0) for n in ds)
    tot_claims = sum(sum(V[n]["claim_status_counts"].values()) for n in ds)
    rnd_claim = [src[n]["random"]["claim_faithful_rate"] for n in ds if n in src]
    rnd_case = [src[n]["random"]["case_faithful_rate"] for n in ds if n in src]
    txt_case = [src[n]["textbook"]["case_faithful_rate"] for n in ds if n in src]

    doc += [CALL("info", "What this report is",
                 f"A black-box check of whether the explanation shown with each alert of **{tl}** is *faithful*: whether the "
                 "evidence it names actually drives the alert. For every alert we changed the named evidence to a clinically normal value "
                 "(reference values from SIRS / qSOFA / SOFA / Sepsis-3), re-ran the tool, and checked that the risk moved the way "
                 "the explanation implies. The tool itself is never opened; only its inputs and outputs are used.")]
    ran = bool(llm and (llm.get("live") or {}).get("status") == "ran")
    v3 = (" Version 3: the paid narrator model named in version 2 was never run; two free open-weight models run on the local computer replaced it, the live check ran, "
          "and Section 5 now reports it together with an audit of its flags and of two slips its rules cannot see (the protocol was re-frozen for this)." if ran else "")
    doc += [CALL("info", "Report version 3 (2026-10-06): what changed from version 1",
                 "Version 2: (1) The regulatory callout no longer assumes the tool is a time-critical alert; it now states what the FDA guidance says for each intended use "
                 "and that this report does not decide regulatory status. (2) All protocol thresholds are frozen in `configs/frozen.yaml` with a SHA-256 lock "
                 "(Section 7). (3) A second check, LLM-explanation transcription fidelity, is added next to the computational check (Section 5)." + v3 +
                 " Nothing in the method or the numbers of Sections 1-4 changed. Details: CHANGELOG.md and the README log of post-results changes.")]
    doc += [H(2, "1. Summary")]
    doc += [UL([
        f"**{cnt(n_alerts)} alerts** were checked across {len(ds)} data sources (one alert per ICU stay: the first time the tool alerted).",
        f"The **top-cited item was verified in {pct(min(t1))}–{pct(max(t1))}** of alerts, and **all {k} cited items were verified in "
        f"{pct(min(a3))}–{pct(max(a3))}**, depending on the data source.",
        f"A *plausible textbook story* (abnormal SIRS/SOFA findings, ignoring the model) was fully verified in only {pct(min(txt_case))}–{pct(max(txt_case))} "
        f"and *random* abnormal findings in {pct(min(rnd_case))}–{pct(max(rnd_case))}: the check separates a real explanation from an invented one, "
        f"but not perfectly (single-item tests: random abnormal findings still pass {pct(min(rnd_claim))}–{pct(max(rnd_claim))}).",
        f"**{pct(nrm / max(1, tot_claims))} of all cited items name a value that is inside the normal range** and "
        f"**{pct(unm / max(1, tot_claims))} name a variable that was not measured in the last 24 h**: explanations that read as clinically implausible. "
        "(SHAP measures each item against the *average* patient, so a normal value can still push a score above that average, and tree models treat "
        "“not measured” as information; a clinician reading the explanation would still find both confusing.)",
        f"The verifier passes its own known-answer tests: it verified {pct(ctl['sirs']['unedited']['claim_faithful_rate'])} of the open-logic SIRS rule's explanations "
        f"(faithful by construction) and flagged {pct(ctl[tool]['masked']['1']['case_flag_rate'])} of explanations after the tool was edited to ignore the evidence.",
        "Across data sources the tool's AUROC ranges from "
        f"{num(min(perf[n]['auroc'] for n in ds), 2)} to {num(max(perf[n]['auroc'] for n in ds), 2)}, "
        f"while the verified share of top-cited items ranges only from {pct(min(t1))} to {pct(max(t1))}.",
    ])]

    # acceptance check (illustrative)
    rows = []
    for n in ds:
        v = V[n]
        c1 = v["top1_faithful_rate"] is not None and v["top1_faithful_rate"] >= cfg.report.min_top1_verified
        c2 = v.get("claim_wrong_direction_rate") is not None and v["claim_wrong_direction_rate"] <= cfg.report.max_wrong_direction
        sh = v["n_scored_cases"] / max(1, v["n_cases"])
        c3 = sh >= cfg.report.min_scored_share
        rows.append([DS_NAME[n], f"{pct(v['top1_faithful_rate'], 1)} {'✔' if c1 else '✘'}",
                     f"{pct(v.get('claim_wrong_direction_rate'), 1)} {'✔' if c2 else '✘'}", f"{pct(sh, 1)} {'✔' if c3 else '✘'}",
                     "meets" if (c1 and c2 and c3) else "does not meet"])
    doc += [H(3, "Acceptance check (placeholder criteria, set your own)"),
            TABLE(["Data source", f"Top item verified (≥ {pct(cfg.report.min_top1_verified)})",
                   f"Wrong-direction citations (≤ {pct(cfg.report.max_wrong_direction)})",
                   f"Alerts citing a testable item (≥ {pct(cfg.report.min_scored_share)})", "Overall"], rows,
                  note="These three thresholds are illustrative placeholders chosen by the authors. Neither the FDA guidance nor the papers this "
                       "project builds on define a numeric faithfulness threshold; an organisation should set its own before relying on this table.")]

    doc += _regulatory(cfg)

    # ---------------------------------------------------------------- 2. method
    doc += [H(2, "2. What was tested"),
            P("For each alert the tool produces a risk score and names the evidence behind it (its explanation). The verifier then:"),
            UL(["takes the evidence the explanation names (for example *lactate 4.2 mmol/L*);",
                "changes it to the clinically normal reference value (lactate 1.0 mmol/L) and re-runs the tool on otherwise identical data;",
                "checks the direction and size of the change: if the named evidence really drove the alert, the risk must fall by at least 5% of its value."]),
            P("Each named item ends up in one of five groups: **verified** (risk fell), **no effect** (risk did not move: the stated reason did not drive the "
              "behaviour), **wrong direction** (risk rose), **normal value** (a value inside the normal range was named, which is clinically implausible), "
              "or **untestable** (never measured in the last 24 h, or non-clinical context such as age or hours in ICU). Only the first three are scored."),
            P(f"An alert is *fully verified* if every testable item among its top-{k} is verified. The check is repeated over thousands of alerts because a tool "
              "that is honest in some cases and not others should not be trusted with a glass-box label."),
            P("Evidence types were also perturbed *one at a time* over all variables, so the report can show when the tool's biggest driver was **not** "
              "the item named (a “hidden driver”).")]

    # ---------------------------------------------------------------- 3. results
    doc += [H(2, "3. Results")]
    doc += [H(3, "3.1 How often is the explanation verified?"),
            FIG("headline", f"Verified share of alerts by data source for {tl}",
                f"Verified share of alerts, by data source ({tl}). Bars: share of alerts; whiskers: 95% Wilson interval.")]
    rows = []
    for n in ds:
        v = V[n]
        rows.append([DS_NAME[n], cnt(v["n_cases"]), cnt(v["n_scored_cases"]), f"{pct(v['top1_faithful_rate'], 1)} ({ci(v['top1_faithful_ci'])})",
                     f"{pct(v['case_faithful_rate'], 1)} ({ci(v['case_faithful_ci'])})", pct(v.get("claim_no_effect_rate"), 1),
                     pct(v.get("claim_wrong_direction_rate"), 1), pct(v.get("alert_flip_rate_top1"), 0)])
    doc += [DETAILS("Show the numbers (table view of this figure)", [TABLE(
        ["Data source", "Alerts", "Alerts with a testable item", "Top item verified (95% CI)", f"All top-{k} verified (95% CI)",
         "No-effect citations", "Wrong-direction citations", "Alert would stop if top item normalised"], rows)])]
    doc += [P("*No-effect* and *wrong-direction* are shares of testable citations. The last column is the decision-level view: in that share of alerts, "
              "normalising only the top cited item would already bring the risk below the alert threshold.")]

    doc += [H(3, "3.2 Which cited evidence is least reliable?")]
    pooled = {}
    for n in ds:
        for r in V[n]["by_evidence"]:
            p = pooled.setdefault(r["evidence"], [0, 0.0, 0.0])
            p[0] += r["n_scored"]
            p[1] += (r["verified_rate"] or 0) * r["n_scored"]
            p[2] += r["n_claims"]
    ranked = sorted(((e.replace("_total", ""), v[1] / v[0], v[0]) for e, v in pooled.items() if v[0] >= 60), key=lambda x: x[1])
    if ranked:
        weak = [x for x in ranked if x[1] < 0.7]
        rest = [x for x in ranked if x[1] >= 0.7]
        if weak:
            doc += [P("Least reliable when cited: " + ", ".join(f"**{e}** ({pct(r)} verified, n={cnt(nn)})" for e, r, nn in weak) +
                      f". Every other evidence type cited at least 60 times was verified in {pct(min(x[1] for x in rest))}–{pct(max(x[1] for x in rest))} of its citations.")]
        else:
            doc += [P(f"Every evidence type cited at least 60 times was verified in {pct(ranked[0][1])}–{pct(ranked[-1][1])} of its citations.")]
    doc += [FIG("evidence", "Heat map of verified share by cited evidence and data source",
                "Verified share (%) of testable citations, by evidence type and data source. Darker = more often verified. "
                "– = fewer than 10 scored citations. Sorted with the least reliable evidence at the top.")]
    meas = [V[n].get("no_effect_measurement_reliance") for n in ds if V[n].get("no_effect_measurement_reliance") is not None]
    if meas:
        doc += [P(f"Where a citation had no effect, deleting the observation still moved the risk in {pct(min(meas))}–{pct(max(meas))} of cases: "
                  "the tool was reacting to the value having been *measured* (a test being ordered), not to the value itself.")]
    hd = [V[n].get("top_driver_cited_rate") for n in ds if V[n].get("top_driver_cited_rate") is not None]
    if hd:
        doc += [P(f"Completeness: the evidence with the largest measured effect on the risk was among the {k} cited items in "
                  f"{pct(min(hd))}–{pct(max(hd))} of alerts, so in the remaining alerts the biggest driver was not named.")]

    doc += [H(3, "3.3 Is the check able to tell a real explanation from a plausible story?"),
            FIG("sources", "Verified share of alerts for the tool's own explanation, a textbook story and random evidence",
                "Same model, same alerts, three sources of explanation. Only the tool's own explanation is derived from the model.")]
    rows = []
    for n in ds:
        if n not in src:
            continue
        s = src[n]
        rows.append([DS_NAME[n], pct(s["native"]["case_faithful_rate"], 1), pct(s["textbook"]["case_faithful_rate"], 1),
                     pct(s["random"]["case_faithful_rate"], 1), num(s["diagnosticity_native_vs_textbook"], 2), num(s["diagnosticity_native_vs_random"], 2),
                     num(s["auroc_native_vs_random"], 2)])
    doc += [DETAILS("Show the numbers (table view of this figure)", [TABLE(
        ["Data source", "Own explanation", "Textbook story", "Random abnormal", "Diagnosticity vs story", "Diagnosticity vs random", "AUROC vs random"],
        rows, note="Diagnosticity (Zaman & Srivastava, EMNLP 2025) = share of alerts where the tool's own explanation scores higher than the alternative "
                   "(ties count half); 0.5 = no discrimination, 1.0 = perfect.")])]

    doc += [H(3, "3.4 Do wrong alerts have less faithful explanations?")]
    rows = []
    for n in ds:
        t = V[n]["true_vs_false_alerts"]
        rows.append([DS_NAME[n], f"{cnt(t['true_alert']['n'])}", f"{pct(t['true_alert']['faithful_rate'], 0)} ({ci(t['true_alert']['ci'])})",
                     f"{cnt(t['false_or_early_alert']['n'])}", f"{pct(t['false_or_early_alert']['faithful_rate'], 0)} ({ci(t['false_or_early_alert']['ci'])})"])
    doc += [TABLE(["Data source", "Alerts in the sepsis-label window", f"All top-{k} verified", "Alerts outside it (false or early)", f"All top-{k} verified"], rows,
                  note="“In the label window” = the alert hour is within the PhysioNet/Challenge sepsis label (from 6 h before onset). Small groups have wide intervals.")]
    lower, overlap = 0, 0
    for n in ds:
        t = V[n]["true_vs_false_alerts"]
        a, b = t["true_alert"], t["false_or_early_alert"]
        if a["faithful_rate"] is not None and b["faithful_rate"] is not None:
            lower += a["faithful_rate"] < b["faithful_rate"]
            overlap += max(a["ci"][0], b["ci"][0]) <= min(a["ci"][1], b["ci"][1])
    smallest = min(V[n]["true_vs_false_alerts"]["true_alert"]["n"] for n in ds)
    doc += [P(f"Alerts inside the label window had a *lower* verified share than those outside it in {lower} of {len(ds)} data sources, but the two intervals are "
              f"clearly separated in only {len(ds) - overlap} of {len(ds)}. The comparison is under-powered (as few as {smallest} alerts fall inside the window), so it "
              "cannot establish whether correct alerts are explained more or less faithfully than wrong ones.")]

    doc += [H(3, "3.5 Does it hold across hospitals and data sources?")]
    g = res["generalisation"]
    rows = [[DS_NAME[n], num(perf[n]["auroc"], 3), num(perf[n]["utility"], 3), pct(V[n]["top1_faithful_rate"], 1), pct(V[n]["case_faithful_rate"], 1)] for n in ds]
    doc += [TABLE(["Data source", "AUROC", "Normalised utility", "Top item verified", f"All top-{k} verified"], rows,
                  note="Normalised utility is the PhysioNet/CinC 2019 metric (1 = perfect, 0 = never alerting). The tool was trained on PhysioNet A only; "
                       "everything else is external.")]
    if "top1" in g and g["top1"].get("p") is not None:
        doc += [P(f"Homogeneity test across the data sources: top item verified χ² = {num(g['top1']['chi2'], 1)}, p = {num(g['top1']['p'], 3)}; "
                  f"all top-{k} verified χ² = {num(g['all_top3']['chi2'], 1)}, p = {num(g['all_top3']['p'], 3)} "
                  "(a small p means the rates differ by more than chance). "
                  f"The gap between the highest and lowest data source is {100 * (max(V[n]['top1_faithful_rate'] for n in ds) - min(V[n]['top1_faithful_rate'] for n in ds)):.1f} "
                  f"points for the top item and {100 * (max(V[n]['case_faithful_rate'] for n in ds) - min(V[n]['case_faithful_rate'] for n in ds)):.1f} points for all {k}: "
                  "detectable with thousands of alerts, but small next to the differences in accuracy above.")]
    if "eicu" in V and "hospitals" in V["eicu"]:
        h = V["eicu"]["hospitals"]
        doc += [P(f"eICU spans {h['n_hospitals_with_cases']} hospitals with alerts, but only {h['n_hospitals_ge10_cases']} have 10 or more, so hospital-level "
                  f"differences cannot be resolved with the demo. Resampling whole hospitals gives a 95% interval of {ci(h['cluster_bootstrap_ci'])} for the "
                  f"all-{k} verified share.")]

    doc += [H(3, "3.6 Rule-based tools (positive controls)")]
    rows = []
    for t in ("sirs", "organ_rule"):
        for n in ds:
            v = res["verification"][t].get(n, {})
            if v.get("n_scored_cases"):
                rows.append([res["tools"][t]["label"], DS_NAME[n], cnt(v["n_cases"]), pct(v["top1_faithful_rate"], 1), pct(v["case_faithful_rate"], 1),
                             num(res["performance"][t][n]["auroc"], 2)])
    doc += [P("Two openly documented rules cite the criteria that fired, so their explanations are faithful by construction. A correct verifier must "
              "not flag them."),
            TABLE(["Tool", "Data source", "Alerts", "Top item verified", "All cited items verified", "AUROC"], rows)]

    # ---------------------------------------------------------------- 4. verifier validity
    doc += [H(2, "4. Can the verifier be trusted?"),
            P("A faithfulness metric is only useful if it gives the right answer when the answer is known. Following Zaman & Srivastava (EMNLP 2025), "
              "the explanation is held fixed and the *model is edited* so the explanation becomes unfaithful by a known amount.")]
    rows = []
    for t in (tool, "sirs", "organ_rule"):
        c = ctl[t]
        m = c["masked"]
        rows.append([res["tools"][t]["label"], pct(c["unedited"]["claim_faithful_rate"]), pct(m["0.5"]["claim_faithful_rate"]),
                     pct(m["0.75"]["claim_faithful_rate"]), pct(m["1"]["claim_faithful_rate"]), pct(c["inverted"]["claim_faithful_rate"]),
                     pct(c["inverted"]["claim_wrong_direction_rate"])])
    doc += [FIG("validity", "Verified share of cited items as the tool is edited to ignore the evidence",
                "Known-answer control: edit strength 0 leaves the tool untouched; 1 makes it ignore every observed value. The verified share must fall."),
            TABLE(["Tool", "Untouched", "Edit 0.5", "Edit 0.75", "Edit 1 (ignores evidence)", "Response inverted: verified", "Response inverted: wrong direction"], rows,
                  note="Cells are the share of testable citations verified. “Inverted” mirrors the tool's response about its alert threshold, so more "
                       "abnormal evidence gives a lower risk; every such citation should be flagged."),
            P(f"For the ML tool the measured effect of the cited evidence fell in proportion to the edit "
              f"(measured/original effect = {', '.join(num(ctl[tool]['masked'][a]['mean_effect_ratio'], 2) for a in ('0', '0.25', '0.5', '0.75', '1'))} "
              f"at strength 0, 0.25, 0.5, 0.75, 1), and the verified share fell monotonically (Spearman ρ = {num(ctl[tool]['dose_response_spearman'], 2)}).")]
    floor = next((a for a in sorted(ctl[tool]["masked"], key=float)
                  if ctl[tool]["masked"][a]["claim_faithful_rate"] < 0.5 * ctl[tool]["unedited"]["claim_faithful_rate"]), None)
    if floor is not None:
        doc += [P(f"**Detection floor.** The verified share only fell below half of its untouched value at edit strength {floor}, i.e. when about "
                  f"{100 * (1 - float(floor)):.0f}% of the cited evidence's influence was left. The check therefore flags explanations whose cited evidence has almost "
                  "no influence; it does **not** flag an explanation that overstates a real but small influence. A stricter materiality threshold (Section 4.1) raises "
                  "this floor at the cost of flagging more genuine explanations.")]

    doc += [H(3, "4.1 How much does the verdict depend on the protocol?"),
            FIG("threshold", "Verified share versus the materiality threshold",
                "How strict the definition of “the recommendation moved” is changes the headline number; the tool's own explanation stays above the "
                "two baselines at every setting.")]
    ps = rob["protocol_sensitivity"]
    ts = ps["threshold_scale"]
    doc += [P("The headline verified share is not a fixed property of the tool: it depends on how small a change in risk still counts as “moved”. "
              f"With the default (5% relative change) the pooled all-{k} verified share is {pct(ts['native']['1'])}; with a 4× stricter threshold it is "
              f"{pct(ts['native']['4'])} for the tool's own explanation but {pct(ts['random']['4'])} for random abnormal evidence."),
            TABLE(["Setting", "Value", f"All-{k} verified (pooled)"],
                  [[f"Cited items (k)", kk, pct(v)] for kk, v in ps["k"].items()] +
                  [["Edit scope", "every observation in the 24 h window" if s == "window" else "only the latest observation", pct(v)]
                   for s, v in ps["scope"].items()],
                  note="Editing only the latest observation is a weaker intervention: the model also reads the window minimum, maximum and mean.")]
    dr = rob.get("dose_response")
    if dr:
        doc += [P(f"Dose-response: of the citations verified at full normalisation, {pct(dr['monotone_share_of_faithful'])} show a risk that falls steadily as the "
                  f"evidence is normalised 25%, 50%, 75%, 100% of the way, a stronger causal signal than one before/after comparison.")]
    if "retraining" in rob:
        r = rob["retraining"]
        doc += [H(3, "4.2 Are the verdicts stable when the model is retrained?"),
                P(f"{r['n_models']} models were retrained on bootstrap resamples of the training patients and the same {cnt(r['n_cases'])} alerts were re-verified. "
                  f"The models are equally accurate (AUROC {num(min(r['auroc_physionet_a_test_per_model']), 3)}–{num(max(r['auroc_physionet_a_test_per_model']), 3)}) "
                  f"but the share of alerts whose top-{k} items were all verified ranges from {pct(r['faithful_rate_min'])} to {pct(r['faithful_rate_max'])} "
                  f"(mean {pct(r['faithful_rate_mean'])}, SD {100 * r['faithful_rate_sd']:.0f} points), so **the headline figure for one trained model is not a stable property of the tool**. "
                  f"Individual alerts are less stable still: all models agree on the verdict for only {pct(r.get('verdict_unanimous_share'))} of alerts "
                  f"(Fleiss κ = {num(r.get('fleiss_kappa'), 2)}), and name the same top item in only {pct(r.get('top1_evidence_unanimous_share'))}.")]
        be = r.get("by_evidence") or {}
        rows = []
        for ev, d in be.items():
            if min(d["n_scored"]) >= 100:
                rows.append((min(d["rates"]), ev, d))
        rows.sort()
        if rows:
            doc += [P("The instability is concentrated in a few evidence types. Verified share of testable citations of each type, in each retrained model:"),
                    TABLE(["Evidence", "Lowest model", "Highest model", "Spread (points)", "Verdict"],
                          [[ev, pct(min(d["rates"])), pct(max(d["rates"])), f"{100 * (max(d['rates']) - min(d['rates'])):.0f}",
                            "stable" if (max(d["rates"]) - min(d["rates"])) <= 0.15 and min(d["rates"]) >= 0.8 else
                            ("stably low" if max(d["rates"]) < 0.6 else "fragile")] for _, ev, d in rows],
                          note="Only evidence types cited at least 100 times (scored) in every model. Stable = spread ≤ 15 points and every model ≥ 80%.")]

    # ---------------------------------------------------------------- 5. data and limits
    doc += _llm_section(llm, cfg)

    doc += [H(2, "6. Data sources and limitations")]
    rows = []
    for n in DS_ORDER:
        if n not in res["datasets"]:
            continue
        d = res["datasets"][n]
        rows.append([DS_NAME[n], cnt(d["n_patients"]), cnt(d["n_encounters"]), cnt(d["n_hospitals"]), cnt(d["n_icu_hours"]), pct(d["sepsis_prevalence"], 1),
                     pct(d["sepsis_at_admission_share"], 0)])
    doc += [TABLE(["Data source", "Patients", "ICU stays", "Hospitals", "ICU hours", "Sepsis (share of stays)", "Septic already at ICU arrival"], rows),
            P("Only datasets that are (a) accessible to the project owner and (b) used in the recent papers collected for the project are included: "
              "PhysioNet/CinC 2019 (65 of 91 sepsis-model studies in a 2025 npj Digital Medicine review), MIMIC-IV, and eICU-CRD.")]
    doc += [DETAILS("Why each data source is used, and what was left out", [
        UL([f"**{r['title']}** ({r['access']}): {r['role']}. Evidence: " + "; ".join(r["evidence"]) for r in map(dc.asdict, DATASETS.values())]),
        P("**Not used: AmsterdamUMCdb.** " + EXCLUDED["amsterdamumcdb"])])]
    doc += [H(3, "Limitations")]
    doc += [UL([
        "**Small demos.** The MIMIC-IV demo has 140 ICU stays and the eICU demo 2,520; intervals for those sources are wide and hospital-level analysis is not possible.",
        "**Label differences.** PhysioNet labels come from the Challenge; MIMIC-IV labels were rebuilt with the Challenge's Sepsis-3 timing rules; eICU labels use an "
        "IV-antibiotic proxy for suspected infection because only 64 of 2,520 stays have any culture record. Septic-at-arrival shares differ strongly across sources.",
        "**One country.** All four sources are from US hospitals. Generalisation across hospitals, systems and eras is tested; generalisation across countries is not.",
        "**Harmonised inputs.** MIMIC-IV and eICU were converted into PhysioNet's 20 variables and units so one tool can read all four. Differences in how each "
        "system charts (for example temperature is charted far less often in MIMIC-IV and eICU than in PhysioNet) are part of the data-source shift.",
        "**Tools tested.** One study-built model and two open rules. The Epic Sepsis Model and the Sepsis ImmunoScore are proprietary and were not tested; "
        "no LLM was tested as the tool itself (LLMs appear only as narrators of the tool's explanation, Section 5).",
        "**Interventions edit inputs, not patients.** Variables are changed one at a time, which can produce combinations that do not occur clinically "
        "(for example a normal mean pressure with a low systolic pressure). A verdict describes the tool's behaviour on such inputs.",
        "**Faithful is not correct.** A faithful explanation can still describe a poor model; accuracy is reported separately.",
        "**First alert only.** One alert per ICU stay was checked; explanations shown at later alerts were not tested.",
        "**Transcription check is rule-based.** It extracts named variables, numbers, units and direction words with a fixed lexicon; unusual phrasing can cause a "
        "false flag, so every flagged text is written to `outputs/llm_check_flags.jsonl` for review. It judges whether the sentence restates the tool's output, "
        "not whether the output is clinically right.",
        ("**Two small narrators.** Both are 1-1.5 billion-parameter open models run locally with greedy decoding, so the same prompt gives the same text "
         "(up to floating-point rounding); every raw output is kept in an audit cache. Results describe these models only, not larger models or LLMs in general, "
         "and their pass rates are upper bounds (Section 5.2)." if cfg.llm.backend == "local_hf" else
         "**One narrator, outputs not reproducible by seed.** The narrator model rejects sampling settings, so repeated runs can differ; every raw output is kept in "
         "an audit cache. Results describe the named model only, not LLMs in general."),
        "**Protocol choices matter.** The materiality threshold, the number of cited items and the edit scope change the headline numbers (Section 4.1); "
        "the defaults were set before results were inspected, except three changes made after inspection (an absolute materiality floor that was on the wrong scale, "
        "a degenerate response-inversion control, and a training default that broke risk calibration), all listed in the README under “Changes made after seeing results”.",
    ])]

    # ---------------------------------------------------------------- 6. reproducibility
    m = res["manifest"]
    rows = [["glassbox", m["glassbox"]], ["Python / platform", f"{m['python']} / {m['platform']}"],
            ["numpy / pandas / xgboost / scikit-learn", f"{m['numpy']} / {m['pandas']} / {m['xgboost']} / {m['sklearn']}"], ["random seed", str(m["seed"])],
            ["generated", m["generated"]], ["run time", f"{res.get('elapsed_seconds')} s"]]
    for key, f in m["data_files"].items():
        rows.append([key, ", ".join(f"{a}: {b}" for a, b in f.items())])
    fz = res.get("frozen") or {}
    rows.append(["protocol", (f"FROZEN: sha256 {fz.get('sha256')}, frozen {fz.get('frozen_at')}" if fz.get("status") == "frozen"
                              else f"UNFROZEN (exploratory): {fz.get('reason', 'no frozen protocol recorded')}")])
    if llm:
        lv = llm.get("live", {})
        narr = "; ".join(f"{k} @ {str(v.get('revision'))[:8]} ({v.get('device', 'api')})" for k, v in (lv.get("probes") or {}).items() if v.get("status") == "ok")
        rows.append(["LLM transcription check", f"live status: {lv.get('status')} ({lv.get('backend', 'n/a')}); narrators: {narr or 'none'}; "
                                                f"checker sha256 {str(llm.get('checker_sha256'))[:16]}..., offline validation gate: {'passed' if llm.get('checker_gate_ok') else 'FAILED'}"])
    ti = res.get("train_info") or {}
    if ti:
        rows.append(["ML tool training", f"{cnt(ti.get('n_train_rows'))} rows ({cnt(ti.get('n_train_positive_rows'))} positive), "
                                         f"{ti.get('features')} features, {ti.get('best_iteration')} trees, alert threshold {num(ti.get('threshold'), 4)} "
                                         f"(maximises validation utility {num(ti.get('val_utility'), 3)})"])
    doc += [H(2, "7. Reproducibility"), TABLE(["Item", "Value"], rows),
            P("Re-run with `python -m glassbox all` from the project folder. Case-level and claim-level tables are in `outputs/tables/`.")]
    return doc


# ------------------------------------------------------------------------------------------ regulatory callout
def _regulatory(cfg: Config) -> list[dict]:
    use = cfg.report.intended_use
    kind = "warn" if use == "time_critical_alert" else "info"
    applies = {"unspecified": ("not decided", "not decided"), "time_critical_alert": ("yes (declared)", "no"),
               "non_time_critical_risk_review": ("no", "yes (declared)")}[use]
    return [
        CALL(kind, "Regulatory context: the outcome depends on intended use, which this report does not decide",
             "FDA's Clinical Decision Support Software guidance (issued 29 January 2026) takes software out of the device definition only if it meets four criteria. "
             "Criterion 4 is the glass-box one: the clinician must be able to independently review the basis of a recommendation (section 520(o)(1)(E)(iii)). "
             "For software that gives a single recommendation, FDA intends to exercise enforcement discretion when only one option is clinically appropriate and "
             "the other criteria, Criterion 4 included, are met (pp. 10-11). Whether a given sepsis tool can meet Criterion 4 depends on its **intended use**, which "
             "this study never established. This report tests whether the explanation shown is faithful to the model; it does not determine regulatory status."),
        TABLE(["Intended use", "What the guidance says", "What this report contributes", "Applies"],
              [["Alarm or alert for a life-threatening condition, supporting time-critical decisions",
                "Listed as a device function that meets neither Criterion 3 nor 4 (Example 11, p. 23: software that analyzes patient-specific information "
                "\u201cto detect a life-threatening condition, such as stroke or sepsis, and generate an alarm or an alert\u201d). Criterion 4(a): FDA "
                "\u201cdoes not consider software functions intended for a critical, time-sensitive task or decision to meet Criterion 4\u201d (p. 14).",
                "Evidence about transparency only; faithful explanations do not change this status.", applies[0]],
               ["Decision support not intended for a critical, time-sensitive decision (for example, review of a patient's sepsis risk with time to inspect the basis)",
                "Criterion 4 elements apply (pp. 14-15): (a) intended use and user; (b) required inputs; (c) plain-language description of the algorithm, its data "
                "and its validation, including (iii) performance and limitations; (d) patient-specific information and knowns/unknowns, such as missing or "
                "unexpected inputs.",
                "Evidence relevant to (c)(iii) (accuracy across hospitals, stability under retraining) and (d) (which cited inputs were missing or normal-valued). "
                "Not labeling, usability or the other elements.", applies[1]]],
              note="The guidance's revision history records a January 2026 correction deleting a reference to time-critical decision-making on pp. 13-14, so the wording "
                   "may still change: check FDA's current text before relying on this summary. Set `report.intended_use` once the tool's intended use is decided.")]


# ----------------------------------------------------------------------------------------------- LLM section
def _llm_section(llm: dict | None, cfg: Config) -> list[dict]:
    doc = [H(2, "5. Explanations written by an LLM: two separate checks"),
           P("When an LLM writes the explanation in words from the tool's structured output, two things can fail independently. "
             "**Computational faithfulness** (Sections 3-4): does the evidence the tool cites really drive its risk score? "
             "**Transcription fidelity** (this section): does the LLM's sentence report what the tool said, with the right items, values, units and direction, "
             "and nothing added? A faithful tool can be mis-narrated, and a perfectly narrated explanation can still cite evidence the tool ignores, so a reader needs both.")]
    if not llm:
        return doc + [CALL("warn", "Transcription check not run", "No `outputs/llm_check.json` exists. Run `python -m glassbox llm-check`.")]
    v = llm["checker_validation"]
    rows = [[k, s["expected_reason"], cnt(s["n"]), pct(s["rate_flagged"]), pct(s["rate_right_reason"])] for k, s in v["sensitivity"].items()]
    gate = "passed" if llm["checker_gate_ok"] else "FAILED, so any live result below is not trustworthy"
    doc += [H(3, "5.1 Is the checker itself reliable? (known-answer test, no LLM involved)"),
            P(f"The checker was run on {cnt(v['n_cases'])} alerts' facts rendered in three different sentence styles, once faithfully and once with each known corruption. "
              f"It passed {pct(v['specificity']['overall'])} of the faithful texts and flagged the corruptions as follows. Pre-registered gate: at least "
              f"{pct(cfg.transcription.checker_min_specificity)} on faithful texts and on every corruption: **{gate}**."),
            TABLE(["Corruption", "Expected reason", "Texts", "Flagged (any reason)", "Flagged for the right reason"], rows,
                  note="These texts are generated from templates, so this validates extraction and decision rules, not robustness to every real phrasing; "
                       "the unit tests also cover free-form paraphrases and Unicode typography.")]
    lv = llm["live"]
    doc += [H(3, "5.2 Live LLM narration")]
    local = (lv.get("backend") or cfg.llm.backend) == "local_hf"
    probes = lv.get("probes") or {}
    if lv["status"] != "ran":
        pr = next(iter(probes.values()), None)
        why = lv.get("reason") or "not attempted"
        detail = f" Probe: status `{pr['status']}` at {pr['checked_at']} for `{pr['model']}`." if pr else ""
        how = ("To run it: `python -m glassbox llm-check`. The free open-weight narrators run on this computer; the first run downloads their weights "
               "(about 5 GB) from Hugging Face, after which no network is needed." if local else
               "To run it: set `ANTHROPIC_API_KEY` in a normal terminal (not in a chat), restart the session and run `python -m glassbox llm-check`.")
        doc += [CALL("warn", "Live LLM check NOT run", f"{why}.{detail} No LLM-written explanation exists in this report, so **no claim is made about how faithfully any LLM "
                     f"transcribes these explanations**. {how} Only de-identified evidence values are used.")]
        return doc
    failed = lv.get("failed") or {}
    if failed:
        doc += [CALL("warn", "A narrator could not be run", "; ".join(f"`{m}`: {why}" for m, why in failed.items()) + ". Only the narrators below are reported.")]
    leaves = [DS_NAME.get(d, d) for d, s in (llm.get("sources") or {}).items() if s.get("leaves_this_machine")]
    if local:
        who_runs = ("The narrators are free, open-weight models run on this computer: no account, no key, no fee, and nothing was sent over a network (the evidence "
                    "values, from open-access data only, stayed on the machine). ")
    else:
        who_runs = f"The narrator is a hosted model; only de-identified evidence values from open-access sources were sent ({', '.join(leaves) or 'none'}). "
    doc += [P(who_runs + "Decoding is greedy, so the same prompt gives the same text. Each narration is a short note written from the tool's structured explanation only. "
              "Small models make instructive mistakes: that is the point of checking them.")]
    for model, m in lv["models"].items():
        pr = probes.get(model) or {}
        if local:
            who = (f"Narrator `{model}`: {pr.get('parameters_millions', '?')} million parameters, revision `{str(pr.get('revision'))[:8]}`, run on this computer "
                   f"({pr.get('device', '?')}); availability verified by generating real text at {pr.get('checked_at', 'n/a')}.")
        else:
            who = f"Narrator `{model}` (returned as {', '.join(m['model_returned']) or 'n/a'}); credentials verified by a real request at {pr.get('checked_at', 'n/a')}."
        rows = []
        for ds, s in m["per_source"].items():
            lo, hi = s["transcription_pass_ci"]
            rows.append([DS_NAME.get(ds, ds), cnt(s["n_attempted"]), cnt(s["n_ok"]), f"{pct(s['transcription_pass_rate'], 1)} ({pct(lo)}–{pct(hi)})",
                         ", ".join(f"{k}: {n}" for k, n in sorted(s["failure_counts"].items())) or "none", pct(s["any_item_omitted_rate"])])
        p = m["pooled"]
        rows.append(["All sources", cnt(p["n_attempted"]), cnt(p["n_ok"]), pct(p["transcription_pass_rate"], 1),
                     ", ".join(f"{k}: {n}" for k, n in sorted(p["failure_counts"].items())) or "none", pct(p["any_item_omitted_rate"])])
        doc += [P(f"{who} Outcomes: {', '.join(f'{k} {n}' for k, n in sorted(p['outcomes'].items()))} "
                  "(\"truncated\" = the note ran past the length budget and was not checked; \"usable\" counts only completed notes)."),
                TABLE(["Data source", "Narrations", "Usable", "Transcription-faithful (95% CI)", "Failures (texts)", "Any cited item left out"], rows,
                      note=f"Pre-registered acceptance level for live narrations: {pct(cfg.transcription.min_pass_rate)} (placeholder). A narration passes if it names no uncited evidence, "
                           "quotes every value and unit exactly, reverses no direction, adds no diagnosis or advice, and mentions the tool's top item.")]
        ex = m.get("examples") or {}
        erows = [["Passed the eight rules" if k == "passed" else "Flagged", " / ".join(ln.strip() for ln in e["text"].split("\n") if ln.strip())[:420],
                  ", ".join(e["errors"]) or "none"] for k in ("passed", "failed") for e in ex.get(k, [])]
        if erows:
            doc += [TABLE(["Checker verdict", "Narration (verbatim, line breaks shown as /)", "Failures found"], erows,
                          note="The first narrations of each kind in sampling order, not hand-picked. Every flagged text is in `outputs/llm_check_flags.jsonl`; "
                               "the checker is rule-based and can mis-flag unusual phrasing, so read the flagged texts yourself.")]
        sl, fa = m.get("uncovered_slips") or {}, llm.get("flag_audit") or {}
        fam = None if fa.get("stale") else (fa.get("by_model") or {}).get(model)
        notes = []
        if p["n_ok"] < p["n_attempted"]:
            notes.append(f"Counting notes that ran past the length budget as failures, {pct(p['transcription_pass_rate'] * p['n_ok'] / p['n_attempted'], 1)} of all "
                         f"{cnt(p['n_attempted'])} narrations were completed and faithful.")
        if fam:
            notes.append(f"Author audit of the {fam['n_flagged']} flagged notes (one reader, not independent of the build): {fam['genuine']} genuine, "
                         f"{fam['genuine_with_a_wrong_label']} genuine but with one wrong label, {fam['false_alarm_only']} false alarms (the only flag did not apply).")
        if sl.get("n_passing"):
            notes.append(f"Three slips fall outside the eight rules (scanned after the results were seen; they change no verdict). Of the {sl['n_passing']} notes that passed: "
                         f"{sl['normal_range_claim']} call a cited item \"within the normal range\" (the tool says it raised the risk), {sl['threshold_on_item']} attach the "
                         f"alert threshold to a lab value or vital sign, and {sl.get('invented_effect', 0)} invent a per-unit effect (\"for every 10 mmHg increase\"); "
                         f"{sl['either']} contain at least one. A pass means the eight rules found no error, not that the note is faithful: read the pass rate as an upper bound.")
        if notes:
            doc += [CALL("warn", f"How far to trust the pass rate for `{model}`", " ".join(notes))]
    xrows = []
    for model, m in lv["models"].items():
        cross = m["pooled"]["cross_tab"]
        for label, key in (("Explanation verified", "faithful"), ("Explanation flagged", "flagged")):
            xrows.append([f"`{model}`", label, cnt(cross[key]["tx_pass"]), cnt(cross[key]["tx_fail"])])
    both = "; ".join(f"`{mn}` {pct(mm['pooled']['end_to_end_faithful_rate'], 1)}" for mn, mm in lv["models"].items())
    doc += [H(3, "5.3 Both checks on the same alerts"),
            TABLE(["Narrator", "Computational check (Sections 3-4)", "Narration faithful", "Narration unfaithful"], xrows,
                  note=f"End-to-end faithful (verified by the computational check AND faithfully narrated), share of usable narrations: {both}.")]
    ip = llm.get("prereg_integrity") or {}
    doc += [P(f"Integrity: protocol {ip.get('config_status')}; frozen at {ip.get('frozen_at')}; first LLM output at {ip.get('first_llm_output_at')}; "
              f"frozen before the first output: {ip.get('frozen_before_first_output')}; checker code unchanged since the freeze: {ip.get('checker_unchanged_since_freeze')}. "
              "Flagged texts: `outputs/llm_check_flags.jsonl`.")]
    return doc
