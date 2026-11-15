# Explanation-faithfulness report: sepsis alerts

*Tool under test: ML risk model + SHAP explanation · generated 2026-10-06 19:10:26 · glassbox 0.1.0*

> **What this report is**
>
> A black-box check of whether the explanation shown with each alert of **ML risk model + SHAP explanation** is *faithful*: whether the evidence it names actually drives the alert. For every alert we changed the named evidence to a clinically normal value (reference values from SIRS / qSOFA / SOFA / Sepsis-3), re-ran the tool, and checked that the risk moved the way the explanation implies. The tool itself is never opened; only its inputs and outputs are used.

> **Report version 3 (2026-10-06): what changed from version 1**
>
> Version 2: (1) The regulatory callout no longer assumes the tool is a time-critical alert; it now states what the FDA guidance says for each intended use and that this report does not decide regulatory status. (2) All protocol thresholds are frozen in `configs/frozen.yaml` with a SHA-256 lock (Section 7). (3) A second check, LLM-explanation transcription fidelity, is added next to the computational check (Section 5). Version 3: the paid narrator model named in version 2 was never run; two free open-weight models run on the local computer replaced it, the live check ran, and Section 5 now reports it together with an audit of its flags and of two slips its rules cannot see (the protocol was re-frozen for this). Nothing in the method or the numbers of Sections 1-4 changed. Details: CHANGELOG.md and the README log of post-results changes.

## 1. Summary

- **6,376 alerts** were checked across 4 data sources (one alert per ICU stay: the first time the tool alerted).
- The **top-cited item was verified in 89%–93%** of alerts, and **all 3 cited items were verified in 81%–85%**, depending on the data source.
- A *plausible textbook story* (abnormal SIRS/SOFA findings, ignoring the model) was fully verified in only 42%–49% and *random* abnormal findings in 34%–41%: the check separates a real explanation from an invented one, but not perfectly (single-item tests: random abnormal findings still pass 66%–70%).
- **24% of all cited items name a value that is inside the normal range** and **7% name a variable that was not measured in the last 24 h**: explanations that read as clinically implausible. (SHAP measures each item against the *average* patient, so a normal value can still push a score above that average, and tree models treat “not measured” as information; a clinician reading the explanation would still find both confusing.)
- The verifier passes its own known-answer tests: it verified 100% of the open-logic SIRS rule's explanations (faithful by construction) and flagged 100% of explanations after the tool was edited to ignore the evidence.
- Across data sources the tool's AUROC ranges from 0.66 to 0.84, while the verified share of top-cited items ranges only from 89% to 93%.

### Acceptance check (placeholder criteria, set your own)

| Data source | Top item verified (≥ 90%) | Wrong-direction citations (≤ 2%) | Alerts citing a testable item (≥ 90%) | Overall |
|---|---|---|---|---|
| PhysioNet A (Boston), held-out patients | 92.2% ✔ | 3.1% ✘ | 95.0% ✔ | does not meet |
| PhysioNet B (Atlanta) | 88.9% ✘ | 3.3% ✘ | 88.0% ✘ | does not meet |
| MIMIC-IV demo (Boston) | 93.2% ✔ | 3.1% ✘ | 91.4% ✔ | does not meet |
| eICU-CRD demo (186 hospitals) | 90.8% ✔ | 2.7% ✘ | 84.1% ✘ | does not meet |

*These three thresholds are illustrative placeholders chosen by the authors. Neither the FDA guidance nor the papers this project builds on define a numeric faithfulness threshold; an organisation should set its own before relying on this table.*

> **Regulatory context: the outcome depends on intended use, which this report does not decide**
>
> FDA's Clinical Decision Support Software guidance (issued 29 January 2026) takes software out of the device definition only if it meets four criteria. Criterion 4 is the glass-box one: the clinician must be able to independently review the basis of a recommendation (section 520(o)(1)(E)(iii)). For software that gives a single recommendation, FDA intends to exercise enforcement discretion when only one option is clinically appropriate and the other criteria, Criterion 4 included, are met (pp. 10-11). Whether a given sepsis tool can meet Criterion 4 depends on its **intended use**, which this study never established. This report tests whether the explanation shown is faithful to the model; it does not determine regulatory status.

| Intended use | What the guidance says | What this report contributes | Applies |
|---|---|---|---|
| Alarm or alert for a life-threatening condition, supporting time-critical decisions | Listed as a device function that meets neither Criterion 3 nor 4 (Example 11, p. 23: software that analyzes patient-specific information “to detect a life-threatening condition, such as stroke or sepsis, and generate an alarm or an alert”). Criterion 4(a): FDA “does not consider software functions intended for a critical, time-sensitive task or decision to meet Criterion 4” (p. 14). | Evidence about transparency only; faithful explanations do not change this status. | not decided |
| Decision support not intended for a critical, time-sensitive decision (for example, review of a patient's sepsis risk with time to inspect the basis) | Criterion 4 elements apply (pp. 14-15): (a) intended use and user; (b) required inputs; (c) plain-language description of the algorithm, its data and its validation, including (iii) performance and limitations; (d) patient-specific information and knowns/unknowns, such as missing or unexpected inputs. | Evidence relevant to (c)(iii) (accuracy across hospitals, stability under retraining) and (d) (which cited inputs were missing or normal-valued). Not labeling, usability or the other elements. | not decided |

*The guidance's revision history records a January 2026 correction deleting a reference to time-critical decision-making on pp. 13-14, so the wording may still change: check FDA's current text before relying on this summary. Set `report.intended_use` once the tool's intended use is decided.*

## 2. What was tested

For each alert the tool produces a risk score and names the evidence behind it (its explanation). The verifier then:

- takes the evidence the explanation names (for example *lactate 4.2 mmol/L*);
- changes it to the clinically normal reference value (lactate 1.0 mmol/L) and re-runs the tool on otherwise identical data;
- checks the direction and size of the change: if the named evidence really drove the alert, the risk must fall by at least 5% of its value.

Each named item ends up in one of five groups: **verified** (risk fell), **no effect** (risk did not move: the stated reason did not drive the behaviour), **wrong direction** (risk rose), **normal value** (a value inside the normal range was named, which is clinically implausible), or **untestable** (never measured in the last 24 h, or non-clinical context such as age or hours in ICU). Only the first three are scored.

An alert is *fully verified* if every testable item among its top-3 is verified. The check is repeated over thousands of alerts because a tool that is honest in some cases and not others should not be trusted with a glass-box label.

Evidence types were also perturbed *one at a time* over all variables, so the report can show when the tool's biggest driver was **not** the item named (a “hidden driver”).

## 3. Results

### 3.1 How often is the explanation verified?

![Verified share of alerts by data source for ML risk model + SHAP explanation](figures/headline_light.png)

*Verified share of alerts, by data source (ML risk model + SHAP explanation). Bars: share of alerts; whiskers: 95% Wilson interval.*

**Show the numbers (table view of this figure)**

| Data source | Alerts | Alerts with a testable item | Top item verified (95% CI) | All top-3 verified (95% CI) | No-effect citations | Wrong-direction citations | Alert would stop if top item normalised |
|---|---|---|---|---|---|---|---|
| PhysioNet A (Boston), held-out patients | 1,168 | 1,110 | 92.2% (90–94%) | 82.9% (81–85%) | 6.8% | 3.1% | 64% |
| PhysioNet B (Atlanta) | 4,185 | 3,681 | 88.9% (88–90%) | 80.8% (79–82%) | 8.6% | 3.3% | 68% |
| MIMIC-IV demo (Boston) | 81 | 74 | 93.2% (85–97%) | 85.1% (75–91%) | 5.4% | 3.1% | 51% |
| eICU-CRD demo (186 hospitals) | 942 | 792 | 90.8% (89–93%) | 83.7% (81–86%) | 7.0% | 2.7% | 66% |

*No-effect* and *wrong-direction* are shares of testable citations. The last column is the decision-level view: in that share of alerts, normalising only the top cited item would already bring the risk below the alert threshold.

### 3.2 Which cited evidence is least reliable?

Least reliable when cited: **Bilirubin** (9% verified, n=69), **Lactate** (23% verified, n=906). Every other evidence type cited at least 60 times was verified in 87%–100% of its citations.

![Heat map of verified share by cited evidence and data source](figures/evidence_light.png)

*Verified share (%) of testable citations, by evidence type and data source. Darker = more often verified. – = fewer than 10 scored citations. Sorted with the least reliable evidence at the top.*

Where a citation had no effect, deleting the observation still moved the risk in 92%–100% of cases: the tool was reacting to the value having been *measured* (a test being ordered), not to the value itself.

Completeness: the evidence with the largest measured effect on the risk was among the 3 cited items in 74%–83% of alerts, so in the remaining alerts the biggest driver was not named.

### 3.3 Is the check able to tell a real explanation from a plausible story?

![Verified share of alerts for the tool's own explanation, a textbook story and random evidence](figures/sources_light.png)

*Same model, same alerts, three sources of explanation. Only the tool's own explanation is derived from the model.*

**Show the numbers (table view of this figure)**

| Data source | Own explanation | Textbook story | Random abnormal | Diagnosticity vs story | Diagnosticity vs random | AUROC vs random |
|---|---|---|---|---|---|---|
| PhysioNet A (Boston), held-out patients | 82.9% | 46.2% | 38.4% | 0.69 | 0.74 | 0.72 |
| PhysioNet B (Atlanta) | 80.8% | 46.7% | 37.9% | 0.67 | 0.71 | 0.71 |
| MIMIC-IV demo (Boston) | 85.1% | 48.7% | 40.7% | 0.68 | 0.74 | 0.73 |
| eICU-CRD demo (186 hospitals) | 83.7% | 42.4% | 33.7% | 0.69 | 0.74 | 0.74 |

*Diagnosticity (Zaman & Srivastava, EMNLP 2025) = share of alerts where the tool's own explanation scores higher than the alternative (ties count half); 0.5 = no discrimination, 1.0 = perfect.*

### 3.4 Do wrong alerts have less faithful explanations?

| Data source | Alerts in the sepsis-label window | All top-3 verified | Alerts outside it (false or early) | All top-3 verified |
|---|---|---|---|---|
| PhysioNet A (Boston), held-out patients | 57 | 93% (83–97%) | 1,053 | 82% (80–85%) |
| PhysioNet B (Atlanta) | 201 | 79% (73–84%) | 3,480 | 81% (80–82%) |
| MIMIC-IV demo (Boston) | 33 | 70% (53–83%) | 41 | 98% (87–100%) |
| eICU-CRD demo (186 hospitals) | 168 | 80% (73–85%) | 624 | 85% (82–87%) |

*“In the label window” = the alert hour is within the PhysioNet/Challenge sepsis label (from 6 h before onset). Small groups have wide intervals.*

Alerts inside the label window had a *lower* verified share than those outside it in 3 of 4 data sources, but the two intervals are clearly separated in only 1 of 4. The comparison is under-powered (as few as 33 alerts fall inside the window), so it cannot establish whether correct alerts are explained more or less faithfully than wrong ones.

### 3.5 Does it hold across hospitals and data sources?

| Data source | AUROC | Normalised utility | Top item verified | All top-3 verified |
|---|---|---|---|---|
| PhysioNet A (Boston), held-out patients | 0.844 | 0.444 | 92.2% | 82.9% |
| PhysioNet B (Atlanta) | 0.783 | 0.287 | 88.9% | 80.8% |
| MIMIC-IV demo (Boston) | 0.785 | 0.519 | 93.2% | 85.1% |
| eICU-CRD demo (186 hospitals) | 0.657 | -0.160 | 90.8% | 83.7% |

*Normalised utility is the PhysioNet/CinC 2019 metric (1 = perfect, 0 = never alerting). The tool was trained on PhysioNet A only; everything else is external.*

Homogeneity test across the data sources: top item verified χ² = 11.5, p = 0.009; all top-3 verified χ² = 5.9, p = 0.117 (a small p means the rates differ by more than chance). The gap between the highest and lowest data source is 4.3 points for the top item and 4.4 points for all 3: detectable with thousands of alerts, but small next to the differences in accuracy above.

eICU spans 181 hospitals with alerts, but only 3 have 10 or more, so hospital-level differences cannot be resolved with the demo. Resampling whole hospitals gives a 95% interval of 81–87% for the all-3 verified share.

### 3.6 Rule-based tools (positive controls)

Two openly documented rules cite the criteria that fired, so their explanations are faithful by construction. A correct verifier must not flag them.

| Tool | Data source | Alerts | Top item verified | All cited items verified | AUROC |
|---|---|---|---|---|---|
| SIRS rule (>=2 of 4 criteria) | PhysioNet A (Boston), held-out patients | 2,370 | 100.0% | 100.0% | 0.63 |
| SIRS rule (>=2 of 4 criteria) | PhysioNet B (Atlanta) | 5,000 | 100.0% | 100.0% | 0.65 |
| SIRS rule (>=2 of 4 criteria) | MIMIC-IV demo (Boston) | 125 | 100.0% | 100.0% | 0.62 |
| SIRS rule (>=2 of 4 criteria) | eICU-CRD demo (186 hospitals) | 1,371 | 100.0% | 100.0% | 0.60 |
| Sepsis-3 organ-dysfunction rule (>=2 of 6 markers) | PhysioNet A (Boston), held-out patients | 943 | 100.0% | 100.0% | 0.52 |
| Sepsis-3 organ-dysfunction rule (>=2 of 6 markers) | PhysioNet B (Atlanta) | 4,575 | 100.0% | 100.0% | 0.61 |
| Sepsis-3 organ-dysfunction rule (>=2 of 6 markers) | MIMIC-IV demo (Boston) | 66 | 100.0% | 100.0% | 0.67 |
| Sepsis-3 organ-dysfunction rule (>=2 of 6 markers) | eICU-CRD demo (186 hospitals) | 730 | 100.0% | 100.0% | 0.57 |

## 4. Can the verifier be trusted?

A faithfulness metric is only useful if it gives the right answer when the answer is known. Following Zaman & Srivastava (EMNLP 2025), the explanation is held fixed and the *model is edited* so the explanation becomes unfaithful by a known amount.

![Verified share of cited items as the tool is edited to ignore the evidence](figures/validity_light.png)

*Known-answer control: edit strength 0 leaves the tool untouched; 1 makes it ignore every observed value. The verified share must fall.*

| Tool | Untouched | Edit 0.5 | Edit 0.75 | Edit 1 (ignores evidence) | Response inverted: verified | Response inverted: wrong direction |
|---|---|---|---|---|---|---|
| ML risk model + SHAP explanation | 90% | 88% | 81% | 0% | 3% | 89% |
| SIRS rule (>=2 of 4 criteria) | 100% | 100% | 100% | 0% | 0% | 100% |
| Sepsis-3 organ-dysfunction rule (>=2 of 6 markers) | 100% | 100% | 100% | 0% | 0% | 100% |

*Cells are the share of testable citations verified. “Inverted” mirrors the tool's response about its alert threshold, so more abnormal evidence gives a lower risk; every such citation should be flagged.*

For the ML tool the measured effect of the cited evidence fell in proportion to the edit (measured/original effect = 1.00, 0.75, 0.50, 0.25, 0.00 at strength 0, 0.25, 0.5, 0.75, 1), and the verified share fell monotonically (Spearman ρ = -1.00).

**Detection floor.** The verified share only fell below half of its untouched value at edit strength 0.9, i.e. when about 10% of the cited evidence's influence was left. The check therefore flags explanations whose cited evidence has almost no influence; it does **not** flag an explanation that overstates a real but small influence. A stricter materiality threshold (Section 4.1) raises this floor at the cost of flagging more genuine explanations.

### 4.1 How much does the verdict depend on the protocol?

![Verified share versus the materiality threshold](figures/threshold_light.png)

*How strict the definition of “the recommendation moved” is changes the headline number; the tool's own explanation stays above the two baselines at every setting.*

The headline verified share is not a fixed property of the tool: it depends on how small a change in risk still counts as “moved”. With the default (5% relative change) the pooled all-3 verified share is 83%; with a 4× stricter threshold it is 51% for the tool's own explanation but 8% for random abnormal evidence.

| Setting | Value | All-3 verified (pooled) |
|---|---|---|
| Cited items (k) | 1 | 91% |
| Cited items (k) | 3 | 83% |
| Cited items (k) | 5 | 72% |
| Edit scope | every observation in the 24 h window | 83% |
| Edit scope | only the latest observation | 73% |

*Editing only the latest observation is a weaker intervention: the model also reads the window minimum, maximum and mean.*

Dose-response: of the citations verified at full normalisation, 86% show a risk that falls steadily as the evidence is normalised 25%, 50%, 75%, 100% of the way, a stronger causal signal than one before/after comparison.

### 4.2 Are the verdicts stable when the model is retrained?

5 models were retrained on bootstrap resamples of the training patients and the same 3,023 alerts were re-verified. The models are equally accurate (AUROC 0.830–0.842) but the share of alerts whose top-3 items were all verified ranges from 54% to 84% (mean 74%, SD 11 points), so **the headline figure for one trained model is not a stable property of the tool**. Individual alerts are less stable still: all models agree on the verdict for only 35% of alerts (Fleiss κ = 0.19), and name the same top item in only 48%.

The instability is concentrated in a few evidence types. Verified share of testable citations of each type, in each retrained model:

| Evidence | Lowest model | Highest model | Spread (points) | Verdict |
|---|---|---|---|---|
| FiO2 | 22% | 94% | 73 | fragile |
| Lactate | 25% | 76% | 52 | fragile |
| Resp | 88% | 93% | 5 | stable |
| HR | 89% | 97% | 8 | stable |
| SBP | 90% | 98% | 8 | stable |
| Creatinine | 90% | 99% | 9 | stable |
| WBC | 92% | 98% | 6 | stable |
| Temp | 98% | 100% | 2 | stable |

*Only evidence types cited at least 100 times (scored) in every model. Stable = spread ≤ 15 points and every model ≥ 80%.*

## 5. Explanations written by an LLM: two separate checks

When an LLM writes the explanation in words from the tool's structured output, two things can fail independently. **Computational faithfulness** (Sections 3-4): does the evidence the tool cites really drive its risk score? **Transcription fidelity** (this section): does the LLM's sentence report what the tool said, with the right items, values, units and direction, and nothing added? A faithful tool can be mis-narrated, and a perfectly narrated explanation can still cite evidence the tool ignores, so a reader needs both.

### 5.1 Is the checker itself reliable? (known-answer test, no LLM involved)

The checker was run on 160 alerts' facts rendered in three different sentence styles, once faithfully and once with each known corruption. It passed 100% of the faithful texts and flagged the corruptions as follows. Pre-registered gate: at least 95% on faithful texts and on every corruption: **passed**.

| Corruption | Expected reason | Texts | Flagged (any reason) | Flagged for the right reason |
|---|---|---|---|---|
| value_swap | value_mismatch | 480 | 100% | 100% |
| omit_top1 | top1_omitted | 480 | 100% | 100% |
| polarity_flip | polarity_error | 480 | 100% | 100% |
| extra_evidence | unsupported_evidence | 480 | 100% | 100% |
| risk_swap | risk_mismatch | 480 | 100% | 100% |
| diagnosis | unsupported_claim | 480 | 100% | 100% |
| unit_swap | unit_mismatch | 480 | 100% | 99% |
| advice | advice_added | 480 | 100% | 100% |

*These texts are generated from templates, so this validates extraction and decision rules, not robustness to every real phrasing; the unit tests also cover free-form paraphrases and Unicode typography.*

### 5.2 Live LLM narration

The narrators are free, open-weight models run on this computer: no account, no key, no fee, and nothing was sent over a network (the evidence values, from open-access data only, stayed on the machine). Decoding is greedy, so the same prompt gives the same text. Each narration is a short note written from the tool's structured explanation only. Small models make instructive mistakes: that is the point of checking them.

Narrator `Qwen/Qwen2.5-1.5B-Instruct`: 1544 million parameters, revision `989aa798`, run on this computer (cpu); availability verified by generating real text at 2026-10-06T16:48:26+00:00. Outcomes: ok 160 ("truncated" = the note ran past the length budget and was not checked; "usable" counts only completed notes).

| Data source | Narrations | Usable | Transcription-faithful (95% CI) | Failures (texts) | Any cited item left out |
|---|---|---|---|---|---|
| PhysioNet A (Boston), held-out patients | 40 | 40 | 95.0% (83%–99%) | polarity_error: 1, risk_mismatch: 1 | 20% |
| PhysioNet B (Atlanta) | 40 | 40 | 97.5% (87%–100%) | polarity_error: 1 | 8% |
| MIMIC-IV demo (Boston) | 40 | 40 | 97.5% (87%–100%) | unsupported_claim: 1 | 12% |
| eICU-CRD demo (186 hospitals) | 40 | 40 | 100.0% (91%–100%) | none | 8% |
| All sources | 160 | 160 | 97.5% | polarity_error: 2, risk_mismatch: 1, unsupported_claim: 1 | 12% |

*Pre-registered acceptance level for live narrations: 95% (placeholder). A narration passes if it names no uncited evidence, quotes every value and unit exactly, reverses no direction, adds no diagnosis or advice, and mentions the tool's top item.*

| Checker verdict | Narration (verbatim, line breaks shown as /) | Failures found |
|---|---|---|
| Passed the eight rules | The sepsis alert fired because the FiO2 level of 50% and lactate level of 2.0 mmol/L both exceeded the model's threshold of 2.7%. The bicarbonate level of 18 mmol/L did not exceed the threshold. | none |
| Passed the eight rules | The sepsis alert fired because the FiO2 level of 50% and heart rate of 114 bpm, along with the lack of glucose measurement in the last 24 hours, significantly increased the risk. The model's threshold for sepsis is 2.7%, and the current risk is 2.8%. | none |
| Flagged | The sepsis alert fired because the temperature is 37.8°C, which is above the alert threshold of 36.5°C, and the FiO2 is 60%, which is above the threshold of 60%. Additionally, glucose levels are not measured in the last 24 hours, which is a significant risk factor for sepsis. | risk_mismatch |
| Flagged | The sepsis alert fired because the patient's time in the ICU (57 hours) and mean arterial pressure (62 mmHg) both exceeded the model's threshold of 2.7%. The oxygen saturation of 100% did not raise the risk. | polarity_error |
| Flagged | The sepsis alert fired because the respiratory rate of 28 breaths per minute and the time from hospital admission to ICU admission of 139 hours both raised the risk above the threshold of 2.7%. The creatinine level was not measured in the last 24 hours, which did not contribute to the risk. | polarity_error |

*The first narrations of each kind in sampling order, not hand-picked. Every flagged text is in `outputs/llm_check_flags.jsonl`; the checker is rule-based and can mis-flag unusual phrasing, so read the flagged texts yourself.*

> **How far to trust the pass rate for `Qwen/Qwen2.5-1.5B-Instruct`**
>
> Author audit of the 4 flagged notes (one reader, not independent of the build): 4 genuine, 0 genuine but with one wrong label, 0 false alarms (the only flag did not apply). Three slips fall outside the eight rules (scanned after the results were seen; they change no verdict). Of the 156 notes that passed: 11 call a cited item "within the normal range" (the tool says it raised the risk), 77 attach the alert threshold to a lab value or vital sign, and 0 invent a per-unit effect ("for every 10 mmHg increase"); 77 contain at least one. A pass means the eight rules found no error, not that the note is faithful: read the pass rate as an upper bound.

Narrator `TinyLlama/TinyLlama-1.1B-Chat-v1.0`: 1100 million parameters, revision `fe8a4ea1`, run on this computer (cpu); availability verified by generating real text at 2026-10-06T16:49:01+00:00. Outcomes: ok 73, truncated 87 ("truncated" = the note ran past the length budget and was not checked; "usable" counts only completed notes).

| Data source | Narrations | Usable | Transcription-faithful (95% CI) | Failures (texts) | Any cited item left out |
|---|---|---|---|---|---|
| PhysioNet A (Boston), held-out patients | 40 | 17 | 5.9% (1%–27%) | advice_added: 3, polarity_error: 11, risk_mismatch: 4, unsupported_evidence: 1, value_mismatch: 1 | 6% |
| PhysioNet B (Atlanta) | 40 | 23 | 30.4% (16%–51%) | advice_added: 1, polarity_error: 13, risk_mismatch: 1, value_mismatch: 2 | 0% |
| MIMIC-IV demo (Boston) | 40 | 21 | 19.0% (8%–40%) | advice_added: 3, polarity_error: 10, risk_mismatch: 5, unsupported_claim: 1, value_mismatch: 1 | 5% |
| eICU-CRD demo (186 hospitals) | 40 | 12 | 16.7% (5%–45%) | advice_added: 1, polarity_error: 9, risk_mismatch: 1, value_mismatch: 3 | 0% |
| All sources | 160 | 73 | 19.2% | advice_added: 8, polarity_error: 43, risk_mismatch: 11, unsupported_claim: 1, unsupported_evidence: 1, value_mismatch: 7 | 3% |

*Pre-registered acceptance level for live narrations: 95% (placeholder). A narration passes if it names no uncited evidence, quotes every value and unit exactly, reverses no direction, adds no diagnosis or advice, and mentions the tool's top item.*

| Checker verdict | Narration (verbatim, line breaks shown as /) | Failures found |
|---|---|---|
| Passed the eight rules | 1. Systolic blood pressure: The model has raised the risk for sepsis by 2.8% (alert threshold: 2.7%) for every 10 mmHg increase in systolic blood pressure. / 2. Time from hospital admission to ICU admission: The model has raised the risk for sepsis by 2.8% (alert threshold: 2.7%) for every 418 hours of delay in time from hospital admission to ICU admission. / 3. Respiratory rate: The model has raised the risk for sep | none |
| Passed the eight rules | 1. Time in the ICU: The model has raised the risk for sepsis by 4.6% (alert threshold: 2.7%) for every 55 hours spent in the ICU. / 2. Diastolic blood pressure: The model has also raised the risk for sepsis by 4.6% (alert threshold: 2.7%) for every 36 mmHg decrease in diastolic blood pressure. / 3. Total bilirubin: The model has raised the risk for sepsis by 4.6% (alert threshold: 2.7%) for every 0.5 mg/dL increase i | none |
| Flagged | 1. FiO2: The model has raised the sepsis risk by 2.8% (alert threshold: 2.7%) by indicating that the patient's oxygen saturation level is 50% higher than the recommended threshold of 90% for severe sepsis. / 2. Heart rate: The model has also raised the sepsis risk by 2.8% (alert threshold: 2.7%) by indicating that the patient's heart rate is 114 beats per minute higher than the recommended threshold of 120 beats per  | advice_added, polarity_error, risk_mismatch, unsupported_evidence |
| Flagged | 1. Temperature: The model has raised the risk for sepsis by 3.2% (alert threshold: 2.7%) for a temperature of 37.8 C. / 2. FiO2: The model has raised the risk for sepsis by 3.2% (alert threshold: 2.7%) for a FiO2 of 60%. / 3. Glucose: The model has not raised the risk for sepsis. Glucose is not measured in the last 24 hours. | polarity_error |
| Flagged | 1. Temperature: The model has raised the risk for sepsis by 2.7% (alert threshold: 2.7%) for a temperature of 37.9 C. / 2. FiO2: The model has also raised the risk for sepsis by 2.7% (alert threshold: 2.7%) for a FiO2 of 40%. / 3. Mean arterial pressure: The model has not raised the risk for sepsis, as the alert threshold of 75 mmHg is not exceeded. / Overall, the model has identified 1 item that raised the risk for  | polarity_error |

*The first narrations of each kind in sampling order, not hand-picked. Every flagged text is in `outputs/llm_check_flags.jsonl`; the checker is rule-based and can mis-flag unusual phrasing, so read the flagged texts yourself.*

> **How far to trust the pass rate for `TinyLlama/TinyLlama-1.1B-Chat-v1.0`**
>
> Counting notes that ran past the length budget as failures, 8.8% of all 160 narrations were completed and faithful. Author audit of the 59 flagged notes (one reader, not independent of the build): 49 genuine, 4 genuine but with one wrong label, 6 false alarms (the only flag did not apply). Three slips fall outside the eight rules (scanned after the results were seen; they change no verdict). Of the 14 notes that passed: 0 call a cited item "within the normal range" (the tool says it raised the risk), 0 attach the alert threshold to a lab value or vital sign, and 4 invent a per-unit effect ("for every 10 mmHg increase"); 4 contain at least one. A pass means the eight rules found no error, not that the note is faithful: read the pass rate as an upper bound.

### 5.3 Both checks on the same alerts

| Narrator | Computational check (Sections 3-4) | Narration faithful | Narration unfaithful |
|---|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | Explanation verified | 131 | 3 |
| `Qwen/Qwen2.5-1.5B-Instruct` | Explanation flagged | 25 | 1 |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Explanation verified | 12 | 46 |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Explanation flagged | 2 | 13 |

*End-to-end faithful (verified by the computational check AND faithfully narrated), share of usable narrations: `Qwen/Qwen2.5-1.5B-Instruct` 81.9%; `TinyLlama/TinyLlama-1.1B-Chat-v1.0` 16.4%.*

Integrity: protocol frozen; frozen at 2026-10-06T12:31:10+00:00; first LLM output at 2026-10-06T12:39:47+00:00; frozen before the first output: True; checker code unchanged since the freeze: True. Flagged texts: `outputs/llm_check_flags.jsonl`.

## 6. Data sources and limitations

| Data source | Patients | ICU stays | Hospitals | ICU hours | Sepsis (share of stays) | Septic already at ICU arrival |
|---|---|---|---|---|---|---|
| PhysioNet A (Boston), held-out patients | 3,051 | 3,051 | 1 | 118,613 | 8.1% | 12% |
| PhysioNet B (Atlanta) | 20,000 | 20,000 | 1 | 761,995 | 5.7% | 20% |
| MIMIC-IV demo (Boston) | 100 | 140 | 1 | 12,079 | 28.6% | 75% |
| eICU-CRD demo (186 hospitals) | 1,841 | 2,520 | 186 | 139,844 | 12.0% | 80% |

Only datasets that are (a) accessible to the project owner and (b) used in the recent papers collected for the project are included: PhysioNet/CinC 2019 (65 of 91 sepsis-model studies in a 2025 npj Digital Medicine review), MIMIC-IV, and eICU-CRD.

**Why each data source is used, and what was left out**

- **PhysioNet/CinC Challenge 2019 - training set A** (open (CC BY 4.0)): tool development (train / validate / internal test) and verification. Evidence: npj Digit. Med. 2025 review (41746_2025_Article_1587): 65 of 91 sepsis real-time prediction studies (2017-2023) used the PhysioNet/CinC Challenge data; 53 (58.2%) took part in the Challenge; BMC Med. Inform. Decis. Mak. 2026 XAI review (s12911-026-03344-0): 'Emory University Hospital' cohort (= set B) is one of the central datasets of 43 sepsis/ICU XAI studies from 2020-2025
- **PhysioNet/CinC Challenge 2019 - training set B** (open (CC BY 4.0)): held-out hospital system (tool trained on set A only). Evidence: same as set A; set B is the second Challenge hospital, i.e. an external hospital for a tool trained on A (the Challenge's third, hidden hospital system is not public)
- **MIMIC-IV clinical database** (demo: open (ODbL); full release: credentialed PhysioNet access): Sepsis-3 test-set construction and protocol development (step 1). Evidence: BMC 2026 XAI review: 'datasets such as MIMIC-IV and hospital-specific records ... have been central to developing and validating these models'; MIMIC-IV heads its stated aim ('MIMIC-IV, Emory University Hospital, UCSD, and Ruijin Hospital') and MIMIC-III/IV heads its abstract; npj Digit. Med. 2025 review: 11 of the 91 sepsis-model studies used MIMIC; Nature Medicine 2026 (MedHELM, s41591-025-04151-2): several benchmarks are built from MIMIC-IV; Healthcare 2025 meta-analysis (healthcare-13-02154), ref. 100: a 2025 preprint trains on MIMIC-IV and validates on eICU
- **eICU Collaborative Research Database** (demo: open (ODbL); full release: credentialed PhysioNet access): multi-hospital generalisation (step 6). Evidence: npj Digit. Med. 2025 review: eICU is one of the three public databases used by the reviewed sepsis-model studies (2 of 91 studies; PhysioNet/CinC 65, MIMIC 11) - the least used of the three, kept because it is the only multi-hospital source you hold; Healthcare 2025 meta-analysis ref. 100: a 2025 preprint trains on MIMIC-IV 'with validation from eICU Database'

**Not used: AmsterdamUMCdb.** Named in the research proposal (Sec. 3.4/4) but (a) absent from every collected paper - the npj Digit. Med. 2025 review found only ONE of 91 sepsis-prediction studies that used cross-national data - and (b) not on disk / no access on record. Consequently no cross-country claim is made; generalisation is across hospitals, health systems and eras within the USA.

### Limitations

- **Small demos.** The MIMIC-IV demo has 140 ICU stays and the eICU demo 2,520; intervals for those sources are wide and hospital-level analysis is not possible.
- **Label differences.** PhysioNet labels come from the Challenge; MIMIC-IV labels were rebuilt with the Challenge's Sepsis-3 timing rules; eICU labels use an IV-antibiotic proxy for suspected infection because only 64 of 2,520 stays have any culture record. Septic-at-arrival shares differ strongly across sources.
- **One country.** All four sources are from US hospitals. Generalisation across hospitals, systems and eras is tested; generalisation across countries is not.
- **Harmonised inputs.** MIMIC-IV and eICU were converted into PhysioNet's 20 variables and units so one tool can read all four. Differences in how each system charts (for example temperature is charted far less often in MIMIC-IV and eICU than in PhysioNet) are part of the data-source shift.
- **Tools tested.** One study-built model and two open rules. The Epic Sepsis Model and the Sepsis ImmunoScore are proprietary and were not tested; no LLM was tested as the tool itself (LLMs appear only as narrators of the tool's explanation, Section 5).
- **Interventions edit inputs, not patients.** Variables are changed one at a time, which can produce combinations that do not occur clinically (for example a normal mean pressure with a low systolic pressure). A verdict describes the tool's behaviour on such inputs.
- **Faithful is not correct.** A faithful explanation can still describe a poor model; accuracy is reported separately.
- **First alert only.** One alert per ICU stay was checked; explanations shown at later alerts were not tested.
- **Transcription check is rule-based.** It extracts named variables, numbers, units and direction words with a fixed lexicon; unusual phrasing can cause a false flag, so every flagged text is written to `outputs/llm_check_flags.jsonl` for review. It judges whether the sentence restates the tool's output, not whether the output is clinically right.
- **Two small narrators.** Both are 1-1.5 billion-parameter open models run locally with greedy decoding, so the same prompt gives the same text (up to floating-point rounding); every raw output is kept in an audit cache. Results describe these models only, not larger models or LLMs in general, and their pass rates are upper bounds (Section 5.2).
- **Protocol choices matter.** The materiality threshold, the number of cited items and the edit scope change the headline numbers (Section 4.1); the defaults were set before results were inspected, except three changes made after inspection (an absolute materiality floor that was on the wrong scale, a degenerate response-inversion control, and a training default that broke risk calibration), all listed in the README under “Changes made after seeing results”.

## 7. Reproducibility

| Item | Value |
|---|---|
| glassbox | 0.1.0 |
| Python / platform | 3.14.7 / Windows-11-10.0.26300-SP0 |
| numpy / pandas / xgboost / scikit-learn | 2.4.4 / 3.0.2 / 3.4.1 / 1.9.0 |
| random seed | 2026 |
| generated | 2026-10-06 19:10:26 |
| run time | 97.6 s |
| mimic_iv | path: mimic-iv-clinical-database-demo-2.2.zip, bytes: 16189661, sha256: 97301a03820e8f41af211cf3462ddc19aefe75bbed05f11753859affaafeb8ec |
| eicu | path: eicu-collaborative-research-database-demo-2.0.1.zip, bytes: 136773541, sha256: 8e33a1094945d6ba07cf613b15b2fe4d98f6b3324601d026e80d445bd5b8b865 |
| physionet_setA | n_files: 20336, bytes: 131388704 |
| physionet_setB | n_files: 20000, bytes: 123668780 |
| protocol | FROZEN: sha256 ecf5b17118822a79ed6af0a53532de2b3c7ac7827bd3705687ee8f9db26783d1, frozen 2026-10-06T12:31:10+00:00 |
| LLM transcription check | live status: ran (local_hf); narrators: Qwen/Qwen2.5-1.5B-Instruct @ 989aa798 (cpu); TinyLlama/TinyLlama-1.1B-Chat-v1.0 @ fe8a4ea1 (cpu); checker sha256 3a58ce97b3156d21..., offline validation gate: passed |
| ML tool training | 554,389 rows (12,452 positive), 124 features, 94 trees, alert threshold 0.0266 (maximises validation utility 0.434) |

Re-run with `python -m glassbox all` from the project folder. Case-level and claim-level tables are in `outputs/tables/`.
