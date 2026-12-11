# Project history and protocol log

This is the development record of the code behind the paper, kept for transparency. It covers the earlier glass-box verification tool (rounds 1 to 3), the preflight for the credentialed datasets (round 4), the pre-registration (round 5), the confirmatory run and every change made after results were seen (round 6 onward). Paths are relative to the repository root. A few working files named below (drafts, literature notes, supervisor materials) are kept outside the public repository.

## Original overview

This codebase implements the research proposal *Verifying Glass Box Explanations in Sepsis Clinical Decision Support Software*.
A sepsis alert tool says **why** it alerted ("lactate 4.2, MAP 58, RR 28"). `glassbox` checks whether that reason is *true*:
it changes the named evidence to a clinically normal value, re-runs the tool, and checks that the risk moved the way the explanation
implies. If it did not, the case is flagged. Repeating this over thousands of alerts, on several hospitals' data, produces a
compliance-style report (`outputs/compliance_report.html`).

The tool under test is never opened. Anything that maps EHR evidence to a risk score plus a stated explanation can be tested
(see [Adding a tool](#adding-a-tool)).

## Datasets: only those available to the authors and used in recent papers

Selection rule: a dataset is used only if (1) the authors have access to it, **and** (2) it is used in the recent
papers collected in this folder. The evidence is stored in `src/glassbox/data/registry.py` and printed by `python -m glassbox datasets`.

| Dataset | What it is | Size | Why it is in | Access |
|---|---|---|---|---|
| **PhysioNet/CinC Challenge 2019**, sets A and B | Public sepsis-prediction competition data: hourly ICU records, one file per patient, with a ready-made `SepsisLabel`. Set A = Beth Israel Deaconess (Boston), set B = Emory (Atlanta) | 40,336 patients, 1.55 M patient-hours | 65 of 91 sepsis-model studies in the npj Digit. Med. 2025 review; Emory in the BMC 2026 XAI review | open |
| **MIMIC-IV** (demo 2.2) | Real EHR from Beth Israel Deaconess, released by MIT; a relational database (vitals, labs, drugs, cultures, ...) | demo: 100 patients, 140 ICU stays | heads the aim of the BMC 2026 XAI review; 11 of 91 studies in the npj review; used in the Nature Medicine 2026 (MedHELM) paper | demo open; full release credentialed |
| **eICU-CRD** (demo 2.0.1) | Philips tele-ICU data from many US hospitals; times are "minutes since ICU admission" | demo: 2,520 stays, 186 hospitals | one of the three public databases in the npj Digit. Med. 2025 review (the least used: 2 of 91 studies); the only multi-hospital source held | demo open; full release credentialed |

**Not used: AmsterdamUMCdb.** It is in the proposal (Sec. 3.4/4) but in none of the collected papers (the npj review found only 1 of 91
sepsis studies with cross-country data) and it is not on disk. Consequence: **all four data sources are US hospitals**, so the code can test
generalisation across hospitals, health systems and eras, but not across countries. `load_cached("amsterdamumcdb")` raises an error on purpose.

Every dataset is converted to one shared table (`data/*.py`): **one row = one patient-hour**, 20 clinical variables in PhysioNet's units
(HR, O2Sat, Temp, SBP, MAP, DBP, Resp, Lactate, Creatinine, Bilirubin_total, Platelets, WBC, BUN, Glucose, Potassium, Hgb, pH, PaCO2, HCO3, FiO2)
plus Age, Gender, HospAdmTime, ICULOS and `sepsis_label` (1 from 6 h before Sepsis-3 onset, the Challenge convention).
MIMIC-IV and eICU have no ready-made label, so `data/sepsis3.py` builds one (suspected infection = IV antibiotic + blood culture in the
Sepsis-3 time windows; organ dysfunction = SOFA >= 2 from `data/sofa.py`). **eICU deviates**: only 64 of its 2,520 demo stays have any culture and
1 has both a culture and an antibiotic, so "suspected infection" there is an IV-antibiotic proxy.

### Using the full credentialed data

The loaders read a zip *or* a folder and stream large tables in chunks, so pointing `configs/default.yaml` at the extracted full MIMIC-IV
(`hosp/`, `icu/`) or the full eICU-CRD folder should work; **this has only been run on the demos.** Use `sepsis3.eicu_infection_rule: abx_and_culture`
on the full eICU. Do not upload credentialed data to a third-party cloud service unless your PhysioNet data-use agreement allows it; the demos and
the Challenge files are open.

## Quick start

```powershell
cd glassbox
pip install -e .[llm-local] # or: set PYTHONPATH=src  and run python -m glassbox ...   ([llm-local] = torch + transformers for the free local narrators)
python -m glassbox datasets # what is used, why, and what is on disk
python -m glassbox all      # prepare + train + run every experiment + LLM transcription check + report (about 3 minutes on a laptop CPU, plus the
                            # one-off local narration: roughly an hour on CPU for both free models; later runs reuse outputs/llm_cache and take seconds)
python -m glassbox verify-frozen   # the protocol thresholds must still match configs/frozen.lock.json
```

Individual steps: `prepare`, `train`, `run`, `llm-check`, `report` (`--help` on each). Run commands use the **frozen protocol** (`configs/frozen.yaml`) and refuse to start if it was edited after freezing; `--unfrozen` runs the working defaults and stamps the outputs exploratory. Outputs land in `outputs/`:
`results.json` (every number), `compliance_report.html` / `.md`, `figures/` (light and dark PNGs), `tables/` (one row per alert and per cited item), `models/`.
Tests: `python -m pytest` (97 tests; the real-data loader tests are skipped if the demo zips are absent, the report test if `outputs/results.json` does not exist yet, and the lock test before the protocol is frozen).

## How the code follows the 7-step methodology

| Step (Research-Methodology.pdf) | Where |
|---|---|
| 1. Build the sepsis test set from MIMIC-IV, scored against Sepsis-3 | `data/mimic_iv.py`, `data/sofa.py`, `data/sepsis3.py` |
| 2. Get the tool's answer and its stated reason | `tools/`: `rules.py` (SIRS, Sepsis-3 organ rule; explanations faithful by construction), `xgb_tool.py` (ML model + exact TreeSHAP), `explainers.py` (textbook story, random evidence) |
| 3. Change the evidence the reason pointed to | `verify/perturb.py` (ablate to a Sepsis-3 reference value / worsen / delete / partial dose), `schema.py` (reference values with their SIRS/qSOFA/SOFA basis) |
| 4. Run the tool again and compare | `verify/effects.py` (change in risk for every variable), `verify/faithfulness.py` (per-claim status) |
| 5. Score the case, faithful or flagged; repeat across many cases | `verify/faithfulness.py`, `experiments.py` (first alert of every ICU stay) |
| 6. Repeat on eICU and the PhysioNet data | `experiments.py`: the tool is trained on PhysioNet A only; the threshold and protocol are frozen; every other source is external |
| 7. Build the compliance report | `report/document.py` (content), `report/charts.py`, `report/render.py` |

### How a claim is judged

For each cited item the verifier records one of: **verified** (risk fell by >= 5% when the item was set to its normal value), **no effect** (flag),
**wrong direction** (flag: risk rose), **normal value** (the explanation named a value inside the normal range: clinically implausible),
**untestable** (never measured in the last 24 h, or non-clinical context such as ICU day). An alert is *fully verified* if every testable item among its
top 3 is. Extras beyond the proposal: *hidden drivers* (was the biggest actual driver named?), *measurement reliance* (does deleting the observation move the risk
when changing its value does not?), *joint ablation* (redundant evidence), *dose-response* (25/50/75/100% normalisation).

### Is the verifier itself valid?

Following Zaman & Srivastava (EMNLP 2025), `verify/controls.py` holds the explanation fixed and edits the *model*: it can ignore the evidence (edit strength 0-1) or
respond backwards. Following FaithCoT-Bench (ICLR 2026) the verdict is instance-level, and it is compared against known-unfaithful explanations. Following
RobustX (IJCAI 2025) `verify/robustness.py` re-verifies the same alerts on models retrained on bootstrap samples.

## Results of the default run (seed 2026), in brief

The full write-up is `outputs/compliance_report.html`. Headlines for the ML tool (trained on PhysioNet A):

| Data source | AUROC | Norm. utility | Top cited item verified | All top-3 verified |
|---|---|---|---|---|
| PhysioNet A, held-out patients | 0.844 | 0.444 | 92% | 83% |
| PhysioNet B (other hospital) | 0.783 | 0.287 | 89% | 81% |
| MIMIC-IV demo | 0.785 | 0.519 | 93% | 85% |
| eICU demo (186 hospitals) | 0.657 | -0.160 | 91% | 84% |

* The open-logic rules (SIRS, organ rule) are verified 100% on every source (positive control). Editing the tool to ignore the evidence makes it 0%.
* A plausible textbook story is fully verified in 42-49% and random abnormal evidence in 34-41% of alerts: the check separates real from invented explanations, but a
  *single-item* test is lenient (random abnormal findings still pass 66-70%), because in a monotone model any abnormal value lowers the risk when normalised.
* **Lactate and bilirubin are the weak spots** (23% and 9% of their citations verified; every other evidence type is 86% or higher). The tool reacts to lactate having been *ordered*, not to its value.
* 24% of cited items name a *normal-range* value and 7% name a variable that was not measured in the last 24 h.
* **Not stable under retraining:** five equally accurate bootstrap models verify between 54% and 84% of alerts; FiO2 (22-94%) and lactate (25-76%) drive the spread,
  while Temp/HR/Resp/creatinine/WBC/SBP are stable at >= 88%.
* The headline depends on the materiality threshold (83% at the default, 51% at 4x stricter); the report shows the whole curve.

## Frozen protocol (round 2)

`configs/frozen.yaml` holds every threshold of the method (materiality, k, scope, training settings, Sepsis-3 timing, acceptance placeholders, narrator model, sample size, checker gates);
`configs/frozen.lock.json` holds its SHA-256 and the UTC time it was frozen. `python -m glassbox verify-frozen` checks it, `freeze --force` is the only way to change it, and a test fails if the
frozen file and the defaults in code ever differ. **What "frozen" does and does not mean:**

* `llm.*` and `transcription.*` are **pre-registered**: fixed before any LLM-written explanation of patient-derived facts existed (`outputs/llm_check.json` records `frozen_before_first_output`). The protocol was re-frozen in round 3 (narrators changed; see below); the lock keeps the superseded lock under `supersedes`, and a smoke test on four synthetic cases preceded the re-freeze and is disclosed below.
* `verify.*`, `tool.*`, `sepsis3.*`, `report.*` are **frozen at the values already used in the 2026-09-30 report**. They were not strictly pre-registered: three were corrected after results were seen (below).
* It is self-attested (local hash and timestamp). There is no external registry entry.

## LLM-explanation transcription check (round 2; narrators changed in round 3)

If an LLM writes the explanation in words, two things can fail independently: the tool's cited evidence may not drive its output (the **computational check**, unchanged), or the sentence may misreport what the
tool said (the **transcription check**, new). `llm/` implements the second: an LLM receives only the tool's structured explanation (top items, values, units, risk, threshold) and writes 2-3 sentences; a
deterministic checker (no LLM judges an LLM) compares the text with the facts and flags eight failure types: uncited evidence, wrong value, wrong unit, reversed direction, wrong risk or threshold, added diagnosis,
added advice, top item missing. Results sit beside the computational verdict for the same alerts (report Section 5).

* **Checker validity (always runs, no model needed):** facts rendered in three sentence styles, faithfully and with each of eight known corruptions; gate is >= 95% specificity and >= 95% right-reason sensitivity per corruption. Current result: 100% specificity, every one of the 3,840 corrupted texts flagged, right reason 100% for seven corruptions and 98.5% for `unit_swap` (template-generated, so this validates the rules, not every real phrasing; unit tests add free-form paraphrases, Unicode typography and eight real outputs of the two local narrators).
* **Free narrators, no key, no fee.** `llm.backend: local_hf` runs two open-weight models (Apache-2.0, ungated, licence read from the Hugging Face model card on 2026-10-06) on this computer with Hugging Face `transformers`:
  `Qwen/Qwen2.5-1.5B-Instruct` (1.5 B parameters) and `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (1.1 B), each pinned to one exact commit (`llm.revisions`), greedy decoding, up to 200 new tokens, CPU, 40 alerts per source (160 notes per model).
  The first run downloads about 5 GB of weights (`trust_remote_code` is never used); afterwards no network is needed.
* **Availability is verified at run time, never assumed.** `llm-check` first loads each model and generates real text, recording status, revision, device, parameter count and time. If that fails, the live result is **"not run"** with the reason (`not_installed`, `out_of_memory`, `model_unavailable`, ...); nothing is simulated.
* **What is processed:** de-identified evidence values (e.g. "lactate = 4.2 mmol/L") and risk percentages only (no identifiers, dates or dataset names). With the local backend nothing leaves the computer, so the data-egress guard (open-access sources only; `llm.allow_credentialed_data`) is not needed; it still applies to the optional hosted backend.
* **Optional hosted backend.** `llm.backend: anthropic` still works for anyone with an API key (the SDK resolves credentials; nothing is read from disk, printed or stored). It is not used here: it costs money and no key is available.
* **Audit trail.** Every raw output goes to `outputs/llm_cache/narrations.jsonl` (model, revision, prompt, text, token counts, time). The cache key includes every generation setting, so a changed setting never reuses old text. Refusals, truncations and errors are recorded as outcomes. There is no silent model fallback.
* The checker's source hash is stored in `llm_check.json` and in the lock. **Any change to `llm/transcription.py` or `llm/controls.py` after the freeze is a methodology change and must be logged below by name** (a test fails if the code and the lock disagree).

### First live results (2026-10-06; frozen protocol; 40 alerts per source = 160 alerts per narrator)

| Narrator | Notes completed | Faithful by the 8 rules (95% CI, of completed) | Faithful, all 160 counted | Flagged notes, author audit | Passing notes with a slip the rules cannot see |
|---|---|---|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | 160 of 160 | 97.5% (94-99%) | 97.5% | 4 flagged, all genuine | 77 of 156 (49%) say a lab value "exceeded the model's threshold of 2.7%"; 11 say an item is "within the normal range" |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 73 of 160 (87 ran past 200 tokens) | 19.2% (12-30%) | 8.8% | 59 flagged: 49 genuine, 4 genuine with a wrong label, 6 false alarms | 4 of 14 invent a per-unit effect ("for every 418 hours of delay ..."), so at most 10 of 73 are clean (<= 13.7%) |

How to read it: (1) Qwen copies values, units and direction almost always, but about half of its passing notes also contain a misleading phrase (the 2.7% alert threshold attached to a lab value) that none of the eight pre-registered rules covers, so **97.5% is an upper bound on faithfulness**.
(2) TinyLlama mostly fails on direction (43 of 73 usable notes say an item "has not raised the risk" although the tool says it did), echoes the prompt, and half of its notes never finish. (3) The two checks are independent: Qwen narrated 25 of the 26 alerts that the computational check had flagged as unfaithful *faithfully*.
(4) These are 1-1.5 B-parameter models and a rule-based checker; the numbers say nothing about larger models. The audit is one reader's judgement (not independent); `outputs/llm_check_flags.jsonl` and `outputs/llm_flag_audit.json` let anyone redo it.

## Caveats

1. **FDA context: status depends on intended use, which this study did not establish.** The guidance in this folder (issued 29 Jan 2026) takes software out of the device definition only if it meets four
   criteria; Criterion 4 (the clinician can independently review the basis) is the glass-box one, and for single-recommendation software FDA intends enforcement discretion only if the other criteria are also
   met (pp. 10-11). Alarm or alert software for a life-threatening condition "such as stroke or sepsis" is listed as a device function (Example 11, p. 23) and Criterion 4(a) says FDA "does not consider
   software functions intended for a critical, time-sensitive task or decision to meet Criterion 4" (p. 14); decision support not intended for a critical, time-sensitive decision is assessed against Criterion 4
   elements (a)-(d) (pp. 14-15). The report presents both branches and decides neither (`report.intended_use` defaults to `unspecified`). The guidance's revision history notes a January 2026 correction on
   pp. 13-14 that deleted a reference to time-critical decision-making, so the wording may change: check the current FDA text. The glass-box framing of the proposal is unchanged.
2. **Acceptance thresholds are placeholders** (`report.min_top1_verified` etc.). No paper or guidance in the folder defines a numeric faithfulness threshold.
3. **Small demos.** MIMIC-IV has 81 alert cases and eICU has too few per hospital for hospital-level analysis. Treat them as pipeline demonstrations.
4. **Perturbing one variable at a time** can create clinically inconsistent inputs; verdicts describe the tool's behaviour on such inputs, not causal effects in patients.
5. **Epic Sepsis Model and Sepsis ImmunoScore are proprietary** and cannot be tested. LLM-written explanations: the transcription check ran with two small free local models (results above). Treat the pass rates as upper bounds from a rule-based checker with known blind spots, not as a statement about LLMs in general.
6. `data/mimic_iv.py` treats arterial and venous blood-gas values alike for pH/PaCO2 and uses PaO2 only when >= 50 mmHg; intubated patients are scored GCS 15 (unassessable = normal).
   These are approximations that can move individual labels in borderline cases (only the ventilator flag provably cannot change the SOFA >= 2 decision).

## Changes made after seeing results (for transparency)

The protocol was written before any result was inspected, with the exceptions below. Items 1-3 (round 1) were defects found in the method; items 4-8 (round 2, 2026-10-06) are one corrected claim plus deliberate additions; items 9-13 (round 3, 2026-10-06) replace the unaffordable paid narrator with free local models, patch the checker after a smoke test, reorganise the folder, and audit the first live results. Nothing in the computational check changed in rounds 2-3: headline numbers are identical (verified for the ML tool on all four sources in round 2; re-verified after the round-3 folder move, see CHANGELOG).

**Round 1 (2026-09-30)**


1. **Materiality floor.** The absolute floor for "the risk moved" was first 0.01, which exceeds the whole alert-risk scale (median 0.03) and demanded a ~30% relative
   change; the case-level verified share was 34% and jumped to 83% at a 5%-relative rule. It was replaced by 5% relative with a 0.001 floor. The report therefore shows the entire
   threshold curve rather than one number.
2. **Response-inversion control.** It first mirrored risk about a "normal patient", which collapsed every rule's risk to ~0 (flagged, but as *no effect* rather than *wrong direction*).
   It now mirrors about the tool's alert threshold.
3. **Training default.** `neg_subsample` defaulted to 0.25, which silently made risk scores non-calibrated; it is now 1.0.

**Round 2 (2026-10-06), logged by name**

4. **Regulatory callout, claim corrected.** The report said "this tool is evaluated as a time-critical alert", so a passing result "is not a route to the non-device CDS exemption". That assumed an intended use the study never established.
   The guidance's own wording turns on intended use (Example 11 concerns software that issues an *alarm or alert*; Criterion 4(a) concerns functions *intended for* a critical, time-sensitive task). The callout now states both branches with page references,
   marks neither as applying, and says the report does not decide regulatory status. `report.intended_use` default changed `time_critical_alert` -> `unspecified` (code and `default.yaml`). The sepsis focus and the glass-box framing are unchanged.
5. **Frozen protocol (new).** `configs/frozen.yaml` + SHA-256 lock + enforcement + tests; scope stated honestly above. Frozen at 2026-10-06T11:56:17Z, before any LLM output existed.
6. **LLM-explanation transcription check (new method, added after the computational results were known).** Checker rules, failure types, corruption controls, gates, narrator model (`claude-opus-5-5`, low effort), sample size (40 per source) and acceptance placeholder were fixed
   in `frozen.yaml` before the first LLM request. Credentials verified at run time; "not run" when the probe fails.
7. **Checker defects fixed before any live output existed** (found by the checker's own tests; logged because the checker hash is recorded): a "last 24 hours" lookback was read as a value; a mention could take the previous item's value; "sex (male)" counted twice;
   abbreviation capitalisation in the test templates; Unicode typography (SpO2 subscripts, micro sign, multiplication sign) now normalised. All before the freeze.
8. **Report restructure.** New Section 5 (two separate checks); old Sections 5-6 renumbered 6-7; a "what changed from version 1" note; protocol hash and probe status added to the reproducibility table. See `CHANGELOG.md`.

**Round 3 (2026-10-06), logged by name**

9. **Narrator changed: paid API -> two free local models (pre-registered config re-frozen).** The round-2 protocol named the paid `claude-opus-5-5`. It was never run (no key; the probe returned `credentials_missing`), so no output was ever produced under it.
   An API key is not affordable, so the narrators are now `Qwen/Qwen2.5-1.5B-Instruct` and `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (both Apache-2.0), pinned to commits `989aa798...` and `fe8a4ea1...`, run locally with greedy decoding, `max_new_tokens` 200 and batch size 16.
   New config keys: `llm.backend`, `llm.revisions`, `llm.max_new_tokens`, `llm.batch_size`, `llm.device`. `configs/frozen.yaml` was regenerated and re-frozen at 2026-10-06T12:31:10Z (sha256 `ecf5b171...`); the lock records the superseded round-2 lock (`88a966f5...`) and the checker's code hash.
   The sepsis focus, the glass-box framing and the computational check are unchanged. Consequence for data handling: a local model sends nothing anywhere, so the open-access egress guard is not applied to the local backend (it still guards the optional hosted backend).
10. **Checker patched after a smoke test, before any patient-derived narration.** Both narrators were run once on four *synthetic* cases (8 notes). The checker of round 2 got 5 of those 8 wrong: 3 false alarms (faithful notes flagged) and 2 real polarity errors reported under the wrong reason. Four defects were fixed in `llm/transcription.py`:
    (a) list markers ("1.", "-") and markdown were read as content (a "3." became an item's value); (b) numbers inside a labelled risk or threshold statement ("raised the risk by 3.4%") were taken as the value of the nearest item;
    (c) the descriptive "the model considers ..." was read as advice (now only the base form "consider", and not after "not"); (d) polarity: "has / does / is not raised / contribute / increase / elevate" and contractions now count (before, only "did not raise").
    The eight notes are in the unit tests verbatim with hand-assigned verdicts. The offline gate was re-run after the patch: specificity 100%, every corruption flagged, right reason 100% except `unit_swap` at 98.5% (7 of 480 terse-style texts: swapping `bpm` for `%` turns "heart rate = 112 %" into something that looks like a risk statement, so it is flagged as `risk_mismatch` instead of `unit_mismatch`).
    The patched checker (sha256 `3a58ce97...`) was frozen before the first patient-derived narration. The round-2 checker's hash was not recorded, so the before/after hashes cannot be compared.
11. **Report Section 5 rewritten for the local narrators.** Backend-aware wording, one cross-tab per narrator (the old code would have printed the "5.3" heading twice with two narrators), example narrations shown verbatim (first of each kind in sampling order, not hand-picked), and the checker-unchanged-since-freeze flag in the integrity line.
12. **Folder reorganised (no method change).** Papers, FDA documents, the owner's documents and the datasets moved into folders; default data paths changed to `../datasets/...` (paths are not part of the frozen protocol). `project-documents/organize_log.csv` lists every move; only regenerable caches were deleted.
    After the move the whole computational experiment was re-run under the frozen protocol and compared with the earlier `results.json`: of 3,466 values, the only difference is the run time.
13. **Audit and descriptive scans after the first live results (no verdict changed).** After the run every flagged note was read (63) and the notes that passed were scanned for three slips the eight rules do not cover: "within the normal range", the alert threshold attached to a lab value, and an invented per-unit effect (new `llm/audit.py`; `outputs/llm_flag_audit.json`; counts in `llm_check.json` and report Section 5).
    Findings: the flags are mostly right (53 genuine, 4 genuine with a wrong label, 6 false alarms: advice words inside "does not give advice" copied from the prompt), about half of Qwen's passing notes attach the alert threshold to a lab value, and 4 of TinyLlama's 14 passing notes invent per-unit effects. **The checker was not changed** (its hash still matches the lock): rewriting rules after seeing results would make the pass rate
    a moving target. Recommended for the next pre-registered version: new rules for item-level thresholds, "within the normal range" and invented per-unit effects, negation handling for advice words, and bare parenthetical thresholds. Also added: the report states the pass rate with truncated notes counted as failures, and labels example notes "Passed the eight rules" / "Flagged" rather than "faithful" / "unfaithful".

**Round 4 (2026-11-15): Phase 0 preflight for the full credentialed releases, before any experiment on them**

No model has been applied to full MIMIC-IV or eICU. These changes only make the loaders able to read the full releases and keep the demos apart.

14. **Paths split.** `paths.mimic_iv` / `paths.eicu` now point at the full releases (`../datasets/mimic-iv-3.1`, `../datasets/eicu-crd-2.0`, only the tables the loaders read, SHA-256 verified on download). The demos moved to `paths.mimic_iv_demo` / `paths.eicu_demo` and are unit-test fixtures only; they never enter a reported result. Tests changed accordingly (`test_tools_and_data.py`, `test_llm_check.py`).
15. **Cache fingerprint.** Cache files are now named `<key>_<fingerprint>_*.parquet`, where the fingerprint hashes the resolved source path, every Sepsis-3 setting and a loader version (`registry.LOADER_VERSION`). Before, pointing `mimic_iv` at the full release would have silently reused the demo cache.
16. **MIMIC-IV chartevents streamed and reduced per chunk; interval expansion vectorised.** The old code kept every raw vital-sign row with its free-text column in memory (tens of millions of strings on the full release) and expanded vasopressor and ventilation intervals hour by hour in Python loops. Check: on the demo the new loader's hourly frame and Sepsis-3 table are identical to the old one's (every column equal, 12,079 hourly rows, 140 stays). Rows with a missing start or end time are now dropped from interval expansion (the old code would have crashed on them; none exist in the demo).
17. **Stays with invalid times are dropped (found when the first full MIMIC-IV build crashed).** MIMIC-IV: stays with a missing ICU in/out time or out <= in are excluded (a missing out-time made the stay length undefined and crashed the grid build). eICU: stays with `unitdischargeoffset` missing or <= 0 are excluded; before, a zero-length stay was silently kept as a 1-hour stay. This changes the eICU **demo** cohort from 2,520 to 2,508 stays (12 stays discharged at minute 0), so the exploratory eICU-demo numbers above were computed on 12 extra zero-length stays; the full eICU-CRD has 1,211 such stays plus 2 with a negative offset. Counts are recorded in each loader's `LOAD_INFO`. MIMIC-IV demo output is unchanged. Also: lab rows are now mapped to ICU stays inside each chunk (identical result on the demo, much lower memory). `LOADER_VERSION` bumped so no earlier cache is reused.
18. **Era variable.** MIMIC-IV stays carry `era` = the patient's `anchor_year_group` (the only real-time signal after date shifting). It is exact for stays in the patient's anchor year and approximate otherwise.

**Round 5 (2026-11-15): pre-registration v1 (`preregistration.yaml`, git tag `prereg-v1`), logged by name**

19. **Label rule for confirmatory runs: ricu defaults (primary); the old rule becomes named sensitivity S1.** `sepsis3.rule = ricu`: first suspected-infection window only, SOFA increase >= 2 over its running minimum from 48 h before to 24 h after suspicion (ricu `sep3` defaults, read on the ricu reference pages). Loaders compute both rules (`sepsis_*`, `sepsis_*_v1`, `sepsis_label_v1`). Before/after on the full data (Phase 0, comparable cohort): MIMIC-IV 7.3% -> 5.96%; eICU 5.6% -> 5.4% (published 5.6% and 4.7%). Demo counts: MIMIC-IV demo 40 -> 34 septic stays, eICU demo 302 -> 238. The eICU gap of 0.7 points to Rockenschaub et al. is accepted as within the published range (4.6-8%) and was **not investigated** (antibiotic concept and hospital exclusion untested); every eICU result is proxy-based (antibiotic-only suspicion).
20. **Protocol values changed for the study:** `verify.max_cases_per_dataset` 5000 -> 20000, `verify.n_retrain_models` 5 -> 20, `report.n_boot` 1000 -> 2000; new `sepsis3.rule`, `ricu_sofa_before_h`, `ricu_sofa_after_h`. `configs/frozen.yaml` re-frozen with `freeze --force` (the lock keeps the superseded lock).
21. **New `glassbox.study` package** (cohort rules after Rockenschaub et al. 2024; tools `xgb_full`, `xgb_nomeas`, `xgb_measonly`, `lr_coef`, `gru_ig`; per-alert lab-value faithfulness; E1-E4 runner that refuses a confirmatory run unless `preregistration.yaml` matches `configs/prereg.lock.json`; Phase 4 analysis). Dry-run on PhysioNet A validation patients and the demos only, before the freeze.
22. **Citation and data-safety fixes (no method change):** npj Digit Med 2025 review is 8:190 (was printed 8:19 in the PI package); the "43 studies" figure from the BMC 2026 review removed (its numbers are misattributed); `registry.py` no longer equates the BMC review's Emory cohort with Challenge set B; `scripts/make_pi_package.py` is pinned to the open demo zips and refuses to run otherwise (after item 14 its default paths would have read the credentialed releases into an emailed package). The FDA transparency paper is cited as Mehta V, Komanduri A, et al.; the medRxiv preprint (Yamamoto et al.) as a not-peer-reviewed preprint about mortality; Wong et al. 2021 as abstract-only.
23. **Git repository created** (`.gitignore` excludes data, caches, models, row-level tables, `*.parquet` and LLM narrations of patient-derived values). No remote.
24. **PhysioNet hourly row counts differ from Reyna et al. 2020 Suppl. Table 1** (set A 790,215 vs 739,663; set B 761,995 vs 684,508) while patient and septic counts match exactly. Our counts are the published files as downloaded (`data/MANIFEST.json`). Not explained; labels are unaffected.

## Confirmatory study results (prereg-v1, 2026-11-15)

Full write-up: `paper_draft.md` (PDF: `paper/paper.pdf`, rebuilt with `python scripts/build_paper_pdf.py`; Section 5 compares seven published sepsis XAI tools, notes in `research/lit_notes/E_deployed_sepsis_xai.md`); report section 8 in `outputs/compliance_report.html` / `.md`; numbers in `outputs/study/analysis.json`, tables in `outputs/study/tables/`, figures in `outputs/study/figures/`. LVF = share of lab-citing alerts whose cited labs are all true to their value (normalising them lowers the risk by >= 5% relative).

**The primary hypothesis was not supported, contrary to the working thesis:** LVF did not fall at new hospitals while accuracy did.

| Dataset (xgb_full) | Lab-citing alerts | LVF (95% CI) | AUROC | LVF without measurement features |
|---|---|---|---|---|
| PhysioNet A test (internal) | 374 | 63.1% (58.6-67.9) | 0.846 | 95.4% |
| PhysioNet B (new hospital) | 1,528 | 62.6% (60.1-65.1) | 0.794 | 94.2% |
| MIMIC-IV (same hospital, later eras) | 8,673 | 72.5% (71.6-73.5) | 0.796 | 91.0% |
| eICU (new hospitals; proxy labels) | 7,767 | 83.1% (81.9-84.3) | 0.732 | 91.2% |

* H1 (primary): B - A = -0.5 points (-6.0 to 5.0); eICU - A = +20.0 points (15.1 to 25.2). Not supported.
* H2 supported: same hospital, later eras, LVF 75.7% (2008-2010) to 69.9% (2020-2022), slope -0.076 log-odds per era (-0.108 to -0.044), AUROC flat.
* H3 supported: without measurement features LVF on A test +32.3 points (26.8 to 37.3), AUROC cost 0.013 (0.002 to 0.025).
* H4 not supported (opposite direction: the full model had no transport drop to shrink). H5 supported: retrain agreement kappa 0.486 (eICU) vs 0.560 (A test).
* Lactate citations are value-faithful in 20-42% of alerts and 98-99% of their failures are measurement-driven; bilirubin 3-12%. The higher eICU rate mostly reflects fewer lactate citations there (13% of lab claims vs 36% on A test); this decomposition is descriptive, not pre-registered.
* Controls: rule tools 100%, measurement-only model 0%, diagnosticity 92.7-97.2% (chance 50%), evidence-ignoring model 0%, inverted model 89.8% wrong direction.

**Round 6 (2026-11-15): execution notes, logged by name**

25. **Confirmatory run restarted once.** The first launch was killed when the terminal session ended (log stopped while loading MIMIC-IV; no output files were written or inspected). It was relaunched unchanged as a detached process with the same frozen protocol and lock.
26. **GRU retrains (E4) use at most 4 epochs** (main GRU: 6), as fixed in the frozen code (`study/run.py`, committed under `prereg-v1`) but not stated in `preregistration.yaml`.
27. **Not pre-registered, reported as descriptive:** the lab-mix decomposition of the eICU result, and per-lab measurement-driven shares by dataset.
28. **Reproducibility check.** Clean re-run (2026-11-15, `scripts/clean_rerun.py`: caches deleted, rebuilt, study and analysis re-run): all 758 values of `run_info.json` identical; 2,095 of 2,099 values of `analysis.json` identical; the 4 others are the eICU variational-Bayes mixed model, differing after the 8th decimal (optimiser noise). Every reported number is reproduced at its reported precision (`outputs/study/rerun_check.json`).
29. **New code after the freeze, no method change:** `study/figures.py`, `study/report.py` (report section 8), `scripts/clean_rerun.py` (cache-cleared re-run and value-by-value comparison).
30. **Exploratory split explanations (after prereg-v1; not a pre-registered test).** `study/split.py` splits the same model's TreeSHAP contributions into "value" and "draws" items per lab and re-verifies the same alerts (`outputs/study/split_explanations.json`). The grouped explanation reproduces the confirmatory per-alert verdicts exactly on all four datasets. Lactate citations become draws items in 97.8-99.5%; value items pass the value test in 95.1-98.1%; draws items pass the removal test in only 36.5-40.5%. Added to answer the reviewer objection that grouping drives the result.
31. **ACM sigconf paper** (`paper/acm/main.tex`, `references.bib`, compile on Overleaf; local preview `paper/acm/preview.pdf` via `scripts/build_acm_preview.py`), new icon diagrams (`scripts/make_acm_diagrams.py`, Tabler icons MIT), TRIPOD+AI map (`paper/acm/TRIPOD_AI_checklist.md`). Affiliations: Muffakham Jah College of Engineering and Technology; King Fahd University of Petroleum and Minerals.
32. **Revision after review (December 2026, exploratory, after prereg-v1).** `study/revision.py` -> `outputs/study/revision.json`: thinning (keep the latest draw) and feature-level count edits; harder checker control with XGBoost trained on synthetic outcomes mixing lactate value and draws in known proportions (share recovered, Spearman 0.96-0.98); lab-mix-standardized per-citation rates (eICU advantage +20.0 -> +3.3 points); retrain spread (58-85% at the training hospital; 54-65% of alerts flip); calibration and alert sensitivity with and without measurement features; denominators (49,982 lab citations, 23,425 testable). Confirmatory per-alert verdicts reproduce exactly. Paper rewritten with the bundled-label framing, softened conclusion, appendix A-F and a cleaned bibliography (32 entries, all cited). New figures fig3_fair and fig5_checks (scripts/make_acm_charts.py).

## Layout

```
configs/default.yaml        working defaults (paths, protocol, report settings)
configs/frozen.yaml         the frozen protocol thresholds (+ frozen.lock.json: SHA-256 and time)
src/glassbox/
  schema.py                 20 canonical variables + Sepsis-3/SIRS/qSOFA reference values (the clinical anchor)
  data/                     sources (zip/folder), physionet2019, mimic_iv, eicu, sofa, sepsis3, registry
  windows.py                CaseBatch: the raw 24 h evidence a tool receives
  tools/                    base (interface), rules, features, xgb_tool, explainers
  verify/                   perturb, effects, faithfulness, controls, robustness, stats
  evaluate/metrics.py       AUROC/AUPRC and the PhysioNet 2019 normalised Utility Score
  pipeline.py experiments.py cli.py     training, all experiments, command line
  frozen.py                 freeze / verify / load the frozen protocol
  llm/                      facts (what the tool said), transcription (checker), controls (known-answer tests), narrate (free local model backend + optional API, run-time probe), audit (descriptive post-hoc scans), run
  report/                   document (content), charts, render (HTML + Markdown)
scripts/make_pi_package.py  builds ../for-PI: a 3-page PDF data overview, an Excel workbook of real samples + data dictionary, and an email draft (open-access data only; every number recomputed from the data on disk)
tests/                      97 tests: verifier known answers, SHAP additivity, loaders, statistics, transcription checker (templates, paraphrases, real local-LLM outputs), narrator + probe (fakes), frozen lock and chain of custody, smoke tests
```

## Adding a tool

Subclass `glassbox.tools.base.Tool`: implement `predict(batch) -> risk in [0, 1]` and `attribution(batch) -> (N, n_evidence)` (your explanation's signed contributions, from which the top-k
risk-raising items are cited), set `threshold`, and add it to `tools` in `experiments.run_all`. A `CaseBatch` holds the raw look-back window (`X`: N x 24 h x 20 variables, NaN = not
measured) and static context (`S`); your tool does its own feature engineering, so the verifier can edit "the evidence" the way an audit would. An LLM-based tool fits the same interface
(render `X` to text, parse the cited evidence back into `attribution`); note the data-use restrictions above before sending credentialed data to an API.

## Compute

The computational check runs on a laptop CPU in a few minutes (training ~20 s). The LLM narration check runs two 1-1.5 B-parameter models on the CPU: roughly an hour once, then it is cached. The installed `torch` here is a CPU build; a CUDA build
would make narration much faster, and `llm.device: cuda` then uses the GPU (a 4 GB laptop GPU fits both models in 16-bit). Larger open-weight models are a natural extension (add them to `llm.models` and pin `llm.revisions`; `tool.device: cuda` also works for the XGBoost tool).

## References used to design the code

Zaman & Srivastava, *A Causal Lens for Evaluating Faithfulness Metrics* (EMNLP 2025); Shen et al., *FaithCoT-Bench* (ICLR 2026); Jiang et al., *RobustX* (IJCAI 2025);
Moll et al., *Evaluating Reasoning Faithfulness in Medical VLMs* (ML4H 2025); Singer et al., Sepsis-3 (JAMA 2016); Reyna et al., PhysioNet/CinC 2019 (Crit Care Med 2020);
the npj Digit. Med. 2025 review of sepsis prediction validation; the BMC MIDM 2026 XAI review; Wong et al. (JAMA Netw Open 2026); FDA CDS guidance (29 Jan 2026).

**Round 7 (December 2026): co-author review of the Journal of Medical Systems version, exploratory, logged by name**

33. **Label duration check (`study/label_check.py` -> `outputs/study/label_check.json`).** PhysioNet septic records end a median of 10 hours after the label turns positive (about 3 hours after onset); in MIMIC-IV and eICU the label stays positive until discharge or the 168-hour follow-up limit (median 111 and 79 positive hours per septic stay). With MIMIC-IV and eICU septic records cut 10 hours after the label turns positive, AUROC falls from 0.796 to 0.616 and from 0.732 to 0.550, utility is unchanged, and lab-value faithful alerts change by at most 0.1 points (72.4% and 83.2%). The same script gives the AUROC of the 20 E4 retrains (0.829-0.848, 0.776-0.808, 0.784-0.804, 0.721-0.741) and confirms the lactate share of tested lab citations (34.7% at the training hospital, 12.9% in eICU).
34. **Era check (`study/era_check.py` -> `outputs/study/era_check.json`).** MIMIC-IV AUROC by era stays flat with PhysioNet-style records (0.605-0.624); the AUROC cost of removing measurement features is 0.021 in MIMIC-IV and 0.006 in eICU with those records. Figure 3a now shows both AUROC values.
