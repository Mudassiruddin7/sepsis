# Changelog

## Report v3 (2026-10-06, later the same day)

**Changed: the narrator is now free and local.** The paid `claude-opus-5-5` named in v2 was never run (no API key; probe `credentials_missing`) and an API key is not affordable. The live check now uses two open-weight models run on the local computer
(`Qwen/Qwen2.5-1.5B-Instruct`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`; Apache-2.0; pinned commits; greedy decoding; no key, no fee, nothing sent over a network). Availability is verified by really generating text at run time. The protocol was re-frozen (lock sha256 `ecf5b171...`,
2026-10-06T12:31:10Z; the lock keeps the superseded v2 lock). The optional hosted backend still exists but is not used.

**Added**
- *First live results* (report Section 5, README "First live results"): Qwen 97.5% faithful by the eight rules (160 of 160 notes completed); TinyLlama 19.2% of the 73 completed notes (87 of 160 never finished), 8.8% counting every note.
- *Audit of the results:* all 63 flagged notes were read (53 genuine, 4 genuine with a wrong label, 6 false alarms) and passing notes were scanned for three slips the eight rules cannot see: about half of Qwen's passing notes attach the 2.7% alert threshold to a lab value (11 also call an item "within the normal range"), and 4 of TinyLlama's 14 passing notes invent per-unit effects.
  So **both pass rates are upper bounds**. The checker was deliberately not changed after the results were seen; recommended rule additions are listed in the README (item 13).
- Checker patched *before* the first patient-derived narration, after a smoke test on four synthetic cases found it wrong on 5 of 8 real notes (list numbers and risk percentages read as item values; "the model considers" read as advice; "has not raised" missed). Logged in the README (item 10).
- Lock file now records the checker's code hash and the lock it replaced; a test fails if the checker changes after the freeze. Report: per-narrator tables, verbatim examples, one "5.3" cross-tab per narrator (the old code would have printed it twice), "what changed" note for v3, limitations rewritten for local greedy models.
- Tests 63 -> 97. Packaging: `pip install -e .[llm-local]`.

**Folder reorganised:** `papers/` (17 PDFs, 5 topic folders), `regulation/`, `project-documents/`, `datasets/`, `glassbox/`; move log in `project-documents/organize_log.csv`; only regenerable caches deleted. The computational experiment was re-run afterwards: of 3,466 values only the run time differs.

**Unchanged:** the computational method and every number in Sections 1-4, the datasets, the sepsis focus, the glass-box framing and the research-statement structure.

## Report v2 (2026-10-06)

**Corrected claim**
- *Regulatory callout.* v1 said the tool "is evaluated as a time-critical alert", so a passing result is "not a route to the non-device CDS exemption". That assumed an intended use the study never established.
  v2 states what the FDA guidance (29 Jan 2026) says for each branch (alarm/alert: Example 11, p. 23 and Criterion 4(a), p. 14; non-time-critical decision support: Criterion 4 elements (a)-(d), pp. 14-15), marks neither as applying,
  and says the report does not decide regulatory status. `report.intended_use` now defaults to `unspecified`. Sepsis focus and glass-box framing unchanged.

**Added**
- *Frozen protocol:* `configs/frozen.yaml` + `configs/frozen.lock.json` (SHA-256, frozen 2026-10-06T11:56:17Z). Run commands refuse a modified file; `--unfrozen` marks outputs exploratory. Transcription-check settings are pre-registered
  (frozen before any LLM output existed); computational-check settings are frozen at their v1 values (not strictly pre-registered: three post-hoc corrections, listed in the README).
- *LLM-explanation transcription check* (`python -m glassbox llm-check`, report Section 5), shown beside the unchanged computational check. Deterministic checker, eight failure types, known-answer validation (passed: 100% specificity, 100% right-reason
  sensitivity on 3,840 corrupted texts). Credentials are verified with a real request at run time.
  **Live status in this release: not run.** The probe at 2026-10-06T11:58:17Z returned `credentials_missing`, so no LLM-written explanation exists and no claim is made about any LLM's transcription accuracy.
- Report: "what changed" note; Section 5 (new), Sections 6-7 renumbered; protocol hash and probe status in the reproducibility table. Tests 35 -> 63.

**Unchanged:** the computational method, its thresholds and its results (Sections 1-4: headline numbers identical, same seed and model), the datasets, and the research-statement structure.

**Why:** the callout asserted more than the guidance supports; the proposal's second contribution (LLM-written explanations in a glass-box setting) needs a check of the *words* as well as of the model; and thresholds that decide a verdict should not be adjustable after the fact without leaving a trace.

## Report v1 (2026-09-30)
Initial codebase and compliance report: Sepsis-3 labels for MIMIC-IV and eICU demos, PhysioNet 2019, perturbation verifier, known-answer controls, robustness, report.
