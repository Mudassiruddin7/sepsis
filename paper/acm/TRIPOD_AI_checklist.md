# TRIPOD+AI reporting map (draft)

Reference: Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction
models that use regression or machine learning methods. BMJ 2024;385:e078378. doi:10.1136/bmj-2023-078378.

This study is an **audit of explanations** of prediction models, not the development of a new clinical model, so several
TRIPOD+AI items apply only partly. The map is organised by the checklist's topics; before submission, copy each entry into
the official checklist form and add its item number. "main.tex" sections refer to `paper/acm/main.tex`.

| TRIPOD+AI topic | Where it is reported | Status |
|---|---|---|
| Title identifies a prediction-model study, the population and the outcome | Title; abstract | Partly: title names sepsis alerts and the question; consider adding "audit" in the subtitle of the journal version |
| Structured abstract | Abstract | Done (background, gap, method, data, results with numbers, conclusion) |
| Background and rationale | Sec. 1, Sec. 2 | Done |
| Objectives (development, validation, or both) | Sec. 1 (question), contributions list | Done: external validation of explanations, plus model variants |
| Data sources, setting, dates | Sec. 4 Data and cohorts; Table 2; Fig. 2 | Done (PhysioNet 2019 sets A/B, MIMIC-IV 3.1 2008-2022, eICU-CRD 2.0 2014-2015) |
| Eligibility criteria and participants | Sec. 4 (Rockenschaub cohort rules); Table 2 stays | Done |
| Data preparation | Sec. 3.1, Sec. 4 (24 h windows, hourly grid) | Done; full code in `src/glassbox/data/` |
| Outcome definition and timing | Sec. 4 Labels (ricu Sepsis-3; Challenge labels) | Done; eICU proxy stated |
| Predictors | Sec. 3.1, Sec. 4 Models (20 variables, window features) | Done |
| Sample size | Sec. 4; power note in `preregistration.yaml`; Limitations | Done (no formal sample-size calculation; power note pre-registered) |
| Missing data | Sec. 3.2 (missingness is the object of study); Sec. 4 (imputation in variants) | Done |
| Analytical methods (models, explanations, statistics) | Sec. 3, Sec. 4 Models, Pre-registration and statistics | Done |
| Class imbalance | Not addressed explicitly | **To add**: state that no resampling was used (negatives kept, `neg_subsample = 1.0`) |
| Fairness | Not analysed | **To add** as a limitation (no subgroup analysis by sex, age or race) |
| Model output and thresholds | Sec. 4 Models and alerts (utility-maximising threshold) | Done |
| Training versus evaluation data | Sec. 4; Fig. 2 | Done (train only on PhysioNet A; all else external) |
| Ethical approval | Ethics and Data Availability | Done |
| Funding | Not stated | **To add** (state "no specific funding" if true) |
| Conflicts of interest | Not stated | **To add** |
| Protocol | `preregistration.yaml`; Sec. 4 | Done (frozen, tagged `prereg-v1`) |
| Registration | Sec. 4 | Partly: locked locally by git tag and checksum; no public registry entry, state this plainly |
| Data sharing | Ethics and Data Availability | Done (PhysioNet credentialed access; no redistribution) |
| Code sharing | Ethics and Data Availability | Done (to be released with the paper) |
| Patient and public involvement | Not done | **To add** a sentence stating that there was none |
| Participant flow and characteristics | Table 2 (stays, septic counts); `outputs/phase0/` | Partly: add a cohort flow diagram or table with each exclusion step (counts are in `outputs/phase0/label_audit.json` and `outputs/study/run_info.json`) |
| Model performance with uncertainty | Table 2 (AUROC, utility, LVF with 95% CI) | Partly: AUROC has no CI in Table 2 except the paired accuracy-cost CI; add calibration if the venue asks |
| Interpretation and implications | Sec. 6 | Done |
| Limitations | Sec. 6 Limitations | Done |
| Usability of the model in practice | Sec. 6 (design consequence) | Done |
