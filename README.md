<h1 align="center">Do Sepsis Alert Explanations Reflect Lab Values or Lab Orders?</h1>

<p align="center">
  <b>Mohammed Mudassir Uddin</b>, Muffakham Jah College of Engineering and Technology, Hyderabad<br>
  <b>Hamdi Al-Jamimi</b>, King Fahd University of Petroleum and Minerals, Dhahran
</p>

<p align="center">
  <a href="preregistration.yaml"><img alt="Pre-registered" src="https://img.shields.io/badge/pre--registered-prereg--v1-2f6fd0"></a>
  <img alt="Alerts audited" src="https://img.shields.io/badge/alerts%20audited-45%2C246-1a9b70">
  <img alt="Hospitals" src="https://img.shields.io/badge/hospitals-121-7b62c9">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/license-MIT-555555"></a>
</p>

Sepsis alert tools increasingly tell clinicians **why** an alert fired, often by naming a lab such as lactate. A lab result carries two signals, though: **the measured value** and **the decision to draw the test**. A model can learn from both, while the explanation shows them under one name, and a clinician reads that name as the lab value.

This repository holds the code, the frozen pre-registration and the aggregate results behind a study that checks, alert by alert, which of the two signals a cited lab really carries.

<p align="center">
  <img src="outputs/study/figures/fig1_verifier_4k.png" alt="One lactate citation checked with a value test and a draws test" width="100%">
</p>
<p align="center"><i>One alert, one cited lab, two tests. Fixing the lactate level barely moves the risk; removing the draws does. The label says "lactate", but the model responded to lactate being drawn.</i></p>

---

## At a glance

| | |
|---|---|
| **Question** | When a sepsis alert names a lab, does the lab's level drive the alert, or the fact that it was drawn? |
| **Method** | Edit each cited lab twice, once on its value and once on its draws, and record which edit moves the predicted risk |
| **Data** | PhysioNet/CinC 2019 (2 hospitals), MIMIC-IV 3.1 (same hospital, later years), eICU-CRD 2.0 (119 hospitals) |
| **Scale** | 45,246 alerts from models trained at one hospital and applied unchanged to 121 hospitals |
| **Headline** | Lactate citations were supported by the lactate value in only **20% to 42%** of alerts |

---

## How the check works

| Edit | What changes | What it answers |
|---|---|---|
| **Value edit** | Abnormal results of the cited lab are set to a normal reference value; the draws stay | Does the lab's **level** drive the alert? |
| **Draws edit** | Every result of the cited lab is removed | Does the fact that the lab **was drawn** drive the alert? |
| **Thinning** | Only the latest draw is kept | Does **how often** it was drawn matter? |
| **Count edit** | The draw count is set to one | Same question, on the count feature alone |

A citation is **value-faithful** when the value edit lowers the predicted risk by at least 5%. When only the draws edit moves the risk, the citation is **draw-driven**. The 5% threshold is relative to the alert's own risk, because alert-level risks are small; the ranking of the four settings is the same at every threshold from 1.25% to 20% (paper, Appendix H).

<p align="center">
  <img src="outputs/study/figures/fig2_design_4k.png" alt="Study design: train at one hospital, test unchanged in three settings, audit every first alert" width="100%">
</p>
<p align="center"><i>Study design. Models are trained once at one hospital, frozen, and audited unchanged in three settings.</i></p>

---

## Main results

<p align="center">
  <img src="outputs/study/figures/fig3_fair_hires.png" alt="Accuracy falls at new hospitals while value-faithful citations stay level once the lab mix is equal" width="100%">
</p>
<p align="center"><i>Accuracy falls at new hospitals, while value-faithful citations stay level once the mix of cited labs is held equal. Open markers show AUROC with MIMIC-IV and eICU septic records cut as in PhysioNet.</i></p>

| Setting | Lab-citing alerts | Lab-value faithful alerts (95% CI) | AUROC | Without measurement features |
|---|---:|---:|---:|---:|
| Training hospital (PhysioNet A, held-out patients) | 374 | 63.1% (58.6 to 67.9) | 0.846 | 95.4% |
| New hospital (PhysioNet B) | 1,528 | 62.6% (60.1 to 65.1) | 0.794 | 94.2% |
| Same hospital, later years (MIMIC-IV) | 8,673 | 72.5% (71.6 to 73.5) | 0.796 | 91.0% |
| 119 new hospitals (eICU-CRD, proxy labels) | 7,767 | 83.1% (81.9 to 84.3) | 0.732 | 91.2% |

MIMIC-IV and eICU labels stay positive until discharge, while PhysioNet septic records end about three hours after onset. With MIMIC-IV and eICU septic records cut the same way, AUROC is 0.616 and 0.550 and the explanation results do not change (`outputs/study/label_check.json`).

**What the numbers say**

1. **Lactate follows the order, not the level.** Lactate citations were value-faithful in 20% to 42% of alerts. For nearly all of the rest, removing the draws moved the risk, while keeping a single draw or lowering the draw count rarely did.
2. **A design choice fixes it at a small cost.** Removing draw counts and recency raised value-faithful alerts from 63.1% to 95.4% at the training hospital, while AUROC fell by only 0.013.
3. **Hospitals mattered less than expected.** Contrary to the pre-registered hypothesis, accuracy fell at new hospitals but explanation behavior did not: with the lab mix held equal, value-faithful citations ranged only from 77.8% to 81.8%.
4. **Single verdicts are fragile.** Across 20 equally accurate retrains, the verdict for a single alert changed in more than half of cases, so a verdict should be reported with its retrain spread.

<p align="center">
  <img src="outputs/study/figures/fig4_labs_hires.png" alt="Value-faithful rate by lab and dataset, with and without measurement features" width="92%">
</p>
<p align="center"><i>Value-faithful rate for each cited lab. Without measurement features (b), lactate rises from 20%–42% to 95%–99% and bilirubin from 3%–12% to 66%–75%.</i></p>

---

## Can the checker be trusted?

The checker was tested on models whose true reasons are known before it was applied to real ones.

<p align="center">
  <img src="outputs/study/figures/fig5_checks_hires.png" alt="Drift over later years, recovery of known value and draw mixes, and spread across retrains" width="100%">
</p>
<p align="center"><i>(a) Drift at the same hospital over later years. (b) Each dot is one citation from a model trained on a known mix of value and draws; the checker's estimate tracks the true share. (c) Spread of the verdict across 20 retrains.</i></p>

- Rule-based tools, which explain themselves correctly by construction, passed every citation. A model edited to ignore its inputs failed every one.
- On synthetic outcomes that mix the lactate value and the draw count in known proportions, the median estimate stayed within 0.03 of the true share, with individual estimates spread widely around it (for example 0.24 to 0.67 at a 50% mix).
- High scores on these controls are expected, not a sign of overfitting: each control was built so that its answer is known.

---

## Repository layout

```
preregistration.yaml     frozen study protocol (SHA-256 in configs/prereg.lock.json, git tag prereg-v1)
configs/                 default settings, frozen thresholds and their locks
src/                     the glassbox package: the checker and the study code
  data/                  loaders for PhysioNet 2019, MIMIC-IV and eICU-CRD; SOFA and Sepsis-3 labels
  tools/                 models under test and their explanations
  verify/                value, draws and control edits; per-citation verdicts; statistics
  study/                 cohort rules, confirmatory run, analysis, later exploratory analyses
tests/                   unit and smoke tests
scripts/                 figure and diagram builders; clean re-run check; co-author review checks
outputs/                 aggregate results only (JSON, CSV, figures, run logs)
  study/                 every number in the paper; figures/ holds the paper's figures
```

---

## Reproduce the study

<details>
<summary><b>1. Get the data</b> (none of it is included here)</summary>

| Dataset | Access |
|---|---|
| PhysioNet/CinC Challenge 2019, sets A and B | Open: <https://physionet.org/content/challenge-2019/> |
| MIMIC-IV 3.1 | Credentialed PhysioNet access: <https://physionet.org/content/mimiciv/3.1/> |
| eICU-CRD 2.0 | Credentialed PhysioNet access: <https://physionet.org/content/eicu-crd/2.0/> |

Default locations are the `paths` entries in `configs/default.yaml` (`../datasets/...`). Point them at your copies.
</details>

<details>
<summary><b>2. Install</b> (Python 3.10 or newer)</summary>

```bash
pip install -e ".[dev]" torch statsmodels
```

The package is imported as `glassbox`; its code sits directly in `src/` (see `pyproject.toml`).
</details>

<details>
<summary><b>3. Run</b></summary>

```bash
python -m glassbox.study.run            # confirmatory run; refuses to start unless preregistration.yaml matches its lock
python -m glassbox.study.analysis       # statistics -> outputs/study/analysis.json
python -m glassbox.study.revision       # exploratory analyses added after review -> outputs/study/revision.json
python -m glassbox.study.split          # exploratory split explanations
python -m glassbox.study.mixed_pairs    # checker control with known value and draw mixes
python -m glassbox.study.label_check    # label-duration and retrain-accuracy checks
python -m glassbox.study.era_check      # AUROC by MIMIC-IV era with PhysioNet-style records
python scripts/make_acm_charts.py       # data figures -> outputs/study/figures/
python scripts/coauthor_checks.py       # December 2026 co-author review numbers
python -m glassbox.study.review3        # 27 December 2026 review analyses (add mimic or mimic_retrains to run those)
python -m pytest                        # tests
```

The confirmatory run took about 48 minutes on a laptop CPU. A clean re-run from empty caches reproduced every reported number (`outputs/study/rerun_check.json`).
</details>

---

## Pre-registration

The protocol in `preregistration.yaml` was frozen on 15 November 2026, before any model was applied to MIMIC-IV or eICU-CRD, and tagged `prereg-v1`. Its SHA-256 is stored in `configs/prereg.lock.json`, and the study runner checks it before starting. The file is stored with Windows line endings, exactly as it was hashed, so `sha256sum preregistration.yaml` reproduces the locked value. Analyses added later, including those that answer the co-author review below, are labeled exploratory.

## Co-author review (December 2026)

The Journal of Medical Systems version was reviewed by the co-author. Each question, its answer and the evidence in this repository are below. All of these analyses came after the pre-registration and are exploratory; none changed a confirmatory verdict.

| Question | Answer | Evidence |
|---|---|---|
| How were hourly labels built for MIMIC-IV and eICU? | Positive from six hours before Sepsis-3 onset, as in PhysioNet, but kept positive until discharge or the 168-hour limit; PhysioNet septic records end about three hours after onset (median 10 positive hours, against 111 in MIMIC-IV and 79 in eICU). With MIMIC-IV and eICU septic records cut the PhysioNet way, AUROC is 0.616 and 0.550 instead of 0.796 and 0.732, utility is unchanged, and lab-value faithful alerts move by at most 0.1 points. MIMIC-IV AUROC by era stays flat with cut records (0.605 to 0.624). | `src/study/label_check.py`, `src/study/era_check.py`, `outputs/study/label_check.json`, `outputs/study/era_check.json` |
| Was set B seen before the lock, and what does `prereg-v1` fix? | Set B and the set A test patients were analyzed in the September and October 2026 development runs, as `prior_exposure` in `preregistration.yaml` records, so the set B arm of H1 is not a blind test. The lock came before any model was applied to the full MIMIC-IV and eICU-CRD releases and fixes the hypotheses, cohort and label rules, the 5% threshold, the 24-hour window, three reasons per alert, the 20,000-alert cap and its seed, the 20 retrains and the analysis plan. The registration is self-attested (git tag plus SHA-256 lock, no external registry). | `preregistration.yaml`, `configs/prereg.lock.json` |
| How were the 20,000 alerts chosen? | Simple random sample of first alerts, without replacement, seed 2026, not stratified; only MIMIC-IV and eICU exceeded the cap. | `src/pipeline.py` (`first_alert_rows`), `preregistration.yaml` (`cap_per_dataset`) |
| Which denominator gives "36% lactate"? | None; the correct share of tested lab citations is 34.7% (159 of 458) at the training hospital and 12.9% (1,263 of 9,827) in eICU. The adjusted eICU difference is +3.34 points, so +3.3 is right. | `outputs/study/label_check.json`, `outputs/study/revision.json` |
| Did sensitivity stay within 1.5 points without measurement features? | Yes; the largest change is 1.48 points (89.16 to 87.68, 71.21 to 72.64, 98.14 to 98.26, 86.41 to 87.11). | `outputs/study/revision.json` (`alerting`) |
| How accurate were the 20 retrains? | AUROC 0.829 to 0.848, 0.776 to 0.808, 0.784 to 0.804 and 0.721 to 0.741, within 0.032 of each other in every dataset, while lab-value faithful alerts range from 58.1% to 84.6% at the training hospital. | `outputs/study/label_check.json` (`retrain_auroc`) |
| How was the true share in the mixed control computed? | From the generating formula alone, r·g/ḡ over r·g/ḡ + (1 − r)·h/h̄ (g: lactate above 2 mmol/L, h: log of one plus the draw count, ḡ and h̄: nonzero training means), never from the checker. Median true shares among cited cases are 0.22 and 0.46 at the 25% and 50% mixes. | `src/study/mixed_pairs.py`, `outputs/study/mixed_control_table.json` |
| Did draw items fail the draws edit in 36.5% to 40.5% of split explanations? | No. `split.py` counted a draw item as failed when the draws edit had not been run for it, which happens when the lab's latest value is normal. `compute_effects(..., missing_all_observed=True)` now runs that edit for every measured lab: draw items pass in 93.5% to 98.9% and value items in 95.1% to 98.1%. The confirmatory analysis does not use the option and is unchanged. | `src/verify/effects.py`, `src/study/split.py`, `outputs/study/split_explanations.json` |
| Why is MIMIC-IV AUROC only 0.616 with matched label durations, when the data come from the training hospital? | Not fully separated. Against the set A test patients, MIMIC-IV 2008 to 2010 has similar measurement rates and medians for most variables, records blood gases and glucose less often, and has matched-duration AUROC of 0.605 to 0.624 in every era, including 2008 to 2010. | `scripts/coauthor_checks.py variables`, `outputs/study/var_compare.json`, `outputs/study/era_check.json` |
| Where do the other figures added in this review come from? | Deletion test on lactate 97.5% to 98.9%; lab-mix-adjusted MIMIC-IV rates 80.4% (2008 to 2010) and 80.1% (2020 to 2022); value-only gain over 20 retrain pairs 21.8 points (2.7 to 32.3). | `scripts/coauthor_checks.py`, `outputs/study/lactate_edits.json`, `outputs/study/nomeas_retrains.json` |
| What does the checker add over a SHAP split, and is the lactate result stable? (27 Dec review) | The checker recovers known value shares within 0.03; the SHAP split gives 0.47 when the true share is 0. Lactate passes in a median of 20% to 33% of set A retrains (range 2% to 83%); pH and bicarbonate or sampled normal values do not change it. All 49,982 lab citations are grouped (45% draws only). | `src/study/review3.py` (`alerts`, `retrains`, `mixed`), `outputs/study/review3_*.json`, `scripts/make_review3_figure.py` |
| Does a model refitted on MIMIC-IV behave differently? | AUROC 0.773 (later MIMIC-IV), 0.705 (set B), 0.681 (eICU); across 20 retrains its lactate citations pass in a median of 88% to 91%, and every retrain passes more than half. Set A labels do not rise with the lactate value. | `src/study/review3.py` (`mimic`, `mimic_retrains`), `outputs/study/review3_mimic.json` |

## Data protection

MIMIC-IV and eICU-CRD are used under the PhysioNet Credentialed Health Data Use Agreement. This repository holds no patient-level data, no trained models and no row-level tables: only aggregate results, with every group of fewer than ten stays suppressed. `.gitignore` blocks data files, caches and per-alert tables.

## License and citation

Code is released under the MIT License (`LICENSE`). The method diagrams use Tabler Icons (MIT). The datasets keep their own licenses and are not redistributed. Citation details are in `CITATION.cff`; until the paper is published, please cite this repository.
