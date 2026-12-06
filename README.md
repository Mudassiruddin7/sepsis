<h1 align="center">Do Sepsis Alerts Cite the Lab Value or the Lab Order?</h1>

<p align="center">
  <b>Mohammed Mudassir Uddin</b>, Muffakham Jah College of Engineering and Technology, Hyderabad<br>
  <b>Hamdi Al-Jamimi</b>, King Fahd University of Petroleum and Minerals, Dhahran
</p>

<p align="center">
  <a href="paper/acm/paper.pdf"><img alt="Paper PDF" src="https://img.shields.io/badge/paper-PDF-b31b1b"></a>
  <a href="preregistration.yaml"><img alt="Pre-registered" src="https://img.shields.io/badge/pre--registered-prereg--v1-2f6fd0"></a>
  <img alt="Alerts audited" src="https://img.shields.io/badge/alerts%20audited-45%2C246-1a9b70">
  <img alt="Hospitals" src="https://img.shields.io/badge/hospitals-121-7b62c9">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/license-MIT-555555"></a>
</p>

Sepsis alert tools increasingly tell clinicians **why** an alert fired, often by naming a lab such as lactate. A lab result carries two signals, though: **the measured value** and **the decision to draw the test**. A model can learn from both, while the explanation shows them under one name, and a clinician reads that name as the lab value.

This repository holds the code, the frozen pre-registration and the aggregate results behind a study that checks, alert by alert, which of the two signals a cited lab really carries.

<p align="center">
  <img src="paper/acm/figures/fig1_verifier_4k.png" alt="One lactate citation checked with a value test and a draws test" width="100%">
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
  <img src="paper/acm/figures/fig2_design_4k.png" alt="Study design: train at one hospital, test unchanged in three settings, audit every first alert" width="100%">
</p>
<p align="center"><i>Study design. Models are trained once at one hospital, frozen, and audited unchanged in three settings.</i></p>

---

## Main results

<p align="center">
  <img src="paper/acm/figures/fig3_fair_hires.png" alt="Accuracy falls at new hospitals while value-faithful citations stay level once the lab mix is equal" width="100%">
</p>
<p align="center"><i>Accuracy falls at new hospitals, while value-faithful citations stay level once the mix of cited labs is held equal.</i></p>

| Setting | Lab-citing alerts | Lab-value faithful alerts (95% CI) | AUROC | Without measurement features |
|---|---:|---:|---:|---:|
| Training hospital (PhysioNet A, held-out patients) | 374 | 63.1% (58.6 to 67.9) | 0.846 | 95.4% |
| New hospital (PhysioNet B) | 1,528 | 62.6% (60.1 to 65.1) | 0.794 | 94.2% |
| Same hospital, later years (MIMIC-IV) | 8,673 | 72.5% (71.6 to 73.5) | 0.796 | 91.0% |
| 119 new hospitals (eICU-CRD, proxy labels) | 7,767 | 83.1% (81.9 to 84.3) | 0.732 | 91.2% |

**What the numbers say**

1. **Lactate follows the order, not the level.** Lactate citations were value-faithful in 20% to 42% of alerts. For nearly all of the rest, removing the draws moved the risk, while keeping a single draw or lowering the draw count rarely did.
2. **A design choice fixes it at a small cost.** Removing draw counts and recency raised value-faithful alerts from 63.1% to 95.4% at the training hospital, while AUROC fell by only 0.013.
3. **Hospitals mattered less than expected.** Contrary to the pre-registered hypothesis, accuracy fell at new hospitals but explanation behavior did not: with the lab mix held equal, value-faithful citations ranged only from 77.8% to 81.8%.
4. **Single verdicts are fragile.** Across 20 equally accurate retrains, the verdict for a single alert changed in more than half of cases, so a verdict should be reported with its retrain spread.

<p align="center">
  <img src="paper/acm/figures/fig4_labs_hires.png" alt="Value-faithful rate by lab and dataset, with and without measurement features" width="92%">
</p>
<p align="center"><i>Value-faithful rate for each cited lab. Without measurement features (b), lactate rises from 20%–42% to 95%–99% and bilirubin from 3%–12% to 66%–75%.</i></p>

---

## Can the checker be trusted?

The checker was tested on models whose true reasons are known before it was applied to real ones.

<p align="center">
  <img src="paper/acm/figures/fig5_checks_hires.png" alt="Drift over later years, recovery of known value and draw mixes, and spread across retrains" width="100%">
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
src/glassbox/            the checker and the study code
  data/                  loaders for PhysioNet 2019, MIMIC-IV and eICU-CRD; SOFA and Sepsis-3 labels
  tools/                 models under test and their explanations
  verify/                value, draws and control edits; per-citation verdicts; statistics
  study/                 cohort rules, confirmatory run, analysis, later exploratory analyses
tests/                   unit and smoke tests
scripts/                 figure, diagram and paper builders; clean re-run check
outputs/                 aggregate results only (JSON, CSV, figures, run logs)
  study/                 every number in the paper
paper/acm/               paper PDF, LaTeX source, bibliography, figures, TRIPOD+AI checklist
docs/                    project history, protocol changes and changelog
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
</details>

<details>
<summary><b>3. Run</b></summary>

```bash
python -m glassbox.study.run            # confirmatory run; refuses to start unless preregistration.yaml matches its lock
python -m glassbox.study.analysis       # statistics -> outputs/study/analysis.json
python -m glassbox.study.revision       # exploratory analyses added after review -> outputs/study/revision.json
python -m glassbox.study.split          # exploratory split explanations
python -m glassbox.study.mixed_pairs    # checker control with known value and draw mixes
python scripts/make_acm_charts.py       # data figures
python scripts/make_acm_diagrams.py     # method diagrams
python scripts/build_acm_preview.py     # paper/acm/paper.pdf (the camera-ready version compiles from main.tex)
python -m pytest                        # tests
```

The confirmatory run took about 48 minutes on a laptop CPU. A clean re-run from empty caches reproduced every reported number (`outputs/study/rerun_check.json`).
</details>

---

## Pre-registration

The protocol in `preregistration.yaml` was frozen on 15 November 2026, before any model was applied to MIMIC-IV or eICU-CRD, and tagged `prereg-v1`. Its SHA-256 is stored in `configs/prereg.lock.json`, and the study runner checks it before starting. Analyses added later, including those that answer reviewer comments, are labeled exploratory in the paper and are listed by name in [`docs/PROJECT_HISTORY.md`](docs/PROJECT_HISTORY.md).

## Data protection

MIMIC-IV and eICU-CRD are used under the PhysioNet Credentialed Health Data Use Agreement. This repository holds no patient-level data, no trained models and no row-level tables: only aggregate results, with every group of fewer than ten stays suppressed. `.gitignore` blocks data files, caches and per-alert tables.

## License and citation

Code is released under the MIT License (`LICENSE`). Icons in `paper/acm/icons` are Tabler Icons (MIT). The datasets keep their own licenses and are not redistributed. Citation details are in `CITATION.cff`; until the paper is published, please cite this repository.
