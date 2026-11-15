# Phase 0 label audit (2026-11-15)

Aggregates only. Sources: `label_audit.json`, `label_sensitivity.json`, `label_ricu.json` (all in this folder), produced by `scripts/phase0_preflight.py`.
Published figures and definitions: `research/lit_notes/D_novelty_search.md` section 4 (Reyna 2020 Suppl. Table 1; Rockenschaub 2024 Table 1; Tranchellini 2026 Table 3; Moor 2023 Table 1).
ricu defaults: eth-mds.github.io/ricu reference pages `label_sep3` and `label_si`, read 2026-11-15.

## Our labels as built (frozen protocol rule)

Rule: suspected infection = IV antibiotic + blood culture in the Sepsis-3 windows (any suspicion episode); SOFA >= 2 (baseline 0) from 24 h before to 12 h after suspicion; onset = earlier of suspicion and SOFA time. eICU: first IV antibiotic only (cultures too sparse, see below).

| Dataset | Stays | Septic stays | Prevalence (95% CI) | Onset median (h from ICU admission) | Onset at or before ICU admission |
|---|---|---|---|---|---|
| PhysioNet A | 20,336 | 1,790 | 8.8% | 34 | 0% (Challenge files start at ICU admission; 11.3% labelled from hour 0) |
| PhysioNet B | 20,000 | 1,142 | 5.7% | 33.5 | 0% (19.5% labelled from hour 0) |
| MIMIC-IV 3.1 | 94,444 | 23,574 | 25.0% (24.7-25.2) | 0.6 | 48.2% |
| eICU-CRD 2.0 | 199,646 | 33,588 | 16.8% (16.7-17.0) | 0.0 | 66.8% |

MIMIC-IV by era (raw, same rule): 2008-2010 25.9% (30,001 stays), 2011-2013 24.3% (19,475), 2014-2016 24.8% (18,135), 2017-2019 24.4% (16,046), 2020-2022 24.7% (10,787).
eICU: 208 hospitals, 205 with at least 10 stays, 175 with at least 100; hospital prevalence p25 0%, median 8.2%, p90 30.9%.
eICU culture coverage: 1.46% of stays have any culture row and 0.53% a blood culture, from 22 hospitals. The antibiotic-only proxy is therefore kept on the full eICU (as the brief directs), not `abx_and_culture`.
Stays dropped for invalid times: MIMIC-IV 14 (missing or reversed ICU in/out time); eICU 1,213 (unit discharge at minute 0 or negative).

## Discrepancies against published figures, with reasons

| # | Dataset | Ours | Published | Reason | Status |
|---|---|---|---|---|---|
| 1 | PhysioNet A | 1,790 / 20,336 (8.8%) | 1,790 / 20,336 (8.8%), Reyna 2020 | none | match |
| 2 | PhysioNet B | 1,142 / 20,000 (5.7%) | 1,142 / 20,000 (5.7%), Reyna 2020 | none | match |
| 3 | MIMIC-IV raw 25.0% | 5.6% (Rockenschaub 2024), 5.2% (Tranchellini 2026) | Published figures exclude onset before ICU hour 6 and sparse stays. With their cohort rules applied: 7.3% (75,472 stays) | explained in part |
| 4 | MIMIC-IV comparable 7.3% vs 5.6% | 5.6% | Label rule differs from ricu (the tool the published study used). Tested step by step: SOFA increase over running minimum 7.05%; plus 2008-2019 only 6.95%; plus 24 h worst-value SOFA 6.91%; **ricu verified defaults (first suspicion window only, SOFA window 48 h before to 24 h after, increase >= 2) with blood cultures 5.96% (69,840 stays) and with any culture 4.98% (55,666 stays)**. The published 5.6% lies between the two. Cohort size under our rule for 2008-2019 is 66,736 vs their 67,056. | explained: the gap is the label rule, not the data |
| 5 | eICU comparable 5.6% (ours) / 5.4% (ricu defaults) | 4.7% (Rockenschaub), 4.6% (Tranchellini), 8% (Moor 2023, other exclusions) | Within the published range. Residual of 0.7 points against the matched study is attributed to the antibiotic concept (we use IV routes in `medication`; ricu's eICU antibiotic concept was not checked) and to hospital exclusion (they dropped 80 hospitals with no case; we drop hospitals with no case under our labels: 105,219 to 118,399 stays vs their 123,864). | explained in direction; residual not tested |
| 6 | Onset time | no published median for MIMIC-IV or eICU found | Our onsets are early because suspicion up to 24 h before ICU admission counts and onset = earlier of suspicion and SOFA time. | no reference to compare |

## Consequence for Phase 2 (open decision, not made here)

Under the frozen rule, 48% (MIMIC-IV) and 67% (eICU) of septic stays have onset at or before ICU admission, so an "early warning" alert cannot precede them. The published onset-prediction cohorts exclude onset before hour 6. Before pre-registration, choose one: (a) keep the frozen rule for continuity with the exploratory results, or (b) pre-register ricu-default labels with the Rockenschaub cohort rules for comparability with the literature. Either way, report both prevalences.
