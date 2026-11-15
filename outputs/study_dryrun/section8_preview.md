## 8. Confirmatory study: lab-value faithfulness under transport (pre-registered)

Pre-registration preregistration.yaml frozen 2026-11-15T11:26:33Z (SHA-256 4beba2e378a7, git tag prereg-v1) before any model was applied to full MIMIC-IV 3.1 or eICU-CRD 2.0. Sections 1-7 above are the earlier exploratory run (demos, v1 labels) and are not confirmatory.

Question: when an alert's explanation cites a lab, is the alert driven by the lab's value, and does that change at new hospitals (PhysioNet B, eICU) and in later eras of the same hospital (MIMIC-IV)? An alert counts as lab-value faithful (LVF) if setting every cited abnormal lab to its normal reference value lowers the risk by at least the frozen materiality threshold. The verifier does not use labels; the label rule (ricu primary, v1 as sensitivity S1) only affects accuracy, the cohort and the correct-versus-false alert comparison. eICU results are proxy-based (antibiotic-only suspicion of infection). MIMIC-IV is the same hospital as the training data.

### 8.1 Hypotheses

| Hypothesis | Estimate (95% CI) | p | Holm p | Verdict |
|---|---|---|---|---|
| H1: eICU demo (dry run) minus A test | 21.8% (9.7% to 33.6%) | 0.000 | - |  |
| H1 overall |  |  |  | not supported |
| H2 | 20.570 (-0.000 to 22.053) | 0.410 | 0.680 | not supported |
| H3 | 31.1% (22.5% to 40.2%) | 0.000 | 0.000 | supported |
| H4 | 23.1% (9.7% to 38.1%) | 0.000 | 0.000 | not supported |
| H5 | -0.072 (-0.245 to 0.089) | 0.340 | 0.680 | not supported |

H1: LVF lower at new hospitals (PhysioNet B and eICU) than on PhysioNet A test (primary; both CIs must exclude 0); H2: LVF declines across MIMIC-IV eras (same hospital, later eras); H3: LVF higher without measurement features (PhysioNet A test); H4: Transport drop A test -> eICU smaller without measurement features; H5: Retrain agreement (Fleiss kappa) lower on eICU than on A test.

### 8.2 Faithfulness next to accuracy

| Tool | Dataset | Alerts | Lab-citing | LVF (95% CI) | Top-1 verified (95% CI) | AUROC | Norm. utility |
|---|---|---|---|---|---|---|---|
| XGBoost + TreeSHAP, with measurement features | PhysioNet A validation (dry run) | 300 | 108 | 63.0% (53.7% to 72.2%) | 87.5% (83.9% to 91.8%) | 0.840 | 0.414 |
| XGBoost + TreeSHAP, with measurement features | MIMIC-IV demo (dry run) | 55 | 24 | 95.8% (86.3% to 100.0%) | 100.0% (100.0% to 100.0%) | 0.766 | -0.499 |
| XGBoost + TreeSHAP, with measurement features | eICU demo (dry run) | 183 | 72 | 84.7% (77.6% to 92.6%) | 88.4% (84.5% to 92.5%) | 0.729 | -0.096 |
| XGBoost + TreeSHAP, without measurement features | PhysioNet A validation (dry run) | 300 | 101 | 94.1% (90.1% to 98.0%) | 98.9% (97.4% to 100.0%) | 0.825 | 0.366 |
| XGBoost + TreeSHAP, without measurement features | MIMIC-IV demo (dry run) | 61 | 28 | 96.4% (88.0% to 100.0%) | 96.2% (90.6% to 100.0%) | 0.729 | -0.704 |
| XGBoost + TreeSHAP, without measurement features | eICU demo (dry run) | 201 | 96 | 92.7% (87.9% to 96.8%) | 95.0% (91.9% to 97.6%) | 0.730 | -0.092 |
| XGBoost, measurement features only (control) | PhysioNet A validation (dry run) | 300 | 97 | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.829 | 0.387 |
| XGBoost, measurement features only (control) | MIMIC-IV demo (dry run) | 51 | 14 | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.757 | -0.449 |
| XGBoost, measurement features only (control) | eICU demo (dry run) | 172 | 26 | 0.0% (0.0% to 0.0%) | 0.0% (0.0% to 0.0%) | 0.714 | -0.130 |
| Logistic regression + coefficients | PhysioNet A validation (dry run) | 300 | 85 | 61.2% (51.7% to 70.6%) | 93.3% (89.7% to 96.0%) | 0.809 | 0.345 |
| Logistic regression + coefficients | MIMIC-IV demo (dry run) | 57 | 20 | 70.0% (50.0% to 88.5%) | 95.7% (90.2% to 100.0%) | 0.785 | -0.124 |
| Logistic regression + coefficients | eICU demo (dry run) | 136 | 47 | 76.6% (65.9% to 88.4%) | 96.6% (93.2% to 99.1%) | 0.720 | 0.047 |
| GRU + integrated gradients | PhysioNet A validation (dry run) | 300 | 85 | 62.4% (52.9% to 71.8%) | 87.1% (83.3% to 90.8%) | 0.795 | 0.312 |
| GRU + integrated gradients | MIMIC-IV demo (dry run) | 59 | 21 | 66.7% (45.4% to 87.0%) | 94.7% (86.5% to 100.0%) | 0.801 | -0.044 |
| GRU + integrated gradients | eICU demo (dry run) | 233 | 66 | 69.7% (56.6% to 80.3%) | 94.6% (91.7% to 97.2%) | 0.700 | 0.039 |
| SIRS rule (positive control) | PhysioNet A validation (dry run) | 300 | 141 | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 0.644 | 0.024 |
| SIRS rule (positive control) | MIMIC-IV demo (dry run) | 99 | 50 | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 0.564 | -0.414 |
| SIRS rule (positive control) | eICU demo (dry run) | 269 | 126 | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 0.561 | 0.040 |
| Sepsis-3 organ rule (positive control) | PhysioNet A validation (dry run) | 300 | 265 | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 0.542 | 0.020 |
| Sepsis-3 organ rule (positive control) | MIMIC-IV demo (dry run) | 47 | 41 | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 0.651 | 0.252 |
| Sepsis-3 organ rule (positive control) | eICU demo (dry run) | 133 | 108 | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 0.591 | 0.006 |

![Lab-value faithful share by dataset, with and without measurement features](study/figures/lvf_by_dataset_light.png)

Accuracy cost of removing measurement features (hourly AUROC, without minus with; paired cluster bootstrap): PhysioNet A validation (dry run) -0.015 (-0.026 to -0.005); MIMIC-IV demo (dry run) -0.037 (-0.067 to -0.010); eICU demo (dry run) 0.001 (-0.013 to 0.013).

### 8.3 MIMIC-IV: same hospital, later eras

| Era | Lab-citing alerts | LVF (95% CI) | AUROC |
|---|---|---|---|
| 2008 - 2010 | <10 | n/a | n/a |
| 2011 - 2013 | 12 | 91.7% (71.4% to 100.0%) | 0.798 |
| 2014 - 2016 | 12 | 100.0% (100.0% to 100.0%) | 0.747 |
| 2017 - 2019 | <10 | n/a | n/a |
| 2020 - 2022 | <10 | n/a | n/a |

![Lab-value faithful share by MIMIC-IV era](study/figures/mimic_eras_light.png)

### 8.4 eICU hospitals (proxy labels)

0 hospitals had at least 10 lab-citing alerts; their LVF rates: 10th percentile n/a, median n/a, 90th percentile n/a.

Mixed-effects logistic (hospital random intercept, variational Bayes): typical-hospital LVF 86.0% (76.5% to 92.1%), between-hospital SD 0.57 on the log-odds scale. GEE (exchangeable): 84.0% (74.9% to 90.2%).

![Distribution of lab-value faithful rates across eICU hospitals](study/figures/eicu_hospitals_light.png)

### 8.5 Robustness and controls

| Tool | Dataset | Alerts re-verified | Fleiss kappa (3-category lab verdict, 20 retrains) | ICC(2,1) face score |
|---|---|---|---|---|
| XGBoost + TreeSHAP, with measurement features | PhysioNet A validation (dry run) | 300 | 0.508 | -0.014 |
| XGBoost + TreeSHAP, with measurement features | MIMIC-IV demo (dry run) | 55 | 0.508 | 0.315 |
| XGBoost + TreeSHAP, with measurement features | eICU demo (dry run) | 183 | 0.436 | 0.275 |
| Logistic regression + coefficients | PhysioNet A validation (dry run) | 300 | 0.549 | 0.311 |
| Logistic regression + coefficients | MIMIC-IV demo (dry run) | 57 | 0.488 | 0.415 |
| Logistic regression + coefficients | eICU demo (dry run) | 136 | 0.520 | 0.498 |
| GRU + integrated gradients | PhysioNet A validation (dry run) | 300 | 0.666 | 0.524 |
| GRU + integrated gradients | MIMIC-IV demo (dry run) | 59 | 0.752 | 0.459 |
| GRU + integrated gradients | eICU demo (dry run) | 233 | 0.611 | 0.252 |

Diagnosticity control (chance 50%): PhysioNet A validation (dry run) 95.0% (measurement-only model classified measurement-driven 94.6%; value-only model classified value-faithful 95.3%); MIMIC-IV demo (dry run) 98.7% (measurement-only model classified measurement-driven 100.0%; value-only model classified value-faithful 97.4%); eICU demo (dry run) 97.2% (measurement-only model classified measurement-driven 100.0%; value-only model classified value-faithful 94.4%).

Known-answer model edits on pooled alerts: {"tool": "xgb_full", "n_cases": 538, "masked": {"0": {"n_scored_claims": 846, "claim_faithful_rate": 0.900709219858156, "claim_no_effect_rate": 0.07446808510638298, "claim_wrong_direction_rate": 0.024822695035460994, "case_flag_rate": 0.17427385892116182, "mean_effect_ratio": 1.0}, "0.25": {"n_scored_claims": 846, "claim_faithful_rate": 0.8912529550827423, "claim_no_effect_rate": 0.0851063829787234, "claim_wrong_direction_rate": 0.02364066193853428, "case_flag_rate": 0.1908713692946058, "mean_effect_ratio": 0.7500001655768503}, "0.5": {"n_scored_claims": 846, "claim_faithful_rate": 0.878250591

![Lab-value faithful share across materiality thresholds](study/figures/threshold_light.png)

### 8.6 Limitations

- All data are from US hospitals; no cross-country claim is made (HiRID and AmsterdamUMCdb were not available).

- eICU labels use an antibiotic-only proxy for suspected infection (cultures exist for 1.46% of stays); its 0.7-point prevalence gap to Rockenschaub et al. was not investigated.

- MIMIC-IV is the same hospital as the training data (PhysioNet A); set A's collection years are not documented, so set A patients may also appear in MIMIC-IV eras up to 2017-2019.

- Three tool families were tested (gradient-boosted trees, logistic regression, a GRU); other model classes may behave differently.

- The Epic Sepsis Model and Sepsis ImmunoScore are proprietary and were not tested.

- One-variable edits can create clinically inconsistent inputs; verdicts describe the tool's behaviour, not causal effects in patients.

- Faithful is not correct: accuracy is reported next to every faithfulness number.

- Regulatory context: under the January 2026 FDA CDS guidance, software intended for a critical, time-sensitive task such as a sepsis alert does not meet Criterion 4 (Criterion 4(a), p. 14; alarm software for sepsis is a device function, Example 11, p. 23); a passing result here is a transparency measure, not a route to exemption from device review.
