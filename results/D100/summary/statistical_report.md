# Statistical Evaluation Report (CEC 2017, D = 100, 29 Functions, 51 Runs)

## 1. 12-Model Friedman Ranking

- **Friedman statistic:** $\chi^2 = 132.21$, $p = 6.21e-23$

| Rank | Model | Friedman Mean Rank | Mean Wall-Clock Time (s) |
| :---: | :--- | :---: | :---: |
| 1 | A_bandit (Proposed) | 2.66 | 3575.71 |
| 2 | A_random (Control) | 3.45 | 3544.18 |
| 3 | Fixed Hybrid (Mig 10%) | 3.48 | 3509.04 |
| 4 | ARO (Mig 10%) | 5.97 | 3601.35 |
| 5 | Fixed Hybrid (No Mig) | 6.34 | 3457.86 |
| 6 | TLBO (Mig 10%) | 6.45 | 3080.11 |
| 7 | DE (Mig 10%) | 7.17 | 3634.33 |
| 8 | DE (No Mig) | 7.59 | 3584.88 |
| 9 | ARO (No Mig) | 7.72 | 3526.17 |
| 10 | TLBO (No Mig) | 8.14 | 3048.89 |
| 11 | ABC (Mig 10%) | 8.59 | 3306.21 |
| 12 | ABC (No Mig) | 10.45 | 3196.66 |

## 2. Pairwise Comparisons: `A_bandit` vs. All Baselines (MWU $\alpha = 0.05$ & Paired Wilcoxon)

| Baseline Model | MWU (`+ / = / -`) | Paired Wilcoxon $p$-value |
| :--- | :---: | :---: |
| A_random (Control) | 12 / 17 / 0 | 2.03e-02 |
| Fixed Hybrid (Mig 10%) | 15 / 14 / 0 | 2.76e-03 |
| ARO (Mig 10%) | 24 / 3 / 2 | 6.07e-04 |
| Fixed Hybrid (No Mig) | 23 / 4 / 2 | 2.00e-06 |
| TLBO (Mig 10%) | 27 / 1 / 1 | 5.22e-08 |
| DE (Mig 10%) | 22 / 0 / 7 | 5.52e-06 |
| DE (No Mig) | 23 / 1 / 5 | 3.98e-06 |
| ARO (No Mig) | 26 / 3 / 0 | 2.78e-05 |
| TLBO (No Mig) | 27 / 1 / 1 | 1.38e-05 |
| ABC (Mig 10%) | 27 / 0 / 2 | 2.11e-05 |
| ABC (No Mig) | 28 / 0 / 1 | 5.10e-07 |

## 3. Control Verification: `A_random` vs. `Fixed Hybrid (Mig 10%)`

- **MWU (`+ / = / -`):** `8 / 15 / 6`
- **Paired Wilcoxon $p$-value:** `1.98e-01`
