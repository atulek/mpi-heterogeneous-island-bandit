# Statistical Evaluation Report (CEC 2017, D = 50, 29 Functions, 51 Runs)

## 1. 12-Model Friedman Ranking

- **Friedman statistic:** $\chi^2 = 151.80$, $p = 6.40e-27$

| Rank | Model | Friedman Mean Rank | Mean Wall-Clock Time (s) |
| :---: | :--- | :---: | :---: |
| 1 | A_bandit (Proposed) | 1.91 | 3375.50 |
| 2 | Fixed Hybrid (Mig 10%) | 3.09 | 3376.63 |
| 3 | A_random (Control) | 3.40 | 3368.39 |
| 4 | TLBO (Mig 10%) | 6.52 | 2967.57 |
| 5 | Fixed Hybrid (No Mig) | 6.74 | 3296.14 |
| 6 | DE (Mig 10%) | 6.78 | 3477.52 |
| 7 | ARO (Mig 10%) | 6.83 | 3464.95 |
| 8 | TLBO (No Mig) | 7.45 | 2887.67 |
| 9 | DE (No Mig) | 7.84 | 3385.78 |
| 10 | ARO (No Mig) | 8.28 | 3354.04 |
| 11 | ABC (Mig 10%) | 9.21 | 3185.13 |
| 12 | ABC (No Mig) | 9.97 | 3083.34 |

## 2. Pairwise Comparisons: `A_bandit` vs. All Baselines (MWU $\alpha = 0.05$ & Paired Wilcoxon)

| Baseline Model | MWU (`+ / = / -`) | Paired Wilcoxon $p$-value |
| :--- | :---: | :---: |
| Fixed Hybrid (Mig 10%) | 17 / 12 / 0 | 1.94e-04 |
| A_random (Control) | 15 / 14 / 0 | 1.70e-03 |
| TLBO (Mig 10%) | 25 / 2 / 2 | 6.48e-06 |
| Fixed Hybrid (No Mig) | 26 / 3 / 0 | 7.45e-09 |
| DE (Mig 10%) | 22 / 2 / 5 | 1.20e-04 |
| ARO (Mig 10%) | 27 / 2 / 0 | 3.73e-08 |
| TLBO (No Mig) | 28 / 0 / 1 | 9.42e-07 |
| DE (No Mig) | 24 / 3 / 2 | 1.04e-07 |
| ARO (No Mig) | 28 / 1 / 0 | 3.73e-09 |
| ABC (Mig 10%) | 28 / 0 / 1 | 1.67e-06 |
| ABC (No Mig) | 26 / 1 / 2 | 9.42e-07 |

## 3. Control Verification: `A_random` vs. `Fixed Hybrid (Mig 10%)`

- **MWU (`+ / = / -`):** `4 / 19 / 6`
- **Paired Wilcoxon $p$-value:** `1.64e-01`
