# Statistical Evaluation Report (CEC 2017, D = 50, 29 Functions, 51 Runs)

## 1. 12-Model Friedman Ranking

- **Friedman statistic:** $\chi^2 = 151.80$, $p = 6.40e-27$

| Rank | Model | Friedman Mean Rank | Mean Wall-Clock Time (s) |
| :---: | :--- | :---: | :---: |
| 1 | AHIM | 1.91 | 3375.50 |
| 2 | HIM | 3.09 | 3376.63 |
| 3 | AHIM-R | 3.40 | 3368.39 |
| 4 | TLBO-M | 6.52 | 2967.57 |
| 5 | HIM-NM | 6.74 | 3296.14 |
| 6 | DE-M | 6.78 | 3477.52 |
| 7 | ARO-M | 6.83 | 3464.95 |
| 8 | TLBO-NM | 7.45 | 2887.67 |
| 9 | DE-NM | 7.84 | 3385.78 |
| 10 | ARO-NM | 8.28 | 3354.04 |
| 11 | ABC-M | 9.21 | 3185.13 |
| 12 | ABC-NM | 9.97 | 3083.34 |

## 2. Pairwise Comparisons: `AHIM` vs. All Baselines (MWU $\alpha = 0.05$ & Paired Wilcoxon)

| Baseline Model | MWU (`+ / = / -`) | Paired Wilcoxon $p$-value |
| :--- | :---: | :---: |
| HIM | 17 / 12 / 0 | 1.94e-04 |
| AHIM-R | 15 / 14 / 0 | 1.70e-03 |
| TLBO-M | 25 / 2 / 2 | 6.48e-06 |
| HIM-NM | 26 / 3 / 0 | 7.45e-09 |
| DE-M | 22 / 2 / 5 | 1.20e-04 |
| ARO-M | 27 / 2 / 0 | 3.73e-08 |
| TLBO-NM | 28 / 0 / 1 | 9.42e-07 |
| DE-NM | 24 / 3 / 2 | 1.04e-07 |
| ARO-NM | 28 / 1 / 0 | 3.73e-09 |
| ABC-M | 28 / 0 / 1 | 1.67e-06 |
| ABC-NM | 26 / 1 / 2 | 9.42e-07 |

## 3. Control Verification: `AHIM-R` vs. `HIM`

- **MWU (`+ / = / -`):** `4 / 19 / 6`
- **Paired Wilcoxon $p$-value:** `1.64e-01`
