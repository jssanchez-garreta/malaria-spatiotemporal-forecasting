# Split Conformal Prediction (`conformal/`)

This directory implements distribution-free uncertainty quantification around point predictions at the $95\%$ nominal confidence level ($\alpha = 0.05$).

## Scripts
- **`23-ConformalPrediction.py`**: Calibrates finite-sample non-conformity quantiles $\hat{q}$ on the 2017–2020 calibration set ($N_{\text{calib}} = 1{,}360$) and evaluates Empirical Coverage Percentage (`ECP`), Mean Prediction Interval Width (`MPIW`), and composite `Winkler Scores` on 2021–2024 ($N_{\text{test}} = 1{,}360$).
- **`23b-Conformal_Subgroup_Coverage.py`**: Disaggregates empirical coverage across individual test years (`2021`–`2024`), macro-ecological zones, and observed burden strata (`Low < 150`, `Moderate 150–320`, `High Surge > 320` cases per $1{,}000$).
- **`23c-Conformal_Truncation_Diagnostics.py`**: Quantifies operational deployment frequencies of negative point forecasts ($\hat{y}_i \lt 0$) and raw negative lower conformal bounds ($L_i = \hat{y}_i - \hat{q} \lt 0$) on the 2021–2024 test set ($N_{\text{test}} = 1{,}360$), verifying coverage invariance under physical non-negativity truncation $\max(0, L_i)$.
- **`26-Disjoint_Conformal_Calibration.py`**: Sensitivity experiment decoupling early stopping / model selection (`2017–2018`, $N = 680$) from conformal calibration (`2019–2020`, $N = 680$) to rule out calibration-reuse optimism bias.
