# Split Conformal Prediction (`conformal/`)

This directory implements distribution-free uncertainty quantification around point predictions at the $95\%$ nominal confidence level ($\alpha = 0.05$).

## Scripts
- **`23-ConformalPrediction.py`**: Calibrates finite-sample non-conformity quantiles $\hat{q}$ on the 2017–2020 calibration set ($N_{\text{calib}} = 1{,}360$) and evaluates Empirical Coverage Percentage (`ECP`), Mean Prediction Interval Width (`MPIW`), and composite `Winkler Scores` on 2021–2024 ($N_{\text{test}} = 1{,}360$).
- **`23b-Conformal_Subgroup_Coverage.py`**: Disaggregates empirical coverage across individual test years (`2021`–`2024`), macro-ecological zones, and observed burden strata (`Low < 150`, `Moderate 150–320`, `High Surge > 320` cases per $1{,}000$).
- **`23c-Conformal_Truncation_Diagnostics.py`**: Quantifies operational deployment frequencies of negative point forecasts ($\hat{y} \lt 0$) and raw negative lower conformal bounds ($L = \hat{y} - \hat{q} \lt 0$) on the 2021–2024 test set ($1{,}360$ observations), verifying coverage invariance under physical non-negativity truncation $\max(0, L)$.
- **`23d-Conditional_and_Mondrian_Conformal.py`**: Evaluates conditional conformal coverage across test years, eco-climatic regimes, burden strata, and per-region 4-year reliability, alongside regime-stratified Mondrian conformal quantiles ($\hat{q}_z$).
- **`23e-MAP_Residual_Diagnostics.py`**: Computes annual spatial autocorrelation (Moran's $I$, inverse Haversine distance weights $\le 500\text{ km}$) of out-of-sample test residuals ($2021\text{--}2024$) and quantifies calibration-to-test non-conformity distribution shifts (variance ratio, 95th-percentile quantile shift, and 1-Wasserstein distance) across top-performing architectures.
- **`26-Disjoint_Conformal_Calibration.py`**: Sensitivity experiment decoupling early stopping / model selection (`2017–2018`, $N = 680$) from conformal calibration (`2019–2020`, $N = 680$) to rule out calibration-reuse optimism bias.
