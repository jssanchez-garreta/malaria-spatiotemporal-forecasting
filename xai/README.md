# Explainable AI: SHAP, PDPs & ALE (`xai/`)

This directory provides model-agnostic global and local interpretability workflows across representative architectures from each paradigm (`Mixed-Effects Panel`, `LightGBM`, and `LSTM`).

## Scripts
- **`22-XAI_SHAP_PDP.py`**: Computes SHAP attributions (`TreeExplainer` for LightGBM, marginal `PermutationExplainer` for Mixed-Effects fixed effects, and standardized sequence perturbations for LSTM) alongside bivariate SHAP dependence plots.
- **`22b-PDP_Enhanced_Support.py`**: Generates 40-point Partial Dependence Plots (`PDPs`) bounded to the 1st–99th training percentiles with $\pm 1\,\text{SE}$ uncertainty bands and test-set empirical density rugs (`Figure5`–`Figure8`).
- **`22c-ALE_Robustness_Check.py`**: Computes first-order Accumulated Local Effects (`ALE`) across 20 quantile bins on the test set to confirm that learned thermal optima and hydrological saturation thresholds are invariant to inter-predictor correlations.
- **`22d-PDP_SingleStep_vs_Sustained_LSTM.py`**: Compares terminal single-step ($\tau = t-1$) versus multi-year sustained-forcing ($\tau = t-5 \dots t-1$) Partial Dependence Plot estimands in LSTM across the 2021–2024 test partition ($1{,}360$ observations).
- 22e-Harmonized_SHAP_and_ICC.py**: Recomputes SHAP attributions across Mixed-Effects, LightGBM, and LSTM on an identical stratified test subset ($N = 300$) with 95% bootstrap confidence intervals, and quantifies the Mixed-Effects random-intercept variance share (ICC) and fixed-only ablation.).
- **`34-ALE_Bootstrap_Thresholds.py`**: Computes correlation-robust first-order Accumulated Local Effects (ALE) and marginal Partial Dependence Plot (PDP) peak response thresholds for LightGBM on the out-of-sample test partition (2021--2024, $`N = 1{,}360`$), estimating $`95\%`$ region-block bootstrap confidence intervals ($`B = 1{,}000`$ resamples of intact 4-year regional blocks) to verify that non-linear temperature, precipitation, lagged rainfall, and relative humidity optima persist under predictor collinearity.
