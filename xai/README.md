# Explainable AI: SHAP, PDPs & ALE (`xai/`)

This directory provides model-agnostic global and local interpretability workflows across representative architectures from each paradigm (`Mixed-Effects Panel`, `LightGBM`, and `LSTM`).

## Scripts
- **`22-XAI_SHAP_PDP.py`**: Computes SHAP attributions (`TreeExplainer` for LightGBM, marginal `PermutationExplainer` for Mixed-Effects fixed effects, and standardized sequence perturbations for LSTM) alongside bivariate SHAP dependence plots.
- **`22b-PDP_Enhanced_Support.py`**: Generates 40-point Partial Dependence Plots (`PDPs`) bounded to the 1st–99th training percentiles with $\pm 1\,\text{SE}$ uncertainty bands and test-set empirical density rugs (`Figure5`–`Figure8`).
- **`22c-ALE_Robustness_Check.py`**: Computes first-order Accumulated Local Effects (`ALE`) across 20 quantile bins on the test set to confirm that learned thermal optima and hydrological saturation thresholds are invariant to inter-predictor correlations.
