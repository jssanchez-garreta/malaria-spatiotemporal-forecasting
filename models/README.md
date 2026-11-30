# Predictive Model Architectures (`models/`)

This directory contains the training, validation, and out-of-sample inference scripts for all nine candidate architectures evaluated across the 2021–2024 test partition ($N_{\text{test}} = 1{,}360$).

## Candidate Architectures
- **Localized Univariate Baseline:**
  - `14-ARIMA.py`: Region-specific $\text{ARIMA}(1,1,0)$ models fitted independently per `admin1` trajectory.
  - `14b-ARIMA_Diagnostics_AutoOrder.py`: Audits MLE convergence vs. persistence fallback rates across all $340$ regions and benchmarks against AIC-selected Auto-ARIMA and damped Exponential Smoothing (ETS).

- **Statistical & Hierarchical Panel Models:**
  - `15-GAM.py`: Generalized Additive Models (`pygam.LinearGAM`) with penalized cubic splines across all five predictors.
  - `16-MixedEffects.py`: Linear Mixed-Effects panel regression (`statsmodels`) with region-specific random intercepts.
- **Tree-Based Ensembles:**
  - `13-randomForest.py`: Bagged Random Forest regressor (`n_estimators=200`).
  - `17-XGBoost.py`: Depth-wise gradient boosting (`XGBRegressor`) with early stopping on 2017–2020.
  - `18-LightGBM.py`: Leaf-wise gradient boosting (`LGBMRegressor`) with early stopping on 2017–2020.
- **Deep Sequential Architectures ($T = 5$ context window):**
  - `07-GRU.py` & `07-GRUdesnormalization.py`: Gated Recurrent Unit network (`32` hidden units) and inverse standardization.
  - `19-LSTM.py`: Long Short-Term Memory network (`32` hidden units) with explicit cell-state gating.
  - `19b-ClimateForced_Sequence_Models.py`: Evaluates GRU, LSTM, and Temporal Transformer under the climate-forced projection scenario (combining the 5-year historical window $t-5$ to $t-1$ with target-year climate covariates $T_t, P_t, H_t$).
  -  `19c-Sequence_Collinearity_Ablation.py`: Evaluates a feature-redundancy ablation on sequential models (LSTM and GRU) over 2021–2024 ($1{,}360$ test observations), contrasting the parity $F=5$ tensor (including per-step `precip_lag1`) against a non-redundant $F=4$ tensor (omitting `precip_lag1`) alongside PDP profile stability.
  - `20-TemporalTransformer.py`: Multi-head self-attention Temporal Transformer (`num_heads=2`, `key_dim=32`).

## Diagnostics & Error Decomposition
- **`08-desnormalizationObservedPredicted.py`**: Aligns and rescales sequential predictions to original incidence units (cases per $1{,}000$).
- **`09-errorByRegion.py`**, **`10-extremeValuesAnalysis.py`**, **`11-temporalStabilityAnalysis.py`**: Spatial error mapping, extreme outbreak residual diagnostics, and multi-year error stability checks.
