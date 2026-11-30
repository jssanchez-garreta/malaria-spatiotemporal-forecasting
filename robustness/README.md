# Sensitivity & Robustness Suite (`robustness/`)

This directory contains targeted robustness experiments verifying that the benchmark conclusions are invariant to operational timing constraints, sample volume, stochastic initialization, spatial aggregation, and autoregressive persistence.

## Scripts
- **`00c-Centroid_Sensitivity.py`**: Quantifies spatial sampling concordance (`Pearson r` and `MAD`) and predictive stability when replacing local `admin1` centroid climate inputs with spatially smoothed national averages.
- **`24-ExAnte_Sensitivity.py`**: Re-evaluates all tabular and panel models under a strictly prospective (*ex-ante*) constraint using exclusively environmental predictors observed up to $t-1$.
- **`25-TrainingHorizon_Robustness.py`**: Matched-horizon sensitivity check restricting tabular and panel models to the exact `2006–2016` training window ($N_{\text{train}} = 3{,}740$) required by $T = 5$ sequence models.
- **`27-MultiSeed_Stability.py`**: Quantifies run-to-run stochastic initialization variance (`Mean ± SD`) across five independent random seeds (`{42, 100, 2024, 7, 99}`) for `LSTM`, `GRU`, and `Temporal Transformer`.
- **`25b-Consolidated_Robustness_Table.py`**: Generates a unified out-of-sample comparison (`2021–2024`, $1{,}360$ test observations) across all nine candidate architectures under the main benchmark (`seed=42`), strictly prospective *ex-ante* ($t-1$ only) predictors, and matched training horizons (`2006–2016`).
- **`28-WithinRegion_Anomaly_Skill.py`**: Decomposes pooled $R^2$ onto de-meaned within-region interannual anomalies ($y_{r,t} - \bar{y}_r$) to measure anomaly correlation ($r_{\text{within}}$) and within-region variance explained ($R^2_{\text{within}}$).
- **`29-Persistence_Climate_Gain.py`**: Benchmarks all architectures against two climate-free reference baselines—naive persistence ($\hat{y}_{r,t} = y_{r,t-1}$) and pooled $\text{AR}(1)$—to quantify the incremental predictive gain from meteorological covariates.
- **`30-Country_Confounding_Sensitivity.py`**: Quantifies and controls for potential country-level programmatic or MAP prior confounding on the 2021–2024 test partition ($1{,}360$ observations) by comparing nested `Country + Admin1` Mixed-Effects and country-fixed-effect LightGBM specifications alongside first-order ALE turning-point stability.
- **`31-Polygon_Grid_Aggregation_Sensitivity.py`**: Evaluates spatial climate aggregation sensitivity by comparing single `admin1` centroid extraction against multi-cell regional polygon-grid averages ($\pm 0.75^\circ$ bounding box from NASA POWER Regional API) across $30$ stratified administrative regions ($750$ region–years).
- **`32-POWER_Grid_Cell_Collisions.py`**: Quantifies NASA POWER mesoscale ($0.5^\circ \times 0.625^\circ$) grid-cell collisions across the $340$ `admin1` centroids and verifies out-of-sample model ranking stability when retaining strictly one representative region per unique climate grid cell.
