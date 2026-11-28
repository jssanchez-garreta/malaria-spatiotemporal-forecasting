# Interpretable and uncertainty-aware malaria incidence forecasting in sub-Saharan Africa: A 25-year multi-regional eco-climatic benchmark

[![DOI](https://shields.io)](https://doi.org)
[![License](https://shields.io)](LICENSE)

Official code and frozen data repository for the multi-regional benchmark study evaluating statistical panel models, tree-based ensembles, and deep neural networks coupled with **Split Conformal Prediction** and **Explainable AI (SHAP, PDPs, and ALE)** for malaria incidence forecasting across **340 first-level administrative regions (`admin1`) in 20 sub-Saharan African countries (2000–2024)**.

---

## Key Highlights

- **Continental Spatio-Temporal Benchmark:** Unified 25-year evaluation (N = 8,500 region–year observations) of nine modeling architectures across 340 `admin1` districts, validated via region-blocked Wilcoxon and Diebold–Mariano tests (N = 340) with Benjamini–Hochberg FDR correction.
- **Distribution-Free Uncertainty Quantification:** Split Conformal Prediction generating 95% prediction intervals without parametric residual assumptions, demonstrating how structured panel and gradient-boosted models (`Mixed-Effects`, `GAM`, `LightGBM`) maintain >96% empirical coverage across post-2020 regime shifts and high-burden surges.
- **Mechanistic Explainability:** Model-agnostic SHAP, Partial Dependence Plots (with ± 1 SE bands and empirical density rugs), and Accumulated Local Effects (ALE) isolating epidemiological memory (`incidence_lag1`), the 22°C--29°C thermal optimum window (peaking at 24°C--27°C), and non-linear hydrological saturation limits.
- **Comprehensive Robustness Suite:** Includes strictly *ex-ante* (t-1 only) forecasting, matched-horizon (2006--2016) fairness checks, multi-seed neural initialization stability, within-region anomaly skill (\(R^2_{\text{within}}\)), spatial smoothing sensitivity, and climate-free persistence baselines.

---

## Repository Structure

```text
malaria-spatiotemporal-forecasting/
├── data/                  # Harmonized panel (final_dataset.csv), spatial crosswalk (region_crosswalk.csv), and preprocessing/API scripts
├── models/                # Training and inference pipelines for all 9 architectures (ARIMA, Mixed-Effects, GAM, RF, XGBoost, LightGBM, GRU, LSTM, Transformer)
├── significance/          # Region-blocked Wilcoxon & Diebold-Mariano tests with BH-FDR correction and regime bootstrap CIs
├── conformal/             # Split Conformal Prediction calibration, disjoint split checks, and subgroup coverage breakdowns
├── xai/                   # SHAP value extraction, beeswarm/dependence plots, enhanced PDPs, and ALE robustness checks
├── robustness/            # Ex-ante sensitivity, matched-horizon checks, multi-seed stability, within-region anomaly skill, and persistence baselines
├── requirements.txt       # Pinned Python environment dependencies
└── README.md              # Benchmark documentation and data dictionary
```

---

## Data Provenance & Variable Dictionary

To prevent external API drift, this archive caches the exact harmonized dataset (`data/final_dataset.csv`) and master spatial crosswalk (`data/region_crosswalk.csv`):
- **Epidemiological Target (`incidence`):** Annual *Plasmodium falciparum* clinical malaria incidence rate (cases per $1{,}000$ population at risk), harmonized from the [Malaria Atlas Project (MAP)](https://malariaatlas.org) `admin1` boundary framework.
- **Meteorological Drivers:** Extracted from the [NASA POWER](https://nasa.gov) Agroclimatology (`AG`) archive ($0.5^\circ \times 0.625^\circ$ native grid) at standardized OpenStreetMap Nominatim `admin1` centroids (`2000–2024`):
  - `temperature`: Mean annual air temperature at 2 m (`T2M`, $^\circ\text{C}$).
  - `precipitation`: Total annual bias-corrected precipitation (`PRECTOTCORR`, $\text{mm yr}^{-1}$).
  - `humidity`: Mean annual relative humidity at 2 m (`RH2M`, $\%$).
- **Engineered Memory Features:** Strictly within-region 1-year lags (`precip_lag1` in $\text{mm yr}^{-1}$ and `incidence_lag1` in cases per $1{,}000$).
- **Macro-Ecological Stratification:** Post-hoc evaluation strata (`Arid/Sahelian`, `Transitional/Highland`, and `Tropical/Humid`) documented in `data/region_crosswalk.csv`.

---

## Out-of-Sample Test Performance Summary (2021–2024, $N_{\text{test}} = 1{,}360$)

| Paradigm | Model Architecture | Val RMSE | Test MAE | Test RMSE | Test $R^2$ | Conformal ECP ($95\%$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Deep Learning | **LSTM** | **18.16** | 13.92 | **19.65** | **0.9689** | 93.38% |
| Statistical Panel | **Mixed-Effects Panel** | 25.02 | **13.66** | 19.97 | 0.9678 | 96.10% |
| Tree Ensembles | **LightGBM** | 26.56 | 14.75 | 20.13 | 0.9673 | **98.16%** |
| Deep Learning | **GRU** | 18.36 | 14.47 | 20.15 | 0.9673 | 92.57% |
| Tree Ensembles | **XGBoost** | 26.80 | 15.05 | 20.63 | 0.9657 | 98.16% |
| Statistical Panel | **GAM** | 25.88 | 15.01 | 21.02 | 0.9644 | 97.21% |
| Tree Ensembles | **Random Forest** | 28.46 | 15.98 | 22.07 | 0.9607 | 97.87% |
| Deep Learning | **Temporal Transformer** | 62.63 | 33.81 | 44.96 | 0.8370 | 99.12% |
| Univariate Baseline | **ARIMA(1,1,0)** | 73.74 | 31.27 | 45.80 | 0.8308 | 99.71% |

---

## Getting Started

```bash
git clone https://github.com
cd malaria-spatiotemporal-forecasting
pip install -r requirements.txt
```

---

## Citation & License

If you use this dataset or benchmark pipeline, please cite:

```bibtex
@article{sanchez2026malaria,
  title   = {Interpretable and uncertainty-aware malaria incidence forecasting in sub-Saharan Africa: A 25-year multi-regional eco-climatic benchmark},
  author  = {S{\'a}nchez, J. S. and S{\'a}nchez-Marqu{\'e}s, R.},
  journal = {Stochastic Environmental Research and Risk Assessment},
  year    = {2026}
}
```

Distributed under the Apache 2.0 License. See `LICENSE` for details.
