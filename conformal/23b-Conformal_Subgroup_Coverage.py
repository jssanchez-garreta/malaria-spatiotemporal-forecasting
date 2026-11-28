# ==============================================================================
# SCRIPT: 23b-Conformal_Subgroup_Coverage.py
# ==============================================================================
# DESCRIPTION:
#   Computes conditional subgroup Empirical Coverage Percentages (ECP %) for
#   calibrated 95% Split Conformal Prediction intervals across test years
#   (2021-2024), macro-ecological regimes (Arid/Sahelian, Transitional/Highland,
#   Tropical/Humid), and observed incidence burden strata (Low, Moderate, High)
#   using the saved out-of-sample prediction files.
#
# INPUTS:
#   - final_dataset.csv   : Harmonized panel dataset (for regime labels).
#   - predictions_*.csv   : Saved out-of-sample predictions (2021-2024) and
#                           calibrated q_hat quantiles from 23-ConformalPrediction.py.
#
# OUTPUTS:
#   - table_conformal_subgroup_coverage.csv : Subgroup ECP (%) breakdown by year,
#                                             eco-regime, and incidence stratum.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas
# ==============================================================================

import os
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# 1. CUANTILES CALIBRADOS q_hat (2017-2020, alpha = 0.05) DE LA TABLA 4
# ------------------------------------------------------------------------------
q_hats = {
    "GRU": 37.5553,
    "LSTM": 38.1468,
    "Mixed-Effects": 49.3700,
    "GAM": 52.9180,
    "LightGBM": 54.7364,
    "XGBoost": 55.2227,
    "Random Forest": 59.0248,
}

model_files = {
    "GRU": "predictions_gru.csv",
    "LSTM": "predictions_lstm.csv",
    "Mixed-Effects": "predictions_mixed_effects.csv",
    "GAM": "predictions_gam.csv",
    "LightGBM": "predictions_lgb.csv",
    "XGBoost": "predictions_xgb.csv",
    "Random Forest": "predictions_rf.csv",
}

arid = {"Burkina Faso", "Chad", "Mali", "Niger", "Senegal", "Sudan"}
highland = {"Ethiopia", "Kenya", "Tanzania", "Uganda"}

def get_regime(country_region):
    c = str(country_region).split(" | ")[0].strip()
    if c in arid:
        return "Arid/Sahelian"
    elif c in highland:
        return "Transitional/Highland"
    return "Tropical/Humid"

def get_burden_stratum(y):
    if y < 150:
        return "Low (<150)"
    elif y <= 320:
        return "Moderate (150-320)"
    return "High Surge (>320)"

# ------------------------------------------------------------------------------
# 2. DESGLOSE DE COBERTURA EMPÍRICA POR SUBGRUPO (AÑO, RÉGIMEN, NIVEL DE RIESGO)
# ------------------------------------------------------------------------------
summary_rows = []

for name in ["LSTM", "GRU", "Mixed-Effects", "GAM", "LightGBM"]:
    path = model_files[name]
    if not os.path.exists(path):
        continue
    df_p = pd.read_csv(path)
    df_p.columns = df_p.columns.str.strip()
    df_p = df_p[df_p["year"] >= 2021].copy()

    q = q_hats[name]
    df_p["covered"] = ((df_p["y_true"] >= df_p["y_pred"] - q) & (df_p["y_true"] <= df_p["y_pred"] + q)).astype(float) * 100
    df_p["Regime"] = df_p["country_region"].apply(get_regime)
    df_p["Burden"] = df_p["y_true"].apply(get_burden_stratum)

    by_year   = df_p.groupby("year")["covered"].mean().round(2).to_dict()
    by_regime = df_p.groupby("Regime")["covered"].mean().round(2).to_dict()
    by_burden = df_p.groupby("Burden")["covered"].mean().round(2).to_dict()

    row = {
        "Model": name,
        "ECP_2021": by_year.get(2021, np.nan),
        "ECP_2022": by_year.get(2022, np.nan),
        "ECP_2023": by_year.get(2023, np.nan),
        "ECP_2024": by_year.get(2024, np.nan),
        "ECP_Arid": by_regime.get("Arid/Sahelian", np.nan),
        "ECP_Highland": by_regime.get("Transitional/Highland", np.nan),
        "ECP_Tropical": by_regime.get("Tropical/Humid", np.nan),
        "ECP_Low": by_burden.get("Low (<150)", np.nan),
        "ECP_Mod": by_burden.get("Moderate (150-320)", np.nan),
        "ECP_High": by_burden.get("High Surge (>320)", np.nan),
    }
    summary_rows.append(row)

res_sub = pd.DataFrame(summary_rows)
print("\n--- COBERTURA EMPÍRICA POR SUBGRUPO (AÑO, RÉGIMEN Y ESTRATO DE INCIDENCIA) ---")
print(res_sub.to_string(index=False))

res_sub.to_csv("table_conformal_subgroup_coverage.csv", index=False)
print("\n✅ Archivo guardado: table_conformal_subgroup_coverage.csv")