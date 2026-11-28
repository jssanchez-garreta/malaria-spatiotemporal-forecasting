# ==============================================================================
# SCRIPT: 21c-Regime_Bootstrap_CI.py
# ==============================================================================
# DESCRIPTION:
#   Computes 95% region-clustered bootstrap confidence intervals (B = 1,000
#   resamples of admin1 regions with replacement to preserve within-region
#   temporal dependence) for out-of-sample RMSE across the three macro-ecological
#   regimes (Arid/Sahelian, Transitional/Highland, Tropical/Humid) using the
#   saved 2021-2024 test prediction CSVs.
#
# INPUTS:
#   - predictions_*.csv : Aligned out-of-sample predictions (2021-2024) for all
#                         nine candidate models.
#
# OUTPUTS:
#   - table_regime_bootstrap_ci.csv : Regime-stratified MAE, RMSE [95% CI], and
#                                     within-regime R2 across the 9 models.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn
# ==============================================================================

import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)

model_files = {
    "LSTM": "predictions_lstm.csv",
    "Mixed-Effects": "predictions_mixed_effects.csv",
    "GAM": "predictions_gam.csv",
    "LightGBM": "predictions_lgb.csv",
    "XGBoost": "predictions_xgb.csv",
    "GRU": "predictions_gru.csv",
    "Random Forest": "predictions_rf.csv",
    "Transformer": "predictions_transformer.csv",
    "ARIMA": "predictions_arima.csv",
}

arid = {"Burkina Faso", "Chad", "Mali", "Niger", "Senegal", "Sudan"}
highland = {"Ethiopia", "Kenya", "Tanzania", "Uganda"}

def get_regime(country_region):
    c = str(country_region).split(" | ")[0].strip()
    if c in arid:
        return "Arid / Sahelian"
    elif c in highland:
        return "Transitional / Highland"
    return "Tropical / Humid"

def region_bootstrap_rmse_ci(df_sub, n_boot=1000):
    regions = df_sub["country_region"].unique()
    n_reg = len(regions)
    # Pre-agrupar errores cuadráticos medios por región para rapidez exacta
    reg_sse = df_sub.groupby("country_region").apply(
        lambda g: np.mean((g["y_true"].values - g["y_pred"].values) ** 2)
    ).values
    boot_rmses = []
    for _ in range(n_boot):
        idx = np.random.randint(0, n_reg, size=n_reg)
        boot_rmses.append(np.sqrt(np.mean(reg_sse[idx])))
    low, high = np.percentile(boot_rmses, [2.5, 97.5])
    return round(float(low), 2), round(float(high), 2)

rows = []
for name, path in model_files.items():
    if not os.path.exists(path):
        continue
    df_p = pd.read_csv(path)
    df_p.columns = df_p.columns.str.strip()
    df_p = df_p[df_p["year"] >= 2021].copy()
    df_p["Regime"] = df_p["country_region"].apply(get_regime)

    row = {"Model": name}
    for reg_key, prefix in [
        ("Arid / Sahelian", "Arid"),
        ("Transitional / Highland", "Highland"),
        ("Tropical / Humid", "Tropical"),
    ]:
        sub = df_p[df_p["Regime"] == reg_key]
        mae = mean_absolute_error(sub["y_true"], sub["y_pred"])
        rmse = np.sqrt(mean_squared_error(sub["y_true"], sub["y_pred"]))
        r2 = r2_score(sub["y_true"], sub["y_pred"])
        ci_low, ci_high = region_bootstrap_rmse_ci(sub, n_boot=1000)

        row[f"{prefix}_MAE"] = round(mae, 2)
        row[f"{prefix}_RMSE"] = round(rmse, 2)
        row[f"{prefix}_RMSE_95CI"] = f"[{ci_low:.2f}, {ci_high:.2f}]"
        row[f"{prefix}_R2"] = round(r2, 4)
    rows.append(row)

res_reg = pd.DataFrame(rows)
print("\n--- ESTRATIFICACIÓN POR RÉGIMEN CON IC 95% BOOTSTRAP AGRUPADO POR REGIÓN ---")
print(res_reg[["Model", "Arid_RMSE", "Arid_RMSE_95CI", "Highland_RMSE", "Highland_RMSE_95CI", "Tropical_RMSE", "Tropical_RMSE_95CI"]].to_string(index=False))

res_reg.to_csv("table_regime_bootstrap_ci.csv", index=False)
print("\n✅ Archivo guardado: table_regime_bootstrap_ci.csv")
