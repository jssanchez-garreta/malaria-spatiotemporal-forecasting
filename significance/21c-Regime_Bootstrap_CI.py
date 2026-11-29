# ==============================================================================
# SCRIPT: 21c-Regime_Bootstrap_CI.py
# ==============================================================================
# DESCRIPTION:
#   Computes 95% region-block bootstrap confidence intervals (B = 1,000
#   resamples of complete 4-year admin1 regional blocks with replacement to
#   preserve within-region serial dependence) for pooled within-regime MAE,
#   RMSE, and stratum-specific R2_z across the three macro-ecological zones
#   (Arid/Sahelian, Transitional/Highland, Tropical/Humid) on the aligned
#   2021-2024 out-of-sample test partition.
#
# INPUTS:
#   - predictions_*.csv : Aligned out-of-sample predictions (2021-2024) for all
#                         nine candidate models.
#
# OUTPUTS:
#   - table_regime_bootstrap_ci.csv : Regime-stratified MAE [95% CI],
#                                     RMSE [95% CI], and R2_z [95% CI].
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

def region_block_bootstrap(df_sub, n_boot=1000):
    # Resample intact 4-year administrative region blocks with replacement
    groups = [g for _, g in df_sub.groupby("country_region")]
    n_reg = len(groups)
    boot_maes, boot_rmses, boot_r2s = [], [], []
    for _ in range(n_boot):
        idx = np.random.randint(0, n_reg, size=n_reg)
        y_t = np.concatenate([groups[i]["y_true"].values for i in idx])
        y_p = np.concatenate([groups[i]["y_pred"].values for i in idx])
        boot_maes.append(np.mean(np.abs(y_t - y_p)))
        boot_rmses.append(np.sqrt(np.mean((y_t - y_p) ** 2)))
        boot_r2s.append(r2_score(y_t, y_p))
    mae_ci = np.percentile(boot_maes, [2.5, 97.5])
    rmse_ci = np.percentile(boot_rmses, [2.5, 97.5])
    r2_ci = np.percentile(boot_r2s, [2.5, 97.5])
    return (
        f"[{mae_ci[0]:.2f}--{mae_ci[1]:.2f}]",
        f"[{rmse_ci[0]:.2f}--{rmse_ci[1]:.2f}]",
        f"[{r2_ci[0]:.4f}--{r2_ci[1]:.4f}]",
    )

out_rows = []
for reg_key in ["Arid / Sahelian", "Transitional / Highland", "Tropical / Humid"]:
    print(f"\n=== {reg_key} ===")
    for name, path in model_files.items():
        if not os.path.exists(path):
            continue
        df_p = pd.read_csv(path)
        df_p.columns = df_p.columns.str.strip()
        sub = df_p[(df_p["year"] >= 2021) & (df_p["country_region"].apply(get_regime) == reg_key)]
        mae = mean_absolute_error(sub["y_true"], sub["y_pred"])
        rmse = np.sqrt(mean_squared_error(sub["y_true"], sub["y_pred"]))
        r2 = r2_score(sub["y_true"], sub["y_pred"])
        mae_ci, rmse_ci, r2_ci = region_block_bootstrap(sub, n_boot=1000)
        print(f"{name:15s} | MAE: {mae:6.2f} {mae_ci:15s} | RMSE: {rmse:6.2f} {rmse_ci:17s} | R2_z: {r2:7.4f} {r2_ci}")
        out_rows.append({
            "Regime": reg_key,
            "Model": name,
            "MAE": round(mae, 2),
            "MAE_95CI": mae_ci,
            "RMSE": round(rmse, 2),
            "RMSE_95CI": rmse_ci,
            "R2_z": round(r2, 4),
            "R2_z_95CI": r2_ci,
        })

pd.DataFrame(out_rows).to_csv("table_regime_bootstrap_ci.csv", index=False)
print("\n✅ Archivo guardado: table_regime_bootstrap_ci.csv")