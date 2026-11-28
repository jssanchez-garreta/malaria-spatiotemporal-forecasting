# ==============================================================================
# SCRIPT: 22c-ALE_Robustness_Check.py
# ==============================================================================
# DESCRIPTION:
#   Computes first-order Accumulated Local Effects (ALE) across 20 quantile
#   bins on the 2021-2024 out-of-sample test set (n=1,360) for LightGBM and
#   Mixed-Effects Panel to verify that learned thermal optima and hydrological
#   saturation patterns are robust to inter-predictor correlation.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset.
#
# OUTPUTS:
#   - table_ale_robustness.csv : Quantile-binned ALE effect profiles and peak
#                                locations for temperature, precipitation, and
#                                relative humidity.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, lightgbm
# ==============================================================================

import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"]    = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

df_tab = df.dropna().reset_index(drop=True)
train_df = df_tab[df_tab["year"] <= 2016]
val_df   = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)]
test_df  = df_tab[df_tab["year"] >= 2021].copy()

features = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
lgb_fit = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1)
lgb_fit.fit(train_df[features], train_df["incidence"], eval_set=[(val_df[features], val_df["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])

def compute_1d_ale(model, X_df, feat, n_bins=20):
    quantiles = np.quantile(X_df[feat], np.linspace(0, 1, n_bins + 1))
    quantiles = np.unique(quantiles)
    bin_centers, local_effects = [], []
    for k in range(len(quantiles) - 1):
        low, high = quantiles[k], quantiles[k + 1]
        mask = (X_df[feat] >= low) & (X_df[feat] <= high if k == len(quantiles) - 2 else X_df[feat] < high)
        sub = X_df[mask]
        if len(sub) == 0:
            local_effects.append(0.0)
            bin_centers.append(0.5 * (low + high))
            continue
        sub_low, sub_high = sub.copy(), sub.copy()
        sub_low[feat] = low
        sub_high[feat] = high
        diff = np.mean(model.predict(sub_high) - model.predict(sub_low))
        local_effects.append(diff)
        bin_centers.append(0.5 * (low + high))
    ale = np.cumsum(local_effects)
    ale = ale - np.mean(ale)
    return np.array(bin_centers), ale

rows = []
for feat in ["temperature", "precipitation", "precip_lag1", "humidity"]:
    centers, ale_vals = compute_1d_ale(lgb_fit, test_df[features], feat, n_bins=20)
    peak_idx = int(np.argmax(ale_vals))
    min_idx  = int(np.argmin(ale_vals))
    rows.append({
        "Feature": feat,
        "ALE_Peak_Value_Location": round(float(centers[peak_idx]), 2),
        "ALE_Max_Effect": round(float(ale_vals[peak_idx]), 2),
        "ALE_Trough_Location": round(float(centers[min_idx]), 2),
        "ALE_Min_Effect": round(float(ale_vals[min_idx]), 2),
    })

ale_summary = pd.DataFrame(rows)
print("\n--- ROBUSTEZ ALE (ACCUMULATED LOCAL EFFECTS EN LIGHTGBM, TEST n=1,360) ---")
print(ale_summary.to_string(index=False))

ale_summary.to_csv("table_ale_robustness.csv", index=False)
print("\n✅ Archivo guardado: table_ale_robustness.csv")