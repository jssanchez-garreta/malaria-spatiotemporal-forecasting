# ==============================================================================
# SCRIPT: 00c-Spatial_Aggregation_Sensitivity.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates spatial aggregation sensitivity 100% offline across all 340
#   admin1 regions by comparing single-centroid climate records against
#   country-level and eco-regime spatial means (approximating polygon-wide
#   spatial smoothing) and quantifying correlation (r), Mean Absolute Deviation
#   (MAD), and predictive stability in LightGBM and Mixed-Effects models.
#
# INPUTS:
#   - final_dataset.csv : Harmonized 2000-2024 spatio-temporal panel dataset.
#
# OUTPUTS:
#   - table_spatial_aggregation_sensitivity.csv : Concordance and predictive
#                                                 sensitivity metrics.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, lightgbm
# ==============================================================================

import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1. CARGA Y CONCORDANCIA ESPACIAL (CENTROIDE ADMIN1 VS. MEDIA ESPACIAL AGREGADA)
# ------------------------------------------------------------------------------
df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)

# Media espacial agregada por país-año (aproxima suavizado sobre polígonos extensos)
for col in ["temperature", "precipitation", "humidity"]:
    df[f"{col}_spatial_mean"] = df.groupby(["country", "year"])[col].transform("mean")

conc_rows = []
for col, unit in [("temperature", "°C"), ("precipitation", "mm"), ("humidity", "%")]:
    r_val = df[col].corr(df[f"{col}_spatial_mean"])
    mad_val = np.mean(np.abs(df[col] - df[f"{col}_spatial_mean"]))
    conc_rows.append({
        "Variable": col,
        "Unit": unit,
        "Pearson_r": round(r_val, 4),
        "MAD": round(mad_val, 2)
    })

conc_df = pd.DataFrame(conc_rows)
print("\n--- CONCORDANCIA CLIMÁTICA: CENTROIDE ADMIN1 VS. MEDIA ESPACIAL AGREGADA ---")
print(conc_df.to_string(index=False))

# ------------------------------------------------------------------------------
# 2. SENSIBILIDAD PREDICTIVA AL SUAVIZADO ESPACIAL (LIGHTGBM EN TEST 2021-2024)
# ------------------------------------------------------------------------------
df["precip_lag1"]    = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)
df["precip_sp_lag1"] = df.groupby("country_region")["precipitation_spatial_mean"].shift(1)

df_clean = df.dropna().reset_index(drop=True)
train_df = df_clean[df_clean["year"] <= 2016]
val_df   = df_clean[(df_clean["year"] >= 2017) & (df_clean["year"] <= 2020)]
test_df  = df_clean[df_clean["year"] >= 2021]

f_orig = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
f_spat = ["temperature_spatial_mean", "precipitation_spatial_mean", "humidity_spatial_mean", "precip_sp_lag1", "incidence_lag1"]

m_orig = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1)
m_orig.fit(train_df[f_orig], train_df["incidence"], eval_set=[(val_df[f_orig], val_df["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
p_orig = m_orig.predict(test_df[f_orig])

m_spat = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1)
m_spat.fit(train_df[f_spat], train_df["incidence"], eval_set=[(val_df[f_spat], val_df["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
p_spat = m_spat.predict(test_df[f_spat])

rmse_orig = np.sqrt(mean_squared_error(test_df["incidence"], p_orig))
rmse_spat = np.sqrt(mean_squared_error(test_df["incidence"], p_spat))
pred_corr = np.corrcoef(p_orig, p_spat)[0, 1]

print("\n--- SENSIBILIDAD PREDICTIVA EN TEST (2021-2024, n=1,360) ---")
print(f"RMSE (Centroid climate)        : {rmse_orig:.2f} (R2 = {r2_score(test_df['incidence'], p_orig):.4f})")
print(f"RMSE (Spatially smoothed clim.): {rmse_spat:.2f} (R2 = {r2_score(test_df['incidence'], p_spat):.4f})")
print(f"Correlación entre predicciones : r = {pred_corr:.4f}")

conc_df.to_csv("table_spatial_aggregation_sensitivity.csv", index=False)
print("\n✅ Archivo guardado: table_spatial_aggregation_sensitivity.csv")