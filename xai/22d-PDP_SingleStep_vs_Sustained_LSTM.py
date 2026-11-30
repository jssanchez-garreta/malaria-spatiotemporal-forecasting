# ==============================================================================
# SCRIPT: 22d-PDP_SingleStep_vs_Sustained_LSTM.py
# ==============================================================================
# DESCRIPTION:
#   Compares the terminal single-step (tau = t-1) PDP estimand against the
#   multi-year sustained-forcing (tau = t-5..t-1) PDP estimand in LSTM on the
#   2021-2024 out-of-sample test partition (N_test = 1,360) to verify whether
#   non-linear environmental inflection points remain invariant across PDP
#   counterfactual definitions.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset.
#
# OUTPUTS:
#   - table_lstm_pdp_estimands.csv : Peak grid values under single-step vs.
#                                    sustained-forcing LSTM PDPs.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, tensorflow
# ==============================================================================

import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models, callbacks

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df = df.dropna().reset_index(drop=True)

features = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence"]
scaler = StandardScaler()
scaler.fit(df.loc[df["year"] <= 2016, features])
df_scaled = df.copy()
df_scaled[features] = scaler.transform(df[features])

T = 5
X, y, y_years = [], [], []
for reg in df_scaled["country_region"].unique():
    g = df_scaled[df_scaled["country_region"] == reg].sort_values("year")
    vals = g[features].values
    yrs = g["year"].values
    for i in range(len(vals) - T):
        X.append(vals[i : i + T])
        y.append(vals[i + T, -1])
        y_years.append(yrs[i + T])

X, y, y_years = np.array(X), np.array(y), np.array(y_years)
tr, va, te = y_years <= 2016, (y_years >= 2017) & (y_years <= 2020), y_years >= 2021

m = models.Sequential([layers.LSTM(32, input_shape=(T, len(features))), layers.Dense(1)])
m.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
m.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=50, batch_size=32,
      callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)], verbose=0)

mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]
X_te = X[te].copy()
tr_raw = df[df["year"] <= 2016]

rows = []
for j, col in enumerate(["temperature", "precipitation", "precip_lag1", "humidity"]):
    lo, hi = np.quantile(tr_raw[col], [0.01, 0.99])
    grid = np.linspace(lo, hi, 40)
    mu_j, sd_j = scaler.mean_[j], scaler.scale_[j]

    pdp_sust, pdp_single = [], []
    for g_val in grid:
        g_std = (g_val - mu_j) / sd_j
        # Sustained forcing (all T=5 steps)
        X_s = X_te.copy()
        X_s[:, :, j] = g_std
        p_s = m.predict(X_s, verbose=0).flatten() * std_inc + mean_inc
        pdp_sust.append(np.mean(p_s))

        # Single terminal step (tau = t-1 only)
        X_1 = X_te.copy()
        X_1[:, -1, j] = g_std
        p_1 = m.predict(X_1, verbose=0).flatten() * std_inc + mean_inc
        pdp_single.append(np.mean(p_1))

    peak_sust = round(float(grid[int(np.argmax(pdp_sust))]), 2)
    peak_single = round(float(grid[int(np.argmax(pdp_single))]), 2)
    corr = round(float(np.corrcoef(pdp_sust, pdp_single)[0, 1]), 4)
    print(f"{col:15s} | Sustained Peak: {peak_sust:8.2f} | Single-Step (t-1) Peak: {peak_single:8.2f} | Curve Corr r: {corr:.4f}")
    rows.append({"Feature": col, "Sustained_Peak": peak_sust, "SingleStep_Peak": peak_single, "Profile_Corr_r": corr})

pd.DataFrame(rows).to_csv("table_lstm_pdp_estimands.csv", index=False)
print("\n✅ Archivo guardado: table_lstm_pdp_estimands.csv")
