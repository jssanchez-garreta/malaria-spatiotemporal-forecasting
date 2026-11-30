# ==============================================================================
# SCRIPT: 19c-Sequence_Collinearity_Ablation.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates a feature-redundancy ablation on sequential deep learning models
#   (LSTM and GRU) over the 2021-2024 out-of-sample test partition
#   (N_test = 1,360), contrasting the parity F=5 sequence tensor
#   (T_tau, P_tau, H_tau, P_{tau-1}, y_tau) against a strictly non-redundant
#   F=4 tensor omitting per-step precip_lag1 (T_tau, P_tau, H_tau, y_tau).
#   Reports predictive accuracy and PDP profile stability across both tensors.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset.
#
# OUTPUTS:
#   - table_sequence_ablation.csv : Out-of-sample MAE, RMSE, R2, and PDP
#                                   profile alignment across F=5 vs. F=4 tensors.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, tensorflow
# ==============================================================================

import os
import random
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models, callbacks

warnings.filterwarnings("ignore")
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df_clean = df.dropna().reset_index(drop=True)

T = 5

def run_tensor_spec(feat_list, label):
    scaler = StandardScaler()
    scaler.fit(df_clean.loc[df_clean["year"] <= 2016, feat_list])
    df_s = df_clean.copy()
    df_s[feat_list] = scaler.transform(df_clean[feat_list])

    X, y, yrs = [], [], []
    for _, g in df_s.groupby("country_region"):
        g = g.sort_values("year")
        vals = g[feat_list].values
        yr_v = g["year"].values
        for i in range(len(vals) - T):
            X.append(vals[i : i + T])
            y.append(vals[i + T, -1])
            yrs.append(yr_v[i + T])

    X, y, yrs = np.array(X), np.array(y), np.array(yrs)
    tr, va, te = yrs <= 2016, (yrs >= 2017) & (yrs <= 2020), yrs >= 2021
    mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]
    y_te_real = y[te] * std_inc + mean_inc

    out_rows = []
    lstm_model = None
    for arch in ["LSTM", "GRU"]:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        cls = layers.LSTM if arch == "LSTM" else layers.GRU
        net = models.Sequential([cls(32, input_shape=(T, len(feat_list))), layers.Dense(1)])
        net.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
        net.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=50, batch_size=32,
                callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)], verbose=0)
        p_te = net.predict(X[te], verbose=0).flatten() * std_inc + mean_inc
        out_rows.append({
            "Tensor_Spec": label,
            "Model": arch,
            "Test_MAE": round(mean_absolute_error(y_te_real, p_te), 2),
            "Test_RMSE": round(np.sqrt(mean_squared_error(y_te_real, p_te)), 2),
            "Test_R2": round(r2_score(y_te_real, p_te), 4),
        })
        if arch == "LSTM":
            lstm_model = net
    return out_rows, lstm_model, X[te], scaler

rows_f5, m_f5, Xte_f5, sc_f5 = run_tensor_spec(["temperature", "precipitation", "humidity", "precip_lag1", "incidence"], "Parity F=5 (with precip_lag1)")
rows_f4, m_f4, Xte_f4, sc_f4 = run_tensor_spec(["temperature", "precipitation", "humidity", "incidence"], "Non-Redundant F=4 (no precip_lag1)")

res_df = pd.DataFrame(rows_f5 + rows_f4)
print("\n--- ABLACIÓN DE REDUNDANCIA EN TENSOR SECUENCIAL (2021-2024) ---")
print(res_df.to_string(index=False))

# Compare sustained-forcing PDP shapes for temperature, precipitation, and humidity between F=5 and F=4 LSTM
tr_raw = df_clean[df_clean["year"] <= 2016]
mean_inc, std_inc = sc_f5.mean_[-1], sc_f5.scale_[-1]
print("\n--- ESTABILIDAD DE PERFILES PDP EN LSTM (F=5 vs. F=4) ---")
for j, col in enumerate(["temperature", "precipitation", "humidity"]):
    lo, hi = np.quantile(tr_raw[col], [0.01, 0.99])
    grid = np.linspace(lo, hi, 40)
    mu_j, sd_j = sc_f5.mean_[j], sc_f5.scale_[j]
    pdp5, pdp4 = [], []
    for g_val in grid:
        g_std = (g_val - mu_j) / sd_j
        X5 = Xte_f5.copy(); X5[:, :, j] = g_std
        X4 = Xte_f4.copy(); X4[:, :, j] = g_std
        pdp5.append(np.mean(m_f5.predict(X5, verbose=0).flatten() * std_inc + mean_inc))
        pdp4.append(np.mean(m_f4.predict(X4, verbose=0).flatten() * std_inc + mean_inc))
    r_pdp = float(pd.Series(pdp5).corr(pd.Series(pdp4)))
    pk5 = round(float(grid[int(np.argmax(pdp5))]), 2)
    pk4 = round(float(grid[int(np.argmax(pdp4))]), 2)
    print(f"{col:15s} | PDP Corr r = {r_pdp:.4f} | Peak F=5: {pk5:8.2f} | Peak F=4: {pk4:8.2f}")

res_df.to_csv("table_sequence_ablation.csv", index=False)
print("\n✅ Archivo guardado: table_sequence_ablation.csv")