# ==============================================================================
# SCRIPT: 19b-ClimateForced_Sequence_Models.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates the three sequential deep learning architectures (LSTM, GRU, and
#   Temporal Transformer) under the Climate-Forced / Scenario Projection
#   information set (combining the 5-year historical window t-5..t-1 with
#   contemporaneous target-year climate covariates T_t, P_t, H_t) using Z-score
#   standardization on both predictors and target incidence, matching the exact
#   training protocol of 07-GRU.py and 19-LSTM.py on the 2021-2024 out-of-sample
#   test partition (N_test = 1,360).
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years).
#
# OUTPUTS:
#   - table_climate_forced_sequences.csv : Val and Test MAE, RMSE, and R2 for
#                                          climate-forced LSTM, GRU, Transformer.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, tensorflow
# ==============================================================================

import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models, callbacks

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

seq_features = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
exo_features = ["temperature", "precipitation", "humidity"]
T = 5

X_seq_list, X_exo_list, y_list, years_list = [], [], [], []

for reg, g in df.groupby("country_region"):
    g = g.dropna(subset=seq_features).sort_values("year").reset_index(drop=True)
    vals_seq = g[seq_features].values
    vals_exo = g[exo_features].values
    vals_y = g["incidence"].values
    yrs = g["year"].values
    for idx in range(T, len(g)):
        X_seq_list.append(vals_seq[idx - T : idx])   # t-5 .. t-1
        X_exo_list.append(vals_exo[idx])             # target-year climate (T_t, P_t, H_t)
        y_list.append(vals_y[idx])
        years_list.append(yrs[idx])

X_seq = np.array(X_seq_list, dtype=np.float32)
X_exo = np.array(X_exo_list, dtype=np.float32)
y_all = np.array(y_list, dtype=np.float32)
years_all = np.array(years_list)

tr_mask = years_all <= 2016
va_mask = (years_all >= 2017) & (years_all <= 2020)
te_mask = years_all >= 2021

scaler_seq = StandardScaler()
X_seq[tr_mask] = scaler_seq.fit_transform(X_seq[tr_mask].reshape(-1, len(seq_features))).reshape(-1, T, len(seq_features))
X_seq[va_mask] = scaler_seq.transform(X_seq[va_mask].reshape(-1, len(seq_features))).reshape(-1, T, len(seq_features))
X_seq[te_mask] = scaler_seq.transform(X_seq[te_mask].reshape(-1, len(seq_features))).reshape(-1, T, len(seq_features))

scaler_exo = StandardScaler()
X_exo[tr_mask] = scaler_exo.fit_transform(X_exo[tr_mask])
X_exo[va_mask] = scaler_exo.transform(X_exo[va_mask])
X_exo[te_mask] = scaler_exo.transform(X_exo[te_mask])

scaler_y = StandardScaler()
y_tr_s = scaler_y.fit_transform(y_all[tr_mask].reshape(-1, 1)).ravel()
y_va_s = scaler_y.transform(y_all[va_mask].reshape(-1, 1)).ravel()

def build_model(arch):
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    inp_seq = layers.Input(shape=(T, len(seq_features)))
    inp_exo = layers.Input(shape=(len(exo_features),))

    if arch == "LSTM":
        h = layers.LSTM(32)(inp_seq)
    elif arch == "GRU":
        h = layers.GRU(32)(inp_seq)
    else:
        x = layers.Dense(32)(inp_seq)
        attn = layers.MultiHeadAttention(num_heads=2, key_dim=32)(x, x)
        x = layers.LayerNormalization()(x + attn)
        ffn = layers.Dense(32, activation="relu")(x)
        x = layers.LayerNormalization()(x + ffn)
        h = layers.GlobalAveragePooling1D()(x)

    merged = layers.Concatenate()([h, inp_exo])
    out = layers.Dense(1)(merged)
    m = models.Model(inputs=[inp_seq, inp_exo], outputs=out)
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    return m

res = []
for arch in ["LSTM", "GRU", "Temporal Transformer"]:
    m = build_model(arch)
    es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    m.fit([X_seq[tr_mask], X_exo[tr_mask]], y_tr_s,
          validation_data=([X_seq[va_mask], X_exo[va_mask]], y_va_s),
          epochs=50, batch_size=32, callbacks=[es], verbose=0)

    p_va = scaler_y.inverse_transform(m.predict([X_seq[va_mask], X_exo[va_mask]], verbose=0)).ravel()
    p_te = scaler_y.inverse_transform(m.predict([X_seq[te_mask], X_exo[te_mask]], verbose=0)).ravel()

    res.append({
        "Model": arch,
        "Val_MAE": round(mean_absolute_error(y_all[va_mask], p_va), 2),
        "Val_RMSE": round(np.sqrt(mean_squared_error(y_all[va_mask], p_va)), 2),
        "Test_MAE": round(mean_absolute_error(y_all[te_mask], p_te), 2),
        "Test_RMSE": round(np.sqrt(mean_squared_error(y_all[te_mask], p_te)), 2),
        "Test_R2": round(r2_score(y_all[te_mask], p_te), 4),
    })

res_df = pd.DataFrame(res)
print("\n--- MODELOS SECUENCIALES BAJO ESCENARIO CLIMATE-FORCED (t-5..t-1 + CLIMA AÑO t) ---")
print(res_df.to_string(index=False))
res_df.to_csv("table_climate_forced_sequences.csv", index=False)
print("\n✅ Archivo guardado: table_climate_forced_sequences.csv")