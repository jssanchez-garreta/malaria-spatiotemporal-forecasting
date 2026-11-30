# ==============================================================================
# SCRIPT: 19b-ClimateForced_Sequence_Models.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates the three sequential deep learning architectures (LSTM, GRU, and
#   Temporal Transformer) under the Climate-Forced / Scenario Projection
#   information set (combining the 5-year historical window t-5..t-1 with
#   contemporaneous target-year climate covariates T_t, P_t, H_t) using Z-score
#   standardization, matching the exact sequence construction and training
#   protocol of 07-GRU.py and 19-LSTM.py on the 2021-2024 out-of-sample test
#   partition (N_test = 1,360).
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
tf.keras.utils.set_random_seed(SEED)

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df = df.dropna().reset_index(drop=True)

features = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence"]
exo_indices = [0, 1, 2]  # temperature, precipitation, humidity at target year t

scaler = StandardScaler()
train_mask_scaler = df["year"] <= 2016
scaler.fit(df.loc[train_mask_scaler, features])

df_scaled = df.copy()
df_scaled[features] = scaler.transform(df[features])

TIME_STEPS = 5
X_seq, X_exo, y, y_years = [], [], [], []

for region in df_scaled["country_region"].unique():
    region_df = df_scaled[df_scaled["country_region"] == region].sort_values("year")
    vals = region_df[features].values
    yrs = region_df["year"].values

    for i in range(len(vals) - TIME_STEPS):
        X_seq.append(vals[i : i + TIME_STEPS])               # t-5 .. t-1
        X_exo.append(vals[i + TIME_STEPS, exo_indices])      # target-year climate (T_t, P_t, H_t)
        y.append(vals[i + TIME_STEPS, -1])                   # target incidence y_t
        y_years.append(yrs[i + TIME_STEPS])

X_seq = np.array(X_seq, dtype=np.float32)
X_exo = np.array(X_exo, dtype=np.float32)
y = np.array(y, dtype=np.float32)
y_years = np.array(y_years)

tr_mask = y_years <= 2016
va_mask = (y_years >= 2017) & (y_years <= 2020)
te_mask = y_years >= 2021

mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]
y_va_real = y[va_mask] * std_inc + mean_inc
y_te_real = y[te_mask] * std_inc + mean_inc

def build_model(arch):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    inp_seq = layers.Input(shape=(TIME_STEPS, len(features)))
    inp_exo = layers.Input(shape=(len(exo_indices),))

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
    m.fit([X_seq[tr_mask], X_exo[tr_mask]], y[tr_mask],
          validation_data=([X_seq[va_mask], X_exo[va_mask]], y[va_mask]),
          epochs=50, batch_size=32, callbacks=[es], verbose=0)

    p_va = m.predict([X_seq[va_mask], X_exo[va_mask]], verbose=0).flatten() * std_inc + mean_inc
    p_te = m.predict([X_seq[te_mask], X_exo[te_mask]], verbose=0).flatten() * std_inc + mean_inc

    res.append({
        "Model": arch,
        "Val_MAE": round(mean_absolute_error(y_va_real, p_va), 2),
        "Val_RMSE": round(np.sqrt(mean_squared_error(y_va_real, p_va)), 2),
        "Test_MAE": round(mean_absolute_error(y_te_real, p_te), 2),
        "Test_RMSE": round(np.sqrt(mean_squared_error(y_te_real, p_te)), 2),
        "Test_R2": round(r2_score(y_te_real, p_te), 4),
    })

res_df = pd.DataFrame(res)
print("\n--- MODELOS SECUENCIALES BAJO ESCENARIO CLIMATE-FORCED (t-5..t-1 + CLIMA AÑO t) ---")
print(res_df.to_string(index=False))
res_df.to_csv("table_climate_forced_sequences.csv", index=False)
print("\n✅ Archivo guardado: table_climate_forced_sequences.csv")