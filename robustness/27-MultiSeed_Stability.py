# ==============================================================================
# SCRIPT: 27-MultiSeed_Stability.py
# ==============================================================================
# DESCRIPTION:
#   Quantifies run-to-run stochastic initialization variability across 5
#   independent random seeds ([42, 100, 2024, 7, 99]) for the three neural
#   sequence architectures (LSTM, GRU, and Temporal Transformer) on the
#   2021-2024 out-of-sample test partition (n=1,360).
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years).
#
# OUTPUTS:
#   - table_multiseed_stability.csv : Mean and SD of Test MAE, RMSE, and R2
#                                     across 5 random seeds.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, tensorflow
# ==============================================================================

import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1. PREPARACIÓN DE SECUENCIAS T=5
# ------------------------------------------------------------------------------
df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)

df_seq_base = df.dropna().reset_index(drop=True)
features_seq = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence"]

scaler = StandardScaler()
scaler.fit(df_seq_base.loc[df_seq_base["year"] <= 2016, features_seq])

df_scaled = df_seq_base.copy()
df_scaled[features_seq] = scaler.transform(df_seq_base[features_seq])

TIME_STEPS = 5
X_seq_all, y_seq_all, seq_years = [], [], []

for region in sorted(df_scaled["country_region"].unique()):
    region_df = df_scaled[df_scaled["country_region"] == region].sort_values("year")
    vals = region_df[features_seq].values
    yrs = region_df["year"].values
    for i in range(len(vals) - TIME_STEPS):
        X_seq_all.append(vals[i : i + TIME_STEPS])
        y_seq_all.append(vals[i + TIME_STEPS, -1])
        seq_years.append(yrs[i + TIME_STEPS])

X_seq_all = np.array(X_seq_all)
y_seq_all = np.array(y_seq_all)
seq_years = np.array(seq_years)

X_tr, y_tr = X_seq_all[seq_years <= 2016], y_seq_all[seq_years <= 2016]
X_va, y_va = X_seq_all[(seq_years >= 2017) & (seq_years <= 2020)], y_seq_all[(seq_years >= 2017) & (seq_years <= 2020)]
X_te, y_te = X_seq_all[seq_years >= 2021], y_seq_all[seq_years >= 2021]

mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]
y_te_real = y_te * std_inc + mean_inc

# ------------------------------------------------------------------------------
# 2. EVALUACIÓN MULTI-SEMILLA (5 SEMILLAS INDEPENDIENTES)
# ------------------------------------------------------------------------------
seeds = [42, 100, 2024, 7, 99]
records = []

def build_transformer(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.Dense(32)(inp)
    attn = layers.MultiHeadAttention(num_heads=2, key_dim=32)(x, x)
    x = layers.LayerNormalization()(layers.Add()([x, attn]))
    ff = layers.Dense(32, activation="relu")(x)
    x = layers.LayerNormalization()(layers.Add()([x, ff]))
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(1)(x)
    return models.Model(inp, out)

for s_val in seeds:
    np.random.seed(s_val)
    tf.random.set_seed(s_val)

    architectures = {
        "LSTM": models.Sequential([layers.LSTM(32, input_shape=(TIME_STEPS, len(features_seq))), layers.Dense(1)]),
        "GRU": models.Sequential([layers.GRU(32, input_shape=(TIME_STEPS, len(features_seq))), layers.Dense(1)]),
        "Temporal Transformer": build_transformer((TIME_STEPS, len(features_seq))),
    }

    for name, mod in architectures.items():
        mod.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
        es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        mod.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=50, batch_size=32, callbacks=[es], verbose=0)
        preds = mod.predict(X_te, verbose=0).flatten() * std_inc + mean_inc

        records.append({
            "Model": name,
            "Seed": s_val,
            "MAE": mean_absolute_error(y_te_real, preds),
            "RMSE": np.sqrt(mean_squared_error(y_te_real, preds)),
            "R2": r2_score(y_te_real, preds),
        })

df_seeds = pd.DataFrame(records)
summary = df_seeds.groupby("Model")[["MAE", "RMSE", "R2"]].agg(["mean", "std"]).round(4)

print("\n--- ESTABILIDAD MULTI-SEMILLA (5 SEMILLAS INDEPENDIENTES) ---")
print(summary)

summary.to_csv("table_multiseed_stability.csv")
print("\n✅ Archivo guardado: table_multiseed_stability.csv")