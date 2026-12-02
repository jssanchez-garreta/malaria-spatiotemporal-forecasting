# ==============================================================================
# SCRIPT: 35-LSTM_PDP_Estimands_Bootstrap.py
# ==============================================================================
# DESCRIPTION:
#   Distinguishes the two LSTM Partial Dependence estimands:
#     (i)  Terminal-step impulse PDP (perturbing only tau = t-1), and
#     (ii) Sustained multi-year regime forcing PDP (forcing all T = 5 steps),
#   computing peak/threshold locations alongside 95% region-block bootstrap
#   confidence intervals (B = 1,000 resamples of intact 4-year regional blocks)
#   for both the primary F = 5 LSTM and the non-redundant F = 4 ablation.
# ==============================================================================

import os
import random
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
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
df_seq = df.dropna(subset=["precip_lag1"]).reset_index(drop=True)

T = 5

def fit_and_bootstrap_lstm(cols, label):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    scaler = StandardScaler()
    scaler.fit(df_seq.loc[df_seq["year"] <= 2016, cols])
    df_s = df_seq.copy()
    df_s[cols] = scaler.transform(df_seq[cols])

    X_s, y_s, yrs_s, regs_s = [], [], [], []
    for reg, g in df_s.groupby("country_region"):
        g = g.sort_values("year")
        vals = g[cols].values
        yrs = g["year"].values
        for i in range(len(vals) - T):
            X_s.append(vals[i : i + T])
            y_s.append(vals[i + T, -1])
            yrs_s.append(yrs[i + T])
            regs_s.append(reg)

    X_s, y_s, yrs_s, regs_s = np.array(X_s), np.array(y_s), np.array(yrs_s), np.array(regs_s)
    m_tr, m_va, m_te = yrs_s <= 2016, (yrs_s >= 2017) & (yrs_s <= 2020), yrs_s >= 2021
    mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]

    net = models.Sequential([layers.LSTM(32, input_shape=(T, len(cols))), layers.Dense(1)])
    net.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    net.fit(
        X_s[m_tr], y_s[m_tr], validation_data=(X_s[m_va], y_s[m_va]),
        epochs=50, batch_size=32,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
        verbose=0
    )

    X_te = X_s[m_te]
    n_reg = 340
    B = 1000
    np.random.seed(SEED)
    boot_idx = np.random.randint(0, n_reg, size=(B, n_reg))

    print(f"\n=== {label} ===")
    for feat_name, phys_label in [("temperature", "Mean Temp (C)"), ("precipitation", "Annual Precip (mm)")]:
        j = cols.index(feat_name)
        raw_vals = df_seq.loc[df_seq["year"] <= 2016, feat_name].values
        lo, hi = np.quantile(raw_vals, [0.01, 0.99])
        grid = np.linspace(lo, hi, 40)
        grid_scaled = (grid - scaler.mean_[j]) / scaler.scale_[j]

        for mode in ["Sustained T=5 Forcing", "Terminal tau=t-1 Impulse"]:
            # Precompute prediction matrix (N_test=1360, G=40)
            pred_mat = np.zeros((X_te.shape[0], len(grid)))
            for g_i, gs in enumerate(grid_scaled):
                X_mod = X_te.copy()
                if mode == "Sustained T=5 Forcing":
                    X_mod[:, :, j] = gs
                else:
                    X_mod[:, -1, j] = gs
                pred_mat[:, g_i] = net.predict(X_mod, batch_size=512, verbose=0).flatten() * std_inc + mean_inc

            pdp_curve = pred_mat.mean(axis=0)
            pt_peak = float(grid[np.argmax(pdp_curve)])

            # Reshape to (340 regions, 4 years, 40 grid points) for fast block bootstrap
            reg_curves = pred_mat.reshape(n_reg, 4, len(grid)).mean(axis=1)
            boot_curves = reg_curves[boot_idx].mean(axis=1)
            boot_peaks = grid[np.argmax(boot_curves, axis=1)]
            ci_lo, ci_hi = np.percentile(boot_peaks, [2.5, 97.5])
            print(f"{phys_label:20s} | {mode:25s} | Peak={pt_peak:8.2f} | 95% Region-Boot CI=[{ci_lo:8.2f}, {ci_hi:8.2f}]")

fit_and_bootstrap_lstm(["temperature", "precipitation", "humidity", "precip_lag1", "incidence"], "Primary LSTM (F=5)")
fit_and_bootstrap_lstm(["temperature", "precipitation", "humidity", "incidence"], "Non-Redundant Ablation LSTM (F=4)")