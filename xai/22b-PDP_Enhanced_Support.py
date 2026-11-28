# ==============================================================================
# SCRIPT: 22b-PDP_Enhanced_Support.py
# ==============================================================================
# DESCRIPTION:
#   Generates individual Partial Dependence Plots (Figure5a/b/c to Figure8a/b/c)
#   for Mixed-Effects Panel, LightGBM, and LSTM on the 2021-2024 out-of-sample
#   test set (n=1,360), enhanced with +/- 1 SE uncertainty bands and empirical
#   test-set support rug plots along the horizontal axis.
# ==============================================================================

import warnings
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
np.random.seed(42)
tf.random.set_seed(42)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# 1. Datos y entrenamiento
df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"]    = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

df_tab = df.dropna().reset_index(drop=True)
train_tab = df_tab[df_tab["year"] <= 2016].copy()
val_tab   = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)].copy()
test_tab  = df_tab[df_tab["year"] >= 2021].copy()

features_tab = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
X_tr, y_tr = train_tab[features_tab], train_tab["incidence"].values
X_va, y_va = val_tab[features_tab], val_tab["incidence"].values
X_te = test_tab[features_tab].copy()

me_fit = smf.mixedlm(
    "incidence ~ temperature + precipitation + humidity + precip_lag1 + incidence_lag1",
    data=train_tab, groups=train_tab["country_region"]
).fit()

lgb_fit = lgb.LGBMRegressor(
    n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1
)
lgb_fit.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(15, verbose=False)])

# LSTM
df_seq_base = df.drop(columns=["incidence_lag1"]).dropna().reset_index(drop=True)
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

X_seq_all, y_seq_all, seq_years = np.array(X_seq_all), np.array(y_seq_all), np.array(seq_years)
X_tr_seq, y_tr_seq = X_seq_all[seq_years <= 2016], y_seq_all[seq_years <= 2016]
X_va_seq, y_va_seq = X_seq_all[(seq_years >= 2017) & (seq_years <= 2020)], y_seq_all[(seq_years >= 2017) & (seq_years <= 2020)]
X_te_seq = X_seq_all[seq_years >= 2021]

mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]

lstm_model = models.Sequential([
    layers.LSTM(32, input_shape=(TIME_STEPS, len(features_seq))),
    layers.Dense(1)
])
lstm_model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
lstm_model.fit(X_tr_seq, y_tr_seq, validation_data=(X_va_seq, y_va_seq), epochs=50, batch_size=32, callbacks=[es], verbose=0)

# 2. Generación de Figuras 5a/b/c a 8a/b/c con bandas +/- 1 SE y rug plot de densidad
pdp_specs = [
    ("temperature",   "Mean Annual Temperature (°C)",      "Figure5"),
    ("precipitation", "Total Annual Precipitation (mm)",   "Figure6"),
    ("precip_lag1",   "Lagged Precipitation t-1 (mm)",     "Figure7"),
    ("humidity",      "Mean Annual Relative Humidity (%)", "Figure8"),
]

for feat, xlabel, fig_prefix in pdp_specs:
    f_min, f_max = np.percentile(train_tab[feat], 1), np.percentile(train_tab[feat], 99)
    grid = np.linspace(f_min, f_max, 40)
    f_idx = features_seq.index(feat)
    rug_vals = test_tab[feat].values

    # (a) Mixed-Effects
    means_me, ses_me = [], []
    for g in grid:
        df_tmp = test_tab.copy()
        df_tmp[feat] = g
        p = me_fit.predict(df_tmp).values
        means_me.append(np.mean(p))
        ses_me.append(np.std(p, ddof=1) / np.sqrt(len(p)))

    # (b) LightGBM
    means_lgb, ses_lgb = [], []
    for g in grid:
        X_tmp = X_te.copy()
        X_tmp[feat] = g
        p = lgb_fit.predict(X_tmp)
        means_lgb.append(np.mean(p))
        ses_lgb.append(np.std(p, ddof=1) / np.sqrt(len(p)))

    # (c) LSTM (perturbación sostenida en T=5 pasos)
    means_lstm, ses_lstm = [], []
    for g in grid:
        g_scaled = (g - scaler.mean_[f_idx]) / scaler.scale_[f_idx]
        X_seq_tmp = X_te_seq.copy()
        X_seq_tmp[:, :, f_idx] = g_scaled
        p = lstm_model.predict(X_seq_tmp, verbose=0).flatten() * std_inc + mean_inc
        means_lstm.append(np.mean(p))
        ses_lstm.append(np.std(p, ddof=1) / np.sqrt(len(p)))

    series_info = [
        ("a", means_me,   ses_me,   "#1f77b4", "Mixed-Effects Panel"),
        ("b", means_lgb,  ses_lgb,  "#ff7f0e", "LightGBM"),
        ("c", means_lstm, ses_lstm, "#2ca02c", "LSTM"),
    ]

    for suffix, m_arr, se_arr, color, title in series_info:
        m_arr, se_arr = np.array(m_arr), np.array(se_arr)
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        ax.plot(grid, m_arr, color=color, lw=2.3, label="Marginal PDP")
        ax.fill_between(grid, m_arr - se_arr, m_arr + se_arr, color=color, alpha=0.18, label="±1 SE")

        if feat == "temperature":
            ax.axvspan(22, 29, color="#d62728", alpha=0.08, label="Optimal window (22–29 °C)")

        # Rug plot de soporte empírico en la base del eje X
        y_min, y_max = ax.get_ylim()
        rug_y = y_min + 0.02 * (y_max - y_min)
        ax.plot(rug_vals, np.full_like(rug_vals, rug_y), "|", color="black", alpha=0.22, markersize=6)

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Predicted Incidence (cases / 1,000)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=9)
        plt.tight_layout()
        plt.savefig(f"{fig_prefix}{suffix}.png", dpi=300, bbox_inches="tight")
        plt.close()

print("✅ Figuras PDP mejoradas (Figure5a/b/c a Figure8a/b/c) guardadas con bandas ±1 SE y rug plots.")