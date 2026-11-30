# ==============================================================================
# SCRIPT: 32-POWER_Grid_Cell_Collisions.py
# ==============================================================================
# DESCRIPTION:
#   Quantifies NASA POWER mesoscale (0.5 deg x 0.625 deg) grid-cell collisions
#   across all 340 admin1 centroids by identifying identical 25-year climate
#   trajectories in final_dataset.csv. Reports:
#     1. Total number of unique POWER grid cells represented.
#     2. Distribution of admin1 regions per unique grid cell.
#     3. Out-of-sample (2021-2024) benchmark sensitivity retaining strictly one
#        representative region per unique grid cell to verify ranking stability.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years).
#
# OUTPUTS:
#   - table_power_grid_collisions.csv : Deduplicated one-region-per-cell
#                                       out-of-sample model comparison.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, statsmodels, lightgbm, tensorflow
# ==============================================================================

import os
import random
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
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

# Identify exact unique NASA POWER grid cells via 25-year climate signatures
cell_sigs = {}
for reg, g in df.groupby("country_region"):
    g = g.sort_values("year")
    sig = tuple(
        np.round(
            np.concatenate([g["temperature"].values, g["precipitation"].values, g["humidity"].values]),
            4,
        )
    )
    cell_sigs.setdefault(sig, []).append(reg)

n_unique_cells = len(cell_sigs)
counts = [len(v) for v in cell_sigs.values()]
dist_series = pd.Series(counts).value_counts().sort_index()

print(f"Total regiones admin1: 340")
print(f"Celdas únicas de malla NASA POWER: {n_unique_cells} ({100.0 * n_unique_cells / 340:.1f}%)")
print(f"Regiones compartiendo celda (colisiones): {340 - n_unique_cells}")
print("\nDistribución de regiones por celda única:")
for k_reg, n_cells in dist_series.items():
    print(f"  {k_reg} región(es)/celda: {n_cells} celdas ({k_reg * n_cells} regiones)")

# Retain strictly 1 representative region per unique POWER grid cell
unique_regions = sorted([regs.pop(0) for regs in cell_sigs.values()])
df_dedup = df[df["country_region"].isin(unique_regions)].sort_values(["country_region", "year"]).reset_index(drop=True)

# Evaluate representative models on deduplicated spatial subset (2021-2024)
df_dedup["precip_lag1"] = df_dedup.groupby("country_region")["precipitation"].shift(1)
df_dedup["incidence_lag1"] = df_dedup.groupby("country_region")["incidence"].shift(1)

# 1. Tabular / Panel models (train 2001-2016)
df_tab = df_dedup.dropna(subset=["precip_lag1", "incidence_lag1"]).reset_index(drop=True)
features = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
tr_t = df_tab[df_tab["year"] <= 2016]
va_t = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)]
te_t = df_tab[df_tab["year"] >= 2021]

me = smf.mixedlm("incidence ~ " + " + ".join(features), tr_t, groups=tr_t["country_region"]).fit(reml=False)
re_map = {k: float(np.asarray(v).ravel().item()) for k, v in me.random_effects.items()}
p_me = me.predict(te_t) + te_t["country_region"].map(re_map).fillna(0.0)

lgbm = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=SEED, verbose=-1)
lgbm.fit(tr_t[features], tr_t["incidence"], eval_set=[(va_t[features], va_t["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
p_lgb = lgbm.predict(te_t[features])

# 2. Sequential models (LSTM, GRU) on deduplicated regions
df_seq = df_dedup.dropna(subset=["precip_lag1"]).reset_index(drop=True)
seq_cols = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence"]
scaler = StandardScaler()
scaler.fit(df_seq.loc[df_seq["year"] <= 2016, seq_cols])
df_seq_s = df_seq.copy()
df_seq_s[seq_cols] = scaler.transform(df_seq[seq_cols])

T = 5
X_s, y_s, yrs_s = [], [], []
for reg, g in df_seq_s.groupby("country_region"):
    g = g.sort_values("year")
    vals = g[seq_cols].values
    yrs = g["year"].values
    for i in range(len(vals) - T):
        X_s.append(vals[i : i + T])
        y_s.append(vals[i + T, -1])
        yrs_s.append(yrs[i + T])

X_s, y_s, yrs_s = np.array(X_s), np.array(y_s), np.array(yrs_s)
m_tr, m_va, m_te = yrs_s <= 2016, (yrs_s >= 2017) & (yrs_s <= 2020), yrs_s >= 2021
mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]
y_te_real = y_s[m_te] * std_inc + mean_inc

seq_preds = {}
for arch in ["LSTM", "GRU"]:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    layer_cls = layers.LSTM if arch == "LSTM" else layers.GRU
    net = models.Sequential([layer_cls(32, input_shape=(T, len(seq_cols))), layers.Dense(1)])
    net.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    net.fit(X_s[m_tr], y_s[m_tr], validation_data=(X_s[m_va], y_s[m_va]), epochs=50, batch_size=32,
            callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)], verbose=0)
    seq_preds[arch] = net.predict(X_s[m_te], verbose=0).flatten() * std_inc + mean_inc

def row_stats(name, yt, yp):
    return {
        "Model": name,
        "Test_MAE": round(mean_absolute_error(yt, yp), 2),
        "Test_RMSE": round(np.sqrt(mean_squared_error(yt, yp)), 2),
        "Test_R2": round(r2_score(yt, yp), 4),
    }

y_tab_true = te_t["incidence"].values
res_df = pd.DataFrame([
    row_stats("LSTM", y_te_real, seq_preds["LSTM"]),
    row_stats("Mixed-Effects Panel", y_tab_true, p_me),
    row_stats("LightGBM", y_tab_true, p_lgb),
    row_stats("GRU", y_te_real, seq_preds["GRU"]),
])

print(f"\n--- SENSIBILIDAD SIN COLISIONES DE CELDA (1 REGIÓN POR CELDA ÚNICA: N_reg={n_unique_cells}, N_test={len(y_tab_true)}) ---")
print(res_df.to_string(index=False))
res_df.to_csv("table_power_grid_collisions.csv", index=False)
print("\n✅ Archivo guardado: table_power_grid_collisions.csv")