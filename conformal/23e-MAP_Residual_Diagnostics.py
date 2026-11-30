# ==============================================================================
# SCRIPT: 23e-MAP_Residual_Diagnostics.py
# ==============================================================================
# DESCRIPTION:
#   Quantifies spatial and temporal residual structure relative to MAP-modeled
#   incidence surfaces across top-performing architectures (LSTM, Mixed-Effects
#   Panel, and LightGBM) by computing:
#     1. Annual spatial autocorrelation (Moran's I, inverse Haversine distance
#        weights <= 500 km) of out-of-sample test residuals (2021-2024).
#     2. Calibration-to-test (2017-2020 vs. 2021-2024) non-conformity score
#        distribution shifts: residual variance ratio, 95th-percentile quantile
#        shift, 1-Wasserstein distance, and two-sample Kolmogorov-Smirnov test.
#
# INPUTS:
#   - final_dataset.csv       : Harmonized spatio-temporal panel dataset.
#   - regions_coordinates.csv : Admin1 centroid latitude/longitude coordinates.
#
# OUTPUTS:
#   - table_map_residual_diagnostics.csv : Spatial Moran's I and calibration-to-
#                                          test shift diagnostics.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scipy, scikit-learn, statsmodels, lightgbm, tensorflow
# ==============================================================================

import os
import random
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import tensorflow as tf
from scipy import stats
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models, callbacks

warnings.filterwarnings("ignore")
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

df = pd.read_csv("final_dataset.csv")
coords = pd.read_csv("regions_coordinates.csv")
coords.columns = coords.columns.str.strip()
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)

lat_col = next(c for c in coords.columns if c.lower().startswith("lat"))
lon_col = next(c for c in coords.columns if c.lower().startswith("lon"))
coords = coords.sort_values("country_region").reset_index(drop=True)
reg_order = coords["country_region"].tolist()

# Spatial weight matrix W (inverse Haversine distance <= 500 km, row-standardized)
lats = np.radians(coords[lat_col].values)
lons = np.radians(coords[lon_col].values)
dlat = lats[:, None] - lats[None, :]
dlon = lons[:, None] - lons[None, :]
a = np.sin(dlat / 2.0) ** 2 + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dlon / 2.0) ** 2
dist_km = 6371.0 * 2.0 * np.arcsin(np.sqrt(a))
np.fill_diagonal(dist_km, np.inf)
W = np.where(dist_km <= 500.0, 1.0 / np.maximum(dist_km, 1.0), 0.0)
row_sums = W.sum(axis=1, keepdims=True)
W = np.divide(W, row_sums, out=np.zeros_like(W), where=row_sums > 0)

def morans_i(vec):
    z = vec - np.mean(vec)
    denom = np.sum(z ** 2)
    if denom == 0:
        return 0.0
    num = float(z @ W @ z)
    return (len(z) / np.sum(W)) * (num / denom)

df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)
feats = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]

df_tab = df.dropna(subset=feats).reset_index(drop=True)
tr_t = df_tab[df_tab["year"] <= 2016].copy()
ca_t = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)].copy()
te_t = df_tab[df_tab["year"] >= 2021].copy()

res_cal, res_test = {}, {}

# Mixed-Effects
me = smf.mixedlm("incidence ~ " + " + ".join(feats), tr_t, groups=tr_t["country_region"]).fit(reml=False)
re_map = {k: float(np.asarray(v).ravel().item()) for k, v in me.random_effects.items()}
res_cal["Mixed-Effects"] = ca_t["incidence"].values - (me.predict(ca_t) + ca_t["country_region"].map(re_map).fillna(0.0)).values
res_test["Mixed-Effects"] = te_t["incidence"].values - (me.predict(te_t) + te_t["country_region"].map(re_map).fillna(0.0)).values

# LightGBM
lgbm = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=SEED, verbose=-1)
lgbm.fit(tr_t[feats], tr_t["incidence"], eval_set=[(ca_t[feats], ca_t["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
res_cal["LightGBM"] = ca_t["incidence"].values - lgbm.predict(ca_t[feats])
res_test["LightGBM"] = te_t["incidence"].values - lgbm.predict(te_t[feats])

# LSTM
df_seq = df.dropna(subset=["precip_lag1"]).reset_index(drop=True)
seq_cols = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence"]
scaler = StandardScaler()
scaler.fit(df_seq.loc[df_seq["year"] <= 2016, seq_cols])
df_seq_s = df_seq.copy()
df_seq_s[seq_cols] = scaler.transform(df_seq[seq_cols])

T = 5
X_s, y_s, yrs_s, regs_s = [], [], [], []
for reg, g in df_seq_s.groupby("country_region"):
    g = g.sort_values("year")
    vals = g[seq_cols].values
    yrs = g["year"].values
    for i in range(len(vals) - T):
        X_s.append(vals[i : i + T])
        y_s.append(vals[i + T, -1])
        yrs_s.append(yrs[i + T])
        regs_s.append(reg)

X_s, y_s, yrs_s, regs_s = np.array(X_s), np.array(y_s), np.array(yrs_s), np.array(regs_s)
m_tr, m_va, m_te = yrs_s <= 2016, (yrs_s >= 2017) & (yrs_s <= 2020), yrs_s >= 2021
mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]

net = models.Sequential([layers.LSTM(32, input_shape=(T, len(seq_cols))), layers.Dense(1)])
net.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
net.fit(X_s[m_tr], y_s[m_tr], validation_data=(X_s[m_va], y_s[m_va]), epochs=50, batch_size=32,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)], verbose=0)

p_c = net.predict(X_s[m_va], verbose=0).flatten() * std_inc + mean_inc
p_t = net.predict(X_s[m_te], verbose=0).flatten() * std_inc + mean_inc
cal_m = ca_t[["country_region", "year", "incidence"]].merge(pd.DataFrame({"country_region": regs_s[m_va], "year": yrs_s[m_va], "p": p_c}), on=["country_region", "year"])
te_m = te_t[["country_region", "year", "incidence"]].merge(pd.DataFrame({"country_region": regs_s[m_te], "year": yrs_s[m_te], "p": p_t}), on=["country_region", "year"])
res_cal["LSTM"] = cal_m["incidence"].values - cal_m["p"].values
res_test["LSTM"] = te_m["incidence"].values - te_m["p"].values

rows = []
for name in ["LSTM", "Mixed-Effects", "LightGBM"]:
    rc, rt = res_cal[name], res_test[name]
    sc, st = np.abs(rc), np.abs(rt)
    var_ratio = float(np.var(rt) / np.var(rc))
    q95_cal = float(np.quantile(sc, 0.95))
    q95_test = float(np.quantile(st, 0.95))
    w_dist = float(stats.wasserstein_distance(sc, st))
    ks_stat, ks_p = stats.ks_2samp(sc, st)

    te_tmp = te_t[["country_region", "year"]].copy()
    te_tmp["res"] = rt
    mi_years = []
    for yr in (2021, 2022, 2023, 2024):
        vec_y = te_tmp[te_tmp["year"] == yr].set_index("country_region").reindex(reg_order)["res"].values
        mi_years.append(morans_i(vec_y))

    rows.append({
        "Model": name,
        "MoranI_2021": round(mi_years.pop(0), 4),
        "MoranI_2022": round(mi_years.pop(0), 4),
        "MoranI_2023": round(mi_years.pop(0), 4),
        "MoranI_2024": round(mi_years.pop(0), 4),
        "Var_Ratio(Test/Cal)": round(var_ratio, 3),
        "q95_Cal": round(q95_cal, 2),
        "q95_Test": round(q95_test, 2),
        "Wasserstein_Dist": round(w_dist, 2),
        "KS_Stat": round(float(ks_stat), 4),
    })

out_df = pd.DataFrame(rows)
print("\n--- DIAGNÓSTICO DE RESIDUOS MAP: AUTOCORRELACIÓN ESPACIAL (MORAN'S I) Y SHIFT CALIBRACIÓN->TEST ---")
print(out_df.to_string(index=False))
out_df.to_csv("table_map_residual_diagnostics.csv", index=False)
print("\n✅ Archivo guardado: table_map_residual_diagnostics.csv")