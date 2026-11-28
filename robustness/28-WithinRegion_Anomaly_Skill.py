# ==============================================================================
# SCRIPT: 28-WithinRegion_Anomaly_Skill.py
# ==============================================================================
# DESCRIPTION:
#   Computes within-region interannual anomaly skill (R2_within, evaluating
#   de-meaned fluctuations y_{r,t} - y_bar_r against y_hat_{r,t} - y_hat_bar_r
#   and training-baseline anomalies) alongside pooled R2 across all nine
#   candidate architectures on the 2021-2024 out-of-sample test set (n=1,360).
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years) containing ['country_region', 'year',
#                         'incidence', 'temperature', 'precipitation', 'humidity'].
#
# OUTPUTS:
#   - table_within_region_skill.csv : Pooled R2, Within-Region Anomaly R2, and
#                                     Anomaly Correlation (r_within) per model.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, statsmodels, pygam, xgboost,
#   lightgbm, tensorflow
# ==============================================================================

import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import tensorflow as tf
import xgboost as xgb
from pygam import LinearGAM, s
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
np.random.seed(42)
tf.random.set_seed(42)

# ------------------------------------------------------------------------------
# 1. PREPARACIÓN DE PARTICIONES ALINEADAS (TRAIN <=2016, VAL 2017-20, TEST 2021-24)
# ------------------------------------------------------------------------------
df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"]    = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

df_tab = df.dropna().reset_index(drop=True)
train_tab = df_tab[df_tab["year"] <= 2016].sort_values(["country_region", "year"]).reset_index(drop=True)
val_tab   = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)].sort_values(["country_region", "year"]).reset_index(drop=True)
test_tab  = df_tab[df_tab["year"] >= 2021].sort_values(["country_region", "year"]).reset_index(drop=True)

features_tab = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
X_tr, y_tr = train_tab[features_tab], train_tab["incidence"].values
X_va, y_va = val_tab[features_tab], val_tab["incidence"].values
X_te, y_te = test_tab[features_tab], test_tab["incidence"].values

# Secuencias T=5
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

# ------------------------------------------------------------------------------
# 2. PREDICCIONES EN TEST (2021-2024, n=1,360)
# ------------------------------------------------------------------------------
test_preds = {}

# ARIMA
arima_p = []
df_hist_2020 = df[df["year"] <= 2020]
for region in test_tab["country_region"].unique():
    y_h = df_hist_2020[df_hist_2020["country_region"] == region].sort_values("year")["incidence"].values
    try:
        p = ARIMA(y_h, order=(1, 1, 0)).fit().forecast(steps=4)
    except Exception:
        p = np.full(4, y_h[-1])
    arima_p.extend(p)
test_preds["ARIMA"] = np.array(arima_p)

# Mixed-Effects
me = smf.mixedlm(
    "incidence ~ temperature + precipitation + humidity + precip_lag1 + incidence_lag1",
    data=train_tab, groups=train_tab["country_region"]
).fit()
test_preds["Mixed-Effects Panel"] = me.predict(test_tab).values

# GAM
gam = LinearGAM(s(0) + s(1) + s(2) + s(3) + s(4)).fit(X_tr.values, y_tr)
test_preds["GAM"] = gam.predict(X_te.values)

# Random Forest
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
test_preds["Random Forest"] = rf.predict(X_te)

# XGBoost
xgb_m = xgb.XGBRegressor(
    n_estimators=500, max_depth=6, learning_rate=0.03, random_state=42, n_jobs=-1,
    early_stopping_rounds=15
)
xgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
test_preds["XGBoost"] = xgb_m.predict(X_te)

# LightGBM
lgb_m = lgb.LGBMRegressor(
    n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1
)
lgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(15, verbose=False)])
test_preds["LightGBM"] = lgb_m.predict(X_te)

# Secuenciales
def train_seq_pred(model_obj):
    model_obj.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model_obj.fit(X_tr_seq, y_tr_seq, validation_data=(X_va_seq, y_va_seq), epochs=50, batch_size=32, callbacks=[es], verbose=0)
    return model_obj.predict(X_te_seq, verbose=0).flatten() * std_inc + mean_inc

test_preds["GRU"] = train_seq_pred(models.Sequential([layers.GRU(32, input_shape=(TIME_STEPS, len(features_seq))), layers.Dense(1)]))
test_preds["LSTM"] = train_seq_pred(models.Sequential([layers.LSTM(32, input_shape=(TIME_STEPS, len(features_seq))), layers.Dense(1)]))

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

test_preds["Temporal Transformer"] = train_seq_pred(build_transformer((TIME_STEPS, len(features_seq))))

# ------------------------------------------------------------------------------
# 3. MÉTRICAS DE HABILIDAD INTRA-REGIONAL (ANOMALÍAS y_{r,t} - y_bar_r)
# ------------------------------------------------------------------------------
eval_df = test_tab[["country_region", "year", "incidence"]].copy()
eval_df["y_within"] = eval_df["incidence"] - eval_df.groupby("country_region")["incidence"].transform("mean")

rows = []
for name in ["LSTM", "Mixed-Effects Panel", "LightGBM", "GRU", "XGBoost", "GAM", "Random Forest", "Temporal Transformer", "ARIMA"]:
    eval_df["pred"] = test_preds[name]
    eval_df["pred_within"] = eval_df["pred"] - eval_df.groupby("country_region")["pred"].transform("mean")

    r2_pooled = r2_score(eval_df["incidence"], eval_df["pred"])
    r2_within = r2_score(eval_df["y_within"], eval_df["pred_within"])
    r_within  = np.corrcoef(eval_df["y_within"], eval_df["pred_within"])[0, 1]

    rows.append({
        "Model": name,
        "Pooled_R2": round(r2_pooled, 4),
        "Within_Region_Anomaly_R2": round(r2_within, 4),
        "Within_Region_Corr_r": round(r_within, 4),
    })

res_within = pd.DataFrame(rows)
print("\n--- HABILIDAD INTRA-REGIONAL DE ANOMALÍAS (TEST 2021-2024, n=1,360) ---")
print(res_within.to_string(index=False))

res_within.to_csv("table_within_region_skill.csv", index=False)
print("\n✅ Archivo guardado: table_within_region_skill.csv")