# ==============================================================================
# SCRIPT: 26-Disjoint_Conformal_Calibration.py
# ==============================================================================
# DESCRIPTION:
#   Strict temporal decoupling of model selection/early stopping (2017-2018,
#   n=680) from Split Conformal Prediction calibration (2019-2020, n=680) to
#   eliminate double-use optimism bias before evaluating out-of-sample coverage
#   and interval efficiency on the 2021-2024 test horizon (n=1,360).
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years) containing ['country_region', 'year',
#                         'incidence', 'temperature', 'precipitation', 'humidity'].
#
# OUTPUTS:
#   - table_disjoint_conformal.csv : Updated Conformal Prediction metrics (q_hat,
#                                    Empirical Coverage, MPIW, Winkler Score)
#                                    under disjoint tuning/calibration splits.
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
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
np.random.seed(42)
tf.random.set_seed(42)

# ------------------------------------------------------------------------------
# 1. PARTICIONES DISJUNTAS: TRAIN (<=2016), TUNE (2017-2018), CALIB (2019-2020), TEST (2021-2024)
# ------------------------------------------------------------------------------
df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"]    = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

df_tab = df.dropna().reset_index(drop=True)
train_tab = df_tab[df_tab["year"] <= 2016].sort_values(["country_region", "year"]).reset_index(drop=True)
tune_tab  = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2018)].sort_values(["country_region", "year"]).reset_index(drop=True)
calib_tab = df_tab[(df_tab["year"] >= 2019) & (df_tab["year"] <= 2020)].sort_values(["country_region", "year"]).reset_index(drop=True)
test_tab  = df_tab[df_tab["year"] >= 2021].sort_values(["country_region", "year"]).reset_index(drop=True)

features_tab = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
X_tr, y_tr   = train_tab[features_tab], train_tab["incidence"].values
X_tu, y_tu   = tune_tab[features_tab], tune_tab["incidence"].values
X_ca, y_ca   = calib_tab[features_tab], calib_tab["incidence"].values
X_te, y_te   = test_tab[features_tab], test_tab["incidence"].values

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

X_seq_all = np.array(X_seq_all)
y_seq_all = np.array(y_seq_all)
seq_years = np.array(seq_years)

X_tr_seq, y_tr_seq = X_seq_all[seq_years <= 2016], y_seq_all[seq_years <= 2016]
X_tu_seq, y_tu_seq = X_seq_all[(seq_years >= 2017) & (seq_years <= 2018)], y_seq_all[(seq_years >= 2017) & (seq_years <= 2018)]
X_ca_seq, y_ca_seq = X_seq_all[(seq_years >= 2019) & (seq_years <= 2020)], y_seq_all[(seq_years >= 2019) & (seq_years <= 2020)]
X_te_seq, y_te_seq = X_seq_all[seq_years >= 2021], y_seq_all[seq_years >= 2021]

mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]

# ------------------------------------------------------------------------------
# 2. ENTRENAMIENTO (EARLY STOPPING SOLO EN 2017-2018) Y CALIBRACIÓN (2019-2020)
# ------------------------------------------------------------------------------
calib_preds, test_preds = {}, {}

# ARIMA
def run_arima_aligned(df_hist, df_target):
    preds = []
    for region in df_target["country_region"].unique():
        y_h = df_hist[df_hist["country_region"] == region].sort_values("year")["incidence"].values
        n_steps = len(df_target[df_target["country_region"] == region])
        try:
            p = ARIMA(y_h, order=(1, 1, 0)).fit().forecast(steps=n_steps)
        except Exception:
            p = np.full(n_steps, y_h[-1])
        preds.extend(p)
    return np.array(preds)

calib_preds["ARIMA"] = run_arima_aligned(df[df["year"] <= 2018], calib_tab)
test_preds["ARIMA"]  = run_arima_aligned(df[df["year"] <= 2020], test_tab)

# Mixed-Effects
me = smf.mixedlm(
    "incidence ~ temperature + precipitation + humidity + precip_lag1 + incidence_lag1",
    data=train_tab, groups=train_tab["country_region"]
).fit()
calib_preds["Mixed-Effects"] = me.predict(calib_tab).values
test_preds["Mixed-Effects"]  = me.predict(test_tab).values

# GAM
gam = LinearGAM(s(0) + s(1) + s(2) + s(3) + s(4)).fit(X_tr.values, y_tr)
calib_preds["GAM"] = gam.predict(X_ca.values)
test_preds["GAM"]  = gam.predict(X_te.values)

# Random Forest
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
calib_preds["Random Forest"] = rf.predict(X_ca)
test_preds["Random Forest"]  = rf.predict(X_te)

# XGBoost (Early stopping solo en 2017-2018)
xgb_m = xgb.XGBRegressor(
    n_estimators=500, max_depth=6, learning_rate=0.03, random_state=42, n_jobs=-1,
    early_stopping_rounds=15
)
xgb_m.fit(X_tr, y_tr, eval_set=[(X_tu, y_tu)], verbose=False)
calib_preds["XGBoost"] = xgb_m.predict(X_ca)
test_preds["XGBoost"]  = xgb_m.predict(X_te)

# LightGBM (Early stopping solo en 2017-2018)
lgb_m = lgb.LGBMRegressor(
    n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1
)
lgb_m.fit(X_tr, y_tr, eval_set=[(X_tu, y_tu)], callbacks=[lgb.early_stopping(15, verbose=False)])
calib_preds["LightGBM"] = lgb_m.predict(X_ca)
test_preds["LightGBM"]  = lgb_m.predict(X_te)

# Modelos secuenciales (Early stopping solo en 2017-2018)
def train_seq_disjoint(model_obj):
    model_obj.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model_obj.fit(
        X_tr_seq, y_tr_seq, validation_data=(X_tu_seq, y_tu_seq),
        epochs=50, batch_size=32, callbacks=[es], verbose=0
    )
    p_ca = model_obj.predict(X_ca_seq, verbose=0).flatten() * std_inc + mean_inc
    p_te = model_obj.predict(X_te_seq, verbose=0).flatten() * std_inc + mean_inc
    return p_ca, p_te

gru_m = models.Sequential([layers.GRU(32, input_shape=(TIME_STEPS, len(features_seq))), layers.Dense(1)])
calib_preds["GRU"], test_preds["GRU"] = train_seq_disjoint(gru_m)

lstm_m = models.Sequential([layers.LSTM(32, input_shape=(TIME_STEPS, len(features_seq))), layers.Dense(1)])
calib_preds["LSTM"], test_preds["LSTM"] = train_seq_disjoint(lstm_m)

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

trans_m = build_transformer((TIME_STEPS, len(features_seq)))
calib_preds["Temporal Transformer"], test_preds["Temporal Transformer"] = train_seq_disjoint(trans_m)

# ------------------------------------------------------------------------------
# 3. CALIBRACIÓN CONFORMAL EN 2019-2020 (n=680) Y EVALUACIÓN EN TEST 2021-2024
# ------------------------------------------------------------------------------
alpha = 0.05
rows = []

for name in ["GRU", "LSTM", "Mixed-Effects", "GAM", "LightGBM", "XGBoost", "Random Forest", "Temporal Transformer", "ARIMA"]:
    p_ca = calib_preds[name]
    p_te = test_preds[name]

    scores = np.abs(y_ca - p_ca)
    n_cal = len(scores)
    q_level = min(1.0, np.ceil((n_cal + 1) * (1 - alpha)) / n_cal)
    q_hat = np.quantile(scores, q_level)

    lower, upper = p_te - q_hat, p_te + q_hat
    ecp = np.mean((y_te >= lower) & (y_te <= upper)) * 100
    mpiw = np.mean(upper - lower)
    winkler = np.mean(
        (upper - lower)
        + (2 / alpha) * (lower - y_te) * (y_te < lower)
        + (2 / alpha) * (y_te - upper) * (y_te > upper)
    )

    rows.append({
        "Model": name,
        "Test_RMSE": round(np.sqrt(mean_squared_error(y_te, p_te)), 2),
        "q_hat (2019-2020)": round(q_hat, 4),
        "Empirical Coverage (%)": round(ecp, 2),
        "MPIW": round(mpiw, 4),
        "Winkler Score": round(winkler, 4),
    })

res_cp = pd.DataFrame(rows).sort_values("MPIW")
print("\n--- CONFORMAL PREDICTION CON CALIBRACIÓN DISJUNTA (TUNE 2017-18 | CALIB 2019-20) ---")
print(res_cp.to_string(index=False))
res_cp.to_csv("table_disjoint_conformal.csv", index=False)
print("\n✅ Archivo guardado: table_disjoint_conformal.csv")