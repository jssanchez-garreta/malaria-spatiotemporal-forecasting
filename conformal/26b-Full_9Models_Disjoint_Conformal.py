# ==============================================================================
# SCRIPT: 26b-Full_9Models_Disjoint_Conformal.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates all nine benchmarked architectures under the strictly disjoint
#   temporal conformal governance protocol:
#     - Model training: <= 2016
#     - Hyperparameter / early-stopping window: 2017-2018 (N = 680)
#     - Conformal calibration window: 2019-2020 (N_calib = 680)
#     - Out-of-sample test evaluation: 2021-2024 (N_test = 1,360)
#   Outputs exact q_hat, ECP (%), MPIW, and Winkler Score (alpha = 0.05) for
#   co-primary tabulation alongside the 2017-2020 calibration protocol.
# ==============================================================================

import os
import random
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import tensorflow as tf
import xgboost as xgb
from pygam import LinearGAM, s
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras import layers, models, callbacks

warnings.filterwarnings("ignore")
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

df = pd.read_csv("final_dataset.csv").sort_values(["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

feats = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
df_tab = df.dropna(subset=feats).reset_index(drop=True)

tr_t = df_tab[df_tab["year"] <= 2016].copy()
es_t = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2018)].copy()
ca_t = df_tab[(df_tab["year"] >= 2019) & (df_tab["year"] <= 2020)].copy().sort_values(["country_region", "year"]).reset_index(drop=True)
te_t = df_tab[df_tab["year"] >= 2021].copy().sort_values(["country_region", "year"]).reset_index(drop=True)

cal_preds, test_preds = {}, {}

# 1. Mixed-Effects (no early stopping; fit on <=2016)
me = smf.mixedlm("incidence ~ " + " + ".join(feats), tr_t, groups=tr_t["country_region"]).fit(reml=False)
re_map = {k: float(np.asarray(v).ravel().item()) for k, v in me.random_effects.items()}
cal_preds["Mixed-Effects"] = (me.predict(ca_t) + ca_t["country_region"].map(re_map).fillna(0.0)).values
test_preds["Mixed-Effects"] = (me.predict(te_t) + te_t["country_region"].map(re_map).fillna(0.0)).values

# 2. GAM (GCV on <=2016)
gam = LinearGAM(s(0, n_splines=10) + s(1, n_splines=10) + s(2, n_splines=10) + s(3, n_splines=10) + s(4, n_splines=10)).gridsearch(
    tr_t[feats].values, tr_t["incidence"].values, progress=False
)
cal_preds["GAM"] = gam.predict(ca_t[feats].values)
test_preds["GAM"] = gam.predict(te_t[feats].values)

# 3. Random Forest (no early stopping; fit on <=2016)
rf = RandomForestRegressor(n_estimators=200, max_depth=None, max_features=1.0, min_samples_leaf=1, random_state=SEED, n_jobs=-1)
rf.fit(tr_t[feats], tr_t["incidence"])
cal_preds["Random Forest"] = rf.predict(ca_t[feats])
test_preds["Random Forest"] = rf.predict(te_t[feats])

# 4. XGBoost (early stopping strictly on 2017-2018)
xgbm = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.03, subsample=1.0, colsample_bytree=1.0, random_state=SEED, early_stopping_rounds=15, eval_metric="rmse")
xgbm.fit(tr_t[feats], tr_t["incidence"], eval_set=[(es_t[feats], es_t["incidence"])], verbose=False)
cal_preds["XGBoost"] = xgbm.predict(ca_t[feats])
test_preds["XGBoost"] = xgbm.predict(te_t[feats])

# 5. LightGBM (early stopping strictly on 2017-2018)
lgbm = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=SEED, verbose=-1)
lgbm.fit(tr_t[feats], tr_t["incidence"], eval_set=[(es_t[feats], es_t["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
cal_preds["LightGBM"] = lgbm.predict(ca_t[feats])
test_preds["LightGBM"] = lgbm.predict(te_t[feats])

# 6. Sequential Deep Networks (early stopping strictly on 2017-2018)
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
m_tr = yrs_s <= 2016
m_es = (yrs_s >= 2017) & (yrs_s <= 2018)
m_ca = (yrs_s >= 2019) & (yrs_s <= 2020)
m_te = yrs_s >= 2021
mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]

for arch in ["GRU", "LSTM", "Temporal Transformer"]:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    if arch in ["LSTM", "GRU"]:
        cls = layers.LSTM if arch == "LSTM" else layers.GRU
        net = models.Sequential([cls(32, input_shape=(T, len(seq_cols))), layers.Dense(1)])
    else:
        inp = layers.Input(shape=(T, len(seq_cols)))
        x = layers.Dense(32)(inp)
        attn = layers.MultiHeadAttention(num_heads=2, key_dim=32)(x, x)
        x = layers.LayerNormalization()(x + attn)
        ffn = layers.Dense(32, activation="relu")(x)
        x = layers.LayerNormalization()(x + ffn)
        x = layers.GlobalAveragePooling1D()(x)
        out = layers.Dense(1)(x)
        net = models.Model(inp, out)
    net.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    net.fit(
        X_s[m_tr], y_s[m_tr], validation_data=(X_s[m_es], y_s[m_es]),
        epochs=50, batch_size=32,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
        verbose=0
    )
    p_c = net.predict(X_s[m_ca], verbose=0).flatten() * std_inc + mean_inc
    p_t = net.predict(X_s[m_te], verbose=0).flatten() * std_inc + mean_inc
    cal_preds[arch] = ca_t[["country_region", "year"]].merge(
        pd.DataFrame({"country_region": regs_s[m_ca], "year": yrs_s[m_ca], "p": p_c}), on=["country_region", "year"]
    )["p"].values
    test_preds[arch] = te_t[["country_region", "year"]].merge(
        pd.DataFrame({"country_region": regs_s[m_te], "year": yrs_s[m_te], "p": p_t}), on=["country_region", "year"]
    )["p"].values

# 7. ARIMA(1,1,0) fit on 2000-2016, fixed-origin multi-step forecast over 2017-2024
arima_ca, arima_te = [], []
for reg, g in df.groupby("country_region"):
    g = g.sort_values("year")
    y_tr_a = g[g["year"] <= 2016]["incidence"].values
    try:
        fc = ARIMA(y_tr_a, order=(1, 1, 0)).fit().forecast(steps=8)
    except Exception:
        fc = np.repeat(y_tr_a[-1], 8)
    for idx_y, yr in enumerate(range(2017, 2021)):
        arima_ca.append({"country_region": reg, "year": yr, "p": float(fc[idx_y])})
    for idx_y, yr in enumerate(range(2021, 2025)):
        arima_te.append({"country_region": reg, "year": yr, "p": float(fc[4 + idx_y])})

cal_preds["ARIMA"] = ca_t[["country_region", "year"]].merge(pd.DataFrame(arima_ca), on=["country_region", "year"])["p"].values
test_preds["ARIMA"] = te_t[["country_region", "year"]].merge(pd.DataFrame(arima_te), on=["country_region", "year"])["p"].values

y_cal = ca_t["incidence"].values
y_test = te_t["incidence"].values
alpha = 0.05
n_cal = len(y_cal)

print("=== STRICTLY DISJOINT CONFORMAL CALIBRATION (2017-2018 Stop | 2019-2020 Calib, N=680 | 2021-2024 Test, N=1360) ===")
for m in ["GRU", "LSTM", "Mixed-Effects", "GAM", "LightGBM", "XGBoost", "Random Forest", "Temporal Transformer", "ARIMA"]:
    s_cal = np.abs(y_cal - cal_preds[m])
    q_hat = float(np.quantile(s_cal, np.ceil((n_cal + 1) * (1 - alpha)) / n_cal))
    L = test_preds[m] - q_hat
    U = test_preds[m] + q_hat
    ecp = 100.0 * np.mean((y_test >= L) & (y_test <= U))
    mpiw = 2.0 * q_hat
    winkler = np.mean(
        (U - L)
        + (2.0 / alpha) * np.maximum(0.0, L - y_test)
        + (2.0 / alpha) * np.maximum(0.0, y_test - U)
    )
    print(f"{m:20s} | q_hat={q_hat:8.4f} | ECP={ecp:5.2f}% | MPIW={mpiw:8.4f} | Winkler={winkler:8.4f}")