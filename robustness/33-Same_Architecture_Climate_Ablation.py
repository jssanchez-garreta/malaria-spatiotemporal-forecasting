# ==============================================================================
# SCRIPT: 33-Same_Architecture_Climate_Ablation.py
# ==============================================================================
# DESCRIPTION:
#   Isolates the incremental predictive contribution of meteorological covariates
#   while holding model architecture, training horizon, and hyperparameters
#   strictly constant across champion paradigms (Mixed-Effects Panel, LightGBM,
#   and LSTM). Compares incidence-only specifications against full eco-climatic
#   specifications on the out-of-sample test partition (2021-2024, N = 1,360).
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset.
#
# OUTPUTS:
#   - Prints paired MAE, RMSE, R2, and within-region anomaly correlation
#     (r_within) for incidence-only vs. climate-augmented models.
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

df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

full_feats = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
inc_only_feats = ["incidence_lag1"]

df_tab = df.dropna(subset=full_feats).reset_index(drop=True)
tr_t = df_tab[df_tab["year"] <= 2016].copy()
va_t = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)].copy()
te_t = df_tab[df_tab["year"] >= 2021].copy().sort_values(["country_region", "year"]).reset_index(drop=True)

def within_r(df_eval, y_hat):
    tmp = df_eval[["country_region", "incidence"]].copy()
    tmp["yhat"] = y_hat
    y_dm = tmp["incidence"] - tmp.groupby("country_region")["incidence"].transform("mean")
    p_dm = tmp["yhat"] - tmp.groupby("country_region")["yhat"].transform("mean")
    return float(np.corrcoef(y_dm, p_dm)[0, 1])

def eval_print(label, y_true, y_pred, df_eval):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    rw = within_r(df_eval, y_pred)
    print(f"{label:32s} | MAE={mae:5.2f} | RMSE={rmse:5.2f} | R2={r2:.4f} | r_within={rw:.4f}")

y_true = te_t["incidence"].values
print("--- SAME-ARCHITECTURE CLIMATE-FEATURE ABLATION (2021-2024, N = 1,360) ---")

# 1. Mixed-Effects Panel: Incidence-only vs. Full Eco-Climatic
for tag, feats in [("Mixed-Effects (Incidence-Only)", inc_only_feats), ("Mixed-Effects (Full Climate)", full_feats)]:
    me = smf.mixedlm("incidence ~ " + " + ".join(feats), tr_t, groups=tr_t["country_region"]).fit(reml=False)
    re_map = {k: float(np.asarray(v).ravel().item()) for k, v in me.random_effects.items()}
    pred = (me.predict(te_t) + te_t["country_region"].map(re_map).fillna(0.0)).values
    eval_print(tag, y_true, pred, te_t)

# 2. LightGBM: Incidence-only vs. Full Eco-Climatic
for tag, feats in [("LightGBM (Incidence-Only)", inc_only_feats), ("LightGBM (Full Climate)", full_feats)]:
    lgbm = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=SEED, verbose=-1)
    lgbm.fit(tr_t[feats], tr_t["incidence"], eval_set=[(va_t[feats], va_t["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
    pred = lgbm.predict(te_t[feats])
    eval_print(tag, y_true, pred, te_t)

# 3. LSTM (T = 5): Univariate Incidence Sequence (F=1) vs. Full Eco-Climatic Sequence (F=5)
df_seq = df.dropna(subset=["precip_lag1"]).reset_index(drop=True)
T = 5

for tag, cols in [("LSTM (Incidence-Only, F=1)", ["incidence"]), ("LSTM (Full Climate, F=5)", ["temperature", "precipitation", "humidity", "precip_lag1", "incidence"])]:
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
    net.fit(X_s[m_tr], y_s[m_tr], validation_data=(X_s[m_va], y_s[m_va]), epochs=50, batch_size=32,
            callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)], verbose=0)
    p_t = net.predict(X_s[m_te], verbose=0).flatten() * std_inc + mean_inc
    tmp = pd.DataFrame({"country_region": regs_s[m_te], "year": yrs_s[m_te], "p": p_t})
    pred = te_t[["country_region", "year"]].merge(tmp, on=["country_region", "year"])["p"].values
    eval_print(tag, y_true, pred, te_t)