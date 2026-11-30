# ==============================================================================
# SCRIPT: 23d-Conditional_and_Mondrian_Conformal.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates conditional Split Conformal Prediction (SCP) reliability on the
#   2021-2024 out-of-sample test partition (N_test = 1,360) across:
#     1. Individual test years (2021, 2022, 2023, 2024).
#     2. Macro-ecological regimes (Arid/Sahelian, Transitional/Highland,
#        Tropical/Humid).
#     3. Observed incidence burden strata (Low < 150, Moderate 150-320,
#        High Surge > 320 cases per 1,000).
#     4. Per-region 4-year empirical coverage distribution (% of 340 regions
#        achieving 4/4 [100%] and >= 3/4 [>= 75%] coverage).
#     5. Regime-stratified Mondrian Conformal Prediction (q_hat_z) calibrated
#        independently per eco-climatic zone on 2017-2020.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset.
#
# OUTPUTS:
#   - table_conditional_conformal.csv : Conditional coverage slices & Mondrian
#                                       regime-stratified comparison.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, statsmodels, pygam, lightgbm, tensorflow
# ==============================================================================

import os
import random
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import tensorflow as tf
from pygam import LinearGAM, s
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

arid = {"Burkina Faso", "Chad", "Mali", "Niger", "Senegal", "Sudan"}
highland = {"Ethiopia", "Kenya", "Tanzania", "Uganda"}

def get_zone(cr):
    c, _, _ = str(cr).partition(" | ")
    c = c.strip()
    if c in arid:
        return "Arid"
    elif c in highland:
        return "Highland"
    return "Tropical"

df["zone"] = df["country_region"].apply(get_zone)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

# 1. Tabular / Panel models (train <=2016, calib 2017-2020, test 2021-2024)
df_tab = df.dropna(subset=["precip_lag1", "incidence_lag1"]).reset_index(drop=True)
feats = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
tr_t = df_tab[df_tab["year"] <= 2016]
ca_t = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)].copy()
te_t = df_tab[df_tab["year"] >= 2021].copy()

preds_cal, preds_test = {}, {}

# Mixed-Effects
me = smf.mixedlm("incidence ~ " + " + ".join(feats), tr_t, groups=tr_t["country_region"]).fit(reml=False)
re_map = {k: float(np.asarray(v).ravel().item()) for k, v in me.random_effects.items()}
preds_cal["Mixed-Effects"] = (me.predict(ca_t) + ca_t["country_region"].map(re_map).fillna(0.0)).values
preds_test["Mixed-Effects"] = (me.predict(te_t) + te_t["country_region"].map(re_map).fillna(0.0)).values

# GAM
gam = LinearGAM(s(0, n_splines=10) + s(1, n_splines=10) + s(2, n_splines=10) + s(3, n_splines=10) + s(4, n_splines=10)).gridsearch(
    tr_t[feats].values, tr_t["incidence"].values, progress=False
)
preds_cal["GAM"] = gam.predict(ca_t[feats].values)
preds_test["GAM"] = gam.predict(te_t[feats].values)

# LightGBM
lgbm = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=SEED, verbose=-1)
lgbm.fit(tr_t[feats], tr_t["incidence"], eval_set=[(ca_t[feats], ca_t["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
preds_cal["LightGBM"] = lgbm.predict(ca_t[feats])
preds_test["LightGBM"] = lgbm.predict(te_t[feats])

# 2. Sequential models (LSTM, GRU)
df_seq = df.dropna(subset=["precip_lag1"]).reset_index(drop=True)
seq_cols = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence"]
scaler = StandardScaler()
scaler.fit(df_seq.loc[df_seq["year"] <= 2016, seq_cols])
df_seq_s = df_seq.copy()
df_seq_s[seq_cols] = scaler.transform(df_seq[seq_cols])

T = 5
X_s, y_s, yrs_s, regs_s, zones_s = [], [], [], [], []
for reg, g in df_seq_s.groupby("country_region"):
    g = g.sort_values("year")
    vals = g[seq_cols].values
    yrs = g["year"].values
    z_val = g["zone"].iloc[0]
    for i in range(len(vals) - T):
        X_s.append(vals[i : i + T])
        y_s.append(vals[i + T, -1])
        yrs_s.append(yrs[i + T])
        regs_s.append(reg)
        zones_s.append(z_val)

X_s, y_s, yrs_s = np.array(X_s), np.array(y_s), np.array(yrs_s)
regs_s, zones_s = np.array(regs_s), np.array(zones_s)
m_tr, m_ca, m_te = yrs_s <= 2016, (yrs_s >= 2017) & (yrs_s <= 2020), yrs_s >= 2021
mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]

for arch in ["LSTM", "GRU"]:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    cls = layers.LSTM if arch == "LSTM" else layers.GRU
    net = models.Sequential([cls(32, input_shape=(T, len(seq_cols))), layers.Dense(1)])
    net.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    net.fit(X_s[m_tr], y_s[m_tr], validation_data=(X_s[m_ca], y_s[m_ca]), epochs=50, batch_size=32,
            callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)], verbose=0)
    p_c = net.predict(X_s[m_ca], verbose=0).flatten() * std_inc + mean_inc
    p_t = net.predict(X_s[m_te], verbose=0).flatten() * std_inc + mean_inc
    cal_df_tmp = pd.DataFrame({"country_region": regs_s[m_ca], "year": yrs_s[m_ca], "p": p_c})
    te_df_tmp = pd.DataFrame({"country_region": regs_s[m_te], "year": yrs_s[m_te], "p": p_t})
    preds_cal[arch] = ca_t[["country_region", "year"]].merge(cal_df_tmp, on=["country_region", "year"])["p"].values
    preds_test[arch] = te_t[["country_region", "year"]].merge(te_df_tmp, on=["country_region", "year"])["p"].values

def conf_quantile(scores, alpha=0.05):
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))

y_cal = ca_t["incidence"].values
y_te = te_t["incidence"].values
alpha = 0.05

cond_rows = []
mondrian_rows = []

for name in ["LSTM", "GRU", "Mixed-Effects", "GAM", "LightGBM"]:
    s_cal = np.abs(y_cal - preds_cal[name])
    s_te = np.abs(y_te - preds_test[name])
    q_glob = conf_quantile(s_cal, alpha)
    cov = (s_te <= q_glob)

    eval_df = te_t[["country_region", "year", "zone", "incidence"]].copy()
    eval_df["cov"] = cov

    # Per-region 4-year reliability
    reg_hits = eval_df.groupby("country_region")["cov"].sum()
    pct_4of4 = 100.0 * float((reg_hits == 4).mean())
    pct_ge3of4 = 100.0 * float((reg_hits >= 3).mean())

    cond_rows.append({
        "Model": name,
        "ECP_2021": round(100 * eval_df[eval_df["year"] == 2021]["cov"].mean(), 2),
        "ECP_2022": round(100 * eval_df[eval_df["year"] == 2022]["cov"].mean(), 2),
        "ECP_2023": round(100 * eval_df[eval_df["year"] == 2023]["cov"].mean(), 2),
        "ECP_2024": round(100 * eval_df[eval_df["year"] == 2024]["cov"].mean(), 2),
        "ECP_Arid": round(100 * eval_df[eval_df["zone"] == "Arid"]["cov"].mean(), 2),
        "ECP_Highland": round(100 * eval_df[eval_df["zone"] == "Highland"]["cov"].mean(), 2),
        "ECP_Tropical": round(100 * eval_df[eval_df["zone"] == "Tropical"]["cov"].mean(), 2),
        "ECP_Low(<150)": round(100 * eval_df[eval_df["incidence"] < 150]["cov"].mean(), 2),
        "ECP_Mod(150-320)": round(100 * eval_df[(eval_df["incidence"] >= 150) & (eval_df["incidence"] <= 320)]["cov"].mean(), 2),
        "ECP_High(>320)": round(100 * eval_df[eval_df["incidence"] > 320]["cov"].mean(), 2),
        "Reg_4of4(%)": round(pct_4of4, 1),
        "Reg_>=3of4(%)": round(pct_ge3of4, 1),
    })

    # Regime-stratified Mondrian SCP (q_hat_z)
    q_z_map = {}
    for z in ["Arid", "Highland", "Tropical"]:
        q_z_map[z] = conf_quantile(s_cal[ca_t["zone"].values == z], alpha)
    q_vec = te_t["zone"].map(q_z_map).values
    cov_m = (s_te <= q_vec)
    L_m, U_m = preds_test[name] - q_vec, preds_test[name] + q_vec
    wink_m = (U_m - L_m) + (2.0 / alpha) * np.maximum(0.0, L_m - y_te) + (2.0 / alpha) * np.maximum(0.0, y_te - U_m)

    mondrian_rows.append({
        "Model": name,
        "q_Arid": round(q_z_map["Arid"], 2),
        "q_Highland": round(q_z_map["Highland"], 2),
        "q_Tropical": round(q_z_map["Tropical"], 2),
        "Global_ECP(%)": round(100 * cov_m.mean(), 2),
        "Tropical_ECP(%)": round(100 * cov_m[te_t["zone"].values == "Tropical"].mean(), 2),
        "Surge(>320)_ECP(%)": round(100 * cov_m[y_te > 320].mean(), 2),
        "Mean_MPIW": round(float(np.mean(2.0 * q_vec)), 2),
        "Winkler": round(float(np.mean(wink_m)), 2),
    })

cond_df = pd.DataFrame(cond_rows)
mond_df = pd.DataFrame(mondrian_rows)

print("\n--- COBERTURA CONDICIONAL POR AÑO, RÉGIMEN, CARGA Y FIABILIDAD POR REGIÓN ---")
print(cond_df.to_string(index=False))

print("\n--- EXTENSIÓN MONDRIAN CONFORMAL ESTRATIFICADO POR RÉGIMEN (q_hat_z) ---")
print(mond_df.to_string(index=False))

cond_df.to_csv("table_conditional_conformal.csv", index=False)
mond_df.to_csv("table_mondrian_conformal.csv", index=False)
print("\n✅ Archivos guardados: table_conditional_conformal.csv, table_mondrian_conformal.csv")