import os
import random
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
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

feats = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
df_tab = df.dropna(subset=feats).reset_index(drop=True)

tr = df_tab[df_tab["year"] <= 2016].copy()
va = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)].copy()
te = df_tab[df_tab["year"] >= 2021].copy().reset_index(drop=True)

# 1. Mixed-Effects Variance Decomposition (ICC) and Fixed-Only vs Full Ablation
me = smf.mixedlm("incidence ~ " + " + ".join(feats), tr, groups=tr["country_region"]).fit(reml=False)
sigma2_u = float(np.asarray(me.cov_re).ravel().item())
sigma2_e = float(me.scale)
icc = sigma2_u / (sigma2_u + sigma2_e)

re_map = {k: float(np.asarray(v).ravel().item()) for k, v in me.random_effects.items()}
p_me_fixed = me.predict(te).values
p_me_full = p_me_fixed + te["country_region"].map(re_map).fillna(0.0).values

print("--- DESCOMPOSICIÓN DE VARIANZA MIXED-EFFECTS (ICC) ---")
print(f"sigma_u = {np.sqrt(sigma2_u):.2f} | sigma_e = {np.sqrt(sigma2_e):.2f} | ICC = {icc:.4f} ({100*icc:.1f}%)")
print(f"Full (Fixed + Random Intercept) -> MAE: {mean_absolute_error(te['incidence'], p_me_full):.2f} | RMSE: {np.sqrt(mean_squared_error(te['incidence'], p_me_full)):.2f} | R2: {r2_score(te['incidence'], p_me_full):.4f}")
print(f"Fixed-Effects Only (u_0,r = 0)  -> MAE: {mean_absolute_error(te['incidence'], p_me_fixed):.2f} | RMSE: {np.sqrt(mean_squared_error(te['incidence'], p_me_fixed)):.2f} | R2: {r2_score(te['incidence'], p_me_fixed):.4f}")

# 2. Identical Stratified Test Subset (N = 300: 100 per macro-ecological zone)
sub_idx = (
    te.groupby("zone", group_keys=False)
    .apply(lambda g: g.sample(n=100, random_state=SEED))
    .index.values
)
te_sub = te.loc[sub_idx].reset_index(drop=True)
bg_df = tr[feats].sample(n=100, random_state=SEED)

# Mixed-Effects SHAP on N=300
expl_me = shap.Explainer(lambda X: me.predict(pd.DataFrame(X, columns=feats)).values, bg_df.values)
sv_me = np.abs(expl_me(te_sub[feats].values).values)

# LightGBM SHAP on same N=300
lgbm = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=SEED, verbose=-1)
lgbm.fit(tr[feats], tr["incidence"], eval_set=[(va[feats], va["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
expl_lgb = shap.TreeExplainer(lgbm)
sv_lgb = np.abs(expl_lgb.shap_values(te_sub[feats]))

# LSTM SHAP on same N=300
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

te_seq_map = {(r, int(y)): idx for idx, (r, y) in enumerate(zip(regs_s[m_te], yrs_s[m_te]))}
aligned_indices = [te_seq_map[(r, int(y))] for r, y in zip(te_sub["country_region"], te_sub["year"])]
X_te_300 = X_s[m_te][aligned_indices]
X_bg_100 = X_s[m_tr][np.random.choice(np.sum(m_tr), size=100, replace=False)]

def lstm_step_wrapper(X_2d):
    X_3d = np.repeat(X_2d[:, None, :], T, axis=1)
    return net.predict(X_3d, verbose=0).flatten() * std_inc + mean_inc

expl_lstm = shap.KernelExplainer(lstm_step_wrapper, X_bg_100[:, -1, :])
sv_lstm = np.abs(expl_lstm.shap_values(X_te_300[:, -1, :], nsamples=100))

B = 1000
b_idx = np.random.randint(0, 300, size=(B, 300))

rows = []
for m_name, mat in [("Mixed-Effects (Fixed)", sv_me), ("LightGBM", sv_lgb), ("LSTM", sv_lstm)]:
    means = mat.mean(axis=0)
    ranks = pd.Series(means).rank(ascending=False).astype(int).values
    for j, f_name in enumerate(feats):
        b_means = mat[:, j][b_idx].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))
        rows.append({
            "Model": m_name,
            "Feature": f_name,
            "Mean_Abs_SHAP": round(float(means[j]), 2),
            "CI_95": f"[{ci_lo:.2f}, {ci_hi:.2f}]",
            "Rank": int(ranks[j]),
        })

res_df = pd.DataFrame(rows)
print("\n--- SHAP ARMONIZADO SOBRE SUBCONJUNTO ESTRATIFICADO IDÉNTICO (N = 300) ---")
print(res_df.to_string(index=False))
res_df.to_csv("table_harmonized_shap_icc.csv", index=False)
print("\n✅ Archivo guardado: table_harmonized_shap_icc.csv")