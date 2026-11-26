# ==============================================================================
# SCRIPT: 23-ConformalPrediction.py
# ==============================================================================
# DESCRIPTION:
#   Unified benchmarking and Split Conformal Prediction (SCP) pipeline across
#   all 9 candidate models (ARIMA, Mixed-Effects, GAM, Random Forest, XGBoost,
#   LightGBM, GRU, LSTM, and Temporal Transformer) on the 2000-2024 malaria
#   panel dataset. Ensures strict alignment by (country_region, year) across
#   calibration (2017-2020, n=1,360) and test (2021-2024, n=1,360) partitions,
#   exports updated accuracy and conformal tables, and generates Figure 11
#   (conformal intervals across all 1,360 test samples) and Figure 12
#   (predicted vs. observed scatter with 95% conformal bands).
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years) containing ['country_region', 'year',
#                         'incidence', 'temperature', 'precipitation', 'humidity'].
#
# OUTPUTS:
#   - table2_accuracy_metrics.csv          : Out-of-sample MAE, RMSE, R2 (Test & Val).
#   - table5_conformal_results.csv         : q_hat, Empirical Coverage, MPIW, Winkler.
#   - Figure11_Conformal_Intervals.png     : 3x3 panel across all 1,360 test samples.
#   - Figure12_Predicted_vs_Observed.png   : 3x3 Predicted vs. Observed scatter plot.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, statsmodels, pygam, xgboost,
#   lightgbm, tensorflow, matplotlib
# ==============================================================================

import warnings
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import tensorflow as tf
import xgboost as xgb
from pygam import LinearGAM, s
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
np.random.seed(42)
tf.random.set_seed(42)

# ------------------------------------------------------------------------------
# 1. CARGA Y PREPARACIÓN ALINEADA POR (country_region, year)
# ------------------------------------------------------------------------------
print("1/4. Cargando dataset y construyendo particiones alineadas...")
df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

# Partición tabular/panel (años 2001-2024; calibración 2017-2020 y test 2021-2024)
df_tab = df.dropna().reset_index(drop=True)
train_tab = df_tab[df_tab["year"] <= 2016].copy()
val_tab   = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)].copy()
test_tab  = df_tab[df_tab["year"] >= 2021].copy()

# Orden canónico estricto para alinear los 9 modelos al 100%
val_tab  = val_tab.sort_values(["country_region", "year"]).reset_index(drop=True)
test_tab = test_tab.sort_values(["country_region", "year"]).reset_index(drop=True)

features_tab = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
X_train_tab, y_train_tab = train_tab[features_tab], train_tab["incidence"].values
X_val_tab, y_val_tab     = val_tab[features_tab], val_tab["incidence"].values
X_test_tab, y_test_tab   = test_tab[features_tab], test_tab["incidence"].values

# Partición secuencial (T=5, normalizada con StandardScaler ajustado en Train)
df_seq_base = df.drop(columns=["incidence_lag1"]).dropna().reset_index(drop=True)
features_seq = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence"]

scaler = StandardScaler()
scaler.fit(df_seq_base.loc[df_seq_base["year"] <= 2016, features_seq])

df_scaled = df_seq_base.copy()
df_scaled[features_seq] = scaler.transform(df_seq_base[features_seq])

TIME_STEPS = 5
X_seq_all, y_seq_all, seq_regions, seq_years = [], [], [], []

for region in sorted(df_scaled["country_region"].unique()):
    region_df = df_scaled[df_scaled["country_region"] == region].sort_values("year")
    vals = region_df[features_seq].values
    yrs = region_df["year"].values
    for i in range(len(vals) - TIME_STEPS):
        X_seq_all.append(vals[i : i + TIME_STEPS])
        y_seq_all.append(vals[i + TIME_STEPS, -1])
        seq_regions.append(region)
        seq_years.append(yrs[i + TIME_STEPS])

X_seq_all   = np.array(X_seq_all)
y_seq_all   = np.array(y_seq_all)
seq_regions = np.array(seq_regions)
seq_years   = np.array(seq_years)

tr_mask  = seq_years <= 2016
val_mask = (seq_years >= 2017) & (seq_years <= 2020)
te_mask  = seq_years >= 2021

X_train_seq, y_train_seq = X_seq_all[tr_mask], y_seq_all[tr_mask]
X_val_seq, y_val_seq     = X_seq_all[val_mask], y_seq_all[val_mask]
X_test_seq, y_test_seq   = X_seq_all[te_mask], y_seq_all[te_mask]

mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]

# Verificación de alineación exacta entre tablas y secuencias
assert np.all(val_tab["country_region"].values == seq_regions[val_mask])
assert np.all(test_tab["country_region"].values == seq_regions[te_mask])

# ------------------------------------------------------------------------------
# 2. ENTRENAMIENTO DE LOS 9 MODELOS CANDIDATOS
# ------------------------------------------------------------------------------
print("2/4. Entrenando los 9 modelos candidatos...")

val_preds_dict  = {}
test_preds_dict = {}

# 1. ARIMA(1,1,0) por región (con fallback de persistencia)
def run_arima_aligned(df_hist, df_target):
    preds = []
    for region in df_target["country_region"].unique():
        y_h = df_hist[df_hist["country_region"] == region].sort_values("year")["incidence"].values
        n_steps = len(df_target[df_target["country_region"] == region])
        try:
            fit_ar = ARIMA(y_h, order=(1, 1, 0)).fit()
            p = fit_ar.forecast(steps=n_steps)
        except Exception:
            p = np.full(n_steps, y_h[-1])
        preds.extend(p)
    return np.array(preds)

val_preds_dict["ARIMA"]  = run_arima_aligned(df[df["year"] <= 2016], val_tab)
test_preds_dict["ARIMA"] = run_arima_aligned(df[df["year"] <= 2020], test_tab)

# 2. Mixed-Effects Panel
me_fit = smf.mixedlm(
    "incidence ~ temperature + precipitation + humidity + precip_lag1 + incidence_lag1",
    data=train_tab, groups=train_tab["country_region"]
).fit()
val_preds_dict["Mixed-Effects"]  = me_fit.predict(val_tab).values
test_preds_dict["Mixed-Effects"] = me_fit.predict(test_tab).values

# 3. GAM
gam = LinearGAM(s(0) + s(1) + s(2) + s(3) + s(4)).fit(X_train_tab.values, y_train_tab)
val_preds_dict["GAM"]  = gam.predict(X_val_tab.values)
test_preds_dict["GAM"] = gam.predict(X_test_tab.values)

# 4. Random Forest
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_train_tab, y_train_tab)
val_preds_dict["Random Forest"]  = rf.predict(X_val_tab)
test_preds_dict["Random Forest"] = rf.predict(X_test_tab)

# 5. XGBoost
xgb_mod = xgb.XGBRegressor(
    n_estimators=500, max_depth=6, learning_rate=0.03, random_state=42, n_jobs=-1,
    early_stopping_rounds=15
)
xgb_mod.fit(X_train_tab, y_train_tab, eval_set=[(X_val_tab, y_val_tab)], verbose=False)
val_preds_dict["XGBoost"]  = xgb_mod.predict(X_val_tab)
test_preds_dict["XGBoost"] = xgb_mod.predict(X_test_tab)

# 6. LightGBM
lgb_mod = lgb.LGBMRegressor(
    n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1
)
lgb_mod.fit(
    X_train_tab, y_train_tab, eval_set=[(X_val_tab, y_val_tab)],
    callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)]
)
val_preds_dict["LightGBM"]  = lgb_mod.predict(X_val_tab)
test_preds_dict["LightGBM"] = lgb_mod.predict(X_test_tab)

# Helper para redes neuronales secuenciales
def train_seq_model(model_obj):
    model_obj.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    model_obj.fit(
        X_train_seq, y_train_seq, validation_data=(X_val_seq, y_val_seq),
        epochs=50, batch_size=32, callbacks=[es], verbose=0
    )
    p_val  = model_obj.predict(X_val_seq, verbose=0).flatten() * std_inc + mean_inc
    p_test = model_obj.predict(X_test_seq, verbose=0).flatten() * std_inc + mean_inc
    return p_val, p_test

# 7. GRU
gru_mod = models.Sequential([layers.GRU(32, input_shape=(TIME_STEPS, len(features_seq))), layers.Dense(1)])
val_preds_dict["GRU"], test_preds_dict["GRU"] = train_seq_model(gru_mod)

# 8. LSTM
lstm_mod = models.Sequential([layers.LSTM(32, input_shape=(TIME_STEPS, len(features_seq))), layers.Dense(1)])
val_preds_dict["LSTM"], test_preds_dict["LSTM"] = train_seq_model(lstm_mod)

# 9. Temporal Transformer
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

trans_mod = build_transformer((TIME_STEPS, len(features_seq)))
val_preds_dict["Temporal Transformer"], test_preds_dict["Temporal Transformer"] = train_seq_model(trans_mod)

# ------------------------------------------------------------------------------
# 3. SPLIT CONFORMAL PREDICTION (95% CONFIDENCE) Y MÉTRICAS DE VALIDACIÓN/TEST
# ------------------------------------------------------------------------------
print("3/4. Calculando intervalos conformales y exportando métricas...")
alpha = 0.05
model_order = [
    "ARIMA", "Mixed-Effects", "GAM",
    "Random Forest", "XGBoost", "LightGBM",
    "GRU", "LSTM", "Temporal Transformer"
]

acc_rows = []
cp_rows  = []
conformal_data = {}

for name in model_order:
    p_val  = val_preds_dict[name]
    p_test = test_preds_dict[name]

    # Métricas de precisión en Validación y Test
    acc_rows.append({
        "Model": name,
        "Val_MAE": round(mean_absolute_error(y_val_tab, p_val), 2),
        "Val_RMSE": round(np.sqrt(mean_squared_error(y_val_tab, p_val)), 2),
        "Test_MAE": round(mean_absolute_error(y_test_tab, p_test), 2),
        "Test_RMSE": round(np.sqrt(mean_squared_error(y_test_tab, p_test)), 2),
        "Test_R2": round(r2_score(y_test_tab, p_test), 4),
    })

    # Calibración conformal sobre Validación (2017-2020, n=1,360)
    calib_scores = np.abs(y_val_tab - p_val)
    n_cal = len(calib_scores)
    q_level = min(1.0, np.ceil((n_cal + 1) * (1 - alpha)) / n_cal)
    q_hat = np.quantile(calib_scores, q_level)

    lower = p_test - q_hat
    upper = p_test + q_hat

    covered = (y_test_tab >= lower) & (y_test_tab <= upper)
    ecp = np.mean(covered) * 100
    mpiw = np.mean(upper - lower)
    winkler = np.mean(
        (upper - lower)
        + (2 / alpha) * (lower - y_test_tab) * (y_test_tab < lower)
        + (2 / alpha) * (y_test_tab - upper) * (y_test_tab > upper)
    )

    cp_rows.append({
        "Model": name,
        "q_hat": round(q_hat, 4),
        "Empirical Coverage (%)": round(ecp, 2),
        "MPIW": round(mpiw, 4),
        "Winkler Score": round(winkler, 4),
    })

    conformal_data[name] = {
        "pred": p_test,
        "lower": lower,
        "upper": upper,
        "q_hat": q_hat,
        "ecp": ecp,
        "mpiw": mpiw,
    }

df_acc = pd.DataFrame(acc_rows).sort_values("Test_RMSE")
df_cp  = pd.DataFrame(cp_rows).sort_values("MPIW")

print("\n--- TABLA DE PRECISIÓN (VALIDACIÓN VS. TEST) ---")
print(df_acc.to_string(index=False))
print("\n--- TABLA 5: CONFORMAL PREDICTION (TEST n=1,360) ---")
print(df_cp.to_string(index=False))

df_acc.to_csv("table2_accuracy_metrics.csv", index=False)
df_cp.to_csv("table5_conformal_results.csv", index=False)

# ------------------------------------------------------------------------------
# 4. GENERACIÓN DE FIGURA 11 Y FIGURA 12 (PANELES 3x3 UNIFICADOS)
# ------------------------------------------------------------------------------
print("4/4. Generando Figura 11 y Figura 12...")

sort_idx = np.argsort(y_test_tab)
y_sorted = y_test_tab[sort_idx]
x_axis   = np.arange(len(y_sorted))

# --- FIGURA 11: Intervalos Conformales en todas las 1,360 muestras de test ---
fig, axes = plt.subplots(3, 3, figsize=(15, 11))

for idx, (ax, name) in enumerate(zip(axes.flat, model_order)):
    d = conformal_data[name]
    ax.fill_between(
        x_axis, d["lower"][sort_idx], d["upper"][sort_idx],
        color="#2b5c8f", alpha=0.22, label="95% CI"
    )
    ax.plot(x_axis, d["pred"][sort_idx], color="#2b5c8f", linewidth=0.8, alpha=0.85, label="Pred")
    ax.plot(x_axis, y_sorted, color="black", linewidth=1.2, label="Real")

    ax.set_title(name, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Test Sample (Sorted by Observed Incidence)", fontsize=8.5)
    ax.set_ylabel("Incidence", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    if idx == 0:
        ax.legend(loc="upper left", fontsize=8, frameon=True)

plt.tight_layout()
plt.savefig("Figure11_Conformal_Intervals.png", dpi=300)
plt.close(fig)

# --- FIGURA 12: Dispersión Predicho vs. Observado con banda conformal ---
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
max_val = max(y_test_tab.max(), 650)
diag = np.linspace(0, max_val, 100)

for idx, (ax, name) in enumerate(zip(axes.flat, model_order)):
    d = conformal_data[name]
    q = d["q_hat"]
    ax.fill_between(diag, diag - q, diag + q, color="#2b5c8f", alpha=0.16, label="95% Conformal Band")
    ax.plot(diag, diag, "k--", linewidth=1.1, label="Identity (y = x)")
    ax.scatter(y_test_tab, d["pred"], s=8, alpha=0.45, color="#2b5c8f", edgecolors="none")

    ax.set_xlim(0, max_val)
    ax.set_ylim(-50, max_val + 50)
    ax.set_title(name, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Observed Incidence", fontsize=8.5)
    ax.set_ylabel("Predicted Incidence", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    if idx == 0:
        ax.legend(loc="upper left", fontsize=8, frameon=True)

plt.tight_layout()
plt.savefig("Figure12_Predicted_vs_Observed.png", dpi=300)
plt.close(fig)

print("\n✅ ¡Script 23-ConformalPrediction.py finalizado con éxito!")