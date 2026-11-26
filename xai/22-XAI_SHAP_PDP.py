# ==============================================================================
# SCRIPT: 22-XAI_SHAP_PDP.py
# ==============================================================================
# DESCRIPTION:
#   Unified Explainable Artificial Intelligence (XAI) pipeline for multi-regional
#   malaria incidence forecasting (2000-2024). Trains the three representative
#   champion models (Mixed-Effects Panel, LightGBM, and LSTM) strictly on the
#   training set (2005-2016) with validation early stopping (2017-2020), verifies
#   out-of-sample test RMSE (2021-2024), and generates all SHAP and Partial
#   Dependence Plots (Figures 1 to 10) on the test set without data leakage.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years) containing ['country_region', 'year',
#                         'incidence', 'temperature', 'precipitation', 'humidity'].
#
# OUTPUTS:
#   - Figure1_SHAP_Global_Importance.png     : Comparative Mean |SHAP| bar plot.
#   - Figure2_SHAP_Beeswarm_Panel.png        : Combined 1x3 beeswarm summary plot.
#   - Figure5_PDP_Temperature.png            : 1x3 PDP for temperature.
#   - Figure6a_PDP_Precipitation.png         : 1x3 PDP for immediate precipitation.
#   - Figure6b_PDP_Precipitation_Lag1.png    : 1x3 PDP for 1-year lagged precip.
#   - Figure7_PDP_Humidity.png               : 1x3 PDP for relative humidity.
#   - Figure8_SHAP_Dependence_Humidity.png   : 1x2 SHAP dependence (LGB vs ME).
#   - Figure9_SHAP_Dependence_PrecipLag1.png : 1x2 SHAP dependence (LGB vs ME).
#   - Figure10_SHAP_Dependence_Temp.png      : 1x2 SHAP dependence (LGB vs ME).
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, statsmodels, lightgbm,
#   tensorflow, shap, matplotlib
# ==============================================================================

import warnings
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.formula.api as smf
import tensorflow as tf
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
np.random.seed(42)
tf.random.set_seed(42)

# ------------------------------------------------------------------------------
# 1. CARGA DE DATOS Y PARTICIÓN CRONOLÓGICA (IDÉNTICA AL BENCHMARK PRINCIPAL)
# ------------------------------------------------------------------------------
print("1/5. Cargando datos y preparando particiones cronológicas...")
df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

# Partición tabular/panel (Mixed-Effects y LightGBM)
df_tab = df.dropna().reset_index(drop=True)
train_tab = df_tab[df_tab["year"] <= 2016].copy()
val_tab   = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)].copy()
test_tab  = df_tab[df_tab["year"] >= 2021].copy()

features_tab = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
X_train_tab, y_train_tab = train_tab[features_tab], train_tab["incidence"]
X_val_tab, y_val_tab     = val_tab[features_tab], val_tab["incidence"]
X_test_tab, y_test_tab   = test_tab[features_tab], test_tab["incidence"]

# Partición secuencial (LSTM con T=5 y normalización Z-score ajustada en Train)
df_seq_base = df.drop(columns=["incidence_lag1"]).dropna().reset_index(drop=True)
features_seq = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence"]

scaler = StandardScaler()
scaler.fit(df_seq_base.loc[df_seq_base["year"] <= 2016, features_seq])

df_scaled = df_seq_base.copy()
df_scaled[features_seq] = scaler.transform(df_seq_base[features_seq])

TIME_STEPS = 5
X_seq_all, y_seq_all, y_years = [], [], []

for region in df_scaled["country_region"].unique():
    region_df = df_scaled[df_scaled["country_region"] == region].sort_values("year")
    vals = region_df[features_seq].values
    yrs = region_df["year"].values
    for i in range(len(vals) - TIME_STEPS):
        X_seq_all.append(vals[i : i + TIME_STEPS])
        y_seq_all.append(vals[i + TIME_STEPS, -1])
        y_years.append(yrs[i + TIME_STEPS])

X_seq_all = np.array(X_seq_all)
y_seq_all = np.array(y_seq_all)
y_years   = np.array(y_years)

X_train_seq, y_train_seq = X_seq_all[y_years <= 2016], y_seq_all[y_years <= 2016]
X_val_seq, y_val_seq     = X_seq_all[(y_years >= 2017) & (y_years <= 2020)], y_seq_all[(y_years >= 2017) & (y_years <= 2020)]
X_test_seq, y_test_seq   = X_seq_all[y_years >= 2021], y_seq_all[y_years >= 2021]

# ------------------------------------------------------------------------------
# 2. ENTRENAMIENTO DE LOS 3 MODELOS CAMPEONES Y VERIFICACIÓN
# ------------------------------------------------------------------------------
print("2/5. Entrenando Mixed-Effects, LightGBM y LSTM...")

# A) Mixed-Effects Panel
formula = "incidence ~ temperature + precipitation + humidity + precip_lag1 + incidence_lag1"
me_fit = smf.mixedlm(formula=formula, data=train_tab, groups=train_tab["country_region"]).fit()

# B) LightGBM Regressor
lgb_model = lgb.LGBMRegressor(
    n_estimators=500, learning_rate=0.03, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1
)
lgb_model.fit(
    X_train_tab, y_train_tab,
    eval_set=[(X_val_tab, y_val_tab)],
    callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)]
)

# C) LSTM Network
lstm_model = Sequential([
    LSTM(32, input_shape=(TIME_STEPS, len(features_seq))),
    Dense(1)
])
lstm_model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
lstm_model.fit(
    X_train_seq, y_train_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=50, batch_size=32, callbacks=[early_stop], verbose=0
)

# Verificación contra Tabla 2
mean_inc, std_inc = scaler.mean_[-1], scaler.scale_[-1]
y_test_lstm_real = y_test_seq * std_inc + mean_inc
pred_lstm_real   = lstm_model.predict(X_test_seq, verbose=0).flatten() * std_inc + mean_inc

print("   -> RMSE Out-of-Sample Test (2021-2024):")
print(f"      * Mixed-Effects: {np.sqrt(mean_squared_error(y_test_tab, me_fit.predict(test_tab))):.2f}")
print(f"      * LightGBM:      {np.sqrt(mean_squared_error(y_test_tab, lgb_model.predict(X_test_tab))):.2f}")
print(f"      * LSTM:          {np.sqrt(mean_squared_error(y_test_lstm_real, pred_lstm_real)):.2f}")

# ------------------------------------------------------------------------------
# 3. CÁLCULO DE VALORES SHAP EN TEST (SIN FUGA DE DATOS)
# ------------------------------------------------------------------------------
print("3/5. Calculando atribuciones SHAP sobre el conjunto de Test (2021-2024)...")

# A) SHAP LightGBM
explainer_lgb = shap.TreeExplainer(lgb_model)
shap_vals_lgb = explainer_lgb.shap_values(X_test_tab)

# B) SHAP Mixed-Effects
bg_tab = shap.sample(X_train_tab, 100, random_state=42)
def me_predict_fn(X_arr):
    return me_fit.predict(pd.DataFrame(X_arr, columns=features_tab)).values

explainer_me = shap.Explainer(me_predict_fn, bg_tab)
shap_vals_me = explainer_me(X_test_tab).values

# C) SHAP LSTM (Marginalizando sobre los 5 pasos temporales en escala original)
X_test_lstm_2d_raw = scaler.inverse_transform(X_test_seq[:, -1, :])
bg_seq_idx = np.random.choice(len(X_train_seq), size=100, replace=False)
bg_lstm_2d_raw = scaler.inverse_transform(X_train_seq[bg_seq_idx, -1, :])

def lstm_predict_marginal(X_2d_raw):
    X_2d_norm = scaler.transform(X_2d_raw)
    X_3d_norm = np.repeat(X_2d_norm[:, np.newaxis, :], TIME_STEPS, axis=1)
    preds_norm = lstm_model.predict(X_3d_norm, verbose=0).flatten()
    return preds_norm * std_inc + mean_inc

eval_idx = np.linspace(0, len(X_test_lstm_2d_raw) - 1, 300, dtype=int)
X_test_lstm_sub = pd.DataFrame(X_test_lstm_2d_raw[eval_idx], columns=features_tab)

explainer_lstm = shap.Explainer(lstm_predict_marginal, bg_lstm_2d_raw)
shap_vals_lstm = explainer_lstm(X_test_lstm_sub.values).values

# ------------------------------------------------------------------------------
# 4. GENERACIÓN DE FIGURAS SHAP (FIGURA 1, PANEL 2-4, Y DEPENDENCE 8-10)
# ------------------------------------------------------------------------------
print("4/5. Generando Figuras SHAP (Figuras 1, 2-4 agrupadas y 8-10)...")

# --- FIGURA 1: Importancia Global Comparativa (Mean |SHAP|) ---
df_imp = pd.DataFrame({
    "Feature": features_tab,
    "Mixed-Effects": np.abs(shap_vals_me).mean(axis=0),
    "LightGBM": np.abs(shap_vals_lgb).mean(axis=0),
    "LSTM": np.abs(shap_vals_lstm).mean(axis=0),
}).set_index("Feature")

df_imp["total"] = df_imp.mean(axis=1)
df_imp = df_imp.sort_values("total", ascending=True).drop(columns=["total"])

fig, ax = plt.subplots(figsize=(8.5, 4.8))
df_imp.plot(kind="barh", ax=ax, color=["#1f77b4", "#d62728", "#2ca02c"], width=0.75)
ax.set_xlabel("Mean |SHAP value| (Impact on Predicted Incidence)", fontsize=10)
ax.set_ylabel("Predictor Variable", fontsize=10)
ax.grid(True, axis="x", linestyle="--", alpha=0.5)
ax.legend(frameon=True, fontsize=9.5)
plt.tight_layout()
plt.savefig("Figure1_SHAP_Global_Importance.png", dpi=300)
plt.close(fig)

# --- FIGURAS 2, 3 y 4: Beeswarm Summary Plots individuales ---
beeswarm_individual = [
    ("Figure2_SHAP_Beeswarm_MixedEffects.png", shap_vals_me, X_test_tab),
    ("Figure3_SHAP_Beeswarm_LightGBM.png", shap_vals_lgb, X_test_tab),
    ("Figure4_SHAP_Beeswarm_LSTM.png", shap_vals_lstm, X_test_lstm_sub),
]

for fname, s_vals, f_data in beeswarm_individual:
    shap.summary_plot(
        s_vals, f_data, show=False, plot_type="dot", color_bar=True
    )
    fig = plt.gcf()
    plt.xlabel("SHAP value (impact on model output)", fontsize=10)
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)

# --- FIGURAS 8, 9 y 10: Dependence Plots Comparativos (1x2: LightGBM vs Mixed-Effects) ---
dep_configs = [
    ("Figure8_SHAP_Dependence_Humidity.png", "humidity", "precip_lag1", "incidence_lag1"),
    ("Figure9_SHAP_Dependence_PrecipLag1.png", "precip_lag1", "incidence_lag1", "precipitation"),
    ("Figure10_SHAP_Dependence_Temp.png", "temperature", "incidence_lag1", "precipitation"),
]

for fname, feat, inter_lgb, inter_me in dep_configs:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    shap.dependence_plot(
        feat, shap_vals_lgb, X_test_tab, interaction_index=inter_lgb,
        ax=axes[0], show=False
    )
    axes[0].grid(True, linestyle="--", alpha=0.4)

    shap.dependence_plot(
        feat, shap_vals_me, X_test_tab, interaction_index=inter_me,
        ax=axes[1], show=False
    )
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ------------------------------------------------------------------------------
# 5. GENERACIÓN DE PARTIAL DEPENDENCE PLOTS INDIVIDUALES (CORREGIDO)
# ------------------------------------------------------------------------------
print("5/5. Generando Partial Dependence Plots individuales (a, b, c)...")

def pdp_tabular(predict_fn, df_eval, feat_name, grid):
    pdp = []
    for val in grid:
        temp_df = df_eval.copy()
        temp_df[feat_name] = val
        pdp.append(np.mean(predict_fn(temp_df)))
    return np.array(pdp)

def pdp_lstm(model, X_seq_norm, scaler_obj, feat_idx, grid_raw):
    pdp = []
    mu_f, sd_f = scaler_obj.mean_[feat_idx], scaler_obj.scale_[feat_idx]
    for val_raw in grid_raw:
        val_norm = (val_raw - mu_f) / sd_f
        X_pert = X_seq_norm.copy()
        X_pert[:, :, feat_idx] = val_norm
        preds_norm = model.predict(X_pert, verbose=0).flatten()
        preds_real = preds_norm * std_inc + mean_inc
        pdp.append(np.mean(preds_real))
    return np.array(pdp)

pdp_specs = [
    ("Figure5", "temperature", "Mean Annual Temperature (°C)", (22, 29, "Thermal window (22–29°C)")),
    ("Figure6", "precipitation", "Total Annual Precipitation (mm)", None),
    ("Figure7", "precip_lag1", "Lagged Annual Precipitation t-1 (mm)", None),
    ("Figure8", "humidity", "Mean Annual Relative Humidity (%)", (50, 75, "Optimal humidity (50–75%)")),
]

model_subfigs = [
    ("a", "#1f77b4"),  # Mixed-Effects
    ("b", "#d62728"),  # LightGBM
    ("c", "#2ca02c"),  # LSTM
]

for fig_prefix, feat, xlabel, band in pdp_specs:
    grid = np.linspace(X_test_tab[feat].min(), X_test_tab[feat].max(), 50)
    curves = [
        pdp_tabular(lambda d: me_fit.predict(d).values, X_test_tab, feat, grid),
        pdp_tabular(lambda d: lgb_model.predict(d), X_test_tab, feat, grid),
        pdp_lstm(lstm_model, X_test_seq, scaler, features_seq.index(feat), grid),
    ]

    for (sub_letter, col), curve in zip(model_subfigs, curves):
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.plot(grid, curve, color=col, linewidth=2.5)
        if band is not None:
            ax.axvspan(band[0], band[1], color="orange", alpha=0.14, label=band[2])
            ax.legend(fontsize=10, loc="best")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Partial Dependence (Incidence)", fontsize=11)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, linestyle="--", alpha=0.45)
        plt.tight_layout()
        plt.savefig(f"{fig_prefix}{sub_letter}.png", dpi=300)
        plt.close(fig)

print("\n✅ ¡Proceso XAI completado! Se han generado Figure5a/b/c, Figure6a/b/c, Figure7a/b/c y Figure8a/b/c.")