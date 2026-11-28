# ==============================================================================
# SCRIPT: 25-TrainingHorizon_Robustness.py
# ==============================================================================
# DESCRIPTION:
#   Robustness check isolating architectural effects from training-sample-volume
#   effects by restricting tabular and panel models (Mixed-Effects Panel, GAM,
#   Random Forest, XGBoost, and LightGBM) to the exact same target-year training
#   horizon (2006-2016, n=3,740) required by T=5 sequence models (LSTM/GRU),
#   while keeping validation (2017-2020) and test (2021-2024) sets identical.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years) containing ['country_region', 'year',
#                         'incidence', 'temperature', 'precipitation', 'humidity'].
#
# OUTPUTS:
#   - table_horizon_robustness.csv : Out-of-sample Test MAE, RMSE, and R2 when
#                                    trained strictly on 2006-2016 (n=3,740).
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, statsmodels, pygam, xgboost,
#   lightgbm
# ==============================================================================

import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import xgboost as xgb
from pygam import LinearGAM, s
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1. CARGA Y PARTICIÓN CON HORIZONTE DE ENTRENAMIENTO IDÉNTICO (2006-2016)
# ------------------------------------------------------------------------------
df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"]    = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

df_tab = df.dropna().reset_index(drop=True)

# Restricción estricta a target years 2006-2016 (n=3,740, idéntico a LSTM/GRU)
train_matched = df_tab[(df_tab["year"] >= 2006) & (df_tab["year"] <= 2016)].copy()
val_tab       = df_tab[(df_tab["year"] >= 2017) & (df_tab["year"] <= 2020)].copy()
test_tab      = df_tab[df_tab["year"] >= 2021].copy()

features_tab = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
X_tr, y_tr = train_matched[features_tab], train_matched["incidence"].values
X_va, y_va = val_tab[features_tab], val_tab["incidence"].values
X_te, y_te = test_tab[features_tab], test_tab["incidence"].values

# ------------------------------------------------------------------------------
# 2. ENTRENAMIENTO Y EVALUACIÓN SOBRE TEST (2021-2024, n=1,360)
# ------------------------------------------------------------------------------
models = {}

me = smf.mixedlm(
    "incidence ~ temperature + precipitation + humidity + precip_lag1 + incidence_lag1",
    data=train_matched, groups=train_matched["country_region"]
).fit()
models["Mixed-Effects Panel"] = me.predict(test_tab).values

gam = LinearGAM(s(0) + s(1) + s(2) + s(3) + s(4)).fit(X_tr.values, y_tr)
models["GAM"] = gam.predict(X_te.values)

rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
models["Random Forest"] = rf.predict(X_te)

xgb_m = xgb.XGBRegressor(
    n_estimators=500, max_depth=6, learning_rate=0.03, random_state=42, n_jobs=-1,
    early_stopping_rounds=15
)
xgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
models["XGBoost"] = xgb_m.predict(X_te)

lgb_m = lgb.LGBMRegressor(
    n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1
)
lgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(15, verbose=False)])
models["LightGBM"] = lgb_m.predict(X_te)

# ------------------------------------------------------------------------------
# 3. EXPORTACIÓN DE RESULTADOS
# ------------------------------------------------------------------------------
rows = []
for name, preds in models.items():
    rows.append({
        "Model": name,
        "Test_MAE": round(mean_absolute_error(y_te, preds), 2),
        "Test_RMSE": round(np.sqrt(mean_squared_error(y_te, preds)), 2),
        "Test_R2": round(r2_score(y_te, preds), 4)
    })

res_df = pd.DataFrame(rows).sort_values("Test_RMSE")
print("\n--- ROBUSTEZ DE HORIZONTE IDÉNTICO (TRAIN 2006-2016, n=3,740) ---")
print(res_df.to_string(index=False))

res_df.to_csv("table_horizon_robustness.csv", index=False)
print("\n✅ Archivo guardado: table_horizon_robustness.csv")
