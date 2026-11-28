# ==============================================================================
# SCRIPT: 24-ExAnte_Sensitivity.py
# ==============================================================================
# DESCRIPTION:
#   Sensitivity analysis evaluating strictly ex-ante early warning forecasting
#   (using only meteorological and epidemiological information observed up to
#   year t-1, with no contemporaneous target-year t climate inputs) across
#   tabular and panel architectures (Mixed-Effects Panel, GAM, Random Forest,
#   XGBoost, and LightGBM) on the out-of-sample test set (2021-2024, n=1,360).
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years) containing ['country_region', 'year',
#                         'incidence', 'temperature', 'precipitation', 'humidity'].
#
# OUTPUTS:
#   - table_exante_sensitivity.csv : Out-of-sample Test MAE, RMSE, and R2 under
#                                    the strictly lagged (t-1 only) scenario.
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
# 1. CARGA Y CONSTRUCCIÓN DE PREDICTORES ESTRICTAMENTE EX-ANTE (SOLO <= t-1)
# ------------------------------------------------------------------------------
df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)

df["temp_lag1"]      = df.groupby("country_region")["temperature"].shift(1)
df["precip_lag1"]    = df.groupby("country_region")["precipitation"].shift(1)
df["hum_lag1"]       = df.groupby("country_region")["humidity"].shift(1)
df["precip_lag2"]    = df.groupby("country_region")["precipitation"].shift(2)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

df_exante = df.dropna().reset_index(drop=True)

train_df = df_exante[df_exante["year"] <= 2016].copy()
val_df   = df_exante[(df_exante["year"] >= 2017) & (df_exante["year"] <= 2020)].copy()
test_df  = df_exante[df_exante["year"] >= 2021].copy()

features_exante = ["temp_lag1", "precip_lag1", "hum_lag1", "precip_lag2", "incidence_lag1"]

X_tr, y_tr = train_df[features_exante], train_df["incidence"].values
X_va, y_va = val_df[features_exante], val_df["incidence"].values
X_te, y_te = test_df[features_exante], test_df["incidence"].values

# ------------------------------------------------------------------------------
# 2. EVALUACIÓN DE MODELOS TABULARES Y DE PANEL BAJO ESCENARIO EX-ANTE
# ------------------------------------------------------------------------------
models = {}

me = smf.mixedlm(
    "incidence ~ temp_lag1 + precip_lag1 + hum_lag1 + precip_lag2 + incidence_lag1",
    data=train_df, groups=train_df["country_region"]
).fit()
models["Mixed-Effects Panel"] = me.predict(test_df).values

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
# 3. RESUMEN COMPARATIVO Y EXPORTACIÓN A CSV (TEST 2021-2024, n=1,360)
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
print("\n--- SENSIBILIDAD EX-ANTE (SOLO INFORMACIÓN HASTA t-1) ---")
print(res_df.to_string(index=False))

res_df.to_csv("table_exante_sensitivity.csv", index=False)
print("\n✅ Archivo guardado: table_exante_sensitivity.csv")
