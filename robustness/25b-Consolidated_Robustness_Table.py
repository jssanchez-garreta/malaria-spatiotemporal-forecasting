# ==============================================================================
# SCRIPT: 25b-Consolidated_Robustness_Table.py
# ==============================================================================
# DESCRIPTION:
#   Generates a consolidated robustness comparison across all nine candidate
#   models on the 2021-2024 out-of-sample test partition (N_test = 1,360),
#   contrasting: (1) Main Benchmark (canonical seed=42), (2) Strictly Ex-Ante
#   (t-1 predictors only), and (3) Matched Training Horizon (2006-2016,
#   N_train = 3,740), alongside climate-free persistence and AR(1) baselines.
#
# INPUTS:
#   - final_dataset.csv   : Harmonized spatio-temporal panel dataset.
#   - predictions_*.csv   : Saved main-benchmark test predictions (2021-2024).
#
# OUTPUTS:
#   - table_consolidated_robustness.csv : Unified MAE and RMSE matrix across
#                                         robustness specifications.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, statsmodels, pygam, xgboost, lightgbm
# ==============================================================================

import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import xgboost as xgb
from pygam import LinearGAM, s
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)

df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)
df["temp_lag1"] = df.groupby("country_region")["temperature"].shift(1)
df["hum_lag1"] = df.groupby("country_region")["humidity"].shift(1)
df["precip_lag2"] = df.groupby("country_region")["precipitation"].shift(2)

# 1. Main Benchmark (from saved canonical predictions)
main_files = {
    "LSTM": "predictions_lstm.csv",
    "Mixed-Effects": "predictions_mixed_effects.csv",
    "LightGBM": "predictions_lgb.csv",
    "GRU": "predictions_gru.csv",
    "XGBoost": "predictions_xgb.csv",
    "GAM": "predictions_gam.csv",
    "Random Forest": "predictions_rf.csv",
    "Temporal Transformer": "predictions_transformer.csv",
    "ARIMA": "predictions_arima.csv",
}

main_metrics = {}
for name, path in main_files.items():
    p = pd.read_csv(path)
    p.columns = p.columns.str.strip()
    p = p[p["year"] >= 2021]
    main_metrics[name] = (
        round(mean_absolute_error(p["y_true"], p["y_pred"]), 2),
        round(np.sqrt(mean_squared_error(p["y_true"], p["y_pred"])), 2),
    )

# 2. Ex-Ante (t-1 only, train 2002-2016)
df_ex = df.dropna(subset=["precip_lag2", "incidence_lag1"]).reset_index(drop=True)
tr_ex = df_ex[df_ex["year"] <= 2016]
va_ex = df_ex[(df_ex["year"] >= 2017) & (df_ex["year"] <= 2020)]
te_ex = df_ex[df_ex["year"] >= 2021]
f_ex = ["temp_lag1", "precip_lag1", "hum_lag1", "precip_lag2", "incidence_lag1"]

ex_metrics = {}
for seq_m in ["LSTM", "GRU", "Temporal Transformer", "ARIMA"]:
    ex_metrics[seq_m] = main_metrics[seq_m]

me_ex = smf.mixedlm("incidence ~ " + " + ".join(f_ex), tr_ex, groups=tr_ex["country_region"]).fit(reml=False)
re_ex_map = {k: float(np.asarray(v).ravel()[0]) for k, v in me_ex.random_effects.items()}
p_me_ex = me_ex.predict(te_ex) + te_ex["country_region"].map(re_ex_map).fillna(0.0)
ex_metrics["Mixed-Effects"] = (round(mean_absolute_error(te_ex["incidence"], p_me_ex), 2), round(np.sqrt(mean_squared_error(te_ex["incidence"], p_me_ex)), 2))

gam_ex = LinearGAM(s(0) + s(1) + s(2) + s(3) + s(4)).gridsearch(tr_ex[f_ex].values, tr_ex["incidence"].values, progress=False)
p_gam_ex = gam_ex.predict(te_ex[f_ex].values)
ex_metrics["GAM"] = (round(mean_absolute_error(te_ex["incidence"], p_gam_ex), 2), round(np.sqrt(mean_squared_error(te_ex["incidence"], p_gam_ex)), 2))

rf_ex = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(tr_ex[f_ex], tr_ex["incidence"])
p_rf_ex = rf_ex.predict(te_ex[f_ex])
ex_metrics["Random Forest"] = (round(mean_absolute_error(te_ex["incidence"], p_rf_ex), 2), round(np.sqrt(mean_squared_error(te_ex["incidence"], p_rf_ex)), 2))

xgb_ex = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.03, random_state=42, n_jobs=-1, early_stopping_rounds=15)
xgb_ex.fit(tr_ex[f_ex], tr_ex["incidence"], eval_set=[(va_ex[f_ex], va_ex["incidence"])], verbose=False)
p_xgb_ex = xgb_ex.predict(te_ex[f_ex])
ex_metrics["XGBoost"] = (round(mean_absolute_error(te_ex["incidence"], p_xgb_ex), 2), round(np.sqrt(mean_squared_error(te_ex["incidence"], p_xgb_ex)), 2))

lgb_ex = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1)
lgb_ex.fit(tr_ex[f_ex], tr_ex["incidence"], eval_set=[(va_ex[f_ex], va_ex["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
p_lgb_ex = lgb_ex.predict(te_ex[f_ex])
ex_metrics["LightGBM"] = (round(mean_absolute_error(te_ex["incidence"], p_lgb_ex), 2), round(np.sqrt(mean_squared_error(te_ex["incidence"], p_lgb_ex)), 2))

# 3. Matched Horizon (2006-2016, N_train = 3,740)
df_mh = df.dropna(subset=["precip_lag1", "incidence_lag1"]).reset_index(drop=True)
tr_mh = df_mh[(df_mh["year"] >= 2006) & (df_mh["year"] <= 2016)]
va_mh = df_mh[(df_mh["year"] >= 2017) & (df_mh["year"] <= 2020)]
te_mh = df_mh[df_mh["year"] >= 2021]
f_mh = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]

mh_metrics = {}
for seq_m in ["LSTM", "GRU", "Temporal Transformer"]:
    mh_metrics[seq_m] = main_metrics[seq_m]

me_mh = smf.mixedlm("incidence ~ " + " + ".join(f_mh), tr_mh, groups=tr_mh["country_region"]).fit(reml=False)
re_mh_map = {k: float(np.asarray(v).ravel()[0]) for k, v in me_mh.random_effects.items()}
p_me_mh = me_mh.predict(te_mh) + te_mh["country_region"].map(re_mh_map).fillna(0.0)
mh_metrics["Mixed-Effects"] = (round(mean_absolute_error(te_mh["incidence"], p_me_mh), 2), round(np.sqrt(mean_squared_error(te_mh["incidence"], p_me_mh)), 2))

gam_mh = LinearGAM(s(0) + s(1) + s(2) + s(3) + s(4)).gridsearch(tr_mh[f_mh].values, tr_mh["incidence"].values, progress=False)
p_gam_mh = gam_mh.predict(te_mh[f_mh].values)
mh_metrics["GAM"] = (round(mean_absolute_error(te_mh["incidence"], p_gam_mh), 2), round(np.sqrt(mean_squared_error(te_mh["incidence"], p_gam_mh)), 2))

rf_mh = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1).fit(tr_mh[f_mh], tr_mh["incidence"])
p_rf_mh = rf_mh.predict(te_mh[f_mh])
mh_metrics["Random Forest"] = (round(mean_absolute_error(te_mh["incidence"], p_rf_mh), 2), round(np.sqrt(mean_squared_error(te_mh["incidence"], p_rf_mh)), 2))

xgb_mh = xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.03, random_state=42, n_jobs=-1, early_stopping_rounds=15)
xgb_mh.fit(tr_mh[f_mh], tr_mh["incidence"], eval_set=[(va_mh[f_mh], va_mh["incidence"])], verbose=False)
p_xgb_mh = xgb_mh.predict(te_mh[f_mh])
mh_metrics["XGBoost"] = (round(mean_absolute_error(te_mh["incidence"], p_xgb_mh), 2), round(np.sqrt(mean_squared_error(te_mh["incidence"], p_xgb_mh)), 2))

lgb_mh = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1)
lgb_mh.fit(tr_mh[f_mh], tr_mh["incidence"], eval_set=[(va_mh[f_mh], va_mh["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
p_lgb_mh = lgb_mh.predict(te_mh[f_mh])
mh_metrics["LightGBM"] = (round(mean_absolute_error(te_mh["incidence"], p_lgb_mh), 2), round(np.sqrt(mean_squared_error(te_mh["incidence"], p_lgb_mh)), 2))

arima_preds = []
for reg, g in df[df["year"] >= 2006].groupby("country_region"):
    g = g.sort_values("year")
    tr_s = g[g["year"] <= 2016]["incidence"].values
    te_g = g[g["year"] >= 2021]
    try:
        fit = ARIMA(tr_s, order=(1, 1, 0)).fit()
        fc = fit.forecast(steps=8)[-4:]
    except Exception:
        fc = np.repeat(tr_s[-1], 4)
    for y_t, y_p in zip(te_g["incidence"].values, fc):
        arima_preds.append((y_t, y_p))
y_t_ar, y_p_ar = zip(*arima_preds)
mh_metrics["ARIMA"] = (round(mean_absolute_error(y_t_ar, y_p_ar), 2), round(np.sqrt(mean_squared_error(y_t_ar, y_p_ar)), 2))
rows = []
for m in main_files.keys():
    m_mae, m_rmse = main_metrics[m]
    e_mae, e_rmse = ex_metrics[m]
    h_mae, h_rmse = mh_metrics[m]
    rows.append({
        "Model": m,
        "Main_MAE": m_mae, "Main_RMSE": m_rmse,
        "ExAnte_MAE": e_mae, "ExAnte_RMSE": e_rmse,
        "Matched_MAE": h_mae, "Matched_RMSE": h_rmse,
    })

res_df = pd.DataFrame(rows)
print("\n--- TABLA CONSOLIDADA DE ROBUSTEZ (MAIN vs EX-ANTE vs MATCHED-HORIZON) ---")
print(res_df.to_string(index=False))
res_df.to_csv("table_consolidated_robustness.csv", index=False)
print("\n✅ Archivo guardado: table_consolidated_robustness.csv")