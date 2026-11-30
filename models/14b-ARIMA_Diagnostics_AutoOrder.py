# ==============================================================================
# SCRIPT: 14b-ARIMA_Diagnostics_AutoOrder.py
# ==============================================================================
# DESCRIPTION:
#   Audits the localized univariate ARIMA(1,1,0) baseline across all 340
#   administrative regions on the 2021-2024 out-of-sample test partition
#   (N_test = 1,360) by:
#     1. Reporting the exact count and percentage of regions achieving MLE
#        convergence vs. triggering the first-order persistence fallback.
#     2. Disaggregating out-of-sample MAE and RMSE across converged vs.
#        fallback regional subsets.
#     3. Benchmarking against AIC-selected Auto-ARIMA (p in {0,1,2}, d in {0,1},
#        q in {0,1}) and Exponential Smoothing (ETS) across all 340 regions.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset.
#
# OUTPUTS:
#   - table_arima_diagnostics.csv : Convergence breakdown and univariate
#                                   sensitivity metrics.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, statsmodels
# ==============================================================================

import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tools.sm_exceptions import ConvergenceWarning

warnings.filterwarnings("ignore")

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)

conv_yt, conv_yp = [], []
fall_yt, fall_yp = [], []
all_yt, all_yp = [], []
auto_yp, ets_yp = [], []

n_converged = 0
n_fallback = 0

orders_grid = [(p, d, q) for p in (0, 1, 2) for d in (0, 1) for q in (0, 1)]

for reg, g in df.groupby("country_region"):
    g = g.sort_values("year").reset_index(drop=True)
    tr = g[g["year"] <= 2016]["incidence"].values
    te = g[g["year"] >= 2021]["incidence"].values

    # 1. Fixed ARIMA(1,1,0) with strict convergence check
    used_fallback = False
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            fit = ARIMA(tr, order=(1, 1, 0)).fit()
            has_conv_warn = any(issubclass(warn.category, ConvergenceWarning) for warn in w)
            if has_conv_warn or not np.isfinite(fit.aic):
                used_fallback = True
            else:
                fc = fit.forecast(steps=8)[-4:]
                if not np.all(np.isfinite(fc)):
                    used_fallback = True
    except Exception:
        used_fallback = True

    if used_fallback:
        n_fallback += 1
        fc = np.repeat(tr[-1], 4)
        fall_yt.extend(te)
        fall_yp.extend(fc)
    else:
        n_converged += 1
        conv_yt.extend(te)
        conv_yp.extend(fc)

    all_yt.extend(te)
    all_yp.extend(fc)

    # 2. AIC-selected Auto-ARIMA(p,d,q)
    best_aic = np.inf
    best_fc = np.repeat(tr[-1], 4)
    for order in orders_grid:
        try:
            m = ARIMA(tr, order=order).fit()
            if np.isfinite(m.aic) and m.aic < best_aic:
                cand_fc = m.forecast(steps=8)[-4:]
                if np.all(np.isfinite(cand_fc)):
                    best_aic = m.aic
                    best_fc = cand_fc
        except Exception:
            continue
    auto_yp.extend(best_fc)

    # 3. Exponential Smoothing (ETS)
    try:
        ets_fit = ExponentialSmoothing(tr, trend="add", damped_trend=True, seasonal=None).fit()
        ets_fc = ets_fit.forecast(steps=8)[-4:]
        if not np.all(np.isfinite(ets_fc)):
            ets_fc = np.repeat(tr[-1], 4)
    except Exception:
        ets_fc = np.repeat(tr[-1], 4)
    ets_yp.extend(ets_fc)

def summarize(label, yt, yp):
    yt, yp = np.array(yt), np.array(yp)
    return {
        "Subset / Specification": label,
        "N_obs": len(yt),
        "Test_MAE": round(mean_absolute_error(yt, yp), 2),
        "Test_RMSE": round(np.sqrt(mean_squared_error(yt, yp)), 2),
        "Test_R2": round(r2_score(yt, yp), 4),
    }

rows = [summarize(f"ARIMA(1,1,0) All Regions ({n_converged}/340 conv.)", all_yt, all_yp)]
if len(conv_yt) > 0:
    rows.append(summarize(f"  -> Converged Regions ({n_converged}/340, {100*n_converged/340:.1f}%)", conv_yt, conv_yp))
if len(fall_yt) > 0:
    rows.append(summarize(f"  -> Fallback Regions ({n_fallback}/340, {100*n_fallback/340:.1f}%)", fall_yt, fall_yp))
rows.append(summarize("Auto-ARIMA (AIC grid, all 340 regions)", all_yt, auto_yp))
rows.append(summarize("Damped ETS (all 340 regions)", all_yt, ets_yp))

res_df = pd.DataFrame(rows)
print("\n--- DIAGNÓSTICO ARIMA(1,1,0) Y SENSIBILIDAD UNIVARIANTE (2021-2024) ---")
print(res_df.to_string(index=False))
res_df.to_csv("table_arima_diagnostics.csv", index=False)
print("\n✅ Archivo guardado: table_arima_diagnostics.csv")