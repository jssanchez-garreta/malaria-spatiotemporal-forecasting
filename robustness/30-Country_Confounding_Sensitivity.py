# ==============================================================================
# SCRIPT: 30-Country_Confounding_Sensitivity.py
# ==============================================================================
# DESCRIPTION:
#   Quantifies and controls for potential country-level programmatic or MAP
#   prior confounding on the 2021-2024 out-of-sample test partition
#   (N_test = 1,360) by comparing:
#     1. Standard Admin1 Mixed-Effects vs. Nested Country + Admin1 Mixed-Effects.
#     2. Standard LightGBM (climate + lags only) vs. Country-Fixed-Effect
#        LightGBM (incorporating country dummy indicators).
#     3. Stability of first-order Accumulated Local Effects (ALE) turning points
#        for climate predictors before and after controlling for country structure.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset.
#
# OUTPUTS:
#   - table_country_confounding_sensitivity.csv : Predictive accuracy & ALE
#                                                 stability under country controls.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn, statsmodels, lightgbm
# ==============================================================================

import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["country"] = df["country_region"].apply(lambda s: str(s).split(" | ")[0].strip())
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)
df = df.dropna(subset=["precip_lag1", "incidence_lag1"]).reset_index(drop=True)

features = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]

tr = df[df["year"] <= 2016].copy()
va = df[(df["year"] >= 2017) & (df["year"] <= 2020)].copy()
te = df[df["year"] >= 2021].copy()

# 1. Standard Admin1 Mixed-Effects vs. Nested Country + Admin1 Mixed-Effects
me_std = smf.mixedlm("incidence ~ " + " + ".join(features), tr, groups=tr["country_region"]).fit(reml=False)
re_std = {k: float(np.asarray(v).ravel()[0]) for k, v in me_std.random_effects.items()}
pred_me_std = me_std.predict(te) + te["country_region"].map(re_std).fillna(0.0)

vcf = {"region": "0 + C(country_region)"}
me_nested = smf.mixedlm("incidence ~ " + " + ".join(features), tr, groups=tr["country"], vc_formula=vcf).fit(reml=False)
pred_me_nested = me_nested.predict(te).values.copy()
for idx_row, row in te.iterrows():
    c_val = row["country"]
    r_val = row["country_region"]
    if c_val in me_nested.random_effects:
        re_vec = me_nested.random_effects[c_val]
        c_eff = float(re_vec.iloc[0])
        r_key = f"C(country_region)[{r_val}]"
        r_eff = float(re_vec[r_key]) if r_key in re_vec.index else 0.0
        pred_me_nested[te.index.get_loc(idx_row)] += (c_eff + r_eff)

# 2. Standard LightGBM vs. Country-Fixed-Effect LightGBM
lgb_std = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1)
lgb_std.fit(tr[features], tr["incidence"], eval_set=[(va[features], va["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
pred_lgb_std = lgb_std.predict(te[features])

tr_c = pd.get_dummies(tr[features + ["country"]], columns=["country"], drop_first=True)
va_c = pd.get_dummies(va[features + ["country"]], columns=["country"], drop_first=True).reindex(columns=tr_c.columns, fill_value=0)
te_c = pd.get_dummies(te[features + ["country"]], columns=["country"], drop_first=True).reindex(columns=tr_c.columns, fill_value=0)

lgb_cfe = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, n_jobs=-1, verbose=-1)
lgb_cfe.fit(tr_c, tr["incidence"], eval_set=[(va_c, va["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
pred_lgb_cfe = lgb_cfe.predict(te_c)

# 3. First-order ALE turning points on LightGBM (Standard vs Country-Fixed-Effects)
def ale_peak(model, X_df, col, n_bins=20):
    vals = X_df[col].values
    quantiles = np.linspace(0.01, 0.99, n_bins + 1)
    edges = np.quantile(vals, quantiles)
    edges = np.unique(edges)
    centers, deltas = [], []
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        mask = (vals >= lo) & (vals <= hi) if b == len(edges) - 2 else (vals >= lo) & (vals < hi)
        if mask.sum() == 0:
            continue
        X_lo = X_df.loc[mask].copy()
        X_hi = X_df.loc[mask].copy()
        X_lo[col] = lo
        X_hi[col] = hi
        deltas.append(np.mean(model.predict(X_hi) - model.predict(X_lo)))
        centers.append(0.5 * (lo + hi))
    ale_vals = np.cumsum(deltas)
    ale_vals -= np.mean(ale_vals)
    best_idx = int(np.argmax(ale_vals))
    return round(float(centers[best_idx]), 2)

ale_summary = {}
for col in ["temperature", "precipitation", "precip_lag1", "humidity"]:
    ale_summary[col] = (ale_peak(lgb_std, te[features], col), ale_peak(lgb_cfe, te_c, col))

def metrics_row(label, y_t, y_p):
    return {
        "Specification": label,
        "Test_MAE": round(mean_absolute_error(y_t, y_p), 2),
        "Test_RMSE": round(np.sqrt(mean_squared_error(y_t, y_p)), 2),
        "Test_R2": round(r2_score(y_t, y_p), 4),
    }

y_test = te["incidence"].values
res_df = pd.DataFrame([
    metrics_row("Mixed-Effects (Admin1 RI)", y_test, pred_me_std),
    metrics_row("Mixed-Effects (Nested Country + Admin1 RI)", y_test, pred_me_nested),
    metrics_row("LightGBM (Climate + Lags Only)", y_test, pred_lgb_std),
    metrics_row("LightGBM (+ Country Fixed Effects)", y_test, pred_lgb_cfe),
])

print("\n--- CONTROL POR ESTRUCTURA DE PAÍS (2021-2024) ---")
print(res_df.to_string(index=False))
print("\n--- PUNTOS PICO ALE (Sin País vs. Con Efectos Fijos de País) ---")
for k, (v_std, v_cfe) in ale_summary.items():
    print(f"{k:15s} | Standard ALE Peak: {v_std:8.2f} | Country-FE ALE Peak: {v_cfe:8.2f}")

res_df.to_csv("table_country_confounding_sensitivity.csv", index=False)
print("\n✅ Archivo guardado: table_country_confounding_sensitivity.csv")