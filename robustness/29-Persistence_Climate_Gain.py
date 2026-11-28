# ==============================================================================
# SCRIPT: 29-Persistence_Climate_Gain.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates two climate-free autoregressive reference baselines on the
#   out-of-sample test set (2021-2024, n=1,360)—naive persistence
#   (y_hat_{r,t} = y_{r,t-1}) and pooled AR(1) regression using only
#   incidence_lag1—to quantify the incremental predictive gain contributed by
#   eco-climatic covariates and non-linear architectures.
#
# INPUTS:
#   - final_dataset.csv : Harmonized spatio-temporal panel dataset (340 regions x
#                         25 years).
#
# OUTPUTS:
#   - table_persistence_baseline.csv : Out-of-sample Test MAE, RMSE, and R2 for
#                                      naive persistence and incidence-only AR(1).
#   - predictions_persistence.csv    : Aligned test predictions for persistence.
#   - predictions_ar1_only.csv       : Aligned test predictions for pooled AR(1).
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scikit-learn
# ==============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

df_clean = df.dropna(subset=["incidence_lag1"]).reset_index(drop=True)
train_df = df_clean[df_clean["year"] <= 2016].copy()
test_df  = df_clean[df_clean["year"] >= 2021].copy()

y_te = test_df["incidence"].values

# 1. Persistencia ingenua: y_hat_{r,t} = y_{r,t-1}
p_pers = test_df["incidence_lag1"].values

# 2. Regresión lineal agrupada AR(1) usando únicamente incidence_lag1
ar1 = LinearRegression().fit(train_df[["incidence_lag1"]], train_df["incidence"])
p_ar1 = ar1.predict(test_df[["incidence_lag1"]])

# Guardar predicciones alineadas con el mismo formato que los 9 modelos
for fname, preds in [("predictions_persistence.csv", p_pers), ("predictions_ar1_only.csv", p_ar1)]:
    out_df = pd.DataFrame({
        "country_region": test_df["country_region"].values,
        "year": test_df["year"].values,
        "y_true": y_te,
        "y_pred": preds,
    })
    out_df.to_csv(fname, index=False)

res = pd.DataFrame([
    {
        "Baseline": "Naive Persistence (y_{t-1})",
        "Test_MAE": round(mean_absolute_error(y_te, p_pers), 2),
        "Test_RMSE": round(np.sqrt(mean_squared_error(y_te, p_pers)), 2),
        "Test_R2": round(r2_score(y_te, p_pers), 4),
    },
    {
        "Baseline": "Pooled AR(1) (incidence_lag1 only)",
        "Test_MAE": round(mean_absolute_error(y_te, p_ar1), 2),
        "Test_RMSE": round(np.sqrt(mean_squared_error(y_te, p_ar1)), 2),
        "Test_R2": round(r2_score(y_te, p_ar1), 4),
    },
])

print("\n--- LÍNEAS BASE SIN CLIMA (PERSISTENCIA Y AR(1) PURO EN TEST 2021-2024) ---")
print(res.to_string(index=False))

res.to_csv("table_persistence_baseline.csv", index=False)
print("\n✅ Archivos guardados: table_persistence_baseline.csv, predictions_persistence.csv, predictions_ar1_only.csv")