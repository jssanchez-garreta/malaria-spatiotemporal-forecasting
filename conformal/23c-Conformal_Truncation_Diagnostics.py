# ==============================================================================
# SCRIPT: 23c-Conformal_Truncation_Diagnostics.py
# ==============================================================================
# DESCRIPTION:
#   Quantifies practical deployment diagnostics for Split Conformal Prediction
#   (95% nominal confidence level) on the 2021-2024 out-of-sample test set
#   (N_test = 1,360): specifically, the percentage and count of test instances
#   yielding negative point predictions (y_hat < 0) or negative raw lower
#   conformal bounds (L_i = y_hat - q_hat < 0) in low-incidence districts,
#   as well as empirical coverage verification under physical non-negativity
#   truncation max(0, L_i).
#
# INPUTS:
#   - predictions_*.csv : Aligned out-of-sample test predictions (2021-2024)
#                         for all nine candidate models.
#   - Calibrated 95% non-conformity quantiles (q_hat) from 2017-2020.
#
# OUTPUTS:
#   - table_conformal_truncation_diagnostics.csv : Per-model percentages of
#                                                  y_hat < 0 and L_i < 0.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas
# ==============================================================================

import numpy as np
import pandas as pd

model_specs = {
    "GRU": ("predictions_gru.csv", 37.5553),
    "LSTM": ("predictions_lstm.csv", 38.1468),
    "Mixed-Effects": ("predictions_mixed_effects.csv", 49.3700),
    "GAM": ("predictions_gam.csv", 52.9180),
    "LightGBM": ("predictions_lgb.csv", 54.7364),
    "XGBoost": ("predictions_xgb.csv", 55.2227),
    "Random Forest": ("predictions_rf.csv", 59.0248),
    "Temporal Transformer": ("predictions_transformer.csv", 126.5052),
    "ARIMA": ("predictions_arima.csv", 161.2272),
}

rows = []
for name, (path, q_hat) in model_specs.items():
    df_p = pd.read_csv(path)
    df_p.columns = df_p.columns.str.strip()
    tst = df_p[df_p["year"] >= 2021].copy()

    y_true = tst["y_true"].values
    y_hat = tst["y_pred"].values
    L_i = y_hat - q_hat
    U_i = y_hat + q_hat

    n_yhat_neg = int(np.sum(y_hat < 0))
    n_Li_neg = int(np.sum(L_i < 0))
    pct_yhat_neg = 100.0 * n_yhat_neg / len(y_hat)
    pct_Li_neg = 100.0 * n_Li_neg / len(L_i)

    ecp_raw = 100.0 * np.mean((y_true >= L_i) & (y_true <= U_i))
    ecp_trunc = 100.0 * np.mean((y_true >= np.maximum(0.0, L_i)) & (y_true <= U_i))

    print(
        f"{name:22s} | q_hat: {q_hat:8.4f} | y_hat < 0: {pct_yhat_neg:5.2f}% ({n_yhat_neg:3d}) | "
        f"L_i < 0: {pct_Li_neg:5.2f}% ({n_Li_neg:4d}) | ECP raw/trunc: {ecp_raw:.2f}% / {ecp_trunc:.2f}%"
    )
    rows.append({
        "Model": name,
        "q_hat": round(q_hat, 4),
        "n_yhat_neg": n_yhat_neg,
        "pct_yhat_neg": round(pct_yhat_neg, 2),
        "n_Li_neg": n_Li_neg,
        "pct_Li_neg": round(pct_Li_neg, 2),
        "ECP_raw": round(ecp_raw, 2),
        "ECP_trunc": round(ecp_trunc, 2),
    })

pd.DataFrame(rows).to_csv("table_conformal_truncation_diagnostics.csv", index=False)
print("\n✅ Archivo guardado: table_conformal_truncation_diagnostics.csv")