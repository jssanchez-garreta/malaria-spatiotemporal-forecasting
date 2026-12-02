# ==============================================================================
# SCRIPT: 23f-PreOutcome_Burden_Strata_Conformal.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates conditional Split Conformal Prediction empirical coverage (ECP)
#   stratified by strictly pre-outcome prior-year incidence (y_{r,t-1} in I_{t-1}:
#   Low < 150, Mid 150-320, High > 320 cases per 1,000) so that burden strata
#   are observable at forecast issuance time without post-outcome conditioning.
# ==============================================================================

import numpy as np
import pandas as pd

df = pd.read_csv("final_dataset.csv").sort_values(["country_region", "year"]).reset_index(drop=True)
df["y_lag1"] = df.groupby("country_region")["incidence"].shift(1)
lag_map = df[["country_region", "year", "y_lag1"]]

arid = {"Burkina Faso", "Chad", "Mali", "Niger", "Senegal", "Sudan"}
highland = {"Ethiopia", "Kenya", "Tanzania", "Uganda"}
def get_zone(cr):
    c = cr.split(" | ")[0].strip()
    if c in arid:
        return "Arid"
    elif c in highland:
        return "Highland"
    return "Tropical"

models_cfg = {
    "LSTM": {
        "file": "predictions_lstm.csv",
        "q_hat": 38.1468,
        "q_z": {"Arid": 33.29, "Highland": 34.84, "Tropical": 48.00},
    },
    "GRU": {
        "file": "predictions_gru.csv",
        "q_hat": 37.5553,
        "q_z": {"Arid": 30.32, "Highland": 34.39, "Tropical": 47.20},
    },
    "Mixed-Effects": {
        "file": "predictions_mixed_effects.csv",
        "q_hat": 49.3700,
        "q_z": None,
    },
    "GAM": {
        "file": "predictions_gam.csv",
        "q_hat": 52.9180,
        "q_z": None,
    },
    "LightGBM": {
        "file": "predictions_lgb.csv",
        "q_hat": 54.7364,
        "q_z": {"Arid": 41.88, "Highland": 39.43, "Tropical": 70.72},
    },
}

print("=== PRE-OUTCOME PRIOR-YEAR BURDEN STRATA (y_{r,t-1}: Low <150, Mid 150-320, High >320) ===")
for name, cfg in models_cfg.items():
    p = pd.read_csv(cfg["file"])
    p.columns = p.columns.str.strip()
    te = p[p["year"] >= 2021].copy()
    te = te.merge(lag_map, on=["country_region", "year"], how="left")
    te["zone"] = te["country_region"].apply(get_zone)

    te["err"] = np.abs(te["y_true"] - te["y_pred"])
    te["cov"] = (te["err"] <= cfg["q_hat"]).astype(float) * 100.0

    m_low = te["y_lag1"] < 150
    m_mid = (te["y_lag1"] >= 150) & (te["y_lag1"] <= 320)
    m_high = te["y_lag1"] > 320

    mond_str = ""
    if cfg["q_z"] is not None:
        te["q_z_val"] = te["zone"].map(cfg["q_z"])
        te["cov_mond"] = (te["err"] <= te["q_z_val"]).astype(float) * 100.0
        mond_str = f" || Mondrian High(y_lag1>320)={te.loc[m_high, 'cov_mond'].mean():5.1f}%"

    print(
        f"{name:14s} | Global q: Low(n={m_low.sum()})={te.loc[m_low, 'cov'].mean():5.1f}% | "
        f"Mid(n={m_mid.sum()})={te.loc[m_mid, 'cov'].mean():5.1f}% | "
        f"High(n={m_high.sum()})={te.loc[m_high, 'cov'].mean():5.1f}%{mond_str}"
    )