# ==============================================================================
# SCRIPT: 20b-Panel_Statistical_Tests_FDR.py
# ==============================================================================
# DESCRIPTION:
#   Reads the saved out-of-sample prediction CSVs (2021-2024, 340 regions x
#   4 years) for all nine models, aggregates absolute loss differentials per
#   region (N = 340 independent spatial units to account for within-region
#   serial correlation), enforces a uniform sign convention (DM < 0 implies
#   Model A has lower loss than Model B), and applies Benjamini-Hochberg FDR
#   multiple-testing adjustment across all 36 model pairs.
#
# INPUTS:
#   - predictions_*.csv : Aligned test predictions for the 9 benchmark models.
#
# OUTPUTS:
#   - table_statistical_significance_panel.csv : Updated Table 2 contrasts with
#                                                region-blocked N=340 inference
#                                                and BH-FDR adjusted p-values.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scipy, statsmodels
# ==============================================================================

import os
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

model_files = {
    "XGBoost": "predictions_xgb.csv",
    "LightGBM": "predictions_lgb.csv",
    "Random Forest": "predictions_rf.csv",
    "GRU": "predictions_gru.csv",
    "LSTM": "predictions_lstm.csv",
    "Transformer": "predictions_transformer.csv",
    "ARIMA": "predictions_arima.csv",
    "Mixed-Effects": "predictions_mixed_effects.csv",
    "GAM": "predictions_gam.csv",
}

loaded_models = {}
for name, path in model_files.items():
    if os.path.exists(path):
        df_m = pd.read_csv(path)
        df_m.columns = df_m.columns.str.strip()
        loaded_models[name] = df_m

model_names = list(loaded_models.keys())

# Calcular los 36 pares agregados por región (N = 340)
all_rows = []
for mA, mB in combinations(model_names, 2):
    merged = pd.merge(
        loaded_models[mA][["country_region", "year", "y_true", "y_pred"]],
        loaded_models[mB][["country_region", "year", "y_pred"]],
        on=["country_region", "year"],
        suffixes=("_A", "_B"),
    ).dropna()

    merged["e_A"] = np.abs(merged["y_true"] - merged["y_pred_A"])
    merged["e_B"] = np.abs(merged["y_true"] - merged["y_pred_B"])
    merged["d_rt"] = merged["e_A"] - merged["e_B"]

    # Diferencial medio por región (N = 340)
    d_r = merged.groupby("country_region")["d_rt"].mean().values
    n_reg = len(d_r)

    dm_stat = np.mean(d_r) / (np.std(d_r, ddof=1) / np.sqrt(n_reg))
    dm_p = 2 * stats.t.sf(np.abs(dm_stat), df=n_reg - 1)
    _, w_p = stats.wilcoxon(d_r)

    all_rows.append({
        "Model_A": mA,
        "Model_B": mB,
        "Wilcoxon_p_raw": w_p,
        "DM_Stat": dm_stat,
        "DM_p_raw": dm_p,
    })

df_all = pd.DataFrame(all_rows)
df_all["Wilcoxon_p_FDR"] = multipletests(df_all["Wilcoxon_p_raw"], method="fdr_bh")[1]
df_all["DM_p_FDR"]       = multipletests(df_all["DM_p_raw"], method="fdr_bh")[1]

planned_contrasts = [
    ("LSTM", "GAM"),
    ("LSTM", "Mixed-Effects"),
    ("LSTM", "LightGBM"),
    ("LSTM", "XGBoost"),
    ("LSTM", "GRU"),
    ("LSTM", "Random Forest"),
    ("LightGBM", "XGBoost"),
    ("LightGBM", "GRU"),
    ("Mixed-Effects", "GAM"),
    ("LSTM", "Transformer"),
    ("LSTM", "ARIMA"),
]

key_rows = []
for mA, mB in planned_contrasts:
    sub = df_all[(df_all["Model_A"] == mA) & (df_all["Model_B"] == mB)]
    if sub.empty:
        sub = df_all[(df_all["Model_A"] == mB) & (df_all["Model_B"] == mA)].copy()
        dm_s = -float(sub["DM_Stat"].iloc[0])
    else:
        dm_s = float(sub["DM_Stat"].iloc[0])

    w_fdr = float(sub["Wilcoxon_p_FDR"].iloc[0])
    dm_fdr = float(sub["DM_p_FDR"].iloc[0])

    if dm_fdr < 0.05:
        sig_label = f"Yes ({mA} Superior)" if dm_s < 0 else f"Yes ({mB} Superior)"
    elif w_fdr < 0.05:
        sig_label = f"Yes ({mA} Superior, Wilcoxon)" if dm_s < 0 else f"Yes ({mB} Superior, Wilcoxon)"
    else:
        sig_label = "No (Parity)"

    key_rows.append({
        "Comparison": f"{mA} vs. {mB}",
        "Wilcoxon_p_FDR": f"{w_fdr:.4e}" if w_fdr < 0.01 else f"{w_fdr:.4f}",
        "DM_Stat": round(dm_s, 4),
        "DM_p_FDR": f"{dm_fdr:.4e}" if dm_fdr < 0.01 else f"{dm_fdr:.4f}",
        "Significance": sig_label,
    })

res_t2 = pd.DataFrame(key_rows)
print("\n--- TABLA 2 CORREGIDA (REGION-BLOCKED N=340 + BH-FDR + SIGNOS CONSISTENTES) ---")
print(res_t2.to_string(index=False))

res_t2.to_csv("table_statistical_significance_panel.csv", index=False)
print("\n✅ Archivo guardado: table_statistical_significance_panel.csv")