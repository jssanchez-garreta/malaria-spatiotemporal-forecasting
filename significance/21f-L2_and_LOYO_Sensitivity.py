# ==============================================================================
# SCRIPT: 21f-L2_and_LOYO_Sensitivity.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates robustness of Table 5 pairwise inference to:
#     1. Squared-error (L2) loss differentials d_{r,t}^{(2)} = (y - yhat_A)^2 - (y - yhat_B)^2
#        averaged within regions (N = 340), matching the RMSE leaderboard metric.
#     2. Leave-one-year-out (LOYO) temporal sensitivity across the four test years
#        (2021, 2022, 2023, 2024), specifically isolating the impact of the 2023 surge.
# ==============================================================================

import itertools
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

model_files = {
    "LSTM": "predictions_lstm.csv",
    "Mixed-Effects": "predictions_mixed_effects.csv",
    "LightGBM": "predictions_lgb.csv",
    "GRU": "predictions_gru.csv",
    "XGBoost": "predictions_xgb.csv",
    "GAM": "predictions_gam.csv",
    "Random Forest": "predictions_rf.csv",
    "Transformer": "predictions_transformer.csv",
    "ARIMA": "predictions_arima.csv",
}

l1_panels, l2_panels = {}, {}
for name, path in model_files.items():
    p = pd.read_csv(path)
    p.columns = p.columns.str.strip()
    p = p[p["year"] >= 2021].copy()
    p["l1"] = np.abs(p["y_true"] - p["y_pred"])
    p["l2"] = (p["y_true"] - p["y_pred"]) ** 2
    l1_panels[name] = p.pivot(index="country_region", columns="year", values="l1").sort_index()
    l2_panels[name] = p.pivot(index="country_region", columns="year", values="l2").sort_index()

models_list = list(model_files.keys())
pairs = list(itertools.combinations(models_list, 2))
key_pairs = [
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

def run_tests(panel_dict, years_subset):
    rows = []
    for mA, mB in pairs:
        diff_mat = panel_dict[mA][years_subset] - panel_dict[mB][years_subset]
        d_reg = diff_mat.mean(axis=1).values
        _, wp = stats.wilcoxon(d_reg)
        ts, tp = stats.ttest_1samp(d_reg, 0.0)
        rows.append({"A": mA, "B": mB, "d_bar": np.mean(d_reg), "wp": wp, "t": ts, "tp": tp})
    df_res = pd.DataFrame(rows)
    _, df_res["wp_fdr"], _, _ = multipletests(df_res["wp"], method="fdr_bh")
    _, df_res["tp_fdr"], _, _ = multipletests(df_res["tp"], method="fdr_bh")
    return df_res

all_years = [2021, 2022, 2023, 2024]
res_l2 = run_tests(l2_panels, all_years)

print("=== 1. SQUARED-ERROR (L2) REGION-BLOCKED INFERENCE (2021-2024, N = 340) ===")
for mA, mB in key_pairs:
    r = res_l2[(res_l2["A"] == mA) & (res_l2["B"] == mB)].squeeze()
    print(f"{mA:13s} vs {mB:13s} | d2_bar={r['d_bar']:+9.2f} | L2_Wilc_pFDR={r['wp_fdr']:.4g} | L2_t={r['t']:+7.4f} (L2_t_pFDR={r['tp_fdr']:.4g})")

print("\n=== 2. LEAVE-ONE-YEAR-OUT (LOYO) SENSITIVITY FOR L1 (t_block pFDR) ===")
loyo_l1 = {yr: run_tests(l1_panels, [y for y in all_years if y != yr]) for yr in all_years}
for mA, mB in key_pairs:
    vals = []
    for yr in all_years:
        r = loyo_l1[yr][(loyo_l1[yr]["A"] == mA) & (loyo_l1[yr]["B"] == mB)].squeeze()
        vals.append(f"-{yr}: d={r['d_bar']:+5.2f} (p={r['tp_fdr']:.3g})")
    print(f"{mA:13s} vs {mB:13s} | " + " | ".join(vals))

print("\n=== 3. LEAVE-ONE-YEAR-OUT (LOYO) SENSITIVITY FOR L2 (t_block pFDR) ===")
loyo_l2 = {yr: run_tests(l2_panels, [y for y in all_years if y != yr]) for yr in all_years}
for mA, mB in key_pairs:
    vals = []
    for yr in all_years:
        r = loyo_l2[yr][(loyo_l2[yr]["A"] == mA) & (loyo_l2[yr]["B"] == mB)].squeeze()
        vals.append(f"-{yr}: p={r['tp_fdr']:.3g}")
    print(f"{mA:13s} vs {mB:13s} | " + " | ".join(vals))