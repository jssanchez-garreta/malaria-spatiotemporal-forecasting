# ==============================================================================
# SCRIPT: 21e-Country_Clustered_Sensitivity.py
# ==============================================================================
# DESCRIPTION:
#   Evaluates sensitivity of key pairwise absolute-error (L1) loss differentials
#   to broader geographic and country-level dependence by:
#     1. Computing country-clustered bootstrap 95% confidence intervals
#        (B = 2,000 resamples of the C = 20 independent countries with
#        replacement) around the grand mean differential d_bar.
#     2. Aggregating loss differentials to the country level (C = 20) and
#        evaluating two-tailed Wilcoxon signed-rank and paired t-tests with
#        Benjamini-Hochberg FDR adjustment across all 36 model pairs.
#
# INPUTS:
#   - predictions_*.csv : Aligned test-set predictions (2021-2024, N = 1,360)
#                         for all nine evaluated models.
#
# OUTPUTS:
#   - Prints country-clustered 95% CIs and country-level BH-FDR p-values for
#     the key benchmark contrasts in Table 5.
#
# REQUIREMENTS:
#   Python >= 3.9, numpy, pandas, scipy, statsmodels
# ==============================================================================

import itertools
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

np.random.seed(42)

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

dfs = []
for name, path in model_files.items():
    p = pd.read_csv(path)
    p.columns = p.columns.str.strip()
    p = p[p["year"] >= 2021].copy()
    p["abs_err"] = np.abs(p["y_true"] - p["y_pred"])
    reg_err = p.groupby("country_region")["abs_err"].mean().rename(name)
    dfs.append(reg_err)

err_mat = pd.concat(dfs, axis=1).sort_index()
err_mat["country"] = [cr.split(" | ")[0].strip() for cr in err_mat.index]
countries = sorted(err_mat["country"].unique())
assert len(countries) == 20, f"Expected 20 countries, got {len(countries)}"

country_err = err_mat.groupby("country")[list(model_files.keys())].mean()

pairs = list(itertools.combinations(model_files.keys(), 2))
B = 2000
c_boot = np.random.choice(countries, size=(B, len(countries)), replace=True)
country_groups = {c: err_mat[err_mat["country"] == c] for c in countries}

rows = []
for mA, mB in pairs:
    d_reg = (err_mat[mA] - err_mat[mB]).values
    d_cnt = (country_err[mA] - country_err[mB]).values

    # Country-clustered bootstrap 95% CI on region-level observations
    boot_means = []
    for b in range(B):
        sampled_df = pd.concat([country_groups[c] for c in c_boot[b]], axis=0)
        boot_means.append(float((sampled_df[mA] - sampled_df[mB]).mean()))
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    _, w_p = stats.wilcoxon(d_cnt)
    t_stat, t_p = stats.ttest_1samp(d_cnt, 0.0)

    rows.append({
        "Model_A": mA,
        "Model_B": mB,
        "Mean_d": float(np.mean(d_reg)),
        "Country_Boot_CI_lo": ci_lo,
        "Country_Boot_CI_hi": ci_hi,
        "Country_Wilc_p": float(w_p),
        "Country_t": float(t_stat),
        "Country_t_p": float(t_p),
    })

res_df = pd.DataFrame(rows)
_, res_df["Country_Wilc_pFDR"], _, _ = multipletests(res_df["Country_Wilc_p"], method="fdr_bh")
_, res_df["Country_t_pFDR"], _, _ = multipletests(res_df["Country_t_p"], method="fdr_bh")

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

print("\n--- SENSIBILIDAD AGRUPADA POR PAÍS (C = 20 PAÍSES) ---")
for mA, mB in key_pairs:
    r = res_df[(res_df["Model_A"] == mA) & (res_df["Model_B"] == mB)].squeeze()
    print(
        f"{mA:13s} vs {mB:13s} | d_bar={r['Mean_d']:+6.2f} | Country95%CI=[{r['Country_Boot_CI_lo']:+6.2f}, {r['Country_Boot_CI_hi']:+6.2f}] | "
        f"W_pFDR={r['Country_Wilc_pFDR']:.4g} | t={r['Country_t']:+6.3f} (pFDR={r['Country_t_pFDR']:.4g})"
    )