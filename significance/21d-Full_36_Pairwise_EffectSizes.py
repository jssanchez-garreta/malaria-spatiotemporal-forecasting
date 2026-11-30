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
assert len(err_mat) == 340, f"Expected 340 regions, got {len(err_mat)}"

pairs = list(itertools.combinations(model_files.keys(), 2))
rows = []
B = 1000
boot_idx = np.random.randint(0, 340, size=(B, 340))

for mA, mB in pairs:
    d_r = (err_mat[mA] - err_mat[mB]).values
    mean_d = float(np.mean(d_r))
    med_d = float(np.median(d_r))
    boot_means = np.mean(d_r[boot_idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    win_rate = 100.0 * float(np.mean(d_r < 0))

    w_stat, w_p = stats.wilcoxon(d_r)
    t_stat, t_p = stats.ttest_1samp(d_r, 0.0)

    rows.append({
        "Model_A": mA,
        "Model_B": mB,
        "Mean_d": mean_d,
        "CI_lo": ci_lo,
        "CI_hi": ci_hi,
        "Median_d": med_d,
        "Win_Rate_Pct": win_rate,
        "Wilcoxon_p_raw": float(w_p),
        "t_stat": float(t_stat),
        "t_p_raw": float(t_p),
    })

res_df = pd.DataFrame(rows)
_, res_df["Wilcoxon_p_FDR"], _, _ = multipletests(res_df["Wilcoxon_p_raw"], method="fdr_bh")
_, res_df["t_p_FDR"], _, _ = multipletests(res_df["t_p_raw"], method="fdr_bh")

res_df.to_csv("table_full_36_pairwise_tests.csv", index=False)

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

print("\n--- CONTRASTES CLAVE CON TAMAÑOS DEL EFECTO PARA TABLA 3 ---")
for mA, mB in key_pairs:
    r = res_df[(res_df["Model_A"] == mA) & (res_df["Model_B"] == mB)].squeeze()
    print(
        f"{mA:13s} vs {mB:13s} | d_bar={r['Mean_d']:+6.2f} [{r['CI_lo']:+6.2f}, {r['CI_hi']:+6.2f}] | "
        f"med={r['Median_d']:+6.2f} | Win={r['Win_Rate_Pct']:5.1f}% | "
        f"W_pFDR={r['Wilcoxon_p_FDR']:.4g} | t={r['t_stat']:+7.4f} (pFDR={r['t_p_FDR']:.4g})"
    )

print("\n✅ Matriz completa de 36 pares guardada en: table_full_36_pairwise_tests.csv")