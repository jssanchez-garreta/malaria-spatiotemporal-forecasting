# ==============================================================================
# SCRIPT: 34-ALE_Bootstrap_Thresholds.py
# ==============================================================================
# DESCRIPTION:
#   Computes correlation-robust first-order Accumulated Local Effects (ALE) and
#   marginal Partial Dependence Plots (PDP) on the out-of-sample test partition
#   (2021-2024, N = 1,360), estimating peak/inflection locations alongside 95%
#   region-block bootstrap confidence intervals (B = 1,000 resamples of intact
#   4-year regional blocks) to verify threshold stability under collinearity.
# ==============================================================================

import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

df = pd.read_csv("final_dataset.csv")
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)
df["precip_lag1"] = df.groupby("country_region")["precipitation"].shift(1)
df["incidence_lag1"] = df.groupby("country_region")["incidence"].shift(1)

feats = ["temperature", "precipitation", "humidity", "precip_lag1", "incidence_lag1"]
df_clean = df.dropna(subset=feats).reset_index(drop=True)

tr = df_clean[df_clean["year"] <= 2016].copy()
va = df_clean[(df_clean["year"] >= 2017) & (df_clean["year"] <= 2020)].copy()
te = df_clean[df_clean["year"] >= 2021].copy().sort_values(["country_region", "year"]).reset_index(drop=True)

model = lgb.LGBMRegressor(
    n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=SEED, verbose=-1
)
model.fit(
    tr[feats], tr["incidence"],
    eval_set=[(va[feats], va["incidence"])],
    callbacks=[lgb.early_stopping(15, verbose=False)]
)

X_te = te[feats].copy()
regions = np.sort(te["country_region"].unique())
n_reg = len(regions)  # 340 regions x 4 years = 1,360

def compute_ale_1d(mdl, X_df, feat, n_bins=20, q_min=0.01, q_max=0.99):
    vals = X_df[feat].values
    lo, hi = np.quantile(vals, [q_min, q_max])
    mask = (vals >= lo) & (vals <= hi)
    X_sub = X_df.loc[mask].reset_index(drop=True)
    v_sub = X_sub[feat].values

    edges = np.unique(np.quantile(v_sub, np.linspace(0, 1, n_bins + 1)))
    bin_idx = np.clip(np.digitize(v_sub, edges) - 1, 0, len(edges) - 2)

    X_lo = X_sub.copy()
    X_hi = X_sub.copy()
    X_lo[feat] = edges[bin_idx]
    X_hi[feat] = edges[bin_idx + 1]

    diffs = mdl.predict(X_hi) - mdl.predict(X_lo)
    df_b = pd.DataFrame({"b": bin_idx, "d": diffs})
    bin_stats = df_b.groupby("b")["d"].agg(["mean", "count"]).reindex(range(len(edges) - 1), fill_value=0.0)

    ale_uncentered = np.concatenate([[0.0], np.cumsum(bin_stats["mean"].values)])
    counts = bin_stats["count"].values
    bin_centers_ale = 0.5 * (ale_uncentered[:-1] + ale_uncentered[1:])
    ale_centered = ale_uncentered - np.sum(bin_centers_ale * counts) / max(np.sum(counts), 1)
    midpoints = 0.5 * (edges[:-1] + edges[1:])
    return midpoints, 0.5 * (ale_centered[:-1] + ale_centered[1:])

def compute_pdp_peak(mdl, X_df, feat, grid_pts=40, q_min=0.01, q_max=0.99):
    lo, hi = np.quantile(X_df[feat].values, [q_min, q_max])
    grid = np.linspace(lo, hi, grid_pts)
    pdp_vals = []
    X_tmp = X_df.copy()
    for g in grid:
        X_tmp[feat] = g
        pdp_vals.append(mdl.predict(X_tmp).mean())
    pdp_vals = np.array(pdp_vals)
    return float(grid[np.argmax(pdp_vals)])

print("--- CORRELATION-ROBUST ALE & PDP THRESHOLDS WITH 95% REGION-BLOCK BOOTSTRAP CIs ---")
B = 1000
np.random.seed(SEED)
boot_reg_idx = np.random.randint(0, n_reg, size=(B, n_reg))

for feat, label in [
    ("temperature", "Mean Temp (C)"),
    ("precipitation", "Immediate Precip (mm)"),
    ("precip_lag1", "Lagged Precip t-1 (mm)"),
    ("humidity", "Relative Humidity (%)"),
]:
    pdp_pk = compute_pdp_peak(model, X_te, feat)
    mids, ale_y = compute_ale_1d(model, X_te, feat, n_bins=20)
    ale_pk = float(mids[np.argmax(ale_y)])

    # Region-block bootstrap (resampling intact 4-year regional blocks)
    boot_pks = []
    # Pre-split X_te by region index (0..339)
    reg_slices = [X_te.iloc[i*4:(i+1)*4] for i in range(n_reg)]
    for b in range(B):
        X_b = pd.concat([reg_slices[idx] for idx in boot_reg_idx[b]], axis=0, ignore_index=True)
        m_b, a_b = compute_ale_1d(model, X_b, feat, n_bins=20)
        boot_pks.append(float(m_b[np.argmax(a_b)]))

    ci_lo, ci_hi = np.percentile(boot_pks, [2.5, 97.5])
    print(f"{label:24s} | PDP Peak={pdp_pk:8.2f} | ALE Peak={ale_pk:8.2f} | ALE 95% Region-Boot CI=[{ci_lo:8.2f}, {ci_hi:8.2f}]")