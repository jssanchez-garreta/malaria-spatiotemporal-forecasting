# ============================================================
# EXTREME VALUES ANALYSIS (REAL)
# ============================================================

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 1. DEFINE THRESHOLD (TOP 10%)
# ------------------------------------------------------------

threshold_high = np.quantile(y_test_real, 0.9)

print("High-incidence threshold (90th percentile):", threshold_high)

# ------------------------------------------------------------
# 2. BUILD DATAFRAME (if not already available)
# ------------------------------------------------------------

extreme_df = pd.DataFrame({
    "real": y_test_real,
    "pred": y_pred_real
})

extreme_df["abs_error"] = np.abs(extreme_df["real"] - extreme_df["pred"])

# ------------------------------------------------------------
# 3. SPLIT DATA
# ------------------------------------------------------------

high_df = extreme_df[extreme_df["real"] >= threshold_high]
normal_df = extreme_df[extreme_df["real"] < threshold_high]

print("\nNumber of high-incidence cases:", len(high_df))
print("Total samples:", len(extreme_df))

# ------------------------------------------------------------
# 4. ERROR STATISTICS
# ------------------------------------------------------------

print("\nHigh-incidence cases error stats:")
print(high_df["abs_error"].describe())

print("\nNormal cases error stats:")
print(normal_df["abs_error"].describe())

# ------------------------------------------------------------
# 5. COMPARISON
# ------------------------------------------------------------

mean_high = high_df["abs_error"].mean()
mean_normal = normal_df["abs_error"].mean()

print("\nMean error (high-incidence):", mean_high)
print("Mean error (normal cases):", mean_normal)

print("\nError ratio (high / normal):", mean_high / mean_normal)