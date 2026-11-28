# ============================================================
# TEMPORAL STABILITY ANALYSIS (REAL)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. BUILD DATAFRAME
# ------------------------------------------------------------

temporal_df = pd.DataFrame({
    "year": y_years[test_mask],
    "real": y_test_real,
    "pred": y_pred_real
})

# absolute error
temporal_df["abs_error"] = np.abs(temporal_df["real"] - temporal_df["pred"])

# ------------------------------------------------------------
# 2. ERROR BY YEAR
# ------------------------------------------------------------

year_errors = (
    temporal_df
    .groupby("year")["abs_error"]
    .mean()
)

print("\nError by year:")
print(year_errors)

print("\nSummary stats by year:")
print(year_errors.describe())

# ------------------------------------------------------------
# 3. PLOT
# ------------------------------------------------------------

plt.figure()

plt.plot(year_errors.index, year_errors.values, marker='o')

plt.xlabel("Year")
plt.ylabel("Mean Absolute Error")
plt.title("Temporal Stability of Prediction Error")

plt.savefig("temporal_error.png", dpi=300, bbox_inches="tight")
plt.show()