# ============================================================
# ERROR BY REGION (REAL ANALYSIS + SUMMARY STATS)
# ============================================================

import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. RECONSTRUCT REGION INDEX FOR SEQUENCES
# ------------------------------------------------------------

regions = []
years = []

for region in df_scaled["country_region"].unique():

    region_df = df_scaled[df_scaled["country_region"] == region].sort_values("year")

    region_years = region_df["year"].values

    # number of sequences for this region
    for i in range(len(region_years) - TIME_STEPS):
        regions.append(region)
        years.append(region_years[i + TIME_STEPS])  # target year

regions = np.array(regions)
years = np.array(years)

# ------------------------------------------------------------
# 2. SELECT TEST SET ONLY
# ------------------------------------------------------------

regions_test = regions[test_mask]
years_test = years[test_mask]

# sanity check
print("Number of test samples:", len(regions_test), len(y_test_real))

# ------------------------------------------------------------
# 3. BUILD DATAFRAME
# ------------------------------------------------------------

error_df = pd.DataFrame({
    "region": regions_test,
    "year": years_test,
    "real": y_test_real,
    "pred": y_pred_real
})

# absolute error
error_df["abs_error"] = np.abs(error_df["real"] - error_df["pred"])

# ------------------------------------------------------------
# 4. ERROR BY REGION
# ------------------------------------------------------------

region_errors = (
    error_df
    .groupby("region")["abs_error"]
    .mean()
    .sort_values(ascending=False)
)

# ------------------------------------------------------------
# 5. OUTPUT RESULTS (TOP / BOTTOM)
# ------------------------------------------------------------

print("\nTop 10 regions with highest error:")
print(region_errors.head(10))

print("\nTop 10 regions with lowest error:")
print(region_errors.tail(10))

# ------------------------------------------------------------
# 6. SUMMARY STATISTICS (GLOBAL + REGIONAL)
# ------------------------------------------------------------

print("\nGlobal error statistics (all test samples):")
print(error_df["abs_error"].describe())

print("\nRegional error statistics (mean error per region):")
print(region_errors.describe())

mae_by_region = (
    region_errors
    .reset_index()
)

mae_by_region.columns = [
    "country_region",
    "mae"
]

mae_by_region.to_csv(
    "mae_by_region.csv",
    index=False
)

print("\n✅ mae_by_region.csv saved")