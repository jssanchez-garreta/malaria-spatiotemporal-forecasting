# ============================================================
# STEP: MERGE INCIDENCE + CLIMATE
# ============================================================

import pandas as pd

from google.colab import files
uploaded = files.upload()

file_names = list(uploaded.keys())

# Identify files: malaria_incidene_clean.csv + climate_data.csv
incidence_file = [f for f in file_names if "incidence" in f][0]
climate_file = [f for f in file_names if "climate" in f][0]

incidence_df = pd.read_csv(incidence_file)
climate_df = pd.read_csv(climate_file)

# ============================================================
# MERGE
# ============================================================

final_df = pd.merge(
    incidence_df,
    climate_df,
    on=["country_region", "year"],
    how="inner"
)

# ============================================================
# CHECKS
# ============================================================

print("Final shape:", final_df.shape)

print("\nMissing values:")
print(final_df.isna().sum())

print("\nSample:")
print(final_df.head())

# ============================================================
# SAVE
# ============================================================

final_df.to_csv("final_dataset.csv", index=False)

print("\n✅ Final dataset saved!")