# ============================================================
# MALARIA INCIDENCE DATA CLEANING (COLAB - LOCAL FILE VERSION)
# ============================================================

# ============================================================
# 0. UPLOAD FILE FROM LOCAL
# ============================================================

from google.colab import files
uploaded = files.upload()

# Obtener nombre del archivo automáticamente (Subnational Unit.csv <-- obtenido de https://data.malariaatlas.org/)
file_path = list(uploaded.keys())[0]

print(f"Loaded file: {file_path}")

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd

# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(file_path)

print("=== INITIAL DATASET ===")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# ============================================================
# 3. FILTER ONLY INCIDENCE RATE
# ============================================================

df = df[df["Metric"].str.contains("Incidence", na=False)]

print("\n=== AFTER FILTERING INCIDENCE ===")
print(df["Metric"].unique())

# ============================================================
# 4. FILTER ADMIN LEVEL (ADM1)
# ============================================================

df = df[df["Admin Level"].str.lower() == "admin1"]

print("\n=== AFTER FILTERING ADMIN LEVEL ===")
print(df["Admin Level"].unique())

# ============================================================
# 5. RENAME COLUMNS (STANDARDIZE)
# ============================================================

df["country"] = df["National Unit"]
df["region"] = df["Name"]

# ============================================================
# 6. CREATE UNIQUE REGION IDENTIFIER
# ============================================================

df["country_region"] = df["country"].str.strip() + " | " + df["region"].str.strip()

# Normalize spacing (important for consistency in merges later)
df["country_region"] = df["country_region"].str.replace(r"\s+", " ", regex=True)

# ============================================================
# 7. SELECT RELEVANT COLUMNS
# ============================================================

df = df[[
    "country",
    "region",
    "country_region",
    "Year",
    "Value"
]]

# Rename for consistency
df = df.rename(columns={
    "Year": "year",
    "Value": "incidence"
})

# ============================================================
# 8. SORT DATA
# ============================================================

df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)

# ============================================================
# 9. DATA QUALITY CHECKS
# ============================================================

print("\n=== DATA QUALITY CHECKS ===")

# Number of regions
n_regions = df["country_region"].nunique()
print(f"\nTotal regions: {n_regions}")

# Year range
year_min = df["year"].min()
year_max = df["year"].max()
print(f"Year range: {year_min} - {year_max}")

# Years per region
years_per_region = df.groupby("country_region")["year"].nunique()

print("\nYears per region distribution:")
print(years_per_region.value_counts().sort_index())

# Missing values
print("\nMissing values:")
print(df.isna().sum())

# Negative values
n_negative = (df["incidence"] < 0).sum()
print(f"\nNegative incidence values: {n_negative}")

# Basic statistics
print("\nIncidence statistics:")
print(df["incidence"].describe())

# ============================================================
# 10. CLEANING
# ============================================================

# Remove negative values (if any)
df = df[df["incidence"] >= 0]

# Remove regions with incomplete time series
expected_years = year_max - year_min + 1

valid_regions = years_per_region[years_per_region == expected_years].index

df = df[df["country_region"].isin(valid_regions)]

print(f"\nRegions after removing incomplete time series: {df['country_region'].nunique()}")

# ============================================================
# 11. FINAL CHECK
# ============================================================

print("\n=== FINAL DATASET ===")
print("Shape:", df.shape)

print("\nSample:")
print(df.head())

# ============================================================
# 12. SAVE CLEAN DATASET  (malaria_incidence_clean.csv)
# ============================================================

output_file = "malaria_incidence_clean.csv"
df.to_csv(output_file, index=False)

print(f"\n✅ Clean dataset saved as: {output_file}")