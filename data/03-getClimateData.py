# ============================================================
# STEP: DOWNLOAD CLIMATE DATA (NASA POWER)
# ============================================================

import pandas as pd
import requests
import time

# ============================================================
# 1. UPLOAD COORDINATES FILE  (regions_coordinates.csv)
# ============================================================

from google.colab import files
uploaded = files.upload()

file_path = list(uploaded.keys())[0]

regions = pd.read_csv(file_path)

print("Regions loaded:", regions.shape)

# ============================================================
# 2. PARAMETERS
# ============================================================

start_year = 2000
end_year = 2024

parameters = "T2M,PRECTOTCORR,RH2M"

base_url = "https://power.larc.nasa.gov/api/temporal/daily/point"

# ============================================================
# 3. FUNCTION TO QUERY NASA API
# ============================================================

def get_climate_data(lat, lon):

    url = (
        f"{base_url}?parameters={parameters}"
        f"&community=AG"
        f"&longitude={lon}"
        f"&latitude={lat}"
        f"&start={start_year}0101"
        f"&end={end_year}1231"
        f"&format=JSON"
    )

    try:
        response = requests.get(url)
        data = response.json()

        daily = data["properties"]["parameter"]

        # Convert to dataframe
        df = pd.DataFrame({
            "date": daily["T2M"].keys(),
            "temperature": daily["T2M"].values(),
            "precipitation": daily["PRECTOTCORR"].values(),
            "humidity": daily["RH2M"].values()
        })

        df["date"] = pd.to_datetime(df["date"])
        df["year"] = df["date"].dt.year

        # Aggregate yearly
        yearly = df.groupby("year").agg({
            "temperature": "mean",
            "precipitation": "sum",
            "humidity": "mean"
        }).reset_index()

        return yearly

    except Exception as e:
        print("Error:", e)
        return None

# ============================================================
# 4. LOOP OVER REGIONS
# ============================================================

all_data = []

for i, row in regions.iterrows():

    lat = row["lat"]
    lon = row["lon"]
    region_id = row["country_region"]

    climate_df = get_climate_data(lat, lon)

    if climate_df is not None:
        climate_df["country_region"] = region_id
        all_data.append(climate_df)

    # progress
    if i % 10 == 0:
        print(f"Processed {i} regions")

    # rate limit (IMPORTANT)
    time.sleep(0.5)

# ============================================================
# 5. CONCAT ALL DATA
# ============================================================

climate_data = pd.concat(all_data, ignore_index=True)

print("Final climate dataset shape:", climate_data.shape)

# ============================================================
# 6. REORDER COLUMNS
# ============================================================

climate_data = climate_data[[
    "country_region",
    "year",
    "temperature",
    "precipitation",
    "humidity"
]]

# ============================================================
# 7. CHECK DATA
# ============================================================

print("\nMissing values:")
print(climate_data.isna().sum())

print("\nSample:")
print(climate_data.head())

# ============================================================
# 8. SAVE
# ============================================================

climate_data.to_csv("climate_data.csv", index=False)

print("\n✅ Climate dataset saved!")