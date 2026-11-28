# ============================================================
# STEP: GET COORDINATES (LAT, LON) FOR EACH REGION
# ============================================================

import pandas as pd
import time
from geopy.geocoders import Nominatim

# ============================================================
# 1. LOAD CLEAN DATASET  (malaria_incidence_clean.csv)
# ============================================================

from google.colab import files
uploaded = files.upload()

file_path = list(uploaded.keys())[0]

df = pd.read_csv(file_path)

# ============================================================
# 2. GET UNIQUE REGIONS
# ============================================================

regions = df[["country", "region", "country_region"]].drop_duplicates()

print("Total regions:", len(regions))

# ============================================================
# 3. SETUP GEOCODER
# ============================================================

geolocator = Nominatim(user_agent="malaria_study")

# ============================================================
# 4. FUNCTION TO GET COORDINATES
# ============================================================

def get_coordinates(region, country):
    try:
        location = geolocator.geocode(f"{region}, {country}")
        if location:
            return location.latitude, location.longitude
        else:
            return None, None
    except:
        return None, None

# ============================================================
# 5. LOOP OVER REGIONS
# ============================================================

latitudes = []
longitudes = []

for i, row in regions.iterrows():

    region_name = row["region"]
    country_name = row["country"]

    lat, lon = get_coordinates(region_name, country_name)

    latitudes.append(lat)
    longitudes.append(lon)

    # Print progress
    if i % 20 == 0:
        print(f"Processed {i} regions")

    # VERY IMPORTANT: rate limiting
    time.sleep(1)

# ============================================================
# 6. STORE RESULTS
# ============================================================

regions["lat"] = latitudes
regions["lon"] = longitudes

# ============================================================
# 7. CHECK RESULTS
# ============================================================

print("\nMissing coordinates:")
print(regions[regions["lat"].isna()].shape[0])

print("\nSample:")
print(regions.head())

# ============================================================
# 8. SAVE
# ============================================================

regions.to_csv("regions_coordinates.csv", index=False)

print("\n✅ Coordinates saved!")