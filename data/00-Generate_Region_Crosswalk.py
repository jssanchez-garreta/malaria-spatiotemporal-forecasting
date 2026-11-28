# ==============================================================================
# SCRIPT: 00-Generate_Region_Crosswalk.py
# ==============================================================================
# DESCRIPTION:
#   Generates the master spatial crosswalk artifact (region_crosswalk.csv)
#   mapping all 340 unique administrative units (admin1) across 20 sub-Saharan
#   African countries to immutable region IDs, MAP administrative labels,
#   eco-climatic regime assignments, and centroid coordinates (if available).
#
# INPUTS:
#   - final_dataset.csv : Harmonized 2000-2024 malaria panel dataset.
#
# OUTPUTS:
#   - region_crosswalk.csv : Master spatial provenance table (340 rows).
# ==============================================================================

import os
import pandas as pd

df = pd.read_csv("final_dataset.csv")

arid_countries = {"Burkina Faso", "Chad", "Mali", "Niger", "Senegal", "Sudan"}
highland_countries = {"Ethiopia", "Kenya", "Tanzania", "Uganda"}

def assign_regime(country):
    if country in arid_countries:
        return "Arid/Sahelian"
    elif country in highland_countries:
        return "Transitional/Highland"
    else:
        return "Tropical/Humid"

crosswalk = (
    df[["country", "region", "country_region"]]
    .drop_duplicates()
    .sort_values(["country", "region"])
    .reset_index(drop=True)
)

crosswalk.insert(0, "region_id", [f"REG_{i+1:03d}" for i in range(len(crosswalk))])
crosswalk = crosswalk.rename(columns={
    "region": "map_admin1_name",
    "country_region": "country_region_key"
})
crosswalk["eco_climatic_regime"] = crosswalk["country"].apply(assign_regime)

# Si existe un archivo de coordenadas en el directorio, lo fusiona automáticamente
for cand in ["coordinates.csv", "regions_coordinates.csv", "centroids.csv"]:
    if os.path.exists(cand):
        coords = pd.read_csv(cand)
        crosswalk = crosswalk.merge(coords, on="country_region_key", how="left")
        break

crosswalk.to_csv("region_crosswalk.csv", index=False)
print(f"✅ Master crosswalk exportado: {len(crosswalk)} regiones -> region_crosswalk.csv")
print(crosswalk.head())
