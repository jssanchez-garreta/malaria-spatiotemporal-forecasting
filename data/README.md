# Data & Preprocessing Pipeline (`data/`)

This directory contains the frozen harmonized panel dataset, the master spatial crosswalk across 340 first-level administrative regions (`admin1`), and the preprocessing scripts used to assemble and validate the 25-year dataset (2000–2024).

## Cached Reproducibility Artifacts
- **`final_dataset.csv`**: Harmonized spatio-temporal panel (`8,500` rows: `340` `admin1` regions × `25` years) combining Malaria Atlas Project (MAP) clinical incidence with NASA POWER (`AG` community, $0.5^\circ \times 0.625^\circ$ grid) meteorological variables.
- **`region_crosswalk.csv`**: Master spatial provenance table mapping immutable region IDs (`REG_001`–`REG_340`), countries, MAP `admin1` labels, composite keys (`country_region_key`), and macro-ecological regime assignments (`Arid/Sahelian`, `Transitional/Highland`, `Tropical/Humid`).
- - **`regions_coordinates.csv`**: Cached OpenStreetMap Nominatim geocoding lookup storing the reference centroid latitude and longitude coordinates for all `340` `admin1` administrative units.
- **`climate_data.csv`**: Cached annual meteorological time series (`temperature`, `precipitation`, `humidity`) retrieved from the NASA POWER Agroclimatology (`AG`) archive across all `340` centroids (`2000–2024`).

## Scripts
- **`00-Generate_Region_Crosswalk.py`**: Generates `region_crosswalk.csv` from `final_dataset.csv`.
- **`00b-Regime_Climate_Summary.py`**: Computes empirical 2000–2024 climate and incidence summary statistics (`mean ± SD`) across the three macro-ecological country-grouped zones.
- **`01-dataCleaning.py`**: Standardizes raw MAP incidence tables and filters target countries/regions.
- **`02-getCoordinates.py`**: Retrieves standardized `admin1` centroid coordinates via the OpenStreetMap Nominatim API.
- **`03-getClimateData.py`**: Extracts daily/annual meteorological series (`T2M`, `PRECTOTCORR`, `RH2M`) from the NASA POWER REST API.
- **`04-mergeIncidenceClimate.py`**: Merges epidemiological and climatic tables into `final_dataset.csv`.
- **`05-EDA.py`**: Exploratory data analysis and distributional plausibility checks.
- **`06-featureEngineering.py`**: Constructs strictly within-region 1-year lagged features (`precip_lag1`, `incidence_lag1`) and $T=5$ sequence tensors.
- **`12-featureEngineeringBaselines.py`**: Prepares aligned tabular splits (`train <= 2016`, `val 2017–2020`, `test 2021–2024`).
