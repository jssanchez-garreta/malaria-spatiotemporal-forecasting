import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

df = pd.read_csv("final_dataset.csv")
coords = pd.read_csv("regions_coordinates.csv")
coords.columns = coords.columns.str.strip()
df = df.sort_values(by=["country_region", "year"]).reset_index(drop=True)

lat_col = next(c for c in coords.columns if c.lower().startswith("lat"))
lon_col = next(c for c in coords.columns if c.lower().startswith("lon"))

# Compute Haversine distance matrix across all 340 admin1 grid cells
lats = np.radians(coords[lat_col].values)
lons = np.radians(coords[lon_col].values)
dlat = lats[:, None] - lats[None, :]
dlon = lons[:, None] - lons[None, :]
a = np.sin(dlat / 2.0) ** 2 + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dlon / 2.0) ** 2
dist_km = 6371.0 * 2.0 * np.arcsin(np.sqrt(a))

# Construct inverse-distance weighted multi-cell polygon neighborhood (radius <= 150 km)
reg_list = coords["country_region"].tolist()
weights = np.where(dist_km <= 150.0, 1.0 / (1.0 + dist_km / 50.0), 0.0)
weights = weights / weights.sum(axis=1, keepdims=True)
w_df = pd.DataFrame(weights, index=reg_list, columns=reg_list)

poly_rows = []
for yr, g in df.groupby("year"):
    g_idx = g.set_index("country_region").reindex(reg_list)
    t_poly = w_df.values @ g_idx["temperature"].values
    p_poly = w_df.values @ g_idx["precipitation"].values
    h_poly = w_df.values @ g_idx["humidity"].values
    for r_name, tp, pp, hp in zip(reg_list, t_poly, p_poly, h_poly):
        poly_rows.append({"country_region": r_name, "year": yr, "temp_poly": tp, "precip_poly": pp, "hum_poly": hp})

sub = df.merge(pd.DataFrame(poly_rows), on=["country_region", "year"]).sort_values(["country_region", "year"]).reset_index(drop=True)

r_temp = float(sub["temperature"].corr(sub["temp_poly"]))
r_prec = float(sub["precipitation"].corr(sub["precip_poly"]))
r_hum = float(sub["humidity"].corr(sub["hum_poly"]))
print(f"Correlación Centroide vs. Vecindad Multi-Celda <=150 km (N={len(sub)}): Temp r={r_temp:.4f} | Precip r={r_prec:.4f} | Hum r={r_hum:.4f}")

sub["precip_lag1_cent"] = sub.groupby("country_region")["precipitation"].shift(1)
sub["precip_lag1_poly"] = sub.groupby("country_region")["precip_poly"].shift(1)
sub["incidence_lag1"] = sub.groupby("country_region")["incidence"].shift(1)
sub = sub.dropna().reset_index(drop=True)

f_cent = ["temperature", "precipitation", "humidity", "precip_lag1_cent", "incidence_lag1"]
f_poly = ["temp_poly", "precip_poly", "hum_poly", "precip_lag1_poly", "incidence_lag1"]

tr, va, te = sub[sub["year"] <= 2016], sub[(sub["year"] >= 2017) & (sub["year"] <= 2020)], sub[sub["year"] >= 2021]

m_cent = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, verbose=-1)
m_cent.fit(tr[f_cent], tr["incidence"], eval_set=[(va[f_cent], va["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
p_cent = m_cent.predict(te[f_cent])

m_poly = lgb.LGBMRegressor(n_estimators=500, num_leaves=31, learning_rate=0.03, random_state=42, verbose=-1)
m_poly.fit(tr[f_poly], tr["incidence"], eval_set=[(va[f_poly], va["incidence"])], callbacks=[lgb.early_stopping(15, verbose=False)])
p_poly = m_poly.predict(te[f_poly])

pred_corr = float(pd.Series(p_cent).corr(pd.Series(p_poly)))
res = pd.DataFrame([
    {"Extraction_Method": "Admin1 Centroid", "Test_MAE": round(mean_absolute_error(te["incidence"], p_cent), 2), "Test_RMSE": round(np.sqrt(mean_squared_error(te["incidence"], p_cent)), 2), "Test_R2": round(r2_score(te["incidence"], p_cent), 4)},
    {"Extraction_Method": "Multi-Cell Spatial Neighborhood (<=150 km)", "Test_MAE": round(mean_absolute_error(te["incidence"], p_poly), 2), "Test_RMSE": round(np.sqrt(mean_squared_error(te["incidence"], p_poly)), 2), "Test_R2": round(r2_score(te["incidence"], p_poly), 4)},
])
print("\n--- SENSIBILIDAD ESPACIAL: CENTROIDE vs. PROMEDIO MULTI-CELDA REGIONAL (340 REGIONES) ---")
print(res.to_string(index=False))
print(f"Correlación entre predicciones fuera de muestra: r = {pred_corr:.4f}")
res.to_csv("table_polygon_grid_sensitivity.csv", index=False)
print("\n✅ Archivo guardado: table_polygon_grid_sensitivity.csv")