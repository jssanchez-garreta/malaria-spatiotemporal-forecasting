# ==============================================================================
# FEATURE ENGINEERING PIPELINE FOR BASELINES
#
# 3 archivos de salida: train_df.csv, val_df.csv, test_df.csv
# Y, además, el archivo dataset_with_lags.csv con todo el dataset procesado
#
# Cada uno de ellos (con extensión .npy, tiene una salida del tipo (3740, 5, 5)
# El primer número es el total de muestras en ese archivo, el segundo es la 
# ventana (time steps) y el tercero el total de features (temperature, humidity,
# precipitation, precip_lag1 e incidence (histórico)
# ===============================================================================

# ============================================================
# 1. IMPORTAR LIBRERÍAS
# ============================================================

import pandas as pd

# ============================================================
# 2. CARGAR DATASET
# ============================================================

df = pd.read_csv("final_dataset.csv")

print("Shape original:", df.shape)

# ============================================================
# 3. ORDENAR POR REGIÓN Y TIEMPO
# ============================================================

df = df.sort_values(['country_region', 'year']).reset_index(drop=True)

# ============================================================
# 4. CREAR VARIABLES LAG
# ============================================================

df['precip_lag1'] = df.groupby('country_region')['precipitation'].shift(1)
df['incidence_lag1'] = df.groupby('country_region')['incidence'].shift(1)

# ============================================================
# 5. ELIMINAR NaNs (por efecto de los lags)
# ============================================================

df = df.dropna().reset_index(drop=True)

print("Shape después de lagging:", df.shape)

# ============================================================
# 6. SPLIT TEMPORAL
# ============================================================

train_df = df[df['year'] <= 2016]
val_df   = df[(df['year'] >= 2017) & (df['year'] <= 2020)]
test_df  = df[df['year'] >= 2021]

# ============================================================
# 7. VERIFICACIÓN
# ============================================================

print("\n--- SPLIT ---")
print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

print("\nAños en cada conjunto:")
print("Train:", train_df['year'].min(), "-", train_df['year'].max())
print("Val:", val_df['year'].min(), "-", val_df['year'].max())
print("Test:", test_df['year'].min(), "-", test_df['year'].max())

# ============================================================
# 8. GUARDAR DATASETS (MUY IMPORTANTE)
# ============================================================

train_df.to_csv("train_df.csv", index=False)
val_df.to_csv("val_df.csv", index=False)
test_df.to_csv("test_df.csv", index=False)

df.to_csv("dataset_with_lags.csv", index=False)

print("\n✅ Particiones y dataset procesado guardados correctamente")