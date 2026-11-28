# ============================================================
# CONVERSIÓN A ESCALA REAL + MÉTRICAS FINALES
# ============================================================

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# 1. Extraer parámetros del scaler (incidence es última feature)
mean_inc = scaler.mean_[-1]
std_inc  = scaler.scale_[-1]

print("Scaler parámetros:")
print("Mean incidence:", mean_inc)
print("Std incidence:", std_inc)

# 2. Desnormalizar
y_test_real = y_test * std_inc + mean_inc
y_pred_real = y_pred * std_inc + mean_inc

# 3. Calcular métricas en escala real
mae_real = mean_absolute_error(y_test_real, y_pred_real)
rmse_real = np.sqrt(mean_squared_error(y_test_real, y_pred_real))

print("\n✅ GRU Results (REAL SCALE)")
print("MAE:", round(mae_real, 3))
print("RMSE:", round(rmse_real, 3))