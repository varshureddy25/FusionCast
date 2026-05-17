import numpy as np
import joblib
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import math

print("Loading test data...")

# Load data
X_test = np.load("data/X_test.npy")
y_test = np.load("data/y_test.npy")

# IMPORTANT: compile=False to avoid H5 deserialization error
model = load_model("models/sales_forecast_lstm.h5", compile=False)

# Load scaler
y_scaler = joblib.load("models/y_scaler.save")

print("Making predictions...")
y_pred_scaled = model.predict(X_test)

# Inverse scaling
y_test_actual = y_scaler.inverse_transform(y_test)
y_pred_actual = y_scaler.inverse_transform(y_pred_scaled)

# Metrics
mae = mean_absolute_error(y_test_actual, y_pred_actual)
rmse = math.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
r2 = r2_score(y_test_actual, y_pred_actual)

# MAPE (safe division)
mape = np.mean(
    np.abs((y_test_actual - y_pred_actual) / (y_test_actual + 1e-8))
) * 100

print("\n📊 Model Evaluation Results")
print("----------------------------------")
print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R²   : {r2:.4f}")
print(f"MAPE : {mape:.2f}%")
print("Actual sample:", y_test_actual[:10])
print("Predicted sample:", y_pred_actual[:10])

