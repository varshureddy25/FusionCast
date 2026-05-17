import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Configuration
# -----------------------------
MODEL_PATH = "models/sales_forecast_lstm.h5"
X_TEST_PATH = "data/X_test.npy"
Y_SCALER_PATH = "models/y_scaler.save"
FORECAST_STEPS = 5   # Predict next 5 time steps

# -----------------------------
# Load Model
# -----------------------------
print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("✅ Model loaded successfully")

# -----------------------------
# Load Data
# -----------------------------
print("Loading sequence data...")
X_test = np.load(X_TEST_PATH)

print("Sequence shape:", X_test.shape)

# -----------------------------
# Load Scaler
# -----------------------------
y_scaler = joblib.load(Y_SCALER_PATH)

# -----------------------------
# Use Last Available Sequence
# -----------------------------
last_sequence = X_test[-1]   # shape: (12, features)
print("Using last sequence for forecasting")
print("Input shape:", last_sequence.shape)

# -----------------------------
# Forecast Future Steps
# -----------------------------
future_predictions = []

current_sequence = last_sequence.copy()

for step in range(FORECAST_STEPS):
    # Model expects shape (1, time_steps, features)
    input_data = current_sequence.reshape(1, current_sequence.shape[0], current_sequence.shape[1])
    
    # Predict next value (scaled)
    next_pred_scaled = model.predict(input_data, verbose=0)
    
    # Store prediction
    future_predictions.append(next_pred_scaled[0][0])
    
    # Update sequence:
    # Remove first timestep and append new prediction
    # For multi-feature case, we append prediction to target feature position only
    next_row = current_sequence[-1].copy()
    
    # Assuming target (Sales) is last feature — adjust if different
    next_row[-1] = next_pred_scaled[0][0]
    
    current_sequence = np.vstack((current_sequence[1:], next_row))

# -----------------------------
# Inverse Scale Predictions
# -----------------------------
future_predictions = np.array(future_predictions).reshape(-1, 1)
future_predictions_actual = y_scaler.inverse_transform(future_predictions).flatten()

# -----------------------------
# Display Results
# -----------------------------
print("\n📈 Future Sales Forecast")
print("----------------------------")

for i, value in enumerate(future_predictions_actual, 1):
    print(f"Step {i}: {value:.2f}")

# -----------------------------
# Plot Forecast
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(range(1, FORECAST_STEPS + 1), future_predictions_actual, marker="o")
plt.title("Future Sales Forecast")
plt.xlabel("Future Time Step")
plt.ylabel("Predicted Sales")
plt.grid(True)
plt.tight_layout()
plt.show()
