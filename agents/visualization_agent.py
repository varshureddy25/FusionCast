import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_absolute_error

# -----------------------------
# Load Test Data
# -----------------------------
print("Loading test data...")

X_test = np.load("data/X_test.npy")
y_test = np.load("data/y_test.npy")

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# Ensure correct dtype
X_test = X_test.astype("float32")
y_test = y_test.astype("float32")

# -----------------------------
# Load Trained Model
# -----------------------------
print("Loading trained model...")

model = tf.keras.models.load_model(
    "models/sales_forecast_lstm.h5",
    compile=False
)

print("✅ Model loaded successfully")

# -----------------------------
# Make Predictions (scaled)
# -----------------------------
print("Making predictions...")

y_pred = model.predict(X_test)
print("Scaled prediction sample:", y_pred[:5])

# -----------------------------
# Inverse Scale
# -----------------------------
print("Inverse scaling predictions...")

y_pred = y_pred.flatten()
y_test = y_test.flatten()


# -----------------------------
# Evaluation
# -----------------------------
mae = mean_absolute_error(y_test, y_pred)
print(f"📊 Test MAE: {mae:.2f}")

# -----------------------------
# Visualization
# -----------------------------
plt.figure(figsize=(12, 6))

plt.plot(y_test[:200], label="Actual", linewidth=2)
plt.plot(y_pred[:200], label="Predicted", linestyle="--")

plt.title("Actual vs Predicted Sales (Sample)")
plt.xlabel("Time Steps")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()
