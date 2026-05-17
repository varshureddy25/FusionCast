import numpy as np
import tensorflow as tf

# -----------------------------
# Load trained model
# -----------------------------
model = tf.keras.models.load_model(
    "models/sales_forecast_lstm.h5",
    compile=False
)

print("✅ Model loaded")

# -----------------------------
# Load full dataset sequences
# -----------------------------
X = np.load("data/X.npy", allow_pickle=True).astype("float32")

print("Loaded sequence data:", X.shape)

# -----------------------------
# Select last available sequence
# -----------------------------
last_sequence = X[-1]        # shape: (timesteps, features)
last_sequence = np.expand_dims(last_sequence, axis=0)

print("Using last sequence for prediction")
print("Input shape:", last_sequence.shape)

# -----------------------------
# Predict future demand
# -----------------------------
prediction = model.predict(last_sequence)
predicted_sales = prediction[0][0]

print("\n📈 Future Demand Prediction")
print("----------------------------")
print(f"Predicted Sales (Next Time Step): {predicted_sales:.2f}")
