import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os

# -----------------------------
# Load Processed Data
# -----------------------------
print("Loading training data...")

X_train = np.load("data/X_train.npy")
y_train = np.load("data/y_train.npy")

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# -----------------------------
# Build LSTM Model
# -----------------------------
# -----------------------------
# Build Stronger LSTM Model
# -----------------------------
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.2),
    LSTM(64),
    Dropout(0.2),
    Dense(64, activation="relu"),
    Dense(1)
])


model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# -----------------------------
# Callbacks
# -----------------------------
os.makedirs("models", exist_ok=True)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/sales_forecast_lstm.h5",
    save_best_only=True,
    monitor="val_loss"
)

# -----------------------------
# Train Model
# -----------------------------
print("Training model...")

history = model.fit(
    X_train,
    y_train,
    epochs=80,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

print("Training complete.")
print("Model saved to models/sales_forecast_lstm.h5")
