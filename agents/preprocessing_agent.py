import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# -----------------------------
# Configuration
# -----------------------------
DATA_PATH = "data/walmart_sales_processed.csv"
SEQUENCE_LENGTH = 12
TEST_SIZE = 0.2
TARGET_COLUMN = "Sales"

# -----------------------------
# Create folders
# -----------------------------
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# -----------------------------
# Load Dataset
# -----------------------------
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print("Columns in dataset:")
print(df.columns.tolist())

# Sort by date if exists
if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

print("Dataset shape:", df.shape)

# -----------------------------
# Feature Selection
# -----------------------------
features = [col for col in df.columns if col not in [TARGET_COLUMN, "Date"]]

X = df[features].values
y = df[TARGET_COLUMN].values.reshape(-1, 1)

print("Feature columns:", features)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")


# -----------------------------
# Create Sequences Function
# -----------------------------
def create_sequences(X, y, seq_length):
    Xs, ys = [], []
    for i in range(len(X) - seq_length):
        Xs.append(X[i:i + seq_length])
        ys.append(y[i + seq_length])
    return np.array(Xs), np.array(ys)

# Create sequences BEFORE scaling
X_seq, y_seq = create_sequences(X, y, SEQUENCE_LENGTH)

print("Sequence shape:", X_seq.shape)

# -----------------------------
# Train/Test Split (Time Series)
# -----------------------------
split_index = int(len(X_seq) * (1 - TEST_SIZE))

X_train = X_seq[:split_index]
X_test = X_seq[split_index:]

y_train = y_seq[:split_index]
y_test = y_seq[split_index:]

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# -----------------------------
# Scaling (NO DATA LEAKAGE)
# -----------------------------
print("Scaling data...")

x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()

# Reshape 3D -> 2D for scaling
X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
X_test_reshaped = X_test.reshape(-1, X_test.shape[-1])

# Fit only on training data
X_train_scaled = x_scaler.fit_transform(X_train_reshaped)
X_test_scaled = x_scaler.transform(X_test_reshaped)

# Reshape back to 3D
X_train = X_train_scaled.reshape(X_train.shape)
X_test = X_test_scaled.reshape(X_test.shape)

# Scale targets
y_train = y_scaler.fit_transform(y_train)
y_test = y_scaler.transform(y_test)

# Save scalers
joblib.dump(x_scaler, "models/x_scaler.save")
joblib.dump(y_scaler, "models/y_scaler.save")

print("Scalers saved.")

# -----------------------------
# Save Processed Data
# -----------------------------
np.save("data/X_train.npy", X_train)
np.save("data/X_test.npy", X_test)
np.save("data/y_train.npy", y_train)
np.save("data/y_test.npy", y_test)

print("Processed data saved successfully.")
print("Preprocessing complete.")
from sklearn.preprocessing import MinMaxScaler

feature_scaler = MinMaxScaler()
X_scaled = feature_scaler.fit_transform(X_features)

y_scaler = MinMaxScaler()
y_scaled = y_scaler.fit_transform(y.reshape(-1,1))
