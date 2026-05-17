import numpy as np
import pandas as pd
import os

def create_sequences(df, target_col="Sales", seq_len=12):
    # ❗ Drop Date column (LSTM cannot use strings)
    if "Date" in df.columns:
        df = df.drop(columns=["Date"])

    X, y = [], []

    feature_cols = df.drop(columns=[target_col]).columns

    for i in range(len(df) - seq_len):
        X.append(df.iloc[i:i+seq_len][feature_cols].values)
        y.append(df.iloc[i+seq_len][target_col])

    return np.array(X), np.array(y)


# -----------------------------
# Load processed data
# -----------------------------
df = pd.read_csv("data/walmart_sales_processed.csv")

X, y = create_sequences(df)

print("X shape:", X.shape)
print("y shape:", y.shape)

# -----------------------------
# Save sequences
# -----------------------------
os.makedirs("data", exist_ok=True)
np.save("data/X.npy", X)
np.save("data/y.npy", y)

print("✅ Sequences saved: data/X.npy and data/y.npy")
