import numpy as np

if __name__ == "__main__":
    X = np.load("data/X.npy", allow_pickle=True)
    y = np.load("data/y.npy", allow_pickle=True)

    split = int(0.8 * len(X))

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    np.save("data/X_train.npy", X_train)
    np.save("data/X_test.npy", X_test)
    np.save("data/y_train.npy", y_train)
    np.save("data/y_test.npy", y_test)

    print("Train samples:", X_train.shape)
    print("Test samples:", X_test.shape)
print("X shape:", X.shape)
print("y shape:", y.shape)

np.save("data/X.npy", X)
np.save("data/y.npy", y)
