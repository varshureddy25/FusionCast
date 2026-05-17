from sklearn.linear_model import LinearRegression
import pickle

def train_model(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model

def save_model(model, path="model/model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(model, f)
