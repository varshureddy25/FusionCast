import pickle

def load_model(path="model/model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

def predict(model, input_data):
    return model.predict(input_data)
