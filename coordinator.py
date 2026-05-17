from agents.data_agent import load_data
from agents.train_agent import train_model, save_model
from agents.eval_agent import evaluate
from sklearn.model_selection import train_test_split
from agents.preprocessing_agent import preprocess_walmart_data

df = preprocess_walmart_data("data/walmart_sales.csv")
print(df.head())

def run_pipeline():
    df = load_data("data/walmart_sales.csv")

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y)

    model = train_model(X_train, y_train)
    save_model(model)

    mse = evaluate(model, X_test, y_test)
    print("Model MSE:", mse)

if __name__ == "__main__":
    run_pipeline()
