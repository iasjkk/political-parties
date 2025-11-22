from fastapi import FastAPI
import mlflow.pyfunc
import pandas as pd

app = FastAPI(title="Tweet Classifier API")

# Load model from MLflow Model Registry
MODEL_URI = "models:/tweet_classifier/Production"
model = mlflow.pyfunc.load_model(MODEL_URI)


@app.post("/predict")
def predict(tweets: list[str]):
    """
    Input: JSON list of tweet texts
    Output: predicted class labels
    """
    df = pd.DataFrame({"tweet": tweets})
    preds = model.predict(df)
    return {"prediction": preds.tolist()}
