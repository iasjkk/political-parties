import os
from fastapi import FastAPI
import mlflow.pyfunc
import pandas as pd

# Set MLflow server & S3 credentials
mlflow.set_tracking_uri("http://localhost:5000")
os.environ["AWS_ACCESS_KEY_ID"] = "minio"
os.environ["AWS_SECRET_ACCESS_KEY"] = "minio123"
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"

app = FastAPI()

# Load the registered model
MODEL_URI = "models:/iris_rf_model/1"  # version 1
model = mlflow.pyfunc.load_model(MODEL_URI)

@app.get("/")
def root():
    return {"message": "API is running"}

@app.post("/predict")
def predict(features: list[float]):
    df = pd.DataFrame([features])
    pred = model.predict(df)
    return {"prediction": int(pred[0])}
