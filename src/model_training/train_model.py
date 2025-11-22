import os
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://localhost:5000")
os.environ["MLFLOW_ARTIFACT_ROOT"] = r"D:\assignment\political-parties\mlruns"
mlflow.set_experiment("tweet_classifier")

# your other imports
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from src.text_loader.loader import DataLoader

class ModelTrainer:
    def __init__(self, data_path="data/Tweets.csv", model_dir="models"):
        self.data_path = data_path
        self.model_dir = model_dir
        self.loader = DataLoader(filepath=self.data_path)
        self.model = None
        self.X = None
        self.y = None

    def load_and_preprocess(self):
        print("[INFO] Loading and preprocessing data...")
        data = self.loader.load_data()
        self.loader.data = data
        self.X = self.loader.preprocess_tweets()
        self.y = self.loader.preprocess_parties()

    def split_data(self, test_size=0.2):
        print("[INFO] Splitting data...")
        return train_test_split(self.X, self.y, test_size=test_size, random_state=42)

    def train_model(self, X_train, y_train):
        print("[INFO] Training XGBoost model...")
        self.model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6
        )
        self.model.fit(X_train, y_train)

    def evaluate(self, X_test, y_test):
        print("[INFO] Evaluating model...")
        preds = self.model.predict(X_test)
        print("\nClassification Report:")
        print(classification_report(y_test, preds))
        accuracy = accuracy_score(y_test, preds)
        print("Accuracy:", accuracy)
        return accuracy

    def save_artifacts(self):
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(self.model, os.path.join(self.model_dir, "xgb_model.pkl"))
        joblib.dump(self.loader.vectorizer, os.path.join(self.model_dir, "tfidf_vectorizer.pkl"))
        joblib.dump(self.loader.encoder, os.path.join(self.model_dir, "label_encoder.pkl"))
        print(f"[INFO] Artifacts saved in '{self.model_dir}/'")

    def log_to_mlflow(self):
        # Wrap model + vectorizer in MLflow PyFunc
        class TweetClassifierWrapper(mlflow.pyfunc.PythonModel):
            def __init__(self, model, vectorizer):
                self.model = model
                self.vectorizer = vectorizer

            def predict(self, context, model_input):
                X = self.vectorizer.transform(model_input['tweet'])
                return self.model.predict(X)

        mlflow.set_tracking_uri("http://localhost:5000")
        mlflow.set_experiment("tweet_classifier")

        with mlflow.start_run() as run:
            wrapped_model = TweetClassifierWrapper(self.model, self.loader.vectorizer)
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=wrapped_model
            )

            mlflow.register_model(
                model_uri=f"runs:/{run.info.run_id}/model",
                name="tweet_classifier"
            )
            print(f"[INFO] Model registered in MLflow: run ID {run.info.run_id}")

    def run(self):
        self.load_and_preprocess()
        X_train, X_test, y_train, y_test = self.split_data()
        self.train_model(X_train, y_train)
        self.evaluate(X_test, y_test)
        self.save_artifacts()
        self.log_to_mlflow()


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run()
