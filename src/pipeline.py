import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from src.config import (MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, MODEL_NAME,MODEL_ACCURACY_THRESHOLD)
from src.utils import get_dataset_hash  
from src.logger import get_logger
from src.config_loader import load_config

logger = get_logger()

# Step 1: Load Data

def load_data():
    logger.info("🔹 Loading dataset")
    X, y = load_iris(return_X_y=True)
    logger.info(f"Dataset loaded with shape: {X.shape}")
    return X, y

# Step 2: Train Model

def train_model(X_train, y_train, config):
    logger.info("🔹 Training model")
    max_iter = config["model"]["max_iter"]
    model = LogisticRegression(max_iter=max_iter)
    model.fit(X_train, y_train)
    logger.info("🔹 Model training completed")
    return model
# Step 3: Evaluate Model

def evaluate_model(model, X_test, y_test):
    logger.info("🔹 Evaluating model")
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    logger.info(f"Model accuracy: {accuracy}")
    return accuracy

# Step 4:  Validate Model

def validate_model(accuracy, config):
    threshold = config["validation"]["accuracy_threshold"]
    logger.info("🔹 Validating model")

    if accuracy >= threshold:
        logger.info("✅ Model passed validation")
        return True
    else:
        logger.info("❌ Model failed validation")
        return False

# Step 5: Promote Model

def promote_model(client):
    logger.info("🔹 Promoting model")
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    latest_version = max([int(v.version) for v in versions])

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=str(latest_version)
    )

    print(f" Promoted version {latest_version} to champion")

# Main Pipeline

def run_pipeline(config_path="configs/pipeline.yaml"):
    print("DEBUG: run_pipeline started")
    logger.info("🚀 Starting pipeline")

    config = load_config(config_path)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    client = MlflowClient()

    X, y = load_data()
    dataset_hash = get_dataset_hash(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["data"]["test_size"],
          random_state=config["data"]["random_state"])

    with mlflow.start_run() as run:
        model = train_model(X_train, y_train, config)
        accuracy = evaluate_model(model, X_test, y_test)

        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("dataset_hash", dataset_hash)
        mlflow.log_metric("accuracy", accuracy)

        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name=MODEL_NAME
            )

        print(f"Run ID: {run.info.run_id}")
        print(f"Accuracy: {accuracy}")

        if validate_model(accuracy, config):
            promote_model(client)
        else:
            print(f"Model not promoted (accuracy below threshold)")

    logger.info("🏁 Pipeline completed")