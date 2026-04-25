import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from mlflow.tracking import MlflowClient
from src.config import (MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, MODEL_NAME,MODEL_ACCURACY_THRESHOLD)
from src.utils import get_dataset_hash

# Set the MLflow tracking URI and experiment name
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

# Load the Iris dataset
X, y = load_iris(return_X_y=True)
dataset_hash = get_dataset_hash(X, y)
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

client = MlflowClient()

with mlflow.start_run() as run:
    # Train a logistic regression model
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    # Make predictions and evaluate the model
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    # Log parameters and metrics

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("dataset_hash", dataset_hash)
    mlflow.log_metric("accuracy", accuracy)

    # Register the model with MLflow
    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name=MODEL_NAME
        )

    print(f"Run ID: {run.info.run_id}")
    print(f"Accuracy: {accuracy}")

     # VALIDATION + AUTO PROMOTION
    if accuracy >= MODEL_ACCURACY_THRESHOLD:
        # Get versions
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        latest_version = max([int(v.version) for v in versions])

        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="champion",
            version=str(latest_version)
        )

        print(f" Promoted version {latest_version} to champion")

    else:
        print(f"Model not promoted (accuracy below threshold)")
