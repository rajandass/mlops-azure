from mlflow.tracking import MlflowClient
from src.config import MODEL_NAME

client = MlflowClient()

# Get all model versions
versions = client.search_model_versions(f"name='{MODEL_NAME}'")

# Extract latest version
latest_version = max([int(v.version) for v in versions])

# MLflow expects string version
latest_version_str = str(latest_version)

# Set alias
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=latest_version_str
)

print(f"Model {MODEL_NAME} version {latest_version} promoted to champion.")