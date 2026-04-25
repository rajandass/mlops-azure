import os
from dotenv import load_dotenv

load_dotenv()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME")
MODEL_NAME = os.getenv("MODEL_NAME")
MODEL_ACCURACY_THRESHOLD = float(os.getenv("MODEL_ACCURACY_THRESHOLD", 0.9))
