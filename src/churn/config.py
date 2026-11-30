"""Configuração central: caminhos, seed e constantes do projeto."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"

RAW_DATA_PATH = ROOT_DIR / os.getenv("CHURN_RAW_DATA_PATH", "data/raw/Telco-Customer-Churn.csv")
PROCESSED_DATA_PATH = ROOT_DIR / os.getenv(
    "CHURN_PROCESSED_DATA_PATH", "data/processed/telco_churn_clean.csv"
)

SEED = int(os.getenv("CHURN_SEED", "42"))
MODEL_PATH = ROOT_DIR / os.getenv("CHURN_MODEL_PATH", "models/model.joblib")
MODEL_METADATA_PATH = MODEL_PATH.with_name("metadata.json")
FAIRNESS_REPORT_PATH = MODEL_PATH.with_name("fairness_report.json")
REFERENCE_PROFILE_PATH = MODEL_PATH.with_name("reference_profile.json")
PREDICTION_STORE_PATH = Path(
    os.getenv("CHURN_PREDICTION_STORE_PATH", str(ROOT_DIR / "data" / "predictions.db"))
)
DEFAULT_THRESHOLD = 0.5
LOG_LEVEL = os.getenv("CHURN_LOG_LEVEL", "INFO").upper()

TARGET = "Churn"
ID_COLUMN = "customerID"

# Split e validação
TEST_SIZE = 0.2
CV_FOLDS = 5

# MLflow: banco SQLite e artefatos na raiz do projeto (ou volume Docker via env)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT_DIR / 'mlflow.db'}")
MLFLOW_ARTIFACTS_DIR = Path(os.getenv("MLFLOW_ARTIFACTS_DIR", str(ROOT_DIR / "mlruns")))
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "churn-telco")


def set_seed(seed: int = SEED) -> None:
    """Fixa as seeds de random e numpy para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
