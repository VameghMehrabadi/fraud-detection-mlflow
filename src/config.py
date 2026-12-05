from pathlib import Path
import os

import yaml

ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = ROOT / "params.yaml"

FEATURES = [
    "amount",
    "distance",
    "hour",
    "frequency",
    "account_age",
    "merchant_risk",
    "device_score",
    "location_score",
    "velocity",
    "previous_frauds",
]


def load_params(path: Path | None = None) -> dict:
    with open(path or PARAMS_PATH, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


REGISTERED_MODEL = "fraud_detector"


def model_path() -> Path:
    return ROOT / "models" / "model.joblib"


def production_path() -> Path:
    return ROOT / "models" / "production.joblib"


def metadata_path() -> Path:
    return ROOT / "models" / "metadata.json"
