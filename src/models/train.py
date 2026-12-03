import json
import logging

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import FEATURES, load_params, metadata_path, model_path, tracking_uri
from src.models.evaluate import score

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("train")


def train() -> dict:
    params = load_params()
    model_params = params["model"]
    threshold = params["training"]["threshold"]
    minimum_f1 = params["metrics"]["minimum_f1"]

    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    model = RandomForestClassifier(
        n_estimators=model_params["n_estimators"],
        max_depth=model_params["max_depth"],
        random_state=model_params["random_state"],
        class_weight="balanced",
        n_jobs=-1,
    )

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("fraud_detection")

    with mlflow.start_run() as run:
        model.fit(train_df[FEATURES], train_df["label"])
        metrics = score(model, test_df, threshold)

        mlflow.log_params(model_params)
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_metrics(metrics)
        mlflow.log_artifact("params.yaml")

        passed = metrics["f1"] >= minimum_f1
        mlflow.set_tag("quality_check", "passed" if passed else "failed")

        if not passed:
            raise ValueError(
                f"F1 {metrics['f1']:.4f} is below the required minimum {minimum_f1}"
            )

        destination = model_path()
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, destination)

        metadata = {
            "run_id": run.info.run_id,
            "features": FEATURES,
            "threshold": threshold,
            "metrics": metrics,
        }
        metadata_path().write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=train_df[FEATURES].head(3),
            registered_model_name="fraud_detector",
        )
        log.info("run=%s metrics=%s", run.info.run_id, metrics)
        return metrics


if __name__ == "__main__":
    train()
