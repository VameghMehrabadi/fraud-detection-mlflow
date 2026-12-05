import hashlib
import json
import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from mlflow.tracking import MlflowClient

from src.config import FEATURES, REGISTERED_MODEL, load_params, metadata_path, model_path, tracking_uri
from src.models.evaluate import score
from src.models.features import FeatureOrder
from src.models.threshold import select_threshold

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("train")


def data_version(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def train() -> dict:
    params = load_params()
    model_params = params["model"]
    target_recall = params["training"]["target_recall"]
    gates = params["metrics"]

    train_df = pd.read_csv("data/processed/train.csv")
    valid_df = pd.read_csv("data/processed/validation.csv")
    test_df = pd.read_csv("data/processed/test.csv")
    version = data_version(
        Path("data/processed/train.csv"),
        Path("data/processed/validation.csv"),
        Path("data/processed/test.csv"),
    )

    pipeline = Pipeline(
        steps=[
            ("features", FeatureOrder(FEATURES)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=model_params["n_estimators"],
                    max_depth=model_params["max_depth"],
                    random_state=model_params["random_state"],
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("fraud_detection")

    with mlflow.start_run() as run:
        pipeline.fit(train_df[FEATURES], train_df["label"])
        valid_probability = pipeline.predict_proba(valid_df[FEATURES])[:, 1]
        operating_point = select_threshold(valid_df["label"], valid_probability, target_recall)
        threshold = operating_point["threshold"]
        metrics = score(pipeline, test_df, threshold)

        mlflow.log_params(model_params)
        mlflow.log_param("target_recall", target_recall)
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("data_version", version)
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_metrics(metrics)
        mlflow.log_metrics({f"validation_{key}": value for key, value in operating_point.items() if isinstance(value, float)})
        mlflow.log_artifact("params.yaml")

        passed = (
            metrics["average_precision"] >= gates["minimum_average_precision"]
            and metrics["recall"] >= gates["minimum_recall"]
        )
        mlflow.set_tag("quality_check", "passed" if passed else "failed")
        if not passed:
            raise ValueError(
                "holdout gate failed: "
                f"average_precision={metrics['average_precision']:.4f} "
                f"recall={metrics['recall']:.4f}"
            )

        bundle = {
            "pipeline": pipeline,
            "threshold": threshold,
            "features": FEATURES,
            "run_id": run.info.run_id,
            "data_version": version,
            "validation": operating_point,
            "metrics": metrics,
        }
        destination = model_path()
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, destination)
        metadata_path().write_text(
            json.dumps({key: value for key, value in bundle.items() if key != "pipeline"}, indent=2),
            encoding="utf-8",
        )
        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=train_df[FEATURES].head(3),
            registered_model_name=REGISTERED_MODEL,
        )
        client = MlflowClient(tracking_uri=tracking_uri())
        client.set_registered_model_alias(REGISTERED_MODEL, "candidate", info.registered_model_version)
        log.info("run=%s threshold=%.4f metrics=%s", run.info.run_id, threshold, metrics)
        return metrics


if __name__ == "__main__":
    train()
