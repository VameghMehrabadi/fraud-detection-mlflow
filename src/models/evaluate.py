import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FEATURES, ROOT, load_params

REPORT = ROOT / "reports" / "metrics.json"


def score(model, frame: pd.DataFrame, threshold: float) -> dict:
    probabilities = model.predict_proba(frame[FEATURES])[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    labels = frame["label"]
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
    }


def load_bundle(path: Path) -> dict:
    artifact = joblib.load(path)
    if isinstance(artifact, dict) and "pipeline" in artifact:
        return artifact
    raise ValueError(f"{path} is not a training bundle")


def evaluate(model_file: Path | None = None) -> dict:
    params = load_params()
    bundle = load_bundle(model_file or ROOT / "models" / "model.joblib")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    metrics = score(bundle["pipeline"], test, bundle["threshold"])
    gates = params["metrics"]
    passed = (
        metrics["average_precision"] >= gates["minimum_average_precision"]
        and metrics["recall"] >= gates["minimum_recall"]
    )
    metrics["threshold"] = bundle["threshold"]
    metrics["minimum_average_precision"] = gates["minimum_average_precision"]
    metrics["minimum_recall"] = gates["minimum_recall"]
    metrics["quality_check"] = "passed" if passed else "failed"
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    if not passed:
        raise SystemExit(
            "holdout gate failed: "
            f"average_precision={metrics['average_precision']:.4f} "
            f"recall={metrics['recall']:.4f}"
        )
    return metrics


if __name__ == "__main__":
    evaluate()
