import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import FEATURES, ROOT, load_params

REPORT = ROOT / "reports" / "metrics.json"


def score(model, frame: pd.DataFrame, threshold: float) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    probabilities = model.predict_proba(frame[FEATURES])[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    labels = frame["label"]
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def evaluate(model_file: Path | None = None) -> dict:
    params = load_params()
    model = joblib.load(model_file or ROOT / "models" / "model.joblib")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    metrics = score(model, test, params["training"]["threshold"])
    minimum = params["metrics"]["minimum_f1"]
    metrics["minimum_f1"] = minimum
    metrics["quality_check"] = "passed" if metrics["f1"] >= minimum else "failed"
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    if metrics["quality_check"] == "failed":
        raise SystemExit(f"F1 {metrics['f1']:.4f} is below {minimum}")
    return metrics


if __name__ == "__main__":
    evaluate()
