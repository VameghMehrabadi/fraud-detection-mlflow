import json

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from src.config import FEATURES
from src.data.validate import validate_frame
from src.models.evaluate import score
from src.monitoring.drift import drift_report
from src.serving.app import app


def _frame(n=40, fraud_rate=0.1, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    data = {name: rng.normal(size=n) for name in FEATURES}
    data["amount"] = abs(data["amount"])
    data["distance"] = abs(data["distance"])
    data["hour"] = rng.integers(0, 24, size=n)
    labels = rng.random(n) < fraud_rate
    data["label"] = labels.astype(int)
    if data["label"].sum() == 0:
        data["label"][0] = 1
    return pd.DataFrame(data)


def test_validate_rejects_missing_class():
    frame = _frame()
    frame["label"] = 0
    try:
        validate_frame(frame, "bad")
    except ValueError as exc:
        assert "both classes" in str(exc)
    else:
        raise AssertionError("expected failure")


def test_score_keys():
    frame = _frame(80, seed=1)
    model = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=1)
    model.fit(frame[FEATURES], frame["label"])
    metrics = score(model, frame, 0.5)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


def test_identical_frames_have_no_drift():
    frame = _frame(seed=2)
    report = drift_report(frame, frame)
    assert report["status"] == "passed"
    assert report["max_psi"] == 0.0


def test_predict_endpoint(tmp_path, monkeypatch):
    frame = _frame(60, seed=3)
    model = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=3, class_weight="balanced")
    model.fit(frame[FEATURES], frame["label"])
    model_file = tmp_path / "model.joblib"
    meta_file = tmp_path / "metadata.json"
    joblib.dump(model, model_file)
    meta_file.write_text(json.dumps({"run_id": "test", "threshold": 0.5}), encoding="utf-8")
    monkeypatch.setattr("src.serving.app.model_path", lambda: model_file)
    monkeypatch.setattr("src.serving.app.metadata_path", lambda: meta_file)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = {name: 1.0 for name in FEATURES}
        body["hour"] = 12
        response = client.post("/predict", json=body)
        assert response.status_code == 200
        payload = response.json()
        assert 0 <= payload["fraud_probability"] <= 1
        assert "fraud_predictions_total" in client.get("/metrics").text
