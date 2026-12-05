import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.config import FEATURES
from src.data.validate import validate_frame
from src.models.evaluate import score
from src.models.features import FeatureOrder
from src.models.threshold import select_threshold
from src.models.promote import require_passed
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
    assert "average_precision" in metrics
    assert metrics["recall"] <= 1


def test_promote_rejects_failed_candidate():
    try:
        require_passed({"quality_check": "failed"})
    except ValueError as exc:
        assert "quality check" in str(exc)
    else:
        raise AssertionError("expected failure")
    require_passed({"quality_check": "passed"})


def test_ready_without_production_model(tmp_path, monkeypatch):
    monkeypatch.setattr("src.serving.app.production_path", lambda: tmp_path / "missing.joblib")
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json={name: 1.0 for name in FEATURES} | {"hour": 1}).status_code == 503


def test_identical_frames_have_no_drift():
    frame = _frame(seed=2)
    report = drift_report(frame, frame)
    assert report["status"] == "passed"
    assert report["max_psi"] == 0.0


def test_threshold_keeps_target_recall_and_max_precision():
    labels = [0, 0, 0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.3, 0.85, 0.9, 0.95]
    chosen = select_threshold(labels, probabilities, target_recall=0.5)
    assert chosen["target_met"] is True
    assert chosen["recall"] >= 0.5
    assert chosen["threshold"] == 0.9


def test_pipeline_uses_column_names():
    frame = _frame(50, seed=4)
    pipeline = Pipeline(
        [
            ("features", FeatureOrder(FEATURES)),
            ("model", RandomForestClassifier(n_estimators=5, max_depth=3, random_state=4)),
        ]
    )
    pipeline.fit(frame[FEATURES], frame["label"])
    shuffled = frame[list(reversed(FEATURES))]
    direct = pipeline.predict_proba(frame[FEATURES])[:, 1]
    via_names = pipeline.predict_proba(shuffled)[:, 1]
    assert (direct == via_names).all()


def test_predict_endpoint(tmp_path, monkeypatch):
    frame = _frame(60, seed=3)
    pipeline = Pipeline(
        [
            ("features", FeatureOrder(FEATURES)),
            ("model", RandomForestClassifier(n_estimators=10, max_depth=3, random_state=3, class_weight="balanced")),
        ]
    )
    pipeline.fit(frame[FEATURES], frame["label"])
    model_file = tmp_path / "model.joblib"
    joblib.dump(
        {"pipeline": pipeline, "features": FEATURES, "threshold": 0.5, "run_id": "test", "data_version": "abc"},
        model_file,
    )
    monkeypatch.setattr("src.serving.app.production_path", lambda: model_file)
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
