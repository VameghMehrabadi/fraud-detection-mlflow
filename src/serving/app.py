import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from starlette.responses import Response

from src.config import production_path

PREDICTIONS = Counter("fraud_predictions_total", "Scored transactions", ["decision"])
LATENCY = Histogram("fraud_predict_seconds", "Prediction latency")


class Transaction(BaseModel):
    amount: float = Field(ge=0)
    distance: float = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    frequency: float
    account_age: float
    merchant_risk: float
    device_score: float
    location_score: float
    velocity: float
    previous_frauds: float


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    run_id: str | None = None
    data_version: str | None = None


STATE: dict = {}


def load_artifacts() -> None:
    path = production_path()
    if not path.exists():
        STATE.clear()
        return
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise RuntimeError("production.joblib must be a training bundle")
    STATE["model"] = bundle["pipeline"]
    STATE["features"] = list(bundle["features"])
    stored_threshold = bundle["threshold"]
    STATE["threshold"] = float(os.getenv("FRAUD_THRESHOLD", stored_threshold))
    STATE["run_id"] = bundle.get("run_id")
    STATE["data_version"] = bundle.get("data_version")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(title="Fraud detector", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if "model" not in STATE:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready", "run_id": STATE.get("run_id")}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type="text/plain; version=0.0.4")


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction):
    if "model" not in STATE:
        raise HTTPException(status_code=503, detail="model not loaded")
    columns = STATE["features"]
    frame = pd.DataFrame([{name: getattr(transaction, name) for name in columns}])
    with LATENCY.time():
        probability = float(STATE["model"].predict_proba(frame)[0, 1])
    is_fraud = probability >= STATE["threshold"]
    PREDICTIONS.labels(decision="fraud" if is_fraud else "legit").inc()
    return Prediction(
        fraud_probability=probability,
        is_fraud=is_fraud,
        threshold=STATE["threshold"],
        run_id=STATE.get("run_id"),
        data_version=STATE.get("data_version"),
    )
