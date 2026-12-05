# Fraud Detection

Production-style MLOps project for a binary fraud classifier. The dataset is synthetic. The workflow covers reproducible data preparation, experiment tracking, a model quality gate, drift checks, and an HTTP scoring service.

## Pipeline

Stages are declared in `dvc.yaml` and configured in `params.yaml`.

| Stage | Responsibility | Output |
| --- | --- | --- |
| `generate` | Build a labeled transaction table | `data/raw/transaction.csv` |
| `prepare` | Stratified train, validation, and test split | `data/processed/train.csv`, `data/processed/validation.csv`, `data/processed/test.csv` |
| `validate` | Check schema, nulls, and class balance | `reports/data_quality.json` |
| `train` | Fit a feature-ordered pipeline, choose the validation threshold, and log the run | `models/model.joblib`, `models/metadata.json` |
| `evaluate` | Score the holdout set and enforce average precision and recall | `reports/metrics.json` |
| `drift` | Compare feature distributions with PSI | `reports/drift.json` |

Training is logged to MLflow under the experiment `fraud_detection`. The saved artifact is one bundle: a scikit-learn pipeline (column order plus the classifier), the decision threshold, feature names, the MLflow run id, and a hash of the three processed splits. The threshold is chosen on the validation split as the highest precision that still reaches `training.target_recall`. A run is registered as `fraud_detector` with the alias `candidate` only when holdout average precision and recall meet `metrics.minimum_average_precision` and `metrics.minimum_recall`. `python -m src.models.promote` checks that tag and moves the alias `production` to the same version, copying the bundle to `models/production.joblib`. The drift stage fails when the largest feature PSI reaches `monitoring.psi_threshold`.

## Requirements

- Python 3.11
- Dependencies in `requirements.txt`

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Unix, activate with `source .venv/bin/activate`.

## Reproduce

```bash
dvc repro
pytest -q
```

The same stages can be run directly:

```bash
python -m src.data.generate
python -m src.data.prepare
python -m src.data.validate
python -m src.models.train
python -m src.models.evaluate
python -m src.monitoring.drift
```

`MLFLOW_TRACKING_URI` defaults to `sqlite:///mlflow.db`. To use the tracking server:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

```bash
set MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

## Scoring service

The API loads `models/production.joblib`. Until a candidate is promoted, `/ready` and `/predict` return 503.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Process liveness |
| `GET` | `/ready` | Model is loaded |
| `POST` | `/predict` | Fraud probability for one transaction |
| `GET` | `/metrics` | Prometheus counters and latency |

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

`FRAUD_THRESHOLD` overrides the decision threshold stored in the model metadata.

Docker Compose starts MLflow on port 5000 and the API on port 8000:

```bash
docker compose up --build
```

## Continuous integration

`.github/workflows/ci.yml` installs dependencies and runs `pytest` on pushes and pull requests.

## Repository layout

```text
src/data          dataset generation, split, and validation
src/models        training and holdout evaluation
src/monitoring    population stability index
src/serving       FastAPI application
models            trained artifact and run metadata
reports           quality, metric, and drift reports
```
