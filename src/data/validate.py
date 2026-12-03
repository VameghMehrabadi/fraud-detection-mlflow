"""Schema and quality checks for raw and processed transaction tables."""

import json
from pathlib import Path

import pandas as pd

from src.config import FEATURES, ROOT

REQUIRED = FEATURES + ["label"]


def validate_frame(df: pd.DataFrame, name: str) -> dict:
    missing_cols = [col for col in REQUIRED if col not in df.columns]
    if missing_cols:
        raise ValueError(f"{name} missing columns: {missing_cols}")

    nulls = int(df[REQUIRED].isna().sum().sum())
    if nulls:
        raise ValueError(f"{name} has {nulls} null values")

    labels = set(df["label"].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{name} label must be 0 or 1, got {labels}")

    if df["label"].nunique() < 2:
        raise ValueError(f"{name} must contain both classes")

    fraud_rate = float(df["label"].mean())
    report = {
        "name": name,
        "rows": int(len(df)),
        "fraud_rate": fraud_rate,
        "nulls": nulls,
        "status": "passed",
    }
    if not 0 < fraud_rate < 0.5:
        raise ValueError(f"{name} fraud rate {fraud_rate:.4f} is outside (0, 0.5)")
    return report


def validate_files() -> None:
    reports = []
    raw = ROOT / "data" / "raw" / "transaction.csv"
    if raw.exists():
        reports.append(validate_frame(pd.read_csv(raw), "raw"))

    for split in ("train", "validation", "test"):
        path = ROOT / "data" / "processed" / f"{split}.csv"
        if path.exists():
            reports.append(validate_frame(pd.read_csv(path), split))

    if not reports:
        raise FileNotFoundError("No datasets found to validate")

    out = ROOT / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_quality.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    validate_files()
