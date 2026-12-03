"""Population stability index between a reference split and a new batch."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURES, ROOT


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    expected_hist, _ = np.histogram(expected, bins=edges)
    actual_hist, _ = np.histogram(actual, bins=edges)
    expected_pct = np.clip(expected_hist / max(expected_hist.sum(), 1), 1e-6, None)
    actual_pct = np.clip(actual_hist / max(actual_hist.sum(), 1), 1e-6, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.2) -> dict:
    scores = {feature: _psi(reference[feature].to_numpy(), current[feature].to_numpy()) for feature in FEATURES}
    max_psi = max(scores.values()) if scores else 0.0
    return {
        "psi": scores,
        "max_psi": max_psi,
        "threshold": threshold,
        "status": "failed" if max_psi >= threshold else "passed",
    }


def main() -> None:
    reference = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    current = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    report = drift_report(reference, current)
    out = ROOT / "reports" / "drift.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"max_psi": report["max_psi"], "status": report["status"]}, indent=2))
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
