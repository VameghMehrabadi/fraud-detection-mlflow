from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

from src.config import FEATURES, load_params


def generate_data():
    params = load_params()["data"]
    fraud_weight = params["fraud_weight"]
    features, labels = make_classification(
        n_samples=params["n_samples"],
        n_features=len(FEATURES),
        n_informative=6,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        weights=[1 - fraud_weight, fraud_weight],
        flip_y=0.01,
        random_state=params["random_state"],
    )

    frame = pd.DataFrame(features, columns=FEATURES)
    frame["amount"] = abs(frame["amount"]) * 100
    frame["distance"] = abs(frame["distance"]) * 100
    frame["hour"] = (abs(frame["hour"]) * 12).astype(int) % 24
    frame["label"] = labels

    output = Path("data/raw")
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "transaction.csv", index=False)
    print(f"Dataset created: {len(frame)} rows")
    print(frame["label"].value_counts())


if __name__ == "__main__":
    generate_data()
