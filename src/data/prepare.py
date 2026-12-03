from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_params


def prepare_data():
    params = load_params()
    frame = pd.read_csv("data/raw/transaction.csv").dropna()
    train, test = train_test_split(
        frame,
        test_size=params["training"]["test_size"],
        random_state=params["data"]["random_state"],
        stratify=frame["label"],
    )
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print(f"train={len(train)} test={len(test)}")


if __name__ == "__main__":
    prepare_data()
