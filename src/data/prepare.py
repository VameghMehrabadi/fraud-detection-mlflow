from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_params


def prepare_data():
    params = load_params()
    frame = pd.read_csv("data/raw/transaction.csv").dropna()
    training = params["training"]
    train_valid, test = train_test_split(
        frame,
        test_size=training["test_size"],
        random_state=params["data"]["random_state"],
        stratify=frame["label"],
    )
    train, valid = train_test_split(
        train_valid,
        test_size=training["validation_size"],
        random_state=params["data"]["random_state"],
        stratify=train_valid["label"],
    )
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    train.to_csv("data/processed/train.csv", index=False)
    valid.to_csv("data/processed/validation.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print(f"train={len(train)} validation={len(valid)} test={len(test)}")


if __name__ == "__main__":
    prepare_data()
