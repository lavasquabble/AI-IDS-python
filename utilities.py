# utils.py
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")


def load_datasets():
    train_path = DATA_DIR / "KDDTrain.csv"
    test_path = DATA_DIR / "KDDTest.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Convert to binary: normal = 0, others = 1
    train_df["binary_label"] = (train_df["attack_type"] != "normal").astype(int)
    test_df["binary_label"] = (test_df["attack_type"] != "normal").astype(int)

    return train_df, test_df
