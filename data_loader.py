from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "data" / "winequality-red.csv"


@dataclass(frozen=True)
class WineData:

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    n_total: int
    n_duplicates_removed: int


def load_wine_data(
    csv_path: str | Path = DEFAULT_CSV_PATH,
    threshold: int = 6,
    test_size: float = 0.2,
    random_state: int = 42,
    deduplicate: bool = True,
) -> WineData:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, sep=";").dropna()
    if "quality" not in df.columns:
        raise ValueError("Missing 'quality' column in dataset.")

    n_before = len(df)
    if deduplicate:
        df = df.drop_duplicates()
    df = df.reset_index(drop=True)
    n_duplicates_removed = n_before - len(df)

    feature_names = [col for col in df.columns if col != "quality"]
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = (df["quality"].to_numpy(dtype=np.int64) >= threshold).astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return WineData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        n_total=len(df),
        n_duplicates_removed=n_duplicates_removed,
    )
