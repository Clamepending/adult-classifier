"""UCI Adult loader with deterministic train/val split."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

NUMERIC_COLS = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL_COLS = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]


def load_adult(seed: int = 0, val_size: float = 0.2):
    """Return (X_train, X_val, y_train, y_val) as pandas frames / numpy arrays.

    Missing values arrive as pandas NaN in categorical columns. y is {0, 1} with 1 = '>50K'.
    Split is stratified on y with the given seed.
    """
    bunch = fetch_openml("adult", version=2, as_frame=True)
    X = bunch.data
    y = (bunch.target == ">50K").astype(int).to_numpy()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=seed, stratify=y,
    )
    return X_train, X_val, y_train, y_val
