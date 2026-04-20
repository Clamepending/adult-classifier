"""Baseline: logistic regression on one-hot-encoded categoricals + scaled numerics.

No feature engineering, no tuning. Handles missing categorical values via an 'MISSING' token.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from adult_classifier.data import CATEGORICAL_COLS, NUMERIC_COLS


def build_pipeline(seed: int = 0) -> Pipeline:
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    pre = ColumnTransformer([
        ("num", num, NUMERIC_COLS),
        ("cat", cat, CATEGORICAL_COLS),
    ])
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])
