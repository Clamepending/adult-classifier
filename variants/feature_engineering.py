"""HistGBT + hand-crafted derived features.

Adds five features on top of the raw ones used by gradient_boosted_trees:
- capital_net = capital-gain - capital-loss
- has_capital_gains = (capital-gain > 0)
- hours_bucket = categorical binning of hours-per-week
- is_married = boolean from marital-status
- log_fnlwgt = log1p(fnlwgt)

These are the kind of derived features a human analyst adds first; each encodes a hypothesis
(capital-net matters more than either side alone; marital-status is load-bearing via a single
flag; hours distribution is bimodal around 40 so binning helps). For HistGBT these may be
marginal since the tree can already split on numeric ranges, but interaction and boolean
features sometimes help.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

from adult_classifier.data import CATEGORICAL_COLS, NUMERIC_COLS

MARRIED_STATUSES = {"Married-civ-spouse", "Married-AF-spouse"}


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["capital_net"] = X["capital-gain"].astype(float) - X["capital-loss"].astype(float)
    X["has_capital_gains"] = (X["capital-gain"] > 0).astype(int)
    hpw = X["hours-per-week"].astype(float)
    X["hours_bucket"] = pd.cut(
        hpw,
        bins=[-np.inf, 20, 40, 50, np.inf],
        labels=["<=20", "21-40", "41-50", ">50"],
    ).astype("category")
    X["is_married"] = X["marital-status"].astype(str).isin(MARRIED_STATUSES).astype(int)
    X["log_fnlwgt"] = np.log1p(X["fnlwgt"].astype(float))
    return X


NEW_NUMERIC = ["capital_net", "has_capital_gains", "is_married", "log_fnlwgt"]
NEW_CATEGORICAL = ["hours_bucket"]


def build_pipeline(seed: int = 0) -> Pipeline:
    fe = FunctionTransformer(add_features, validate=False)

    numeric_cols = NUMERIC_COLS + NEW_NUMERIC
    categorical_cols = CATEGORICAL_COLS + NEW_CATEGORICAL

    num = SimpleImputer(strategy="median")
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    pre = ColumnTransformer([
        ("num", num, numeric_cols),
        ("cat", cat, categorical_cols),
    ])
    cat_indices = list(range(len(numeric_cols), len(numeric_cols) + len(categorical_cols)))
    clf = HistGradientBoostingClassifier(
        categorical_features=cat_indices,
        random_state=seed,
    )
    return Pipeline([("fe", fe), ("pre", pre), ("clf", clf)])
