"""HistGradientBoosting on raw features with native categorical support.

No tuning — sklearn defaults. Establishes the tree-model ceiling before we add engineering or tuning on top.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from adult_classifier.data import CATEGORICAL_COLS, NUMERIC_COLS


def build_pipeline(seed: int = 0) -> Pipeline:
    num = SimpleImputer(strategy="median")
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    pre = ColumnTransformer([
        ("num", num, NUMERIC_COLS),
        ("cat", cat, CATEGORICAL_COLS),
    ])
    cat_indices = list(range(len(NUMERIC_COLS), len(NUMERIC_COLS) + len(CATEGORICAL_COLS)))
    clf = HistGradientBoostingClassifier(
        categorical_features=cat_indices,
        random_state=seed,
    )
    return Pipeline([("pre", pre), ("clf", clf)])
