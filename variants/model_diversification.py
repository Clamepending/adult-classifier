"""RandomForestClassifier on the same raw features as rank-1 HistGBT.

Tests whether a bagged-tree ensemble with different inductive bias (bootstrap + feature
sub-sampling, no sequential boosting) reaches or beats the boosted-tree ceiling on Adult.
Uses ordinal-encoded categoricals (RF doesn't have native categorical handling). n_estimators
large enough that it's a fair comparison, not a throwaway.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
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
    clf = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=seed,
    )
    return Pipeline([("pre", pre), ("clf", clf)])
