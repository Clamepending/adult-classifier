"""Stacking ensemble: RandomForest + HistGBT base learners, LogisticRegression meta-learner.

Tests whether combining the two tree-model flavors (bagging vs boosting) yields a small
but real gain over rank-1 HistGBT alone. Model-diversification showed RF trails HistGBT
by 0.0105 beyond-noise, but the inductive biases differ enough (bootstrap + feature
sub-sampling vs sequential residual-fitting) that stacked out-of-fold predictions could
capture complementary signal.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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

    histgbt = HistGradientBoostingClassifier(
        categorical_features=cat_indices,
        random_state=seed,
    )
    rf = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=seed,
    )
    meta = LogisticRegression(max_iter=1000, solver="lbfgs")

    stack = StackingClassifier(
        estimators=[("histgbt", histgbt), ("rf", rf)],
        final_estimator=meta,
        stack_method="predict_proba",
        cv=5,
        n_jobs=1,
        passthrough=False,
    )
    return Pipeline([("pre", pre), ("clf", stack)])
