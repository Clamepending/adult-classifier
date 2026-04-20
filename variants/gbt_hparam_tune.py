"""HistGBT with per-seed hyperparameter tuning via RandomizedSearchCV.

Search space covers learning_rate, max_leaf_nodes, min_samples_leaf, l2_regularization.
Inner 3-fold CV on train picks best config; outer eval reports val AUC on the held-out
split (same split as rank-1 at this seed).
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from adult_classifier.data import CATEGORICAL_COLS, NUMERIC_COLS

PARAM_DIST = {
    "clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
    "clf__max_leaf_nodes": [15, 31, 63, 127],
    "clf__min_samples_leaf": [10, 20, 50, 100],
    "clf__l2_regularization": [0.0, 0.1, 1.0],
    "clf__max_iter": [100, 200, 300],
}


def build_pipeline(seed: int = 0) -> RandomizedSearchCV:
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
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    search = RandomizedSearchCV(
        pipe,
        param_distributions=PARAM_DIST,
        n_iter=12,
        cv=3,
        scoring="roc_auc",
        random_state=seed,
        n_jobs=-1,
        refit=True,
    )
    return search
