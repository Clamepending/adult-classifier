"""One-shot driver for the gbt-fe-ablation move.

Runs feature_engineering with each derived feature dropped in turn + a 'none' control
(full FE retained). 5 seeds per configuration. Writes per-(drop, seed) JSON to
outputs/fe_ablation/<drop>/seed_<N>.json and a top-level summary.json.

Usage: python -m scripts.fe_ablation
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

from adult_classifier.data import CATEGORICAL_COLS, NUMERIC_COLS, load_adult
from variants.feature_engineering import (
    MARRIED_STATUSES,
    NEW_CATEGORICAL,
    NEW_NUMERIC,
)

DROPS = ["none", "capital_net", "has_capital_gains", "hours_bucket", "is_married", "log_fnlwgt"]
SEEDS = [0, 1, 2, 3, 4]


def add_features_excluding(drop: str):
    def _fn(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if drop != "capital_net":
            X["capital_net"] = X["capital-gain"].astype(float) - X["capital-loss"].astype(float)
        if drop != "has_capital_gains":
            X["has_capital_gains"] = (X["capital-gain"] > 0).astype(int)
        if drop != "hours_bucket":
            hpw = X["hours-per-week"].astype(float)
            X["hours_bucket"] = pd.cut(
                hpw,
                bins=[-np.inf, 20, 40, 50, np.inf],
                labels=["<=20", "21-40", "41-50", ">50"],
            ).astype("category")
        if drop != "is_married":
            X["is_married"] = X["marital-status"].astype(str).isin(MARRIED_STATUSES).astype(int)
        if drop != "log_fnlwgt":
            X["log_fnlwgt"] = np.log1p(X["fnlwgt"].astype(float))
        return X
    return _fn


def build_pipeline_excluding(drop: str, seed: int) -> Pipeline:
    fe = FunctionTransformer(add_features_excluding(drop), validate=False)
    numeric_cols = list(NUMERIC_COLS) + [c for c in NEW_NUMERIC if c != drop]
    categorical_cols = list(CATEGORICAL_COLS) + [c for c in NEW_CATEGORICAL if c != drop]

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


def run_one(drop: str, seed: int, outdir: Path) -> dict:
    X_train, X_val, y_train, y_val = load_adult(seed=seed)
    pipe = build_pipeline_excluding(drop, seed)
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    proba = pipe.predict_proba(X_val)[:, 1]
    pred = (proba >= 0.5).astype(int)
    m = {
        "drop": drop,
        "seed": int(seed),
        "val_auc": float(roc_auc_score(y_val, proba)),
        "val_f1": float(f1_score(y_val, pred)),
        "val_acc": float(accuracy_score(y_val, pred)),
        "fit_seconds": float(fit_s),
    }
    out = outdir / drop
    out.mkdir(parents=True, exist_ok=True)
    (out / f"seed_{seed}.json").write_text(json.dumps(m, indent=2) + "\n")
    return m


def main() -> None:
    outdir = Path("outputs") / "fe_ablation"
    outdir.mkdir(parents=True, exist_ok=True)

    table = {}
    for drop in DROPS:
        aucs = []
        print(f"=== drop={drop} ===")
        for seed in SEEDS:
            m = run_one(drop, seed, outdir)
            aucs.append(m["val_auc"])
            print(f"  seed={seed} val_auc={m['val_auc']:.4f}")
        mean = float(np.mean(aucs))
        std = float(np.std(aucs, ddof=1))
        table[drop] = {"mean": mean, "std": std, "n": len(aucs)}
        print(f"  → mean={mean:.4f} std={std:.4f}")

    summary = {"seeds": SEEDS, "drops": DROPS, "table": table}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
