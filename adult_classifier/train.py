"""Train one variant for one seed. Writes a JSON metrics file.

Usage: python -m adult_classifier.train --variant <name> --seed <int> [--outdir outputs]
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from adult_classifier.data import load_adult


def run(variant: str, seed: int, outdir: str) -> dict:
    mod = importlib.import_module(f"variants.{variant}")
    build = getattr(mod, "build_pipeline")

    X_train, X_val, y_train, y_val = load_adult(seed=seed)
    pipe = build(seed=seed)

    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0

    proba = pipe.predict_proba(X_val)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "variant": variant,
        "seed": int(seed),
        "val_auc": float(roc_auc_score(y_val, proba)),
        "val_f1": float(f1_score(y_val, pred)),
        "val_acc": float(accuracy_score(y_val, pred)),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "fit_seconds": float(fit_s),
    }
    if hasattr(pipe, "best_params_"):
        metrics["best_params"] = {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                                   for k, v in pipe.best_params_.items()}
    if hasattr(pipe, "best_score_"):
        metrics["best_cv_score"] = float(pipe.best_score_)

    out = Path(outdir) / variant
    out.mkdir(parents=True, exist_ok=True)
    (out / f"seed_{seed}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def summarize(variant: str, outdir: str) -> dict:
    out = Path(outdir) / variant
    seed_files = sorted(out.glob("seed_*.json"))
    aucs = [json.loads(p.read_text())["val_auc"] for p in seed_files]
    f1s = [json.loads(p.read_text())["val_f1"] for p in seed_files]
    accs = [json.loads(p.read_text())["val_acc"] for p in seed_files]
    summary = {
        "variant": variant,
        "n_seeds": len(aucs),
        "val_auc_mean": float(np.mean(aucs)) if aucs else None,
        "val_auc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        "val_f1_mean": float(np.mean(f1s)) if f1s else None,
        "val_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
        "val_acc_mean": float(np.mean(accs)) if accs else None,
        "val_acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "seeds": [int(p.stem.split("_")[1]) for p in seed_files],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--outdir", default="outputs")
    p.add_argument("--summarize", action="store_true", help="After this run, also refresh summary.json")
    args = p.parse_args()

    m = run(args.variant, args.seed, args.outdir)
    print(json.dumps(m))
    if args.summarize:
        s = summarize(args.variant, args.outdir)
        print("SUMMARY", json.dumps(s))


if __name__ == "__main__":
    main()
