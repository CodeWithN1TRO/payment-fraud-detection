"""Select on training folds, fit once on train and choose a cutoff on validation."""

import json
import os
from time import monotonic

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .data import digest, folds, load, split, xy
from .metrics import curve, evaluate, select_threshold
from .schema import FEATURES, MODELS, REPORTS
from .scoring import save_model

SEED = 42
JOBS = max(1, min(6, os.cpu_count() or 1))
CANDIDATES = ("Logistic Regression", "Random Forest", "XGBoost")


def build(name, y):
    if name == "Logistic Regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced", max_iter=1200, random_state=SEED
            ),
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=160,
            max_depth=18,
            max_samples=0.75,
            class_weight="balanced_subsample",
            n_jobs=JOBS,
            random_state=SEED,
        )
    if name == "XGBoost":
        neg, pos = np.bincount(y)
        return XGBClassifier(
            n_estimators=260,
            learning_rate=0.065,
            max_depth=5,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            eval_metric="aucpr",
            scale_pos_weight=float(np.sqrt(neg / pos)),
            n_jobs=JOBS,
            random_state=SEED,
        )
    raise ValueError(name)


def compare(train):
    results = {}
    for name in CANDIDATES:
        scores = []
        for i, (past, future) in enumerate(folds(train), 1):
            t0 = monotonic()
            x, y = xy(past)
            future_x, future_y = xy(future)
            fitted = build(name, y).fit(x, y)
            pred = fitted.predict_proba(future_x)[:, 1]
            point = evaluate(future_y, pred, 0.5)
            point.update(
                fold=i,
                train_rows=len(y),
                train_frauds=int(y.sum()),
                train_end=int(past.Time.max()),
                eval_start=int(future.Time.min()),
                eval_end=int(future.Time.max()),
            )
            scores.append(point)
            print(
                f"{name} | fold {i} | AP {point['average_precision']:.4f} | {monotonic() - t0:.1f}s",
                flush=True,
            )
        results[name] = {
            key: float(np.mean([s[key] for s in scores]))
            for key in ("average_precision", "precision", "recall")
        }
        results[name]["folds"] = scores
    return results


def train_model(train, validation, source, models=MODELS, reports=REPORTS):
    cv = compare(train)
    winner = max(cv, key=lambda name: cv[name]["average_precision"])
    print(f"Refitting {winner} on all training rows", flush=True)
    x, y = xy(train)
    clf = build(winner, y).fit(x, y)
    if winner != "Logistic Regression":
        clf.set_params(n_jobs=1)  # no thread pool fan-out for single payments
    val_x, val_y = xy(validation)
    scores = clf.predict_proba(val_x)[:, 1]
    cutoff = select_threshold(val_y, scores)
    metrics = evaluate(val_y, scores, cutoff)
    models.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    artifact = save_model(clf, winner, models)
    meta = {
        **source,
        "model": winner,
        "features": FEATURES,
        "threshold": cutoff,
        "policy": "maximum validation F1, highest cutoff on ties",
        "train_rows": len(y),
        "train_frauds": int(y.sum()),
        "train_end": int(train.Time.max()),
        "validation_end": int(validation.Time.max()),
        "model_sha256": digest(artifact),
    }
    (models / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    selection = {
        "manifest": meta,
        "cv": cv,
        "validation": metrics,
        "validation_curve": curve(val_y, scores),
    }
    (reports / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"Validation at {cutoff}: {metrics}")
    return selection


if __name__ == "__main__":
    frame, source = load()
    train, validation, _ = split(frame)
    with threadpool_limits(limits=1, user_api="blas"):
        train_model(train, validation, source)
