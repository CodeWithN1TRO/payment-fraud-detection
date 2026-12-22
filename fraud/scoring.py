"""Load one verified local artifact. The API and holdout use the same score path."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .schema import FEATURES, MODELS


def save_model(clf, name, directory):
    if name == "XGBoost":
        target = directory / "classifier.json"
        clf.save_model(target)
    else:
        import joblib

        target = directory / "classifier.joblib"
        joblib.dump(clf, target, compress=3)
    return target


class Scorer:
    def __init__(self, directory: Path = MODELS):
        self.meta = json.loads((directory / "manifest.json").read_text())
        self.name = self.meta["model"]
        self.threshold = float(self.meta["threshold"])
        if not (0 <= self.threshold <= 1) or self.meta["features"] != FEATURES:
            raise ValueError("Unexpected decision policy or feature list")
        native = self.name == "XGBoost"
        target = directory / ("classifier.json" if native else "classifier.joblib")
        model_bytes = target.read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != self.meta["model_sha256"]:
            raise ValueError("Model checksum mismatch")
        if native:
            import xgboost as xgb

            self.clf = xgb.Booster()
            self.clf.load_model(bytearray(model_bytes))
            self.clf.set_param({"nthread": 1})
            count = self.clf.num_features()
        elif self.name in {"Logistic Regression", "Random Forest"}:
            # Only use joblib with artifacts you trained yourself.
            import io

            import joblib

            self.clf = joblib.load(io.BytesIO(model_bytes))
            count = self.clf.n_features_in_
        else:
            raise ValueError("Unknown model")
        if count != len(FEATURES):
            raise ValueError("Unexpected model dimension")

    def scores(self, matrix):
        if self.name == "XGBoost":
            return self.clf.inplace_predict(np.asarray(matrix, dtype=np.float32))
        return self.clf.predict_proba(matrix)[:, 1]

    def predict(self, fields):
        row = [[fields[name] for name in FEATURES]]
        score = float(self.scores(np.asarray(row))[0])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid score")
        return {
            "score": score,
            "threshold": self.threshold,
            "decision": "review" if score >= self.threshold else "pass",
            "model": self.name,
            "version": self.meta["model_sha256"][:12],
        }
