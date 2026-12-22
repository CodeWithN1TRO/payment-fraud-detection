"""Decision policy and fraud-centric evaluation. AP is step-wise PR area."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)


def select_threshold(y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    p, r = precision[:-1], recall[:-1]  # the last point has no threshold
    f1 = 2 * p * r / np.maximum(p + r, 1e-15)
    # Thresholds ascend. Resolve exact ties in favour of fewer alerts.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(y, score, cutoff):
    tn, fp, fn, tp = map(
        int, confusion_matrix(y, score >= cutoff, labels=[0, 1]).ravel()
    )
    return {
        "rows": len(y),
        "frauds": tp + fn,
        "alerts": tp + fp,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "average_precision": float(average_precision_score(y, score)),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def curve(y, scores):
    p, r, t = precision_recall_curve(y, scores)
    # Only changes in recall and a sample of intervening points are needed to draw the curve.
    points = np.unique(
        np.r_[0, np.flatnonzero(np.diff(r)), np.linspace(0, len(t) - 1, 70, dtype=int)]
    )
    return [[float(t[i]), float(p[i]), float(r[i])] for i in points]
