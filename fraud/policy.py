"""Precompute review workload at hypothetical cutoffs on validation only."""

import json

import numpy as np

from .data import load, split, xy
from .schema import REPORTS
from .scoring import Scorer


def build_policy():
    model = Scorer()
    frame, source = load()
    if source["csv_sha256"] != model.meta["csv_sha256"]:
        raise ValueError("Wrong CSV for current model")
    validation = split(frame)[1]
    x, y = xy(validation)
    scores = model.scores(x).astype(float)
    grid = sorted(
        {model.threshold, 0.001, 0.005, 0.995, 0.999, *(i / 100 for i in range(1, 100))}
    )
    points = []
    for cutoff in grid:
        alert = scores >= cutoff
        tp = int(np.sum(alert & (y == 1)))
        points.append([cutoff, tp, int(alert.sum()) - tp])
    output = dict(model_sha256=model.meta["model_sha256"], points=points)
    (REPORTS / "validation_policy.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


if __name__ == "__main__":
    build_policy()
