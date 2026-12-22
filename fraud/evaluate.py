"""One explicit, write-once final evaluation per report directory."""

import json

from .data import load, split, xy
from .metrics import evaluate
from .schema import REPORTS
from .scoring import Scorer


def final_check():
    target = REPORTS / "holdout.json"
    if target.exists():
        raise SystemExit(
            "Final report already exists. Read reports/holdout.json instead of retuning."
        )
    scorer = Scorer()
    results = json.loads((REPORTS / "selection.json").read_text())
    frame, source = load()
    if (
        results["manifest"] != scorer.meta
        or source["csv_sha256"] != scorer.meta["csv_sha256"]
    ):
        raise ValueError("CSV, model and selection report must belong to one run")
    _, validation, test = split(frame)
    if (
        int(validation.Time.max()) != scorer.meta["validation_end"]
        or test.Time.min() <= validation.Time.max()
    ):
        raise ValueError("Holdout boundary mismatch")
    x, y = xy(test)
    metrics = evaluate(y, scorer.scores(x), scorer.threshold)
    result = {
        "manifest": scorer.meta,
        "start": int(test.Time.min()),
        "end": int(test.Time.max()),
        "test": metrics,
        "unique_frauds": int(frame.Class.sum()),
    }
    with target.open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    final_check()
