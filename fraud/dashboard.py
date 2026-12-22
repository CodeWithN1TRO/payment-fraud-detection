"""Render an API-backed web UI or a standalone XGBoost demo from saved results."""

import json
from pathlib import Path

from .schema import MODELS, REPORTS, ROOT


def render(manifest, standalone=False):
    samples = {
        name: json.loads((ROOT / "examples" / (name + ".json")).read_text())
        for name in ["routine", "unusual", "review"]
    }
    data = dict(samples=samples, meta=manifest, offline=standalone)
    try:
        holdout, selection, policy = [
            json.loads((REPORTS / file).read_text())
            for file in ["holdout.json", "selection.json", "validation_policy.json"]
        ]
        if (
            manifest == holdout["manifest"] == selection["manifest"]
            and manifest["model_sha256"] == policy["model_sha256"]
        ):
            data.update(
                test=holdout["test"],
                validation=selection["validation"],
                policy=policy["points"],
                cv={
                    name: v["average_precision"] for name, v in selection["cv"].items()
                },
            )
    except FileNotFoundError:
        pass  # A fresh fit must not display stale or partial metrics.
    if standalone:
        if manifest["model"] != "XGBoost":
            raise ValueError(
                "The offline HTML exporter supports the native binary XGBoost model."
            )
        learner = json.loads((MODELS / "classifier.json").read_text())["learner"]
        data["base"] = json.loads(learner["learner_model_param"]["base_score"])[0]
        data["trees"] = [
            [
                t[k]
                for k in (
                    "left_children",
                    "right_children",
                    "split_indices",
                    "split_conditions",
                )
            ]
            for t in learner["gradient_booster"]["model"]["trees"]
        ]
    page = (ROOT / "web/index.html").read_text(encoding="utf-8")
    return page.replace(
        "/*__TRACE_DATA__*/null",
        json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    from .scoring import Scorer

    path = Path("dist/Trace-Demo.html")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(Scorer().meta, standalone=True), encoding="utf-8")
    print(path)
