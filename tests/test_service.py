import json

import pytest
from fastapi.testclient import TestClient

from fraud.api import app, example, model
from fraud.schema import MODELS, REPORTS
from fraud.scoring import Scorer


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as connection:
        yield connection


@pytest.mark.parametrize(
    "sample,decision", [("review", "review"), ("routine", "pass"), ("unusual", "pass")]
)
def test_prediction(client, sample, decision):
    row = example(sample)
    result = client.post("/predict", json=dict(reversed(list(row.items()))))
    assert result.status_code == 200
    output = result.json()
    assert output == model().predict(row)
    assert output["decision"] == decision
    assert 0 <= output["score"] <= 1
    assert (output["score"] >= output["threshold"]) == (decision == "review")


@pytest.mark.parametrize(
    "key,value",
    [
        ("Amount", -1),
        ("V1", "0.5"),
        ("V2", None),
        ("V6", True),
        ("Amount", 1e30),
        ("Class", 1),
        ("Time", 0),
        ("card_number", "private-field"),
    ],
)
def test_bad_payment(client, key, value):
    response = client.post("/predict", json={**example("routine"), key: value})
    assert response.status_code == 422
    assert "private-field" not in response.text


def test_absent_and_nonfinite(client):
    row = example("review")
    del row["V10"]
    assert "V10" in client.post("/predict", json=row).json()["invalid_fields"]
    row["V10"] = float("nan")
    response = client.post(
        "/predict",
        content=json.dumps(row),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_public_contract(client):
    assert client.get("/health").json()["version"] == model().meta["model_sha256"][:12]
    assert "/*__TRACE_DATA__*/" not in client.get("/").text
    schema = client.get("/openapi.json").json()["components"]["schemas"]["Payment"]
    assert len(schema["required"]) == 29
    assert not schema["additionalProperties"]


def test_manifest_check(tmp_path):
    (tmp_path / "manifest.json").write_bytes((MODELS / "manifest.json").read_bytes())
    (tmp_path / "classifier.json").write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        Scorer(tmp_path)


def test_frozen_reports_match_served_artifact():
    holdout = json.loads((REPORTS / "holdout.json").read_text())
    selection = json.loads((REPORTS / "selection.json").read_text())
    assert holdout["manifest"] == selection["manifest"] == model().meta
    assert holdout["start"] > selection["manifest"]["validation_end"]
    assert (
        max(
            selection["cv"], key=lambda name: selection["cv"][name]["average_precision"]
        )
        == model().name
    )
    policy = json.loads((REPORTS / "validation_policy.json").read_text())
    assert policy["model_sha256"] == model().meta["model_sha256"]
    assert [
        model().threshold,
        selection["validation"]["tp"],
        selection["validation"]["fp"],
    ] in policy["points"]
    t = holdout["test"]
    assert t["tp"] + t["fn"] == t["frauds"] and t["tp"] + t["fp"] == t["alerts"]
