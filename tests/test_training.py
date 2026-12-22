import json

import numpy as np
import pandas as pd
import pytest

from fraud.data import digest, folds, prepare, split, xy
from fraud.metrics import evaluate, select_threshold
from fraud.schema import FEATURES
from fraud.scoring import Scorer, save_model
from fraud.train import CANDIDATES, build


def toy():
    rng = np.random.default_rng(37)
    df = pd.DataFrame(rng.normal(size=(260, 29)), columns=FEATURES)
    df["Amount"] = df.Amount.abs()
    df["Time"] = np.arange(len(df)) // 7
    df["Class"] = (np.arange(len(df)) % 7 == 0).astype(int)
    return df


def test_chronological_isolation():
    frame = toy()
    later = frame.iloc[[4]].copy()
    later["Time"] = 500
    later["Class"] = 1
    out = prepare(pd.concat([later, frame]))
    assert len(out) == len(frame)
    assert out.Class.sum() == frame.Class.sum()
    train, val, test = split(out)
    assert train.Time.max() < val.Time.min() <= val.Time.max() < test.Time.min()
    assert len(train) + len(val) + len(test) == len(out)
    windows = list(folds(train))
    assert len(windows) == 3
    for past, future in windows:
        assert past.Time.max() < future.Time.min()
        assert future.Time.max() < val.Time.min()
        assert not set(past.index) & set(future.index)


@pytest.mark.parametrize(
    "field,bad", [("Class", 2), ("Amount", -1), ("Time", -1), ("V1", np.nan)]
)
def test_reject_bad_data(field, bad):
    frame = toy()
    frame.loc[0, field] = bad
    with pytest.raises(ValueError):
        prepare(frame)


def test_selection_handles_equal_scores():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.3, 0.3, 0.9])
    assert select_threshold(labels, scores) == 0.3
    result = evaluate(labels, scores, 0.3)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 1, 0)
    assert evaluate(labels, scores, 0.99)["precision"] == 0


@pytest.mark.parametrize("name", CANDIDATES)
def test_each_model_can_fit_and_serve(name, tmp_path):
    x, y = xy(toy())
    clf = build(name, y).fit(x, y)
    if name == "Logistic Regression":
        np.testing.assert_allclose(clf.steps[0][1].mean_, x.mean(axis=0))
    if name == "XGBoost":
        assert clf.scale_pos_weight == pytest.approx(np.sqrt((y == 0).sum() / y.sum()))
    path = save_model(clf, name, tmp_path)
    manifest = {
        "model": name,
        "threshold": 0.5,
        "model_sha256": digest(path),
        "features": FEATURES,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    np.testing.assert_allclose(
        Scorer(tmp_path).scores(x), clf.predict_proba(x)[:, 1], atol=1e-7
    )
