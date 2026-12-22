"""Immutable data preparation and strictly chronological partitions."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import COLUMNS, DATA, FEATURES

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DIGEST = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(path=DATA):
    if path.exists():
        if digest(path) != DIGEST:
            raise ValueError(
                "Existing CSV differs from the mirror. Keep your own CSV or move it first."
            )
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        part = Path(temp) / "download"
        with (
            urllib.request.urlopen(URL, timeout=120) as source,
            part.open("wb") as dest,
        ):
            shutil.copyfileobj(source, dest)
        if digest(part) != DIGEST:
            raise ValueError(
                "Unexpected dataset digest. Check the source before using it."
            )
        part.replace(path)


def prepare(raw):
    if len(raw.columns) != len(COLUMNS) or set(raw.columns) != set(COLUMNS):
        raise ValueError("Expected exactly Time, V1 through V28, Amount and Class.")
    if (
        not np.isfinite(raw.to_numpy(dtype=float)).all()
        or not raw["Class"].isin([0, 1]).all()
    ):
        raise ValueError("Non-finite data or invalid label.")
    if (raw[["Amount", "Time"]] < 0).any().any():
        raise ValueError("Amount and elapsed seconds must be non-negative.")
    ordered = raw.sort_values("Time", kind="stable")
    # Retain the first observation of each model input, without reading labels.
    return ordered.drop_duplicates(FEATURES, keep="first").reset_index(drop=True)


def load(path=DATA):
    if not path.exists():
        raise FileNotFoundError(
            "Run python -m fraud.data or supply data/creditcard.csv."
        )
    raw = pd.read_csv(path, dtype=np.float64)
    return prepare(raw), {"csv_sha256": digest(path), "raw_rows": len(raw)}


def boundary(frame, fraction):
    time = frame["Time"].to_numpy()
    i = int(len(time) * fraction)
    # Move the entire boundary second into the later block.
    return int(np.searchsorted(time, time[i], side="left"))


def split(frame):
    a, b = boundary(frame, 0.60), boundary(frame, 0.80)
    if not 0 < a < b < len(frame):
        raise ValueError("Need more distinct time groups for a holdout.")
    return frame.iloc[:a], frame.iloc[a:b], frame.iloc[b:]


def folds(train, n=3):
    cuts = [boundary(train, k / (n + 1)) for k in range(1, n + 1)] + [len(train)]
    for start, stop in zip(cuts, cuts[1:]):
        if start == 0 or stop <= start:
            raise ValueError("Need more distinct time groups for cross-validation.")
        yield train.iloc[:start], train.iloc[start:stop]


def xy(frame):
    labels = frame["Class"].to_numpy(dtype=np.int8)
    if np.unique(labels).size != 2:
        raise ValueError("Each evaluation window must contain both classes.")
    return frame[FEATURES].to_numpy(dtype=np.float64), labels


if __name__ == "__main__":
    download()
    print(f"Verified {DATA.name} ({DIGEST})")
