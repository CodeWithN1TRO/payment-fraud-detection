"""The public contract is independent of column order in request JSON."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/creditcard.csv"
RUN = Path(os.environ.get("TRACE_RUN_DIR", ROOT))
MODELS = RUN / "models"
REPORTS = RUN / "reports"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
COLUMNS = ["Time", *FEATURES, "Class"]
