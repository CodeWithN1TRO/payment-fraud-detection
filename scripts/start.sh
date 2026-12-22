#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  python3.12 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements-api.txt -c requirements-lock.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "Open http://127.0.0.1:8000 after startup. Stop with Ctrl+C."
exec .venv/bin/python -m uvicorn fraud.api:app --host 127.0.0.1 --port 8000 --no-access-log
