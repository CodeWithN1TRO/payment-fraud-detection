# Trace · Real-time payment fraud detection

Trace scores a single anonymised payment and returns a **pass** or **review** recommendation. FastAPI loads a trained XGBoost model once. The dashboard lets you replay synthetic payments, change the inputs and explore the cost of sending more payments to analysts.

**Final chronological test** · 55,135 payments · 74 frauds · 54 alerts · **52 caught, 22 missed, 2 false alerts**

| Precision | Recall | PR-AUC (average precision) | F1 |
| ---: | ---: | ---: | ---: |
| 96.30% | 70.27% | 0.7948 | 0.8125 |

![Trace dashboard showing a synthetic payment and the validation threshold simulator](reports/dashboard.png)

## Run the demo

The model and evaluation reports are included. Serving requires no Kaggle login or training step. Use Python 3.12 on 64-bit Windows or Linux.

**Windows PowerShell**

```powershell
.\scripts\start.ps1
```

**Linux**

```bash
bash scripts/start.sh
```

Open [the local dashboard](http://127.0.0.1:8000) or [interactive API docs](http://127.0.0.1:8000/docs). Pick **High risk**, then **Routine**. Select **Start replay** to send 12 synthetic requests. Drag the validation slider to see how many legitimate payments would join the review queue. The slider only changes the simulation.

**Manual setup** also works when the PowerShell script cannot run. Create a virtual environment with `py -3.12 -m venv .venv` on Windows or `python3.12 -m venv .venv` on Linux. Activate it with `.\.venv\Scripts\Activate.ps1` or `source .venv/bin/activate`. You can use the virtual environment's Python executable directly if activation is disabled.

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
python -m uvicorn fraud.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

For a portable demo, run `python -m fraud.dashboard` and open `dist/Trace-Demo.html`. It contains the numeric XGBoost trees and computes scores locally in JavaScript. The dashboard served by FastAPI calls the real Python endpoint. Use the API as the reference for decisions near a floating-point boundary.

## API contract

| Route | Purpose |
| --- | --- |
| `POST /predict` | Score one payment. A score at or above the saved threshold triggers review. |
| `GET /health` | Check model readiness and version. |
| `GET /examples/{scenario}` | Get a synthetic routine, unusual or review vector. |
| `GET /` | Use the dashboard and local session history. |

Supply **exactly 29 numbers** as JSON fields, V1 through V28 and Amount. Amount must be non-negative. Inputs must be finite and at most 1 billion in absolute value. The service orders fields by name and rejects missing fields, unknown keys, numeric strings, booleans and invalid amounts with HTTP 422. Time is reserved for splitting. Class is the label. Never submit real card numbers, CVVs or customer details.

```bash
curl -fsS -H "Content-Type: application/json" -d @examples/review.json http://127.0.0.1:8000/predict
```

In PowerShell, use `curl.exe` for this command. The supplied synthetic example returns the following result.

```json
{
  "score": 0.9314290881156921,
  "threshold": 0.8799074292182922,
  "decision": "review",
  "model": "XGBoost",
  "version": "4e6defd9081c"
}
```

Scores rank risk. Class weighting changes their interpretation, so a score of 0.93 does **not** establish a 93% chance of fraud. A review decision does not automatically decline a payment.

## Data and exploration

The [ULB / Worldline credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) has 284,807 transactions over approximately 48 hours, including 492 labelled frauds (0.173%). The downloader uses the [TensorFlow mirror](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) and checks the file digest. You can instead place the Kaggle file at `data/creditcard.csv`. The raw CSV stays local.

After sorting by elapsed seconds, the pipeline keeps the earliest occurrence of every distinct V1–V28 and Amount vector. It ignores the label and time when comparing vectors. This removes 9,144 repeated inputs, leaving **275,663 observations and 473 frauds**. Some repeats may represent real repeated payments. These results describe unique feature vectors and may differ from an evaluation of all events.

![Training-only amount distributions and fraud rates by elapsed hour](reports/exploration.png)

- In training, 342 of 165,396 observations were frauds (0.207%). The median fraud amount was 11.395, compared with 23.22 for legitimate payments. A high-amount rule alone would miss many small frauds.
- Elapsed hour 26 contained 27 frauds in 1,716 observations (1.57%). Hour 29 contained none in 1,276. The file covers too little time to establish a daily pattern. Time orders the observations and stays out of the feature set.
- The [profile](reports/exploration.json) and [hourly counts](reports/hourly.csv) use the training window for feature analysis. The final test labels were reserved for the last evaluation.

## Model selection and threshold

The 60/20/20 split moves all observations sharing a boundary second into the later block. No preprocessing is fitted on future rows.

| Window | Elapsed seconds | Payments | Frauds | Use |
| --- | ---: | ---: | ---: | --- |
| Training | 0–120,293 | 165,396 | 342 | Three expanding-window folds, then fit the selected model |
| Validation | 120,294–144,950 | 55,132 | 57 | Maximise F1 and freeze the decision threshold |
| Final test | 144,951–172,792 | 55,135 | 74 | Evaluate the frozen model and threshold once |

Each fold trains on an increasing prefix and evaluates on the next block of 41,349 rows. The first training prefix contains 41,349 observations. All three models use the same folds. Selection uses **mean average precision (AP)**, the step-weighted area summarising the precision–recall curve. The precision and recall columns below use a common 0.5 diagnostic threshold and are averaged by fold.

| Model | Fold 1 AP | Fold 2 AP | Fold 3 AP | Mean AP | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7553 | 0.6106 | 0.8394 | 0.7351 | 8.32% | 84.70% |
| Random Forest | 0.8443 | 0.7149 | 0.8112 | 0.7901 | 93.27% | 64.56% |
| **XGBoost** | **0.8516** | **0.7271** | **0.8199** | **0.7995** | 86.36% | 75.58% |

- Logistic Regression fits a fresh StandardScaler and balanced class weights within each training fold.
- Random Forest uses balanced weights calculated per bootstrap sample.
- XGBoost uses the square root of the current training negative-to-positive ratio to temper the effect of a few rare examples. No synthetic examples enter training or evaluation.
- XGBoost led by 0.0094 mean AP over the forest. The narrow gap and variation across time windows limit what one can conclude from this benchmark.

The winning model is fitted on the training window alone. With no business cost matrix, the decision policy maximises validation F1, breaking ties toward fewer reviews. At 0.5 it caught 43 frauds with 8 false alerts. At **0.8799074** it caught 42 with 1 false alert. This saved eight reviews while missing one additional fraud. The model and threshold stayed fixed for the final test.

| Final decision | Actually fraud | Actually legitimate |
| --- | ---: | ---: |
| Review | 52 | 2 |
| Pass | 22 | 55,059 |

See [fold and validation metrics](reports/selection.json), [holdout results](reports/holdout.json) and the [model manifest](models/manifest.json). The manifest binds the CSV digest, input order, model digest and cutoff. The API verifies the model checksum at startup. Use trusted artifacts only.

## Reproduce the experiment

In an activated environment with the full requirements installed, run the following from the repository root. Omit the first command if you supplied a different Kaggle export.

```bash
python -m fraud.data
python -m fraud.reproduce baseline
```

Inspect `runs/baseline/reports/selection.json` and the validation policy. When the model and policy are frozen, the separate final command creates a write-once report for that run.

```bash
python -m fraud.reproduce baseline --final
```

The workflow leaves the shipped model and reports intact. Choose a fresh run name for an independent experiment. Repeatedly checking the same test period while choosing parameters biases the result. Use a new future window for subsequent model development. To serve another run, set `TRACE_RUN_DIR` to its directory before starting Uvicorn. The full environment supports all three model families. The slim Docker and Lambda builds package the supplied XGBoost winner.

## Verification and latency

```bash
python -m pytest -q
python -m ruff check .
python -m fraud.benchmark --requests 500
```

The benchmark requires a running local API. The recorded [HTTP latency run](reports/latency.json) used one Uvicorn worker, one persistent client, three rotating synthetic payloads and 20 warm-up requests. On Linux x86-64 with Python 3.12, the next 500 serial calls measured **4.26 ms median, 8.47 ms p95 and 18.63 ms p99**. Cloud cold starts, concurrent users and external network latency are outside this measurement.

## Docker and AWS

```bash
docker build --platform linux/amd64 -t trace-fraud:local .
docker run --rm -p 127.0.0.1:8000:8000 trace-fraud:local
```

The container runs as a non-root user and excludes the dataset. [GitHub Actions](.github/workflows/ci.yml) runs tests and smoke checks for the image and Lambda ZIP. It has no deployment step.

Follow the [AWS deployment guide](deploy/README.md) for a signed Lambda Function URL, cost warnings and cleanup. The cloud build uses a ZIP with an ASGI adapter and a temporary S3 upload. It does not require running a permanent server or storing a container image in ECR.

## Limits and next steps

This is a synchronous scoring prototype using an anonymised benchmark. The original PCA transformation and account identifiers are unavailable. A raw card payment cannot be converted into this schema from its amount alone. The source PCA fitting procedure cannot be audited here. Chronological testing reduces one kind of leakage but cannot prove generalisation to new customers.

Only 74 frauds appeared in the final test. Twenty-two passed undetected. Before any operational use, obtain representative recent data and delayed outcomes, validate customer-level splits, calibrate scores, define review capacity and error costs, and monitor recall, alert volume and drift. Keep the unauthenticated local service on loopback.
