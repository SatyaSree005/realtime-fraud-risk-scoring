# Real-Time Fraud Risk Scoring

Scores card transactions for fraud risk and decides whether to approve, review or block each one. An XGBoost model trained on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) dataset runs behind a FastAPI service, which explains every flagged transaction and logs every decision to SQLite.

Everything runs locally on a CPU. No GPU, Docker or external services are needed.

## Results

### Model comparison

Models are trained on the earliest 80% of transactions and validated on the latest 20% (118,108 transactions, 3.44% fraud).

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.1536 | 0.8110 |
| Random Forest | 0.4312 | 0.8689 |
| **XGBoost** (served, `xgb-v1.0.0`) | **0.5242** | **0.9082** |

PR-AUC is the main metric because fraud is rare: random guessing would score about 0.034.

### Decision thresholds

| Decision | Fraud probability | Precision | Recall | False-positive rate |
|---|---|---:|---:|---:|
| `BLOCK` | ≥ 0.9069 | 80.0% | 32.8% | 0.29% |
| `MANUAL_REVIEW` | ≥ 0.4649 | 30.4% | 65.0% | 5.32% |
| `APPROVE` | below 0.4649 | – | – | – |

The `MANUAL_REVIEW` row counts everything at or above its threshold, including blocked transactions. Both thresholds were chosen on the validation set they are measured on, so expect slightly weaker results on new data.

### API latency

| Metric | Median run | Range over 5 runs |
|---|---:|---:|
| Mean | 16.18 ms | 15.45–16.59 ms |
| p50 | 13.24 ms | 13.04–13.38 ms |
| p95 | 40.32 ms | 37.04–47.49 ms |

Each run replays 500 validation transactions (463 approved, 29 sent to review, 8 blocked), one at a time, against a local Uvicorn server. Times are full round trips, including the database write. Measured on a Windows 11 laptop with an Intel Core i7-1355U and 16 GB of RAM.

The p95 is about three times the p50 because flagged transactions also get a SHAP explanation, which takes scoring from about 3 ms to about 30 ms.

## Setup

Requires Python 3.12. Tested on Windows 11.

Clone the repository, then run every command from its root folder:

```
git clone https://github.com/<your-username>/realtime-fraud-risk-scoring.git
cd realtime-fraud-risk-scoring
```

**1. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned -Force   # this window only
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**2. Install dependencies**

```
python -m pip install -r requirements.txt
```

**3. Train the model**

The trained model is included, so you can skip this step if you only want to run the API. The tests and the benchmark also need `artifacts/test_payloads.json`, which is not in the repository because it contains Kaggle data. Training creates it.

Download the data from [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data) and place these two files in `data/`:

- `train_transaction.csv`
- `train_identity.csv`

```
python scripts/train.py
```

This takes about 3 minutes and 2 GB of RAM, prints the model comparison and writes three files to `artifacts/`.

**4. Start the API**

```
uvicorn app.main:app
```

Interactive documentation is at http://127.0.0.1:8000/docs.

**5. Run the tests**

```
pytest -v
```

The tests need `artifacts/test_payloads.json` from step 3. They use their own temporary database.

**6. Measure latency (optional)**

This also needs `artifacts/test_payloads.json`. With the API running, in a second terminal with the environment activated:

```
python scripts/benchmark_latency.py
```

Each run adds 500 rows to the API's audit database.

## Architecture

```
 TRAINING (offline)                        SERVING

 data/*.csv                                POST /api/v1/score
     |                                          |
     v                                          v
 scripts/train.py                          Validate request ------> 422 if invalid
   load, join, sort by time                     |
   build past-only features                     v
   compare three models                    Align to feature_names,
   choose thresholds                       fill gaps with medians
     |                                          |
     v                                          v
 artifacts/  ---- loaded at startup ---->  XGBoost probability
   xgb_fraud_model.joblib                       |
   model_metadata.json                          +-- below review --> APPROVE, no reasons
   test_payloads.json                           |
                                                +-- otherwise -----> MANUAL_REVIEW or BLOCK
                                                |                    with top 3 SHAP reasons
                                                v
                                           Save to SQLite, then respond
```

| Path | Purpose |
|---|---|
| `scripts/train.py` | Feature engineering, model comparison, threshold selection and export |
| `scripts/benchmark_latency.py` | Latency benchmark |
| `app/main.py` | API routes and startup |
| `app/scoring.py` | Feature alignment, prediction, decision and SHAP reasons |
| `app/schemas.py` | Request and response validation |
| `app/database.py`, `app/models.py` | SQLite connection and audit table |
| `app/config.py` | Settings |
| `tests/test_api.py` | API test suite |

### Design choices

- **No look-ahead in training.** Card history features use only earlier transactions. Medians, category frequencies and dropped columns are decided on the training split alone.
- **SHAP only when needed.** About 93% of transactions are approved and skip the explanation.
- **Audit before response.** A decision is saved before it is returned, so none goes unrecorded.
- **One database connection.** SQLite allows a single writer. Queueing requests for one connection avoids `database is locked` errors under load.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Service status and model version |
| `POST /api/v1/score` | Score a transaction and log the decision |
| `GET /api/v1/audit/{transaction_id}` | Every logged decision for a transaction, newest first |

Request, with `features` shortened (training writes complete examples to `artifacts/test_payloads.json`):

```json
{
  "transaction_id": 3519956,
  "TransactionAmt": 6.517,
  "features": {"C1": 28.0, "C8": 21.0, "C4": 11.0}
}
```

Response to the complete version, with all 227 features. The shortened request above scores only 0.668 and returns `MANUAL_REVIEW`, because the other features are filled with medians.

```json
{
  "transaction_id": 3519956,
  "fraud_probability": 0.9876357913017273,
  "decision": "BLOCK",
  "reasons": [
    {"feature": "C1", "value": 28.0, "shap_value": 1.2808001041412354},
    {"feature": "C8", "value": 21.0, "shap_value": 0.9895725846290588},
    {"feature": "C4", "value": 11.0, "shap_value": 0.775830090045929}
  ],
  "model_version": "xgb-v1.0.0",
  "latency_ms": 24.359
}
```

`shap_value` is how strongly a feature pushed the score towards fraud, in log-odds. Amounts of zero or less, and `NaN` or infinite values, are rejected with HTTP 422.

### Configuration

Override any setting with an environment variable of the same name.

| Variable | Default |
|---|---|
| `DATABASE_URL` | `sqlite+aiosqlite:///./fraud_audit.db` |
| `MODEL_PATH` | `artifacts/xgb_fraud_model.joblib` |
| `METADATA_PATH` | `artifacts/model_metadata.json` |

## Limitations

- **Features must be computed by the caller.** The API does not accept raw transactions. It fills any missing feature with its training median without warning, so an incomplete request can look safer than it is.
- **No authentication.** Keep the service on your own machine or behind a gateway.
- **Anonymised features.** Kaggle does not say what most columns, such as `C1` or `V70`, mean, so SHAP reasons name the column but can't fully explain it.
