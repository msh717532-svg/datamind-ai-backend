# DataMind AI Backend

FastAPI backend for CSV/XLSX/XLS data exploration, preprocessing, classification training, and predictions.

## Requirements and setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API is available at `http://localhost:8000`; interactive OpenAPI documentation is at `http://localhost:8000/docs`.

Configure allowed frontend origins with a comma-separated environment variable. By default, `http://localhost:3000` and `http://localhost:5173` are allowed:

```bash
CORS_ORIGINS=https://your-frontend.example.com uvicorn app.main:app
```

`MAX_UPLOAD_BYTES` sets the upload-size limit (default 25 MiB). `MAX_PREPROCESS_ROWS` limits the number of records returned by `/preprocess` (default 50,000).

## API

Every file endpoint expects a multipart form upload in the `file` field. CSV, XLSX, and XLS files are supported; uploads are size-limited, and duplicate column names and unreadable files are rejected.

| Method and path | Form fields | Result |
| --- | --- | --- |
| `GET /health` | — | Service health |
| `POST /analyze` | `file` | Shape, column types, missing values, duplicate-row count, numeric and categorical summaries |
| `POST /preprocess` | `file`, `missing_strategy`, `encoding`, `scaling`, `fill_value` | Processed records, resulting column types, shape, and settings |
| `POST /train` | `file`, `target`, `model`, `test_size` | `202 Accepted` with a `job_id` |
| `GET /train/{job_id}` | — | `queued`, `running`, `completed` with measured metrics, or `failed` with an error |
| `POST /predict` | `job_id`, `file` | Predictions from a successfully completed training job |

Preprocessing options: `missing_strategy` is `drop`, `mean`, `median`, `most_frequent`, or `constant`; `encoding` is `onehot`, `label`, or `none`; `scaling` is `standard`, `minmax`, or `none`. Numeric columns are imputed with the selected numeric strategy; categorical columns use their most frequent value (or the constant value). The default options are median imputation, one-hot encoding, and standard scaling.

Supported `model` values are `decision_tree`, `random_forest`, `logistic_regression`, `knn`, `svm`, and `gradient_boosting`. All models are classifiers. Training rejects missing target values, targets with fewer than two classes, invalid split sizes, and splits that cannot be stratified. Precision, recall, and F1 are weighted averages; the confusion matrix class order is returned in `class_labels`. Metrics come from the actual held-out test split and are never placeholders.

For example:

```bash
curl -F 'file=@customers.csv' -F 'target=churn' \
  -F 'model=random_forest' -F 'test_size=0.2' \
  http://localhost:8000/train
curl http://localhost:8000/train/JOB_ID
curl -F 'job_id=JOB_ID' -F 'file=@new_customers.csv' \
  http://localhost:8000/predict
```

The training queue and fitted models are held in process memory, so jobs and models are lost on restart and are not shared across multiple worker processes. This lightweight setup is intended for local development and single-process deployment; use a persistent job store/model registry before scaling out.

## Tests

```bash
pip install -r requirements.txt
pip install pytest httpx
python -m pytest -q
```
