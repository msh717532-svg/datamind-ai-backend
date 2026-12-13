from io import BytesIO
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def csv_upload(data: bytes, filename: str = "data.csv"):
    return {"file": (filename, BytesIO(data), "text/csv")}


def test_health_and_analysis():
    assert client.get("/health").json() == {"status": "ok"}
    response = client.post(
        "/analyze",
        files=csv_upload(b"feature,label\n1,a\n2,b\n2,b\n"),
    )
    assert response.status_code == 200
    result = response.json()
    assert result["shape"] == {"rows": 3, "columns": 2}
    assert result["duplicate_rows"] == 1
    assert result["data_types"]["feature"] == "int64"


def test_upload_validation_and_preprocess():
    unsupported = client.post("/analyze", files=csv_upload(b"a\n1\n", "data.txt"))
    assert unsupported.status_code == 415

    response = client.post(
        "/preprocess",
        files=csv_upload(b"number,group\n1,a\n,b\n3,a\n"),
        data={"missing_strategy": "median", "encoding": "onehot", "scaling": "none"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["shape"]["rows"] == 3
    assert "group_a" in body["columns"]
    assert body["processed_data"][1]["number"] == 2.0


def test_excel_analysis():
    content = BytesIO()
    pd.DataFrame({"value": [1, 2], "label": ["a", "b"]}).to_excel(content, index=False)
    response = client.post(
        "/analyze",
        files={"file": ("sample.xlsx", BytesIO(content.getvalue()), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert response.status_code == 200
    assert response.json()["shape"] == {"rows": 2, "columns": 2}


@pytest.mark.parametrize(
    "model_name",
    ["decision_tree", "random_forest", "logistic_regression", "knn", "svm", "gradient_boosting"],
)
def test_train_job_metrics_and_predictions(model_name):
    frame = pd.DataFrame(
        {
            "feature": list(range(30)),
            "category": ["a", "b"] * 15,
            "label": ["low"] * 15 + ["high"] * 15,
        }
    )
    csv_bytes = frame.to_csv(index=False).encode()
    response = client.post(
        "/train",
        files=csv_upload(csv_bytes),
        data={"target": "label", "model": model_name, "test_size": "0.2"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    for _ in range(100):
        result = client.get(f"/train/{job_id}").json()
        if result["status"] in {"completed", "failed"}:
            break
        time.sleep(0.02)
    assert result["status"] == "completed", result
    assert set(result["result"]) >= {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "confusion_matrix",
        "class_labels",
    }

    new_data = pd.DataFrame({"feature": [100, 101], "category": ["a", "new"]})
    prediction = client.post(
        "/predict",
        data={"job_id": job_id},
        files=csv_upload(new_data.to_csv(index=False).encode()),
    )
    assert prediction.status_code == 200
    assert len(prediction.json()["predictions"]) == 2


def test_unknown_job_and_bad_target():
    unknown = client.get("/train/not-a-job")
    assert unknown.status_code == 404

    response = client.post(
        "/train",
        files=csv_upload(b"feature,label\n1,a\n2,b\n3,a\n4,b\n"),
        data={"target": "missing", "model": "decision_tree"},
    )
    job_id = response.json()["job_id"]
    for _ in range(100):
        result = client.get(f"/train/{job_id}").json()
        if result["status"] in {"completed", "failed"}:
            break
        time.sleep(0.02)
    assert result["status"] == "failed"
    assert "does not exist" in result["error"]
