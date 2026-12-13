from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from uuid import uuid4

import pandas as pd
from fastapi import HTTPException
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from app.data import json_safe
from app.models import MODEL_NAMES, create_pipeline

executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="datamind-train")
_lock = Lock()
_jobs: dict[str, dict] = {}
_artifacts: dict[str, dict] = {}


def _stringify_categories(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        result[column] = result[column].map(
            lambda value: str(value) if not pd.isna(value) else float("nan")
        )
    return result


def _train(job_id: str, frame: pd.DataFrame, target: str, model_name: str, test_size: float):
    with _lock:
        _jobs[job_id]["status"] = "running"
    try:
        if model_name not in MODEL_NAMES:
            raise ValueError(f"model must be one of {sorted(MODEL_NAMES)}.")
        if target not in frame.columns:
            raise ValueError(f"Target column '{target}' does not exist.")
        if frame[target].isna().any():
            raise ValueError("The target column contains missing values; clean them before training.")
        if frame[target].nunique() < 2:
            raise ValueError("The target column must contain at least two classes.")
        if not 0.1 <= test_size <= 0.5:
            raise ValueError("test_size must be between 0.1 and 0.5.")

        features = frame.drop(columns=[target])
        labels = frame[target]
        if features.empty:
            raise ValueError("At least one feature column is required.")
        categorical_features = features.select_dtypes(exclude="number").columns.tolist()
        features = _stringify_categories(features, categorical_features)

        try:
            x_train, x_test, y_train, y_test = train_test_split(
                features,
                labels,
                test_size=test_size,
                random_state=42,
                stratify=labels,
            )
        except ValueError as exc:
            raise ValueError(f"Unable to create a stratified train/test split: {exc}") from exc

        pipeline = create_pipeline(x_train, model_name, len(x_train))
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        labels_order = pipeline.named_steps["classifier"].classes_.tolist()
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
            "f1_score": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels_order).tolist(),
            "class_labels": labels_order,
            "test_rows": int(len(y_test)),
            "train_rows": int(len(y_train)),
        }
        with _lock:
            _artifacts[job_id] = {
                "pipeline": pipeline,
                "features": list(features.columns),
                "categorical_features": categorical_features,
                "target": target,
                "model": model_name,
            }
            _jobs[job_id].update(status="completed", result=json_safe(metrics))
    except Exception as exc:
        with _lock:
            _jobs[job_id].update(status="failed", error=str(exc))


def start_training(frame: pd.DataFrame, target: str, model_name: str, test_size: float) -> dict:
    if model_name not in MODEL_NAMES:
        raise HTTPException(status_code=422, detail=f"model must be one of {sorted(MODEL_NAMES)}.")
    if not 0.1 <= test_size <= 0.5:
        raise HTTPException(status_code=422, detail="test_size must be between 0.1 and 0.5.")

    job_id = str(uuid4())
    with _lock:
        _jobs[job_id] = {"job_id": job_id, "status": "queued"}
    executor.submit(_train, job_id, frame.copy(), target, model_name, test_size)
    return {"job_id": job_id, "status": "queued"}


def get_job(job_id: str) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Training job not found.")
        return json_safe(job.copy())


def predict(job_id: str, frame: pd.DataFrame) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        artifact = _artifacts.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Training job not found.")
        if job["status"] != "completed" or artifact is None:
            raise HTTPException(status_code=409, detail="The training job has not completed successfully.")
        model = artifact["pipeline"]
        expected_features = artifact["features"]
        categorical_features = artifact["categorical_features"]

    missing = [column for column in expected_features if column not in frame.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Prediction file is missing required feature columns: {missing}.")
    try:
        prediction_frame = _stringify_categories(frame[expected_features], categorical_features)
        values = model.predict(prediction_frame).tolist()
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Could not generate predictions: {exc}") from exc

    return json_safe(
        {
            "job_id": job_id,
            "model": artifact["model"],
            "predictions": values,
            "rows": len(values),
        }
    )
