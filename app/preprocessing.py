import pandas as pd
from fastapi import HTTPException
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from app.config import MAX_PREPROCESS_ROWS
from app.data import json_safe

MISSING_STRATEGIES = {"drop", "mean", "median", "most_frequent", "constant"}
ENCODINGS = {"onehot", "label", "none"}
SCALERS = {"standard", "minmax", "none"}


def preprocess_frame(
    frame: pd.DataFrame,
    missing_strategy: str,
    encoding: str,
    scaling: str,
    fill_value: str,
) -> dict:
    if missing_strategy not in MISSING_STRATEGIES:
        raise HTTPException(status_code=422, detail=f"missing_strategy must be one of {sorted(MISSING_STRATEGIES)}.")
    if encoding not in ENCODINGS:
        raise HTTPException(status_code=422, detail=f"encoding must be one of {sorted(ENCODINGS)}.")
    if scaling not in SCALERS:
        raise HTTPException(status_code=422, detail=f"scaling must be one of {sorted(SCALERS)}.")

    result = frame.copy()
    numeric_columns = result.select_dtypes(include="number").columns.tolist()
    categorical_columns = result.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    if missing_strategy == "drop":
        result = result.dropna().copy()
    else:
        for column in result.columns:
            if not result[column].isna().any():
                continue
            if missing_strategy == "constant":
                value = fill_value
            elif missing_strategy == "most_frequent" or column in categorical_columns:
                modes = result[column].mode(dropna=True)
                value = modes.iloc[0] if not modes.empty else (fill_value if missing_strategy == "constant" else "missing")
            elif missing_strategy == "mean":
                value = result[column].mean()
            else:
                value = result[column].median()
            result[column] = result[column].fillna(value)

    if result.empty:
        raise HTTPException(status_code=422, detail="Preprocessing removed all rows.")

    if encoding == "onehot" and categorical_columns:
        existing = [column for column in categorical_columns if column in result.columns]
        result = pd.get_dummies(result, columns=existing, dtype=int)
    elif encoding == "label":
        for column in categorical_columns:
            if column not in result.columns:
                continue
            values = result[column].astype(str)
            categories = sorted(values.unique())
            category_codes = {value: index for index, value in enumerate(categories)}
            result[column] = values.map(category_codes).astype("int64")

    scale_columns = [column for column in numeric_columns if column in result.columns]
    if scaling != "none" and scale_columns:
        scaler = StandardScaler() if scaling == "standard" else MinMaxScaler()
        result.loc[:, scale_columns] = scaler.fit_transform(result[scale_columns])

    if len(result) > MAX_PREPROCESS_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"Preprocessed output exceeds the {MAX_PREPROCESS_ROWS}-row response limit.",
        )

    records = result.astype(object).where(pd.notna(result), None).to_dict(orient="records")
    return json_safe(
        {
            "shape": {"rows": int(result.shape[0]), "columns": int(result.shape[1])},
            "columns": list(result.columns),
            "data_types": {column: str(dtype) for column, dtype in result.dtypes.items()},
            "processed_data": records,
            "settings": {
                "missing_strategy": missing_strategy,
                "encoding": encoding,
                "scaling": scaling,
            },
        }
    )
