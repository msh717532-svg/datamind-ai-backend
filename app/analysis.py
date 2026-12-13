import pandas as pd

from app.data import json_safe


def analyze_frame(frame: pd.DataFrame) -> dict:
    missing_count = frame.isna().sum()
    numeric = frame.select_dtypes(include="number")
    categorical = frame.select_dtypes(exclude="number")
    return json_safe(
        {
            "shape": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
            "columns": list(frame.columns),
            "data_types": {column: str(dtype) for column, dtype in frame.dtypes.items()},
            "missing_values": {
                column: {
                    "count": int(missing_count[column]),
                    "percentage": round(float(missing_count[column] / len(frame) * 100), 2),
                }
                for column in frame.columns
            },
            "duplicate_rows": int(frame.duplicated().sum()),
            "numeric_summary": numeric.describe().to_dict(),
            "categorical_summary": categorical.describe().to_dict(),
        }
    )
