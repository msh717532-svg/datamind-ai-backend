from io import BytesIO
import math
import zipfile

import pandas as pd
from fastapi import HTTPException, UploadFile
from openpyxl.utils.exceptions import InvalidFileException
from xlrd.biffh import XLRDError

from app.config import MAX_UPLOAD_BYTES

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


async def read_upload(file: UploadFile) -> pd.DataFrame:
    filename = (file.filename or "").strip()
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a CSV, XLSX, or XLS file.",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        if extension == ".csv":
            frame = pd.read_csv(BytesIO(content))
        else:
            frame = pd.read_excel(BytesIO(content), engine="openpyxl" if extension == ".xlsx" else "xlrd")
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        ValueError,
        OSError,
        zipfile.BadZipFile,
        InvalidFileException,
        XLRDError,
    ) as exc:
        raise HTTPException(status_code=422, detail=f"Could not read the uploaded file: {exc}") from exc

    if frame.empty:
        raise HTTPException(status_code=422, detail="The uploaded file has no data rows.")
    if len(frame.columns) == 0:
        raise HTTPException(status_code=422, detail="The uploaded file has no columns.")
    if frame.columns.duplicated().any():
        raise HTTPException(status_code=422, detail="Column names must be unique.")
    frame.columns = [str(column) for column in frame.columns]
    return frame


def json_safe(value):
    """Convert NumPy/pandas values and missing values into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    if pd.isna(value):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
