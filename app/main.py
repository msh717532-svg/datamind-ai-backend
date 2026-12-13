from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.analysis import analyze_frame
from app.config import CORS_ORIGINS
from app.data import read_upload
from app.preprocessing import preprocess_frame
from app.training import get_job, predict, start_training

app = FastAPI(
    title="DataMind AI API",
    description="Data analysis, preprocessing, classification training, and prediction.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    frame = await read_upload(file)
    return analyze_frame(frame)


@app.post("/preprocess")
async def preprocess(
    file: UploadFile = File(...),
    missing_strategy: str = Form("median"),
    encoding: str = Form("onehot"),
    scaling: str = Form("standard"),
    fill_value: str = Form("0"),
):
    frame = await read_upload(file)
    return preprocess_frame(frame, missing_strategy, encoding, scaling, fill_value)


@app.post("/train", status_code=202)
async def train(
    file: UploadFile = File(...),
    target: str = Form(...),
    model: str = Form("random_forest"),
    test_size: float = Form(0.2),
):
    frame = await read_upload(file)
    return start_training(frame, target, model, test_size)


@app.get("/train/{job_id}")
async def training_status(job_id: str):
    return get_job(job_id)


@app.post("/predict")
async def prediction(
    job_id: str = Form(...),
    file: UploadFile = File(...),
):
    frame = await read_upload(file)
    return predict(job_id, frame)
