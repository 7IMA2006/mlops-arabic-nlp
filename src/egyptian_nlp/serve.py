from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from . import predict

app = FastAPI(title="mlops-arabic-nlp", version="0.1.0")


class PredictRequest(BaseModel):
    text: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict_dialect(req: PredictRequest) -> dict:
    return predict.predict(req.text)
