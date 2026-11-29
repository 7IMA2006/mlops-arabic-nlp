from __future__ import annotations

import os,secrets,time
from fastapi import FastAPI,Depends,Header,HTTPException
from pydantic import BaseModel,Field,field_validator,ConfigDict
from fastapi.responses import PlainTextResponse
from .metrics import Metrics

from . import predict

app = FastAPI(title="mlops-arabic-nlp", version="0.2.0")
metrics=Metrics()


@app.middleware('http')
async def observe_http(request,call_next):
    started=time.monotonic();status=500
    try:
        response=await call_next(request);status=response.status_code
        return response
    finally:
        metrics.observe(request.url.path,status,time.monotonic()-started)



class PredictRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    text: str=Field(min_length=1,max_length=4000)

    @field_validator('text')
    @classmethod
    def not_blank(cls,value):
        from .data import normalize_key
        if not normalize_key(value):raise ValueError('Text must have nonblank normalized content')
        return value


def authorize(x_api_key: str | None=Header(default=None)):
    expected=os.environ.get('ENLP_API_KEY','')
    if not expected:raise HTTPException(503,'Set ENLP_API_KEY before enabling predictions')
    if not x_api_key or not secrets.compare_digest(x_api_key.encode('utf-8'),expected.encode('utf-8')):raise HTTPException(401,'Invalid API key')


@app.get("/health")
def health() -> dict:
    try:predict.load_model()
    except Exception:raise HTTPException(503,'Model unavailable')
    return {"status": "ok"}


@app.post("/predict",dependencies=[Depends(authorize)])
def predict_dialect(req: PredictRequest) -> dict:
    try:return predict.predict(req.text)
    except predict.InvalidText:raise HTTPException(422,'Invalid text')
    except predict.ModelUnavailable:raise HTTPException(503,'Model unavailable')


@app.get('/metrics',dependencies=[Depends(authorize)],response_class=PlainTextResponse)
def operational_metrics():
    return metrics.render()
