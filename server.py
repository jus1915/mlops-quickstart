from __future__ import annotations

import os
import threading
import time
from typing import List

import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_URI = os.getenv("MODEL_URI", "models:/demo_autoencoder/Production")
MODEL_REFRESH_SECONDS = int(os.getenv("MODEL_REFRESH_SECONDS", "300"))

app = FastAPI(title="Demo Autoencoder API", version="0.1.0")

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: mlflow.pyfunc.PyFuncModel | None = None
_MODEL_TIMESTAMP = 0.0


class PredictionRequest(BaseModel):
    records: List[dict]


def _load_model() -> mlflow.pyfunc.PyFuncModel:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    return mlflow.pyfunc.load_model(MODEL_URI)


def _get_model(force: bool = False) -> mlflow.pyfunc.PyFuncModel:
    global _MODEL_CACHE, _MODEL_TIMESTAMP
    if force:
        with _MODEL_LOCK:
            _MODEL_CACHE = _load_model()
            _MODEL_TIMESTAMP = time.time()
            return _MODEL_CACHE

    if _MODEL_CACHE is None or (time.time() - _MODEL_TIMESTAMP) > MODEL_REFRESH_SECONDS:
        with _MODEL_LOCK:
            if _MODEL_CACHE is None or (time.time() - _MODEL_TIMESTAMP) > MODEL_REFRESH_SECONDS:
                _MODEL_CACHE = _load_model()
                _MODEL_TIMESTAMP = time.time()

    return _MODEL_CACHE  # type: ignore[return-value]


@app.on_event("startup")
def warm_model() -> None:
    _get_model(force=True)


@app.get("/health")
def healthcheck():
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/predict")
def predict(request: PredictionRequest):
    if not request.records:
        raise HTTPException(status_code=400, detail="records list cannot be empty")

    frame = pd.DataFrame(request.records)
    model = _get_model()
    predictions = model.predict(frame)
    return {
        "reconstruction_error": predictions["reconstruction_error"].tolist(),
        "record_count": len(request.records),
    }


@app.post("/reload")
def reload_model():
    _get_model(force=True)
    return {"status": "reloaded", "model_uri": MODEL_URI}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
