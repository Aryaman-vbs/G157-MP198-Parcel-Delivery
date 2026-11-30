"""FastAPI prediction service for MP198 Parcel Delivery Days."""

from __future__ import annotations

import json
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        return json.dumps(payload)


def configure_logger() -> logging.Logger:
    """Configure stdout JSON logger for predictions."""
    log = logging.getLogger("mp198.api")
    log.setLevel(logging.INFO)
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        log.addHandler(handler)
    log.propagate = False
    return log


logger = configure_logger()

app = FastAPI(title="MP198 Parcel Delivery Days API", version="1.0.0")


class PredictRequest(BaseModel):
    """Input features for delivery_days prediction with client validation rules."""

    distance_km: float = Field(..., ge=2.5, description="Distance in km (must be >= 2.5)")
    weight_kg: float = Field(..., gt=0, le=55.0, description="Parcel weight in kg (must be <= 55)")
    hub_backlog: int = Field(..., ge=0)
    pin_code_tier: int = Field(..., ge=1, le=3)
    declared_value_rs: float = Field(..., ge=0)
    transfers: int = Field(..., ge=0)
    service: Literal["standard", "express", "economy"]
    destination: Literal["Metro", "Tier-2", "Rural"]


class PredictResponse(BaseModel):
    """Prediction response payload."""

    prediction: float


@lru_cache(maxsize=1)
def load_model(model_path: str | None = None) -> Any:
    """Load the serialized scikit-learn pipeline once."""
    path = Path(model_path or os.getenv("MODEL_PATH", "models/model.joblib"))
    return joblib.load(path)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint for Kubernetes probes."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Predict parcel delivery days and emit one JSON log line to stdout."""
    model = load_model()
    row = pd.DataFrame([request.model_dump()])
    pred = float(model.predict(row)[0])

    logger.info(
        "prediction_served",
        extra={
            "extra_fields": {
                "service": request.service,
                "destination": request.destination,
                "prediction": round(pred, 4),
            }
        },
    )
    return PredictResponse(prediction=pred)
