"""Pytest suite for MP198 cleaning, validation rules, and FastAPI endpoints."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from app import main as api_main
from src.mp198.cleaning import clean_dataframe

client = TestClient(api_main.app)


def test_health_endpoint() -> None:
    """GET /health returns 200 and status ok."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_valid_and_client_rules(monkeypatch) -> None:
    """POST /predict returns a prediction for valid input and 422 for rule violations."""
    dummy = DummyRegressor(strategy="constant", constant=4.5)
    dummy.fit([[0]], [4.5])
    monkeypatch.setattr(api_main, "load_model", lambda *args, **kwargs: dummy)

    valid_payload = {
        "distance_km": 120.0,
        "weight_kg": 10.5,
        "hub_backlog": 500,
        "pin_code_tier": 2,
        "declared_value_rs": 3000.0,
        "transfers": 2,
        "service": "standard",
        "destination": "Metro",
    }
    ok_resp = client.post("/predict", json=valid_payload)
    assert ok_resp.status_code == 200
    assert ok_resp.json()["prediction"] == 4.5

    # Rule 1: weight_kg > 55 must return 422
    heavy_payload = {**valid_payload, "weight_kg": 55.1}
    assert client.post("/predict", json=heavy_payload).status_code == 422

    # Rule 2: distance_km < 2.5 must return 422
    short_payload = {**valid_payload, "distance_km": 2.4}
    assert client.post("/predict", json=short_payload).status_code == 422


def test_clean_dataframe_fixes_issues() -> None:
    """Cleaning drops leaking column, fixes Rural metre mixup, and replaces -1 sentinel."""
    df = pd.DataFrame(
        {
            "record_id": ["R1", "R2"],
            "date": ["2026-01-01", "2026-01-02"],
            "distance_km": [500.0, 250000.0],
            "weight_kg": [5.0, 10.0],
            "hub_backlog": [100, 200],
            "pin_code_tier": [2, -1],
            "declared_value_rs": [1000.0, 2000.0],
            "transfers": [1, 2],
            "service": ["standard", "express"],
            "destination": ["Metro", "Rural"],
            "days_from_tracking_page": [3.0, 6.0],
            "delivery_days": [3.1, 6.0],
        }
    )
    cleaned = clean_dataframe(df)
    assert "days_from_tracking_page" not in cleaned.columns
    assert cleaned.loc[1, "distance_km"] == 250.0
    assert cleaned.loc[1, "pin_code_tier"] == 2.0
