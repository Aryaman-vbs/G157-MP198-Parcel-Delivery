"""Data cleaning utilities for MP198 Parcel Delivery Days."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.mp198.audit import load_params


def clean_dataframe(df: pd.DataFrame, *, pin_code_fill: float | None = None) -> pd.DataFrame:
    """Clean raw parcel delivery records.

    - Drops leaking column ``days_from_tracking_page`` if present.
    - Converts Rural ``distance_km`` recorded in metres back to km (divide by 1000).
    - Replaces sentinel ``-1`` in ``pin_code_tier`` with the median valid tier.
    """
    cleaned = df.copy()

    if "days_from_tracking_page" in cleaned.columns:
        cleaned = cleaned.drop(columns=["days_from_tracking_page"])

    if {"destination", "distance_km"}.issubset(cleaned.columns):
        rural_metres = (cleaned["destination"] == "Rural") & (cleaned["distance_km"] > 5000)
        cleaned.loc[rural_metres, "distance_km"] = cleaned.loc[rural_metres, "distance_km"] / 1000.0

    if "pin_code_tier" in cleaned.columns:
        cleaned["pin_code_tier"] = cleaned["pin_code_tier"].replace(-1, np.nan)
        fill_val = (
            pin_code_fill
            if pin_code_fill is not None
            else float(cleaned["pin_code_tier"].median())
        )
        cleaned["pin_code_tier"] = cleaned["pin_code_tier"].fillna(fill_val)

    return cleaned


def run_cleaning(params_path: str | Path = "params.yaml") -> pd.DataFrame:
    """Load raw train.csv, clean it, and save to data/processed/train_clean.csv."""
    params = load_params(params_path)
    raw_df = pd.read_csv(params["data"]["train_raw"])
    clean_df = clean_dataframe(raw_df)

    out_path = Path(params["data"]["train_clean"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_path, index=False)
    print(f"Saved cleaned train data to {out_path} with shape {clean_df.shape}")
    return clean_df


if __name__ == "__main__":
    run_cleaning()
