"""Audit raw train.csv for the seven data quality issues."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def audit_data(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Inspect train.csv against later.csv and holdout_features.csv for all 7 issues."""
    params = load_params(params_path)
    train_df = pd.read_csv(params["data"]["train_raw"])
    later_df = pd.read_csv(params["data"]["later_raw"])
    holdout_df = pd.read_csv(params["data"]["holdout_features"])

    print(f"train.csv shape: {train_df.shape}")
    print(f"later.csv shape: {later_df.shape}")
    print(f"holdout_features.csv shape: {holdout_df.shape}")
    print(f"train.csv sha256: {file_sha256(params['data']['train_raw'])}\n")

    # 1. Leaking column
    extra_cols = [c for c in train_df.columns if c not in holdout_df.columns and c != "delivery_days"]
    print("1. LEAKING COLUMN candidates (in train, not in holdout):", extra_cols)
    for col in extra_cols:
        if pd.api.types.is_numeric_dtype(train_df[col]):
            corr = train_df[col].corr(train_df["delivery_days"])
            mae = (train_df[col] - train_df["delivery_days"]).abs().mean()
            print(f"   {col}: corr={corr:.6f}, mean_abs_diff={mae:.6f}")

    # 2. Unit mixup (grouped by destination)
    print("\n2. UNIT MIXUP check (by destination):")
    num_cols = params["model"]["numeric_features"]
    for col in num_cols:
        stats = train_df.groupby("destination")[col].agg(["min", "mean", "max"])
        ratios = stats["mean"] / stats["mean"].median()
        if (ratios > 5).any() or (ratios < 0.2).any():
            print(f"   [SUSPECT] {col}:\n{stats}\n")
        else:
            print(f"   [OK] {col}: means={stats['mean'].round(2).to_dict()}")

    # 3. Sentinel values
    print("\n3. SENTINEL VALUE check:")
    for col in num_cols:
        vc = train_df[col].value_counts()
        top_val, top_cnt = vc.index[0], int(vc.iloc[0])
        neg_cnt = int((train_df[col] < 0).sum())
        suspects = vc[vc.index.isin([-1, -999, -9999, 999, 9999, 99999])]
        if neg_cnt > 0 or not suspects.empty or top_cnt > 10:
            print(f"   {col}: top={top_val} (count={top_cnt}), neg_count={neg_cnt}, suspects={suspects.to_dict()}")

    # 4. Duplicate rows
    exact_dups = int(train_df.duplicated().sum())
    id_dups = int(train_df["record_id"].duplicated().sum())
    print(f"\n4. DUPLICATE ROWS: exact={exact_dups}, record_id_dups={id_dups}")

    # 5. Stuck sensor (sorted by date)
    print("\n5. STUCK SENSOR check (longest consecutive run when sorted by date):")
    sorted_df = train_df.sort_values("date").reset_index(drop=True)
    for col in num_cols:
        vals = sorted_df[col]
        runs = (vals != vals.shift()).cumsum()
        run_lengths = sorted_df.groupby(runs).agg(
            value=(col, "first"),
            count=(col, "size"),
            start_date=("date", "first"),
            end_date=("date", "last"),
        )
        longest = run_lengths.sort_values("count", ascending=False).iloc[0]
        print(f"   {col}: longest_run={int(longest['count'])} rows, value={longest['value']}, "
              f"start={longest['start_date']}, end={longest['end_date']}")

    # 6. Target typos
    print("\n6. TARGET TYPOS check:")
    y_sorted = np.sort(train_df["delivery_days"].dropna().values)
    print(f"   min={y_sorted[0]}, p95={np.percentile(y_sorted, 95):.2f}, p99={np.percentile(y_sorted, 99):.2f}, max={y_sorted[-1]}")
    print(f"   top 15 values: {y_sorted[-15:]}")

    # 7. Spelling variants
    print("\n7. SPELLING VARIANTS check:")
    for col in ["service", "destination"]:
        print(f"   train[{col}]: {train_df[col].value_counts(dropna=False).to_dict()}")
        print(f"   later[{col}]: {later_df[col].value_counts(dropna=False).to_dict()}")

    return {"exact_dups": exact_dups}


if __name__ == "__main__":
    audit_data()
