"""Train v1 regression models with MLflow tracking and register the champion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.mp198.audit import file_sha256, load_params
from src.mp198.cleaning import clean_dataframe


def build_pipeline(
    regressor: Any,
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Create a preprocessing + regression scikit-learn Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])


def train_v1(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Run 3+ experiments on cleaned train.csv, register best v1, set champion alias."""
    params = load_params(params_path)
    raw_df = pd.read_csv(params["data"]["train_raw"])
    data_sha = file_sha256(params["data"]["train_raw"])
    clean_df = clean_dataframe(raw_df)

    features = params["model"]["features"]
    target = params["model"]["target"]
    num_feats = params["model"]["numeric_features"]
    cat_feats = params["model"]["categorical_features"]

    X = clean_df[features]
    y = clean_df[target]
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=params["model"]["test_size"],
        random_state=params["model"]["random_state"],
    )

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    experiment_name = params["mlflow"]["experiment_name"]
    mlflow.set_experiment(experiment_name)
    reg_model_name = params["mlflow"]["registered_model_name"]

    candidates = [
        ("ridge_alpha_1", Ridge(alpha=1.0)),
        (
            "rf_150_depth10",
            RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42),
        ),
        (
            "gbr_150_lr0.08",
            GradientBoostingRegressor(
                n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42
            ),
        ),
    ]

    best_run_id = None
    best_mae = float("inf")
    best_pipeline = None
    best_name = ""

    for run_name, estimator in candidates:
        pipe = build_pipeline(estimator, num_feats, cat_feats)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_val)
        val_mae = float(mean_absolute_error(y_val, preds))

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_param("data_sha256", data_sha)
            mlflow.log_param("model_type", type(estimator).__name__)
            mlflow.log_param("stage", "v1")
            mlflow.log_metric("val_mae", val_mae)
            mlflow.sklearn.log_model(
                pipe,
                name="model",
                serialization_format="cloudpickle",
            )
            print(f"Run {run_name} (id={run.info.run_id}): val_mae={val_mae:.4f}")

            if val_mae < best_mae:
                best_mae = val_mae
                best_run_id = run.info.run_id
                best_pipeline = pipe
                best_name = run_name

    # Register best v1 model and set @champion alias
    model_uri = f"runs:/{best_run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=reg_model_name)
    client = MlflowClient()
    client.set_registered_model_alias(reg_model_name, "champion", mv.version)

    # Save champion pipeline for FastAPI serving
    model_out = Path(params["model"]["model_path"])
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_out)

    print(
        f"\nBest v1: {best_name} | run_id={best_run_id} | val_mae={best_mae:.4f} "
        f"| registered={reg_model_name} v{mv.version} (@champion)"
    )
    return {
        "experiment_name": experiment_name,
        "best_run_id": best_run_id,
        "best_mae": best_mae,
        "registered_model_name": reg_model_name,
        "champion_version": int(mv.version),
    }


if __name__ == "__main__":
    train_v1()
