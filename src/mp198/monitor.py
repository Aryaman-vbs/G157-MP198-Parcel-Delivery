"""Drift monitoring (PSI), v2 retraining, promotion rule, and holdout predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from src.mp198.audit import file_sha256, load_params
from src.mp198.cleaning import clean_dataframe
from src.mp198.train import build_pipeline


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Compute 10-bin Population Stability Index (PSI) between expected and actual."""
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected.dropna().values, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected.dropna().values, bins=edges)
    act_counts, _ = np.histogram(actual.dropna().values, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def run_monitoring_and_retrain(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Compute PSI, group MAEs, retrain v2, apply promotion rule, and predict holdout."""
    params = load_params(params_path)
    train_raw = pd.read_csv(params["data"]["train_raw"])
    train_clean = clean_dataframe(train_raw)
    later_df = pd.read_csv(params["data"]["later_raw"])
    holdout_df = pd.read_csv(params["data"]["holdout_features"])
    data_sha = file_sha256(params["data"]["train_raw"])

    features = params["model"]["features"]
    target = params["model"]["target"]
    num_feats = params["model"]["numeric_features"]
    cat_feats = params["model"]["categorical_features"]

    # Load v1 champion model
    v1_model = joblib.load(params["model"]["model_path"])

    # 1. PSI for every numeric column
    psi_bins = int(params["monitoring"]["psi_bins"])
    psi_scores = {
        col: round(compute_psi(train_clean[col], later_df[col], bins=psi_bins), 4)
        for col in num_feats
    }
    most_drifted = max(psi_scores, key=psi_scores.get)
    print("PSI scores:", psi_scores)
    print("Most drifted feature:", most_drifted)

    # 2. v1 MAE on later.csv per destination
    later_preds_v1 = v1_model.predict(later_df[features])
    later_df = later_df.copy()
    later_df["v1_pred"] = later_preds_v1
    mae_by_group: dict[str, float] = {}
    for grp in ["Metro", "Tier-2", "Rural"]:
        sub = later_df[later_df["destination"] == grp]
        mae_by_group[grp] = round(float(mean_absolute_error(sub[target], sub["v1_pred"])), 4)
    worst_group = max(mae_by_group, key=mae_by_group.get)
    print("v1 MAE by destination:", mae_by_group)
    print("Worst served group:", worst_group)

    # 3. Sort later.csv by date, retrain v2 on train_clean + first 70% of later.csv
    later_sorted = later_df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * float(params["monitoring"]["retrain_train_frac"]))
    later_train = later_sorted.iloc[:split_idx]
    later_check = later_sorted.iloc[split_idx:]

    combined_train = pd.concat(
        [train_clean[features + [target]], later_train[features + [target]]],
        ignore_index=True,
    )

    v2_model = build_pipeline(Ridge(alpha=1.0), num_feats, cat_feats)
    v2_model.fit(combined_train[features], combined_train[target])

    mae_v1_check = round(
        float(mean_absolute_error(later_check[target], v1_model.predict(later_check[features]))),
        4,
    )
    mae_v2_check = round(
        float(mean_absolute_error(later_check[target], v2_model.predict(later_check[features]))),
        4,
    )

    min_imp = float(params["monitoring"]["promotion_min_improvement"])
    should_promote = mae_v2_check <= (1.0 - min_imp) * mae_v1_check
    decision = "promote" if should_promote else "keep"
    print(f"Check MAE -> v1: {mae_v1_check}, v2: {mae_v2_check}, decision: {decision}")

    # Log v2 to MLflow & register version 2
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
    reg_model_name = params["mlflow"]["registered_model_name"]

    with mlflow.start_run(run_name="v2_retrain_ridge") as run:
        mlflow.log_param("data_sha256", data_sha)
        mlflow.log_param("model_type", "Ridge")
        mlflow.log_param("stage", "v2")
        mlflow.log_metric("mae_v1_check", mae_v1_check)
        mlflow.log_metric("mae_v2_check", mae_v2_check)
        mlflow.sklearn.log_model(
            v2_model,
            name="model",
            serialization_format="cloudpickle",
        )
        v2_run_id = run.info.run_id

    mv2 = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=reg_model_name)
    client = MlflowClient()
    if should_promote:
        client.set_registered_model_alias(reg_model_name, "champion", mv2.version)
        joblib.dump(v2_model, params["model"]["model_path"])
        champion_version = int(mv2.version)
        champion_model = v2_model
    else:
        champion_version = 1
        champion_model = v1_model

    # 4. Predict holdout_features.csv using @champion
    holdout_preds = champion_model.predict(holdout_df[features])
    pred_df = pd.DataFrame(
        {
            "record_id": holdout_df["record_id"],
            "prediction": np.round(holdout_preds, 4),
        }
    )
    out_path = Path(params["data"]["predictions_out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_path, index=False)
    print(f"Saved {len(pred_df)} holdout predictions to {out_path}")

    return {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": mae_v1_check,
        "mae_v2_on_check": mae_v2_check,
        "decision": decision,
        "champion_version": champion_version,
    }


if __name__ == "__main__":
    run_monitoring_and_retrain()
