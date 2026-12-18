"""Regression metrics, uncertainty summaries and row-level prediction provenance."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import FEATURES, TARGET


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    """Calculate the existing prediction metrics using scikit-learn definitions."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    mse = float(mean_squared_error(actual_values, predicted_values))
    return {
        "N": len(actual_values),
        "MSE": mse,
        "RMSE": float(math.sqrt(mse)),
        "MAE": float(mean_absolute_error(actual_values, predicted_values)),
        "R2": float(r2_score(actual_values, predicted_values)),
        "Mean_Error": float(np.mean(predicted_values - actual_values)),
        "Negative_Predictions": int(np.sum(predicted_values < 0)),
    }


def summarize_fold_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize outer-fold variability without treating folds as new experiments."""
    frame = pd.DataFrame(fold_metrics)
    summary: dict[str, Any] = {}
    for metric in ["MSE", "RMSE", "MAE", "R2", "Mean_Error"]:
        values = frame[metric].to_numpy(dtype=float)
        standard_deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        margin = 1.96 * standard_deviation / math.sqrt(len(values)) if len(values) > 1 else 0.0
        mean = float(np.mean(values))
        summary[f"NestedCV_{metric}_Mean"] = mean
        summary[f"NestedCV_{metric}_SD"] = standard_deviation
        summary[f"NestedCV_{metric}_CI95_Low"] = mean - margin
        summary[f"NestedCV_{metric}_CI95_High"] = mean + margin
    summary["NestedCV_Folds"] = len(frame)
    summary["NestedCV_CI_Note"] = (
        "Normal-approximation descriptive interval across outer-fold scores; folds are not "
        "independent experimental replications."
    )
    return summary


def prediction_records(
    model_name: str,
    frame: pd.DataFrame,
    positions: np.ndarray,
    predictions: np.ndarray,
    evaluation_stage: str,
    fold: int | None = None,
) -> list[dict[str, Any]]:
    """Return traceable row-level predictions with error contributions."""
    records: list[dict[str, Any]] = []
    for position, predicted in zip(positions, predictions):
        row = frame.iloc[int(position)]
        actual = float(row[TARGET])
        residual = actual - float(predicted)
        record = {
            "Model": model_name,
            "Evaluation_Stage": evaluation_stage,
            "Source_Row_ID": int(row["Source_Row_ID"]),
            "Run_ID": row["Run_ID"],
            "Condition_ID": row["Condition_ID"],
            "Group_ID": row["Group_ID"],
            "Grouping_Basis": row["Grouping_Basis"],
            "Data_Origin": row["Data_Origin"],
            **{feature: float(row[feature]) for feature in FEATURES},
            "Actual_Ammonia_ppm": actual,
            "Predicted_Ammonia_ppm": float(predicted),
            "Residual_Actual_minus_Predicted": residual,
            "Absolute_Error": abs(residual),
            "Squared_Error": residual**2,
        }
        if fold is not None:
            record["Fold"] = fold
        records.append(record)
    return records
