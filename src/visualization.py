"""Publication-oriented figures generated from saved analytical results."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .config import FEATURES, TARGET
from .output import file_safe_name


def plot_parameter_importance(importance: pd.DataFrame, output_path: Path) -> None:
    """Plot model-agnostic permutation importance with permutation variability."""
    data = importance[importance["Method"].str.startswith("Permutation")].copy()
    models = data["Model"].unique()
    figure, axes = plt.subplots(
        math.ceil(len(models) / 2),
        2,
        figsize=(12, 4 * math.ceil(len(models) / 2)),
        squeeze=False,
    )
    for axis, model_name in zip(axes.flat, models):
        subset = data[data["Model"] == model_name].sort_values("Importance_Mean")
        axis.barh(
            subset["Feature"],
            subset["Importance_Mean"],
            xerr=subset["Importance_SD"],
            color="#4472C4",
            alpha=0.85,
        )
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(model_name)
        axis.set_xlabel("Increase in locked-test MSE after permutation")
    for axis in axes.flat[len(models) :]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_effect_curves(data: pd.DataFrame, model_name: str, output_path: Path) -> None:
    """Plot model-based main effects over observed feature support."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = {
        "Temperature_C": "Temperature (°C)",
        "Feed_Rate_rpm": "Feed rate (rpm)",
        "Pressure_kPa": "Pressure (kPa)",
    }
    for axis, feature in zip(axes, FEATURES):
        subset = data[data["Feature"] == feature]
        axis.plot(
            subset["Grid_Value"],
            subset["Mean_Predicted_Ammonia_ppm"],
            marker="o" if len(subset) <= 5 else None,
            color="#4472C4",
        )
        axis.fill_between(
            subset["Grid_Value"],
            subset["Mean_CI95_Low_Predicted_Ammonia_ppm"],
            subset["Mean_CI95_High_Predicted_Ammonia_ppm"],
            color="#4472C4",
            alpha=0.15,
            label="Descriptive 95% interval for mean",
        )
        axis.set_xlabel(labels[feature])
        axis.set_ylabel("Mean predicted ammonia (ppm)")
        axis.grid(alpha=0.25)
    figure.suptitle(f"Predictive parameter effects: {model_name}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_feed_specific_surfaces(
    frame: pd.DataFrame,
    estimator: Pipeline,
    model_name: str,
    grid_points: int,
    output_path: Path,
) -> None:
    """Plot interpolated temperature-pressure surfaces at observed feed levels."""
    feed_levels = np.sort(frame["Feed_Rate_rpm"].unique())
    temperature = np.linspace(
        frame["Temperature_C"].min(), frame["Temperature_C"].max(), grid_points
    )
    figure = plt.figure(figsize=(7 * len(feed_levels), 6))
    for position, feed_rate in enumerate(feed_levels, start=1):
        observed = frame[np.isclose(frame["Feed_Rate_rpm"], feed_rate)]
        pressure = np.linspace(
            observed["Pressure_kPa"].min(),
            observed["Pressure_kPa"].max(),
            grid_points,
        )
        temperature_grid, pressure_grid = np.meshgrid(temperature, pressure)
        grid = pd.DataFrame(
            {
                "Temperature_C": temperature_grid.ravel(),
                "Feed_Rate_rpm": np.full(temperature_grid.size, feed_rate),
                "Pressure_kPa": pressure_grid.ravel(),
            }
        )
        predictions = estimator.predict(grid).reshape(temperature_grid.shape)
        axis = figure.add_subplot(1, len(feed_levels), position, projection="3d")
        axis.plot_surface(
            temperature_grid,
            pressure_grid,
            predictions,
            cmap="viridis",
            alpha=0.75,
            linewidth=0,
        )
        axis.scatter(
            observed["Temperature_C"],
            observed["Pressure_kPa"],
            observed[TARGET],
            color="red",
            s=16,
            label="Observed",
        )
        axis.set_xlabel("Temperature (°C)")
        axis.set_ylabel("Pressure (kPa)")
        axis.set_zlabel("Ammonia (ppm)")
        axis.set_title(f"Feed rate = {feed_rate:g} rpm")
        axis.legend(loc="upper right")
    figure.suptitle(
        f"Model-estimated feed-specific response surfaces: {model_name}\n"
        "Surfaces interpolate within each feed level's observed pressure range"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_interaction_strength(interactions: pd.DataFrame, output_path: Path) -> None:
    """Plot descriptive, prediction-based pairwise interaction magnitudes."""
    models = interactions["Model"].unique()
    figure, axes = plt.subplots(
        math.ceil(len(models) / 2),
        2,
        figsize=(12, 4 * math.ceil(len(models) / 2)),
        squeeze=False,
    )
    for axis, model_name in zip(axes.flat, models):
        subset = interactions[interactions["Model"] == model_name]
        axis.barh(
            subset["Feature_Pair"],
            subset["Interaction_RMSE_ppm"],
            color="#70AD47",
        )
        axis.set_title(model_name)
        axis.set_xlabel("Non-additive prediction component (RMSE, ppm)")
        axis.grid(axis="x", alpha=0.25)
    for axis in axes.flat[len(models) :]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def create_evaluation_figures(
    comparison: pd.DataFrame,
    holdout_predictions: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Preserve comparison, table and per-model diagnostic figures."""
    valid = comparison.copy().sort_values("Validation_MSE")

    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.barh(valid["Model"], valid["Validation_MSE"], color="#4472C4")
    axis.invert_yaxis()
    axis.set_xlabel("Fixed real-validation MSE")
    axis.set_title("Model selection on the 31-row real validation partition")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        figures_dir / "model_comparison.png", dpi=300, bbox_inches="tight"
    )
    plt.close(figure)

    table_columns = [
        "Model",
        "Validation_MSE",
        "Validation_RMSE",
        "Validation_MAE",
        "Validation_R2",
        "Test_MSE",
        "Test_R2",
    ]
    table_data = valid[table_columns].copy()
    for column in table_columns[1:]:
        table_data[column] = table_data[column].map(lambda value: f"{value:.5f}")
    figure, axis = plt.subplots(figsize=(15, 1.8 + 0.55 * len(table_data)))
    axis.axis("off")
    table = axis.table(
        cellText=table_data.values,
        colLabels=[
            "Model",
            "Validation MSE",
            "Validation RMSE",
            "Validation MAE",
            "Validation R²",
            "Test MSE",
            "Test R²",
        ],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.28, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.4)
    for column in range(len(table_columns)):
        table[(0, column)].set_facecolor("#1F4E78")
        table[(0, column)].set_text_props(color="white", weight="bold")
    figure.tight_layout()
    figure.savefig(
        figures_dir / "model_comparison_table.png", dpi=300, bbox_inches="tight"
    )
    plt.close(figure)

    for model_name in valid["Model"].tolist():
        subset = holdout_predictions[holdout_predictions["Model"] == model_name]
        if subset.empty:
            continue
        actual = subset["Actual_Ammonia_ppm"]
        predicted = subset["Predicted_Ammonia_ppm"]
        residual = subset["Residual_Actual_minus_Predicted"]
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        low = min(float(actual.min()), float(predicted.min()))
        high = max(float(actual.max()), float(predicted.max()))
        axes[0].scatter(actual, predicted, color="#4472C4", alpha=0.8)
        axes[0].plot([low, high], [low, high], "k--", linewidth=1)
        axes[0].set_xlabel("Observed ammonia (ppm)")
        axes[0].set_ylabel("Predicted ammonia (ppm)")
        axes[0].set_title("Observed vs predicted")
        axes[1].scatter(predicted, residual, color="#C55A11", alpha=0.8)
        axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
        axes[1].set_xlabel("Predicted ammonia (ppm)")
        axes[1].set_ylabel("Residual: observed − predicted (ppm)")
        axes[1].set_title("Residual diagnostic")
        figure.suptitle(model_name)
        figure.tight_layout()
        figure.savefig(
            figures_dir / f"diagnostic_{file_safe_name(model_name)}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(figure)
