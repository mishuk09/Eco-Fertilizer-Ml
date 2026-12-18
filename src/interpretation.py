"""Predictive parameter importance, effects, interactions and bounded search."""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import FEATURES, TARGET, RunConfig
from .output import file_safe_name
from .visualization import (
    plot_effect_curves,
    plot_feed_specific_surfaces,
    plot_interaction_strength,
    plot_parameter_importance,
)


@dataclass
class InterpretationResults:
    """Tables supporting the operating-parameter research objective."""

    importance: pd.DataFrame
    effects: pd.DataFrame
    interactions: pd.DataFrame
    bounded_search: pd.DataFrame
    shap_importance: pd.DataFrame


def parameter_influence(
    frame: pd.DataFrame,
    holdout_index: np.ndarray,
    fitted_models: dict[str, Any],
    config: RunConfig,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Calculate locked-test permutation importance after configurations freeze."""
    X_holdout = frame.iloc[holdout_index][FEATURES]
    y_holdout = frame.iloc[holdout_index][TARGET]
    repeats = min(config.permutation_repeats, 10) if config.quick else config.permutation_repeats
    rows: list[dict[str, object]] = []
    for model_name, estimator in fitted_models.items():
        logger.info("Permutation importance after final evaluation: %s", model_name)
        result = permutation_importance(
            estimator,
            X_holdout,
            y_holdout,
            scoring="neg_mean_squared_error",
            n_repeats=repeats,
            random_state=config.random_state,
            n_jobs=config.n_jobs,
        )
        for feature_index, feature in enumerate(FEATURES):
            samples = result.importances[feature_index]
            standard_deviation = (
                float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0
            )
            mean = float(np.mean(samples))
            margin = (
                1.96 * standard_deviation / math.sqrt(len(samples))
                if len(samples) > 1
                else 0.0
            )
            rows.append(
                {
                    "Model": model_name,
                    "Method": "Permutation importance (increase in MSE)",
                    "Feature": feature,
                    "Importance_Mean": mean,
                    "Importance_SD": standard_deviation,
                    "Importance_CI95_Low": mean - margin,
                    "Importance_CI95_High": mean + margin,
                    "Repeats": len(samples),
                    "Uncertainty_Note": (
                        "Variability across repeated permutations on the locked real test set; "
                        "not full sampling or model-parameter uncertainty."
                    ),
                }
            )
        underlying = estimator.named_steps.get("model")
        if hasattr(underlying, "feature_importances_") and len(
            underlying.feature_importances_
        ) == len(FEATURES):
            for feature, importance in zip(FEATURES, underlying.feature_importances_):
                rows.append(
                    {
                        "Model": model_name,
                        "Method": "Tree impurity importance (supporting only)",
                        "Feature": feature,
                        "Importance_Mean": float(importance),
                        "Importance_SD": np.nan,
                        "Importance_CI95_Low": np.nan,
                        "Importance_CI95_High": np.nan,
                        "Repeats": np.nan,
                        "Uncertainty_Note": (
                            "Model-specific supporting measure; not causal evidence."
                        ),
                    }
                )
    return pd.DataFrame(rows)


def optional_shap_analysis(
    fitted_models: dict[str, Any],
    X_holdout: pd.DataFrame,
    enabled: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Return optional tree SHAP summaries without making SHAP a core dependency."""
    if not enabled:
        return pd.DataFrame(columns=["Model", "Feature", "Mean_Absolute_SHAP"])
    try:
        import shap  # type: ignore
    except ImportError:
        logger.warning("SHAP requested but not installed; continuing without SHAP")
        return pd.DataFrame(columns=["Model", "Feature", "Mean_Absolute_SHAP"])
    rows: list[dict[str, object]] = []
    for model_name in ["Random Forest", "Decision Tree"]:
        estimator = fitted_models.get(model_name)
        if estimator is None:
            continue
        explainer = shap.TreeExplainer(estimator.named_steps["model"])
        shap_values = np.asarray(explainer.shap_values(X_holdout))
        for feature, value in zip(FEATURES, np.mean(np.abs(shap_values), axis=0)):
            rows.append(
                {
                    "Model": model_name,
                    "Feature": feature,
                    "Mean_Absolute_SHAP": float(value),
                }
            )
    return pd.DataFrame(rows)


def _feature_grids(frame: pd.DataFrame, points: int) -> dict[str, np.ndarray]:
    return {
        "Temperature_C": np.linspace(
            frame["Temperature_C"].min(), frame["Temperature_C"].max(), points
        ),
        "Feed_Rate_rpm": np.sort(frame["Feed_Rate_rpm"].unique()),
        "Pressure_kPa": np.sort(frame["Pressure_kPa"].unique()),
    }


def effect_and_interaction_analysis(
    frame: pd.DataFrame,
    holdout_index: np.ndarray,
    fitted_models: dict[str, Any],
    config: RunConfig,
    figures_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate model-based main effects and descriptive non-additive interactions."""
    reference = frame.iloc[holdout_index][FEATURES].copy()
    points = min(config.temperature_grid_points, 31) if config.quick else config.temperature_grid_points
    grids = _feature_grids(frame, points)
    effect_rows: list[dict[str, object]] = []
    interaction_rows: list[dict[str, object]] = []

    for model_name, estimator in fitted_models.items():
        logger.info("Predictive effects and interactions: %s", model_name)
        model_effect_rows: list[dict[str, object]] = []
        grand_mean = float(np.mean(estimator.predict(reference)))
        main_effects: dict[str, np.ndarray] = {}

        for feature in FEATURES:
            means: list[float] = []
            for value in grids[feature]:
                changed = reference.copy()
                changed[feature] = value
                predictions = estimator.predict(changed)
                prediction_sd = float(np.std(predictions, ddof=1))
                prediction_se = prediction_sd / math.sqrt(len(predictions))
                mean = float(np.mean(predictions))
                means.append(mean)
                record = {
                    "Model": model_name,
                    "Feature": feature,
                    "Grid_Value": float(value),
                    "Mean_Predicted_Ammonia_ppm": mean,
                    "SD_Predicted_Ammonia_ppm": prediction_sd,
                    "Mean_SE_Predicted_Ammonia_ppm": prediction_se,
                    "Mean_CI95_Low_Predicted_Ammonia_ppm": mean - 1.96 * prediction_se,
                    "Mean_CI95_High_Predicted_Ammonia_ppm": mean + 1.96 * prediction_se,
                    "Reference_Set": "locked real test observations",
                    "Uncertainty_Note": (
                        "Descriptive uncertainty in the reference-distribution mean; not a "
                        "full model-parameter confidence interval."
                    ),
                }
                effect_rows.append(record)
                model_effect_rows.append(record)
            main_effects[feature] = np.asarray(means)

        plot_effect_curves(
            pd.DataFrame(model_effect_rows),
            model_name,
            figures_dir / f"effects_{file_safe_name(model_name)}.png",
        )
        plot_feed_specific_surfaces(
            frame,
            estimator,
            model_name,
            points,
            figures_dir / f"surfaces_{file_safe_name(model_name)}.png",
        )

        for first, second in itertools.combinations(FEATURES, 2):
            surface = np.empty((len(grids[first]), len(grids[second])))
            for first_index, first_value in enumerate(grids[first]):
                for second_index, second_value in enumerate(grids[second]):
                    changed = reference.copy()
                    changed[first] = first_value
                    changed[second] = second_value
                    surface[first_index, second_index] = float(
                        np.mean(estimator.predict(changed))
                    )
            non_additive = (
                surface
                - main_effects[first][:, None]
                - main_effects[second][None, :]
                + grand_mean
            )
            interaction_rmse = float(np.sqrt(np.mean(non_additive**2)))
            surface_sd = float(np.std(surface, ddof=1)) if surface.size > 1 else 0.0
            interaction_rows.append(
                {
                    "Model": model_name,
                    "Feature_1": first,
                    "Feature_2": second,
                    "Feature_Pair": f"{first} × {second}",
                    "Interaction_RMSE_ppm": interaction_rmse,
                    "Normalized_Interaction": (
                        interaction_rmse / surface_sd if surface_sd > 0 else np.nan
                    ),
                    "Grid_Combinations": int(surface.size),
                    "Interpretation_Note": (
                        "Descriptive non-additive model prediction component within observed "
                        "factor support; not a causal interaction test."
                    ),
                }
            )

    effects = pd.DataFrame(effect_rows)
    interactions = pd.DataFrame(interaction_rows)
    plot_interaction_strength(
        interactions, figures_dir / "parameter_interactions.png"
    )
    return effects, interactions


def bounded_operating_search(
    frame: pd.DataFrame,
    fitted_models: dict[str, Any],
    config: RunConfig,
) -> pd.DataFrame:
    """Search only observed feed-pressure combinations and temperature support."""
    temperature = np.linspace(
        frame["Temperature_C"].min(),
        frame["Temperature_C"].max(),
        max(config.temperature_grid_points, 101),
    )
    observed_pairs = frame[["Feed_Rate_rpm", "Pressure_kPa"]].drop_duplicates()
    candidates = pd.DataFrame(
        [
            (temp, feed, pressure)
            for feed, pressure in observed_pairs.itertuples(index=False, name=None)
            for temp in temperature
        ],
        columns=FEATURES,
    )
    rows: list[dict[str, object]] = []
    for model_name, estimator in fitted_models.items():
        prediction = estimator.predict(candidates)
        minimum_index = int(np.argmin(prediction))
        minimum = candidates.iloc[minimum_index]
        rows.append(
            {
                "Model": model_name,
                "Solution": "Minimum model-predicted candidate",
                **minimum.to_dict(),
                "Predicted_Ammonia_ppm": float(prediction[minimum_index]),
                "Prediction_Is_Nonnegative": bool(prediction[minimum_index] >= 0),
                "Domain": "observed temperature support and feed-pressure combinations only",
                "Validation_Status": "Requires physical experimental validation",
            }
        )
        nonnegative = np.flatnonzero(prediction >= 0)
        if len(nonnegative):
            index = int(nonnegative[np.argmin(prediction[nonnegative])])
            candidate = candidates.iloc[index]
            rows.append(
                {
                    "Model": model_name,
                    "Solution": "Lowest nonnegative model-predicted candidate (not clipped)",
                    **candidate.to_dict(),
                    "Predicted_Ammonia_ppm": float(prediction[index]),
                    "Prediction_Is_Nonnegative": True,
                    "Domain": "observed temperature support and feed-pressure combinations only",
                    "Validation_Status": "Requires physical experimental validation",
                }
            )
    return pd.DataFrame(rows)


def run_interpretation(
    frame: pd.DataFrame,
    holdout_index: np.ndarray,
    fitted_models: dict[str, Any],
    config: RunConfig,
    figures_dir: Path,
    logger: logging.Logger,
) -> InterpretationResults:
    """Run interpretation only after training and locked-test evaluation complete."""
    importance = parameter_influence(
        frame, holdout_index, fitted_models, config, logger
    )
    plot_parameter_importance(
        importance, figures_dir / "parameter_importance.png"
    )
    effects, interactions = effect_and_interaction_analysis(
        frame,
        holdout_index,
        fitted_models,
        config,
        figures_dir,
        logger,
    )
    bounded = bounded_operating_search(frame, fitted_models, config)
    shap_importance = optional_shap_analysis(
        fitted_models,
        frame.iloc[holdout_index][FEATURES],
        config.with_shap,
        logger,
    )
    return InterpretationResults(
        importance=importance,
        effects=effects,
        interactions=interactions,
        bounded_search=bounded,
        shap_importance=shap_importance,
    )
