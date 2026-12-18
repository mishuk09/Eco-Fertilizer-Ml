"""Post-augmentation train/validation splitting and locked-real-test evaluation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, train_test_split

from .augmentation import generate_training_rows
from .config import FEATURES, ML_MODEL_NAMES, TARGET, RunConfig
from .evaluation import prediction_records, regression_metrics
from .historical_reference import build_historical_mse_reference
from .models import build_ml_model_specs
from .splitting import PrimarySplit, create_development_split


@dataclass
class TrainingResults:
    """Fitted models and traceable post-augmentation-split artifacts."""

    fitted_models: dict[str, Any]
    comparison: pd.DataFrame
    validation_predictions: pd.DataFrame
    holdout_predictions: pd.DataFrame
    best_parameters: dict[str, Any]
    selection: dict[str, Any]
    historical_reference: dict[str, Any]
    split_assignments: pd.DataFrame
    leakage_audit: dict[str, Any]
    validation_training_synthetic_provenance: pd.DataFrame
    synthetic_training_provenance: pd.DataFrame
    augmentation_fit_summary: pd.DataFrame
    hyperparameter_validation_results: pd.DataFrame
    mlp_hyperparameter_analysis: pd.DataFrame
    augmentation_summary: dict[str, Any]


def _readable_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    return {key.removeprefix("pipeline__"): value for key, value in parameters.items()}


def _development_xy(
    frame: pd.DataFrame, positions: np.ndarray
) -> tuple[pd.DataFrame, pd.Series]:
    selected = frame.iloc[positions]
    source_ids = selected["Source_Row_ID"].to_numpy()
    X = selected[FEATURES].copy()
    X.index = source_ids
    y = pd.Series(selected[TARGET].to_numpy(), index=source_ids, name=TARGET)
    return X, y


def build_post_augmentation_pool(
    frame: pd.DataFrame,
    primary: PrimarySplit,
    config: RunConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Augment all 157 real development rows before any validation split."""
    development = frame.iloc[primary.development_index].copy()
    real_pool = development[
        ["Source_Row_ID", "Condition_ID", "Group_ID", *FEATURES, TARGET]
    ].copy()
    real_pool.insert(0, "Pool_Row_ID", [f"REAL_{value}" for value in real_pool["Source_Row_ID"]])
    real_pool.insert(1, "Data_Origin", "Original")
    real_pool.insert(2, "Augmentation_Method", "none")

    if not config.augmentation_enabled:
        return real_pool.reset_index(drop=True), pd.DataFrame()

    X_development, y_development = _development_xy(frame, primary.development_index)
    synthetic = generate_training_rows(
        X_development,
        y_development,
        str(config.augmentation_method),
        config.random_state,
        synthetic_ratio=config.synthetic_ratio,
        gan_epochs=config.gan_epochs,
        ctgan_epochs=config.ctgan_epochs,
    )
    generation_metadata = dict(synthetic.attrs)
    synthetic = synthetic.reset_index(drop=True)
    synthetic.attrs.update(generation_metadata)
    synthetic.insert(0, "Pool_Row_ID", [f"SYN_{index + 1:04d}" for index in range(len(synthetic))])
    synthetic["Source_Row_ID"] = pd.NA
    synthetic["Condition_ID"] = pd.NA
    synthetic["Group_ID"] = pd.NA
    combined = pd.concat([real_pool, synthetic], ignore_index=True, sort=False)
    return combined, synthetic


def split_post_augmentation_pool(
    pool: pd.DataFrame, config: RunConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Perform the requested shuffled 80/20 row split after augmentation."""
    positions = np.arange(len(pool), dtype=int)
    training, validation = train_test_split(
        positions,
        test_size=config.post_augmentation_validation_fraction,
        random_state=config.random_state,
        shuffle=True,
    )
    return np.sort(training), np.sort(validation)


def split_real_only_pool(
    frame: pd.DataFrame,
    pool: pd.DataFrame,
    primary: PrimarySplit,
    config: RunConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Use the exact group-disjoint 126/31 development split for real-only."""
    if config.augmentation_enabled:
        raise ValueError("The fixed real-only split cannot be used with augmentation")
    development = create_development_split(frame, primary, config)
    training_ids = set(frame.iloc[development.training_index]["Source_Row_ID"])
    validation_ids = set(frame.iloc[development.validation_index]["Source_Row_ID"])
    pool_source_ids = pd.to_numeric(pool["Source_Row_ID"], errors="raise").astype(int)
    training = np.flatnonzero(pool_source_ids.isin(training_ids).to_numpy())
    validation = np.flatnonzero(pool_source_ids.isin(validation_ids).to_numpy())
    if len(training) != 126 or len(validation) != 31:
        raise RuntimeError(
            "Real-only split did not reproduce the required 126/31 allocation"
        )
    return np.sort(training), np.sort(validation)


def _origin_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    origins: pd.Series,
    origin: str,
) -> dict[str, Any]:
    mask = (
        origins.ne("Original").to_numpy()
        if origin == "Synthetic"
        else origins.eq(origin).to_numpy()
    )
    if not mask.any():
        return {"N": 0, "MSE": np.nan, "RMSE": np.nan, "MAE": np.nan, "R2": np.nan}
    metrics = regression_metrics(actual[mask], predicted[mask])
    return {key: metrics[key] for key in ["N", "MSE", "RMSE", "MAE", "R2"]}


def _pool_prediction_records(
    model_name: str,
    rows: pd.DataFrame,
    predictions: np.ndarray,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for (_, row), predicted in zip(rows.iterrows(), predictions):
        actual = float(row[TARGET])
        residual = actual - float(predicted)
        records.append(
            {
                "Model": model_name,
                "Evaluation_Stage": "post_augmentation_validation",
                "Pool_Row_ID": row["Pool_Row_ID"],
                "Source_Row_ID": row.get("Source_Row_ID", pd.NA),
                "Data_Origin": row["Data_Origin"],
                "Augmentation_Method": row.get("Augmentation_Method", "none"),
                **{feature: float(row[feature]) for feature in FEATURES},
                "Actual_Ammonia_ppm": actual,
                "Predicted_Ammonia_ppm": float(predicted),
                "Residual_Actual_minus_Predicted": residual,
                "Absolute_Error": abs(residual),
                "Squared_Error": residual**2,
            }
        )
    return records


def _parse_parent_ids(row: pd.Series) -> set[int]:
    identifiers: set[int] = set()
    columns = [
        "Parent_Source_Row_ID",
        "Neighbour_Source_Row_ID",
        "Parent_Source_Row_IDs_Left",
        "Parent_Source_Row_IDs_Right",
    ]
    for column in columns:
        if column not in row or pd.isna(row[column]):
            continue
        for item in str(row[column]).split("|"):
            item = item.strip()
            if not item:
                continue
            try:
                identifiers.add(int(float(item)))
            except ValueError:
                continue
    return identifiers


def _post_split_audit(
    pool: pd.DataFrame,
    training: np.ndarray,
    validation: np.ndarray,
    primary: PrimarySplit,
    config: RunConfig,
) -> dict[str, Any]:
    train_rows = pool.iloc[training]
    validation_rows = pool.iloc[validation]
    keys = FEATURES + [TARGET]
    train_keys = {tuple(values) for values in train_rows[keys].to_numpy(dtype=float)}
    validation_keys = [tuple(values) for values in validation_rows[keys].to_numpy(dtype=float)]
    validation_exact_matches = int(sum(key in train_keys for key in validation_keys))

    real_training_ids = set(
        pd.to_numeric(
            train_rows.loc[train_rows["Data_Origin"] == "Original", "Source_Row_ID"],
            errors="coerce",
        ).dropna().astype(int)
    )
    real_validation_ids = set(
        pd.to_numeric(
            validation_rows.loc[
                validation_rows["Data_Origin"] == "Original", "Source_Row_ID"
            ],
            errors="coerce",
        ).dropna().astype(int)
    )
    real_training_groups = set(
        train_rows.loc[train_rows["Data_Origin"] == "Original", "Group_ID"].dropna()
    )
    real_validation_groups = set(
        validation_rows.loc[
            validation_rows["Data_Origin"] == "Original", "Group_ID"
        ].dropna()
    )

    validation_parent_crossings = 0
    for _, row in validation_rows[validation_rows["Data_Origin"] != "Original"].iterrows():
        if _parse_parent_ids(row) & real_training_ids:
            validation_parent_crossings += 1
    training_parent_crossings = 0
    for _, row in train_rows[train_rows["Data_Origin"] != "Original"].iterrows():
        if _parse_parent_ids(row) & real_validation_ids:
            training_parent_crossings += 1

    return {
        **primary.audit,
        "cleaning_before_primary_split": True,
        "locked_test_created_before_augmentation": True,
        "augmentation_before_training_validation_split": bool(config.augmentation_enabled),
        "augmentation_source_rows": len(primary.development_index),
        "post_augmentation_pool_rows": len(pool),
        "post_augmentation_training_rows": len(training),
        "post_augmentation_validation_rows": len(validation),
        "post_augmentation_validation_fraction": config.post_augmentation_validation_fraction,
        "development_split_strategy": (
            "shuffled row split after augmentation"
            if config.augmentation_enabled
            else "exact 126/31 group-disjoint real-only split"
        ),
        "training_real_rows": int((train_rows["Data_Origin"] == "Original").sum()),
        "training_synthetic_rows": int((train_rows["Data_Origin"] != "Original").sum()),
        "validation_real_rows": int((validation_rows["Data_Origin"] == "Original").sum()),
        "validation_synthetic_rows": int((validation_rows["Data_Origin"] != "Original").sum()),
        "validation_rows_exactly_matching_training_feature_target": validation_exact_matches,
        "validation_synthetic_rows_with_traceable_parent_in_training": validation_parent_crossings,
        "training_synthetic_rows_with_traceable_parent_in_validation": training_parent_crossings,
        "real_training_validation_group_overlap": len(
            real_training_groups.intersection(real_validation_groups)
        ),
        "all_real_development_rows_exposed_to_generation_before_validation_split": bool(config.augmentation_enabled),
        "generative_parent_traceability": (
            "Unavailable for GAN/CTGAN; the generator was fitted to all 157 development rows"
            if config.augmentation_method in {"gan-exploratory", "ctgan-exploratory"}
            else "Audited where parent identifiers are emitted"
        ),
        "validation_independent_of_augmentation": not config.augmentation_enabled,
        "test_data_origin": "Original real only",
        "test_used_for_hyperparameter_or_model_selection": False,
        "methodological_status": (
            "Deliberate sensitivity experiment; augmented validation is not an unbiased generalisation estimate"
            if config.augmentation_enabled
            else "Real-only reference with exact group-disjoint 126/31 development split"
        ),
    }


def _fit_validation_search(
    model_name: str,
    estimator: Any,
    parameter_grid: dict[str, list[Any]],
    training_rows: pd.DataFrame,
    validation_rows: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[
    Any,
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, float],
]:
    X_train = training_rows[FEATURES]
    y_train = training_rows[TARGET]
    X_validation = validation_rows[FEATURES]
    y_validation = validation_rows[TARGET]
    best_estimator: Any | None = None
    best_parameters: dict[str, Any] | None = None
    best_metrics: dict[str, Any] | None = None
    candidate_rows: list[dict[str, Any]] = []
    mlp_candidate_rows: list[dict[str, Any]] = []
    candidate_fit_seconds = 0.0
    training_evaluation_seconds = 0.0
    validation_evaluation_seconds = 0.0
    for candidate_number, parameters in enumerate(ParameterGrid(parameter_grid), start=1):
        candidate = clone(estimator).set_params(**parameters)
        fit_started = time.perf_counter()
        candidate.fit(X_train, y_train)
        current_candidate_fit_seconds = time.perf_counter() - fit_started
        candidate_fit_seconds += current_candidate_fit_seconds
        training_evaluation_started = time.perf_counter()
        training_prediction = candidate.predict(X_train)
        training_metrics = regression_metrics(
            y_train.to_numpy(), training_prediction
        )
        training_real_metrics = _origin_metrics(
            y_train.to_numpy(),
            training_prediction,
            training_rows["Data_Origin"],
            "Original",
        )
        training_synthetic_metrics = _origin_metrics(
            y_train.to_numpy(),
            training_prediction,
            training_rows["Data_Origin"],
            "Synthetic",
        )
        candidate_training_evaluation_seconds = (
            time.perf_counter() - training_evaluation_started
        )
        training_evaluation_seconds += candidate_training_evaluation_seconds
        validation_evaluation_started = time.perf_counter()
        prediction = candidate.predict(X_validation)
        metrics = regression_metrics(y_validation.to_numpy(), prediction)
        real_metrics = _origin_metrics(
            y_validation.to_numpy(), prediction, validation_rows["Data_Origin"], "Original"
        )
        synthetic_metrics = _origin_metrics(
            y_validation.to_numpy(),
            prediction,
            validation_rows["Data_Origin"],
            "Synthetic",
        )
        candidate_validation_evaluation_seconds = (
            time.perf_counter() - validation_evaluation_started
        )
        validation_evaluation_seconds += candidate_validation_evaluation_seconds
        candidate_rows.append(
            {
                "Model": model_name,
                "Candidate": candidate_number,
                "Parameters": _readable_parameters(parameters),
                "Candidate_Fit_Seconds": current_candidate_fit_seconds,
                "Candidate_Training_Evaluation_Seconds": candidate_training_evaluation_seconds,
                "Candidate_Validation_Evaluation_Seconds": candidate_validation_evaluation_seconds,
                **{f"Training_{key}": value for key, value in training_metrics.items()},
                **{
                    f"Training_RealOnly_{key}": value
                    for key, value in training_real_metrics.items()
                },
                **{
                    f"Training_SyntheticOnly_{key}": value
                    for key, value in training_synthetic_metrics.items()
                },
                **{f"Validation_{key}": value for key, value in metrics.items()},
                **{f"Validation_RealOnly_{key}": value for key, value in real_metrics.items()},
                "Training_Rows": len(training_rows),
                "Training_Real_Rows": int((training_rows["Data_Origin"] == "Original").sum()),
                "Training_Synthetic_Rows": int((training_rows["Data_Origin"] != "Original").sum()),
                "Validation_Real_Rows": int((validation_rows["Data_Origin"] == "Original").sum()),
                "Validation_Synthetic_Rows": int((validation_rows["Data_Origin"] != "Original").sum()),
            }
        )
        if model_name == "Multi-Layer Perceptron":
            readable = _readable_parameters(parameters)
            hidden_layers = tuple(readable["model__hidden_layer_sizes"])
            mlp_candidate_rows.append(
                {
                    "Model": model_name,
                    "Candidate": candidate_number,
                    "Hidden_Layer_Sizes": "x".join(str(value) for value in hidden_layers),
                    "Hidden_Layer_Count": len(hidden_layers),
                    "Hidden_Unit_Count": int(sum(hidden_layers)),
                    "Alpha": float(readable["model__alpha"]),
                    **{
                        f"Training_{key}": value
                        for key, value in training_metrics.items()
                    },
                    **{
                        f"Training_RealOnly_{key}": value
                        for key, value in training_real_metrics.items()
                    },
                    **{
                        f"Training_SyntheticOnly_{key}": value
                        for key, value in training_synthetic_metrics.items()
                    },
                    **{f"Validation_{key}": value for key, value in metrics.items()},
                    **{
                        f"Validation_RealOnly_{key}": value
                        for key, value in real_metrics.items()
                    },
                    **{
                        f"Validation_SyntheticOnly_{key}": value
                        for key, value in synthetic_metrics.items()
                    },
                    "Training_Rows": len(training_rows),
                    "Training_Real_Rows": int(
                        (training_rows["Data_Origin"] == "Original").sum()
                    ),
                    "Training_Synthetic_Rows": int(
                        (training_rows["Data_Origin"] != "Original").sum()
                    ),
                    "Validation_Real_Rows": int(
                        (validation_rows["Data_Origin"] == "Original").sum()
                    ),
                    "Validation_Synthetic_Rows": int(
                        (validation_rows["Data_Origin"] != "Original").sum()
                    ),
                }
            )
        if best_metrics is None or float(metrics["MSE"]) < float(best_metrics["MSE"]):
            best_estimator = candidate
            best_parameters = parameters
            best_metrics = metrics
    if best_estimator is None or best_parameters is None or best_metrics is None:
        raise RuntimeError(f"No hyperparameter candidate fitted for {model_name}")
    logger.info(
        "Selected %s setting by validation MSE %.8f",
        model_name,
        float(best_metrics["MSE"]),
    )
    return (
        best_estimator,
        best_parameters,
        best_metrics,
        candidate_rows,
        mlp_candidate_rows,
        {
            "candidate_fit_seconds": candidate_fit_seconds,
            "training_evaluation_seconds": training_evaluation_seconds,
            "validation_evaluation_seconds": validation_evaluation_seconds,
            "hyperparameter_candidates": float(len(candidate_rows)),
        },
    )


def evaluate_models(
    frame: pd.DataFrame,
    primary: PrimarySplit,
    config: RunConfig,
    logger: logging.Logger,
) -> TrainingResults:
    """Evaluate the fixed real-only baseline or a post-augmentation split."""
    pool, synthetic = build_post_augmentation_pool(frame, primary, config)
    generation_metadata = dict(synthetic.attrs)
    if config.augmentation_enabled:
        training_positions, validation_positions = split_post_augmentation_pool(
            pool, config
        )
        validation_label = "post-augmentation validation partition"
        validation_warning = (
            "Validation is not independent when augmentation precedes splitting."
        )
    else:
        training_positions, validation_positions = split_real_only_pool(
            frame, pool, primary, config
        )
        validation_label = "fixed group-disjoint real validation partition"
        validation_warning = "No augmentation contamination; operating groups are disjoint."
    training_rows = pool.iloc[training_positions].copy()
    validation_rows = pool.iloc[validation_positions].copy()
    pool["Post_Augmentation_Split"] = "training"
    pool.loc[validation_positions, "Post_Augmentation_Split"] = "validation"
    if not synthetic.empty:
        synthetic = pool[pool["Data_Origin"] != "Original"].copy()
        synthetic.attrs.update(generation_metadata)

    test = primary.holdout_index
    test_frame = frame.iloc[test]
    X_test = test_frame[FEATURES]
    y_test = test_frame[TARGET]

    specifications = build_ml_model_specs(config)
    fitted_models: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []
    validation_prediction_rows: list[dict[str, Any]] = []
    test_prediction_rows: list[dict[str, Any]] = []
    parameter_log: dict[str, Any] = {}
    candidate_rows: list[dict[str, Any]] = []
    mlp_candidate_rows: list[dict[str, Any]] = []
    augmentation_rows: list[dict[str, Any]] = []

    for model_name, (base_estimator, parameter_grid) in specifications.items():
        model_workflow_started = time.perf_counter()
        logger.info("Post-augmentation validation search: %s", model_name)
        (
            validation_estimator,
            best_params,
            validation_metrics,
            rows,
            mlp_rows,
            search_timing,
        ) = _fit_validation_search(
            model_name,
            base_estimator,
            parameter_grid,
            training_rows,
            validation_rows,
            logger,
        )
        candidate_rows.extend(rows)
        mlp_candidate_rows.extend(mlp_rows)
        selected_validation_started = time.perf_counter()
        validation_prediction = validation_estimator.predict(validation_rows[FEATURES])
        selected_validation_prediction_seconds = (
            time.perf_counter() - selected_validation_started
        )
        validation_prediction_rows.extend(
            _pool_prediction_records(model_name, validation_rows, validation_prediction)
        )
        validation_real_metrics = _origin_metrics(
            validation_rows[TARGET].to_numpy(),
            validation_prediction,
            validation_rows["Data_Origin"],
            "Original",
        )
        validation_synthetic_metrics = _origin_metrics(
            validation_rows[TARGET].to_numpy(),
            validation_prediction,
            validation_rows["Data_Origin"],
            "Synthetic",
        )

        selection_training_prediction = validation_estimator.predict(
            training_rows[FEATURES]
        )
        selection_training_metrics = regression_metrics(
            training_rows[TARGET].to_numpy(), selection_training_prediction
        )
        selection_training_real_metrics = _origin_metrics(
            training_rows[TARGET].to_numpy(),
            selection_training_prediction,
            training_rows["Data_Origin"],
            "Original",
        )
        selection_training_synthetic_metrics = _origin_metrics(
            training_rows[TARGET].to_numpy(),
            selection_training_prediction,
            training_rows["Data_Origin"],
            "Synthetic",
        )

        final_estimator = clone(base_estimator).set_params(**best_params)
        final_refit_started = time.perf_counter()
        final_estimator.fit(pool[FEATURES], pool[TARGET])
        final_refit_fit_seconds = time.perf_counter() - final_refit_started
        fitted_models[model_name] = final_estimator
        final_refit_prediction = final_estimator.predict(pool[FEATURES])
        final_refit_metrics = regression_metrics(
            pool[TARGET].to_numpy(), final_refit_prediction
        )
        final_refit_real_metrics = _origin_metrics(
            pool[TARGET].to_numpy(),
            final_refit_prediction,
            pool["Data_Origin"],
            "Original",
        )
        final_refit_synthetic_metrics = _origin_metrics(
            pool[TARGET].to_numpy(),
            final_refit_prediction,
            pool["Data_Origin"],
            "Synthetic",
        )
        test_prediction_started = time.perf_counter()
        test_prediction = final_estimator.predict(X_test)
        test_prediction_seconds = time.perf_counter() - test_prediction_started
        test_metrics = regression_metrics(y_test.to_numpy(), test_prediction)
        test_prediction_rows.extend(
            prediction_records(model_name, frame, test, test_prediction, "locked_real_test")
        )

        strategy = str(config.augmentation_method) if config.augmentation_enabled else "Real only"
        comparison_rows.append(
            {
                "Model": model_name,
                "Training_Strategy": strategy,
                "Hyperparameter_Search_Fit_Seconds": search_timing[
                    "candidate_fit_seconds"
                ],
                "Hyperparameter_Search_Training_Evaluation_Seconds": search_timing[
                    "training_evaluation_seconds"
                ],
                "Hyperparameter_Search_Validation_Evaluation_Seconds": search_timing[
                    "validation_evaluation_seconds"
                ],
                "Selected_Validation_Prediction_Seconds": selected_validation_prediction_seconds,
                "Final_Refit_Fit_Seconds": final_refit_fit_seconds,
                "Test_Prediction_Seconds": test_prediction_seconds,
                "Model_Workflow_Seconds": time.perf_counter() - model_workflow_started,
                **{
                    f"SelectionTraining_{key}": value
                    for key, value in selection_training_metrics.items()
                },
                **{
                    f"SelectionTraining_RealOnly_{key}": value
                    for key, value in selection_training_real_metrics.items()
                },
                **{
                    f"SelectionTraining_SyntheticOnly_{key}": value
                    for key, value in selection_training_synthetic_metrics.items()
                },
                **{f"Validation_{key}": value for key, value in validation_metrics.items()},
                **{f"Validation_RealOnly_{key}": value for key, value in validation_real_metrics.items()},
                **{f"Validation_SyntheticOnly_{key}": value for key, value in validation_synthetic_metrics.items()},
                **{
                    f"FinalRefitTraining_{key}": value
                    for key, value in final_refit_metrics.items()
                },
                **{
                    f"FinalRefitTraining_RealOnly_{key}": value
                    for key, value in final_refit_real_metrics.items()
                },
                **{
                    f"FinalRefitTraining_SyntheticOnly_{key}": value
                    for key, value in final_refit_synthetic_metrics.items()
                },
                **{f"Test_{key}": value for key, value in test_metrics.items()},
                "Hyperparameter_Candidates": len(rows),
                "PostAug_Training_Rows": len(training_rows),
                "PostAug_Training_Real_Rows": int((training_rows["Data_Origin"] == "Original").sum()),
                "PostAug_Training_Synthetic_Rows": int((training_rows["Data_Origin"] != "Original").sum()),
                "PostAug_Validation_Rows": len(validation_rows),
                "PostAug_Validation_Real_Rows": int((validation_rows["Data_Origin"] == "Original").sum()),
                "PostAug_Validation_Synthetic_Rows": int((validation_rows["Data_Origin"] != "Original").sum()),
                "Real_Development_Rows_Final": len(primary.development_index),
                "Synthetic_Training_Rows_Final": len(synthetic),
                "Real_Test_Rows": len(test),
                "Validation_Data_Origin": (
                    "Mixed original and synthetic" if config.augmentation_enabled else "Original real only"
                ),
                "Test_Data_Origin": "Original real only",
            }
        )
        parameter_log[model_name] = {
            "selection_basis": f"lowest MSE on the {validation_label}",
            "selected_parameters": _readable_parameters(best_params),
            "selected_training_metrics_diagnostic_only": selection_training_metrics,
            "selected_validation_metrics": validation_metrics,
            "final_refit_training_metrics_diagnostic_only": final_refit_metrics,
            "computational_timing_seconds": {
                **search_timing,
                "selected_validation_prediction_seconds": selected_validation_prediction_seconds,
                "final_refit_fit_seconds": final_refit_fit_seconds,
                "test_prediction_seconds": test_prediction_seconds,
                "model_workflow_seconds": time.perf_counter()
                - model_workflow_started,
            },
            "warning": validation_warning,
        }
        augmentation_rows.append(
            {
                "Model": model_name,
                "Training_Strategy": strategy,
                "Real_Development_Rows_Augmented": len(primary.development_index),
                "Synthetic_Rows_Generated_Before_Split": len(synthetic),
                "PostAug_Training_Rows": len(training_rows),
                "PostAug_Validation_Rows": len(validation_rows),
                "Validation_Contains_Synthetic": bool(
                    (validation_rows["Data_Origin"] != "Original").any()
                ),
                "Test_Rows_Real": len(test),
            }
        )

    comparison = pd.DataFrame(comparison_rows).sort_values("Validation_MSE")
    selected_name = str(
        comparison[comparison["Model"].isin(ML_MODEL_NAMES)].iloc[0]["Model"]
    )
    selected_row = comparison[comparison["Model"] == selected_name].iloc[0]
    selection = {
        "selected_ml_model": selected_name,
        "selection_basis": f"lowest MSE on the {validation_label}",
        "test_used_for_selection": False,
        "validation_independence_warning": (
            "Augmentation was fitted before validation splitting; the validation metric is potentially contaminated."
            if config.augmentation_enabled
            else "Real-only reference contains no augmentation contamination."
        ),
        "selected_validation_metrics": {
            key.removeprefix("Validation_"): value
            for key, value in selected_row.items()
            if str(key).startswith("Validation_")
        },
        "selected_test_metrics": {
            key.removeprefix("Test_"): value
            for key, value in selected_row.items()
            if str(key).startswith("Test_")
        },
    }
    historical_reference = build_historical_mse_reference(
        selected_name, float(selected_row["Test_MSE"])
    )

    test_assignments = frame.iloc[test][
        ["Source_Row_ID", "Condition_ID", "Group_ID", *FEATURES, TARGET]
    ].copy()
    test_assignments.insert(
        0, "Pool_Row_ID", [f"TEST_{value}" for value in test_assignments["Source_Row_ID"]]
    )
    test_assignments.insert(1, "Data_Origin", "Original")
    test_assignments.insert(2, "Augmentation_Method", "none")
    test_assignments["Post_Augmentation_Split"] = "locked_test"
    split_assignments = pd.concat([pool, test_assignments], ignore_index=True, sort=False)

    leakage_audit = _post_split_audit(
        pool, training_positions, validation_positions, primary, config
    )
    synthetic_training = synthetic[
        synthetic["Post_Augmentation_Split"] == "training"
    ].copy() if not synthetic.empty else pd.DataFrame()
    augmentation_summary = {
        "enabled": config.augmentation_enabled,
        "method": config.augmentation_method if config.augmentation_enabled else None,
        "split_order": (
            "locked real test first; augmentation second; training-validation split third"
            if config.augmentation_enabled
            else "locked real test first; exact group-disjoint 126/31 development split"
        ),
        "real_development_rows_augmented": len(primary.development_index),
        "synthetic_rows_generated": len(synthetic),
        "augmentation_generation_seconds": float(
            synthetic.attrs.get("generation_seconds", 0.0)
        ),
        "augmentation_generation_cache_status": synthetic.attrs.get(
            "generation_cache_status", "not_applicable"
        ),
        "augmentation_input_rows": int(
            synthetic.attrs.get("augmentation_input_rows", len(primary.development_index))
        ),
        "augmentation_predictor_features": int(
            synthetic.attrs.get("predictor_features", len(FEATURES))
        ),
        "augmentation_joint_dimensions_including_target": int(
            synthetic.attrs.get("joint_dimensions_including_target", len(FEATURES) + 1)
        ),
        "post_augmentation_pool_rows": len(pool),
        "post_augmentation_training_rows": len(training_rows),
        "post_augmentation_validation_rows": len(validation_rows),
        "validation_data_origin": (
            "Mixed original and synthetic" if config.augmentation_enabled else "Original real only"
        ),
        "test_rows": len(test),
        "test_data_origin": "Original real only",
        "scientific_status": "Methodological sensitivity experiment; not primary evidence",
    }
    return TrainingResults(
        fitted_models=fitted_models,
        comparison=comparison,
        validation_predictions=pd.DataFrame(validation_prediction_rows),
        holdout_predictions=pd.DataFrame(test_prediction_rows),
        best_parameters=parameter_log,
        selection=selection,
        historical_reference=historical_reference,
        split_assignments=split_assignments,
        leakage_audit=leakage_audit,
        validation_training_synthetic_provenance=synthetic_training,
        synthetic_training_provenance=synthetic.copy(),
        augmentation_fit_summary=pd.DataFrame(augmentation_rows),
        hyperparameter_validation_results=pd.DataFrame(candidate_rows),
        mlp_hyperparameter_analysis=pd.DataFrame(mlp_candidate_rows),
        augmentation_summary=augmentation_summary,
    )
