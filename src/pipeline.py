"""Top-level orchestration for the post-augmentation-split sensitivity run."""

from __future__ import annotations

import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd

from .audit import audit_and_prepare_dataset
from .augmentation import validate_augmentation_configuration
from .config import PUBLISHED_PSO, RunConfig
from .data_loader import load_source_dataset
from .grouping import add_group_identifiers
from .interpretation import run_interpretation
from .output import (
    configure_logging,
    file_safe_name,
    prepare_run_directory,
    write_json,
    write_table,
)
from .provenance import (
    build_limitations,
    build_run_metadata,
    sha256_file,
)
from .splitting import create_primary_split
from .splitting import PrimarySplit
from .training import TrainingResults, evaluate_models
from .visualization import create_evaluation_figures


def _save_models(training: TrainingResults, run_dir: Path) -> None:
    """Save the five complete fitted machine-learning pipelines."""
    for model_name, estimator in training.fitted_models.items():
        joblib.dump(
            estimator,
            run_dir / "models" / f"{file_safe_name(model_name)}.joblib",
        )


def _save_core_outputs(
    run_dir: Path,
    frame: pd.DataFrame,
    data_report: dict[str, object],
    duplicates: pd.DataFrame,
    condition_summary: pd.DataFrame,
    primary_split: PrimarySplit,
    training: TrainingResults,
) -> None:
    """Persist audit, split, metric, prediction and fitted-model artifacts."""
    # The fifth source column contains old row-level PSO predictions. It is audited
    # for source traceability but excluded from all current-study data products.
    analysis_columns = [column for column in frame.columns if column != PUBLISHED_PSO]
    duplicate_columns = [
        column for column in duplicates.columns if column != PUBLISHED_PSO
    ]
    write_table(frame[analysis_columns], run_dir / "data" / "processed_data.csv")
    write_table(
        duplicates[duplicate_columns], run_dir / "data" / "duplicate_rows.csv"
    )
    write_table(condition_summary, run_dir / "data" / "condition_summary.csv")
    write_json(run_dir / "data" / "data_quality_report.json", data_report)
    write_table(
        training.split_assignments,
        run_dir / "data" / "post_augmentation_split_assignments.csv",
    )
    write_table(
        training.validation_predictions,
        run_dir / "predictions" / "validation_predictions.csv",
    )
    write_json(run_dir / "data" / "leakage_audit.json", training.leakage_audit)
    write_table(training.comparison, run_dir / "metrics" / "model_comparison.csv")
    write_json(
        run_dir / "metrics" / "best_parameters.json", training.best_parameters
    )
    write_json(run_dir / "metrics" / "model_selection.json", training.selection)
    write_json(
        run_dir / "metrics" / "historical_rsm_pso_reference.json",
        training.historical_reference,
    )
    write_table(
        training.holdout_predictions,
        run_dir / "predictions" / "test_predictions.csv",
    )
    if not training.synthetic_training_provenance.empty:
        write_table(
            training.synthetic_training_provenance,
            run_dir / "data" / "synthetic_training_provenance.csv",
        )
    if not training.validation_training_synthetic_provenance.empty:
        write_table(
            training.validation_training_synthetic_provenance,
            run_dir / "data" / "synthetic_validation_training_provenance.csv",
        )
    write_table(
        training.augmentation_fit_summary,
        run_dir / "metrics" / "augmentation_fit_summary.csv",
    )
    write_table(
        training.hyperparameter_validation_results,
        run_dir / "metrics" / "hyperparameter_validation_results.csv",
    )
    write_table(
        training.mlp_hyperparameter_analysis,
        run_dir / "metrics" / "mlp_hyperparameter_analysis.csv",
    )
    _save_models(training, run_dir)


def run_pipeline(config: RunConfig) -> int:
    """Execute the sensitivity pipeline while preserving source and previous outputs."""
    run_started = time.perf_counter()
    if not config.quick and not config.pressure_unit_confirmed:
        print(
            "Full run blocked: confirm the pressure unit from laboratory records and rerun "
            "with --confirm-pressure-unit. Use --quick for verification only.",
            file=sys.stderr,
        )
        return 2
    run_dir = prepare_run_directory(config.output_root, config.run_name)
    logger = configure_logging(run_dir)
    logger.info("Run directory: %s", run_dir)
    source_hash_before = sha256_file(config.input_path)

    try:
        augmentation = validate_augmentation_configuration(config)
        write_json(run_dir / "configuration.json", asdict(config))
        data_preparation_started = time.perf_counter()
        loaded = load_source_dataset(config, logger)
        identified = add_group_identifiers(loaded.frame, config)
        frame, data_report, duplicates, condition_summary = audit_and_prepare_dataset(
            identified, config, loaded.pressure_input_unit_applied
        )
        data_preparation_seconds = time.perf_counter() - data_preparation_started
        data_report["data_loading_grouping_cleaning_seconds"] = data_preparation_seconds
        logger.info(
            "Loaded %d original rows; %d analysis rows; %d condition groups",
            data_report["input_rows"],
            data_report["analysis_rows"],
            data_report["unique_input_conditions"],
        )
        if config.duplicate_policy == "drop-exact":
            logger.warning(
                "Strict cleaning removed %d exact-copy rows; source is unchanged",
                data_report["rows_removed_by_strict_deduplication"],
            )

        primary_split = create_primary_split(frame, config)
        logger.info(
            "Primary group split: %d development rows, %d locked real test rows",
            len(primary_split.development_index),
            len(primary_split.holdout_index),
        )
        if config.augmentation_enabled:
            logger.warning(
                "Sensitivity design: augment %d real development rows before the 80/20 training-validation split",
                len(primary_split.development_index),
            )
        else:
            logger.info(
                "Real-only reference: exact group-disjoint 126/31 development split"
            )

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            training_started = time.perf_counter()
            training = evaluate_models(frame, primary_split, config, logger)
            training_seconds = time.perf_counter() - training_started
            augmentation = {**augmentation, **training.augmentation_summary}
            interpretation_started = time.perf_counter()
            interpretation = run_interpretation(
                frame,
                primary_split.holdout_index,
                training.fitted_models,
                config,
                run_dir / "figures",
                logger,
            )
            interpretation_seconds = time.perf_counter() - interpretation_started

        output_generation_started = time.perf_counter()
        _save_core_outputs(
            run_dir,
            frame,
            data_report,
            duplicates,
            condition_summary,
            primary_split,
            training,
        )
        write_table(
            interpretation.importance,
            run_dir / "interpretation" / "parameter_importance.csv",
        )
        write_table(
            interpretation.effects,
            run_dir / "interpretation" / "parameter_effect_curves.csv",
        )
        write_table(
            interpretation.interactions,
            run_dir / "interpretation" / "parameter_interactions.csv",
        )
        write_table(
            interpretation.bounded_search,
            run_dir / "interpretation" / "bounded_operating_search.csv",
        )
        if not interpretation.shap_importance.empty:
            write_table(
                interpretation.shap_importance,
                run_dir / "interpretation" / "tree_shap_importance.csv",
            )

        create_evaluation_figures(
            training.comparison,
            training.holdout_predictions,
            run_dir / "figures",
        )
        warning_rows = [
            {
                "Category": item.category.__name__,
                "Message": str(item.message),
                "Filename": item.filename,
                "Line": item.lineno,
            }
            for item in captured
        ]
        write_table(
            pd.DataFrame(
                warning_rows,
                columns=["Category", "Message", "Filename", "Line"],
            ),
            run_dir / "metrics" / "warnings.csv",
        )

        limitations = build_limitations(data_report, config)
        metadata = build_run_metadata(
            config, data_report, training.selection, augmentation
        )
        write_json(run_dir / "limitations.json", limitations)
        write_json(run_dir / "run_metadata.json", metadata)
        write_json(run_dir / "augmentation_status.json", augmentation)

        source_hash_after = sha256_file(config.input_path)
        integrity = {
            "input_sha256_before": source_hash_before,
            "input_sha256_after": source_hash_after,
            "source_unchanged": source_hash_before == source_hash_after,
        }
        write_json(run_dir / "data" / "source_integrity.json", integrity)
        if not integrity["source_unchanged"]:
            raise RuntimeError("Immutable source dataset changed during the run")

        computational_timing = {
            "data_loading_grouping_cleaning_seconds": data_preparation_seconds,
            "augmentation_generation_seconds": float(
                augmentation.get("augmentation_generation_seconds", 0.0)
            ),
            "model_training_tuning_and_evaluation_seconds": training_seconds,
            "interpretation_and_explanatory_analysis_seconds": interpretation_seconds,
            "output_serialization_and_figure_generation_seconds": time.perf_counter()
            - output_generation_started,
            "total_pipeline_seconds": time.perf_counter() - run_started,
            "timing_method": "time.perf_counter wall-clock elapsed seconds",
            "cache_warning": (
                "GAN or CTGAN generation time may represent cache retrieval when the "
                "augmentation cache status is disk_hit."
            ),
        }
        write_json(run_dir / "metrics" / "computational_timing.json", computational_timing)

        logger.info("Completed successfully")
        logger.info("Selected ML model: %s", training.selection["selected_ml_model"])
        if not config.pressure_unit_confirmed:
            logger.warning(
                "Verification output only: pressure unit remains unconfirmed"
            )
        return 0
    except Exception:
        logger.exception("Pipeline failed")
        return 1
