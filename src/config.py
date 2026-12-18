"""Central, immutable configuration for the research pipeline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


FEATURES = ["Temperature_C", "Feed_Rate_rpm", "Pressure_kPa"]
TARGET = "Ammonia_ppm"
PUBLISHED_PSO = "Published_PSO_ppm"
SOURCE_COLUMNS = [
    "Temperature_C",
    "Feed_Rate_rpm",
    "Pressure_raw",
    TARGET,
    PUBLISHED_PSO,
]
ML_MODEL_NAMES = [
    "Random Forest",
    "K-Nearest Neighbors",
    "Decision Tree",
    "Support Vector Regression",
    "Multi-Layer Perceptron",
]


@dataclass(frozen=True)
class RunConfig:
    """All choices required to reproduce one analysis run."""

    input_path: Path
    output_root: Path
    run_name: str | None
    pressure_input_unit: str
    pressure_unit_confirmed: bool
    expected_source_rows: int
    duplicate_policy: str
    grouping_basis: str
    run_id_map: Path | None
    holdout_rows: int
    validation_rows: int
    post_augmentation_validation_fraction: float
    random_state: int
    n_jobs: int
    permutation_repeats: int
    temperature_grid_points: int
    augmentation_enabled: bool
    augmentation_method: str | None
    synthetic_ratio: float
    replicate_structure_confirmed: bool
    measurement_variability_confirmed: bool
    smogn_rare_response_objective_confirmed: bool
    generative_model_sensitivity_confirmed: bool
    gan_epochs: int
    ctgan_epochs: int
    quick: bool
    with_shap: bool


def parse_args(argv: list[str] | None = None) -> RunConfig:
    """Parse command-line options without embedding machine-specific paths."""
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Post-augmentation-split methodological sensitivity pipeline."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "sources" / "data.xls",
        help="Immutable headerless .xls/.xlsx source, or a documented headered CSV.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root / "outputs" / "corrected_ml",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--pressure-input-unit", choices=["Pa", "kPa", "auto"], default="Pa"
    )
    parser.add_argument(
        "--confirm-pressure-unit",
        action="store_true",
        help="Record that the selected pressure unit was verified from laboratory records.",
    )
    parser.add_argument("--expected-source-rows", type=int, default=238)
    parser.add_argument(
        "--grouping-basis", choices=["condition", "run"], default="condition"
    )
    parser.add_argument(
        "--run-id-map",
        type=Path,
        default=None,
        help="Optional verified file with Source_Row_ID and Run_ID columns.",
    )
    parser.add_argument(
        "--holdout-rows",
        type=int,
        default=18,
        help="Exact number of cleaned real observations reserved for final testing.",
    )
    parser.add_argument(
        "--validation-rows",
        type=int,
        default=31,
        help="Legacy compatibility field; post-augmentation validation uses a fraction.",
    )
    parser.add_argument(
        "--post-augmentation-validation-fraction",
        type=float,
        default=0.20,
        help="Fraction of the augmented development pool assigned to validation.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--permutation-repeats", type=int, default=100)
    parser.add_argument("--temperature-grid-points", type=int, default=101)
    parser.add_argument(
        "--enable-augmentation",
        action="store_true",
        help="Enable one augmentation method before the experimental 80/20 split.",
    )
    parser.add_argument(
        "--augmentation-method",
        choices=[
            "within-stratum-midpoint-interpolation",
            "constrained-random-interpolation",
            "empirically-calibrated-noise",
            "smogn-sensitivity",
            "gan-exploratory",
            "ctgan-exploratory",
        ],
        default=None,
    )
    parser.add_argument(
        "--synthetic-ratio",
        type=float,
        default=1.0,
        help="Synthetic-to-real ratio for methods without an interval-defined count.",
    )
    parser.add_argument("--confirm-replicates", action="store_true")
    parser.add_argument("--confirm-measurement-variability", action="store_true")
    parser.add_argument("--confirm-smogn-rare-response-objective", action="store_true")
    parser.add_argument("--confirm-generative-model-sensitivity", action="store_true")
    parser.add_argument("--gan-epochs", type=int, default=300)
    parser.add_argument("--ctgan-epochs", type=int, default=300)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--with-shap", action="store_true")
    args = parser.parse_args(argv)

    if args.expected_source_rows < 1:
        parser.error("--expected-source-rows must be positive")
    if args.holdout_rows < 1 or args.validation_rows < 1:
        parser.error("--holdout-rows and --validation-rows must be positive")
    if args.holdout_rows + args.validation_rows >= args.expected_source_rows:
        parser.error("holdout and validation counts leave no training observations")
    if args.grouping_basis == "run" and args.run_id_map is None:
        parser.error("--grouping-basis run requires --run-id-map")
    if args.enable_augmentation and args.augmentation_method is None:
        parser.error("--enable-augmentation requires --augmentation-method")
    if not 0 < args.synthetic_ratio <= 1:
        parser.error("--synthetic-ratio must be in (0, 1]")
    if args.gan_epochs < 1 or args.ctgan_epochs < 1:
        parser.error("--gan-epochs and --ctgan-epochs must be positive")
    if not 0 < args.post_augmentation_validation_fraction < 1:
        parser.error("--post-augmentation-validation-fraction must be in (0, 1)")

    return RunConfig(
        input_path=args.input.resolve(),
        output_root=args.output_root.resolve(),
        run_name=args.run_name,
        pressure_input_unit=args.pressure_input_unit,
        pressure_unit_confirmed=args.confirm_pressure_unit,
        expected_source_rows=args.expected_source_rows,
        duplicate_policy="drop-exact",
        grouping_basis=args.grouping_basis,
        run_id_map=args.run_id_map.resolve() if args.run_id_map else None,
        holdout_rows=args.holdout_rows,
        validation_rows=args.validation_rows,
        post_augmentation_validation_fraction=(
            args.post_augmentation_validation_fraction
        ),
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        permutation_repeats=args.permutation_repeats,
        temperature_grid_points=args.temperature_grid_points,
        augmentation_enabled=args.enable_augmentation,
        augmentation_method=args.augmentation_method,
        synthetic_ratio=args.synthetic_ratio,
        replicate_structure_confirmed=args.confirm_replicates,
        measurement_variability_confirmed=args.confirm_measurement_variability,
        smogn_rare_response_objective_confirmed=(
            args.confirm_smogn_rare_response_objective
        ),
        generative_model_sensitivity_confirmed=(
            args.confirm_generative_model_sensitivity
        ),
        gan_epochs=args.gan_epochs,
        ctgan_epochs=args.ctgan_epochs,
        quick=args.quick,
        with_shap=args.with_shap,
    )
