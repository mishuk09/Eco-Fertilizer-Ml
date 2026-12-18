"""Tests for the deliberate post-augmentation-split sensitivity experiment."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.audit import audit_and_prepare_dataset
from src.augmentation import (
    CTGAN,
    EMPIRICAL_NOISE,
    GAN,
    MIDPOINT,
    RANDOM_INTERPOLATION,
    SMOGN,
    SUPPORTED_METHODS,
)
from src.config import RunConfig
from src.data_loader import load_source_dataset
from src.grouping import add_group_identifiers
from src.models import build_ml_model_specs
from src.provenance import sha256_file
from src.splitting import create_primary_split
from src.training import (
    _post_split_audit,
    build_post_augmentation_pool,
    split_real_only_pool,
    split_post_augmentation_pool,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_config(**changes: object) -> RunConfig:
    values: dict[str, object] = {
        "input_path": PROJECT_ROOT / "sources" / "data.xls",
        "output_root": PROJECT_ROOT / "outputs" / "corrected_ml",
        "run_name": None,
        "pressure_input_unit": "Pa",
        "pressure_unit_confirmed": True,
        "expected_source_rows": 238,
        "duplicate_policy": "drop-exact",
        "grouping_basis": "condition",
        "run_id_map": None,
        "holdout_rows": 18,
        "validation_rows": 31,
        "post_augmentation_validation_fraction": 0.20,
        "random_state": 42,
        "n_jobs": 1,
        "permutation_repeats": 5,
        "temperature_grid_points": 21,
        "augmentation_enabled": False,
        "augmentation_method": None,
        "synthetic_ratio": 1.0,
        "replicate_structure_confirmed": True,
        "measurement_variability_confirmed": True,
        "smogn_rare_response_objective_confirmed": True,
        "generative_model_sensitivity_confirmed": True,
        "gan_epochs": 2,
        "ctgan_epochs": 1,
        "quick": True,
        "with_shap": False,
    }
    values.update(changes)
    return RunConfig(**values)


class QuietLogger:
    def warning(self, *_: object) -> None:
        pass


def cleaned_frame(config: RunConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    loaded = load_source_dataset(config, QuietLogger())
    identified = add_group_identifiers(loaded.frame, config)
    frame, report, _, _ = audit_and_prepare_dataset(
        identified, config, loaded.pressure_input_unit_applied
    )
    return frame, report


class PostAugmentationSplitInvariantTests(unittest.TestCase):
    def test_source_is_immutable_and_deduplicates_238_to_175(self) -> None:
        config = make_config()
        before = sha256_file(config.input_path)
        frame, report = cleaned_frame(config)
        after = sha256_file(config.input_path)
        self.assertEqual(before, after)
        self.assertEqual(report["input_rows"], 238)
        self.assertEqual(report["rows_removed_by_strict_deduplication"], 63)
        self.assertEqual(len(frame), 175)

    def test_locked_test_is_created_before_augmentation(self) -> None:
        config = make_config()
        frame, _ = cleaned_frame(config)
        primary = create_primary_split(frame, config)
        self.assertEqual(len(primary.development_index), 157)
        self.assertEqual(len(primary.holdout_index), 18)
        development_groups = set(frame.iloc[primary.development_index]["Group_ID"])
        test_groups = set(frame.iloc[primary.holdout_index]["Group_ID"])
        self.assertFalse(development_groups & test_groups)
        self.assertEqual(set(frame.iloc[primary.holdout_index]["Data_Origin"]), {"Original"})

    def test_real_only_uses_exact_group_disjoint_126_31_split(self) -> None:
        config = make_config()
        frame, _ = cleaned_frame(config)
        primary = create_primary_split(frame, config)
        pool, synthetic = build_post_augmentation_pool(frame, primary, config)
        training, validation = split_real_only_pool(frame, pool, primary, config)
        self.assertTrue(synthetic.empty)
        self.assertEqual(len(pool), 157)
        self.assertEqual(len(training), 126)
        self.assertEqual(len(validation), 31)
        training_groups = set(pool.iloc[training]["Group_ID"])
        validation_groups = set(pool.iloc[validation]["Group_ID"])
        self.assertFalse(training_groups & validation_groups)

    def test_midpoint_is_generated_before_80_20_split(self) -> None:
        config = make_config(augmentation_enabled=True, augmentation_method=MIDPOINT)
        frame, _ = cleaned_frame(config)
        primary = create_primary_split(frame, config)
        pool, synthetic = build_post_augmentation_pool(frame, primary, config)
        training, validation = split_post_augmentation_pool(pool, config)
        self.assertEqual(len(synthetic), 84)
        self.assertEqual(len(pool), 241)
        self.assertEqual(len(training), 192)
        self.assertEqual(len(validation), 49)
        self.assertTrue((pool.iloc[validation]["Data_Origin"] != "Original").any())

    def test_midpoint_audit_detects_parent_related_validation(self) -> None:
        config = make_config(augmentation_enabled=True, augmentation_method=MIDPOINT)
        frame, _ = cleaned_frame(config)
        primary = create_primary_split(frame, config)
        pool, _ = build_post_augmentation_pool(frame, primary, config)
        training, validation = split_post_augmentation_pool(pool, config)
        audit = _post_split_audit(pool, training, validation, primary, config)
        self.assertEqual(len(pool), 241)
        self.assertTrue(audit["augmentation_before_training_validation_split"])
        self.assertGreater(audit["validation_synthetic_rows"], 0)
        self.assertGreater(
            audit["validation_synthetic_rows_with_traceable_parent_in_training"], 0
        )
        self.assertFalse(audit["validation_independent_of_augmentation"])

    def test_only_six_augmentation_methods_are_supported(self) -> None:
        self.assertEqual(
            SUPPORTED_METHODS,
            {
                MIDPOINT,
                RANDOM_INTERPOLATION,
                EMPIRICAL_NOISE,
                SMOGN,
                GAN,
                CTGAN,
            },
        )
    def test_full_mlp_grid_remains_nine_candidates(self) -> None:
        specs = build_ml_model_specs(make_config(quick=False))
        grid = specs["Multi-Layer Perceptron"][1]
        self.assertEqual(len(grid["model__hidden_layer_sizes"]), 3)
        self.assertEqual(len(grid["model__alpha"]), 3)

    def test_split_is_reproducible(self) -> None:
        config = make_config(augmentation_enabled=True, augmentation_method=MIDPOINT)
        frame, _ = cleaned_frame(config)
        primary = create_primary_split(frame, config)
        pool, _ = build_post_augmentation_pool(frame, primary, config)
        first = split_post_augmentation_pool(pool, config)
        second = split_post_augmentation_pool(pool, config)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_five_existing_models_are_preserved(self) -> None:
        self.assertEqual(
            set(build_ml_model_specs(make_config())),
            {
                "Random Forest",
                "K-Nearest Neighbors",
                "Decision Tree",
                "Support Vector Regression",
                "Multi-Layer Perceptron",
            },
        )


if __name__ == "__main__":
    unittest.main()
