"""Exact-count, group-disjoint development, validation and test partitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import RunConfig


@dataclass(frozen=True)
class PrimarySplit:
    """Cleaned-real development and locked-test row positions."""

    development_index: np.ndarray
    holdout_index: np.ndarray
    assignments: pd.DataFrame
    audit: dict[str, Any]


@dataclass(frozen=True)
class DevelopmentSplit:
    """Fixed real training and validation row positions within development data."""

    training_index: np.ndarray
    validation_index: np.ndarray
    assignments: pd.DataFrame
    audit: dict[str, Any]


def assert_disjoint_groups(
    first_groups: pd.Series | np.ndarray,
    second_groups: pd.Series | np.ndarray,
    context: str,
) -> None:
    overlap = set(first_groups).intersection(set(second_groups))
    if overlap:
        raise RuntimeError(f"Group leakage in {context}: {sorted(overlap)[:5]}")


def _exact_group_subset(
    frame: pd.DataFrame,
    candidate_index: np.ndarray,
    target_rows: int,
    random_state: int,
    context: str,
) -> np.ndarray:
    """Select complete groups totalling an exact row count without using outcomes."""
    candidates = frame.iloc[candidate_index]
    group_positions = {
        str(group): group_frame.index.to_numpy(dtype=int)
        for group, group_frame in candidates.groupby("Group_ID", sort=True)
    }
    group_ids = np.asarray(list(group_positions), dtype=object)
    rng = np.random.default_rng(random_state)
    rng.shuffle(group_ids)

    # Subset-sum dynamic programming. Shuffling gives a reproducible random choice
    # among the many valid group combinations; no target value enters selection.
    solutions: dict[int, tuple[str, ...]] = {0: ()}
    for group_id in group_ids:
        size = len(group_positions[str(group_id)])
        additions: dict[int, tuple[str, ...]] = {}
        for total, selected in list(solutions.items()):
            new_total = total + size
            if new_total <= target_rows and new_total not in solutions:
                additions.setdefault(new_total, selected + (str(group_id),))
        solutions.update(additions)
        if target_rows in solutions:
            break
    if target_rows not in solutions:
        sizes = sorted(len(rows) for rows in group_positions.values())
        raise ValueError(
            f"Cannot construct {context} with exactly {target_rows} rows while "
            f"keeping groups intact. Available group sizes: {sizes}"
        )
    selected_groups = set(solutions[target_rows])
    selected = np.sort(
        np.concatenate([group_positions[group] for group in selected_groups])
    )
    if len(selected) != target_rows:
        raise RuntimeError(f"{context} exact-row allocation failed")
    return selected.astype(int)


def _identifier_columns() -> list[str]:
    return [
        "Source_Row_ID",
        "Run_ID",
        "Condition_ID",
        "Group_ID",
        "Grouping_Basis",
        "Data_Origin",
    ]


def create_primary_split(frame: pd.DataFrame, config: RunConfig) -> PrimarySplit:
    """Reserve exactly 18 cleaned real rows as a group-disjoint locked test set."""
    if set(frame["Data_Origin"].unique()) != {"Original"}:
        raise ValueError("Primary split must be created from original real data only")
    all_index = np.arange(len(frame), dtype=int)
    holdout_index = _exact_group_subset(
        frame,
        all_index,
        config.holdout_rows,
        config.random_state,
        "locked test set",
    )
    development_index = np.setdiff1d(all_index, holdout_index, assume_unique=True)
    assert_disjoint_groups(
        frame.iloc[development_index]["Group_ID"],
        frame.iloc[holdout_index]["Group_ID"],
        "development/test split",
    )
    assignments = frame[_identifier_columns()].copy()
    assignments["Primary_Split"] = "development"
    assignments.loc[holdout_index, "Primary_Split"] = "test"
    assignments["Development_Split"] = pd.NA
    audit = {
        "cleaned_real_rows": len(frame),
        "requested_test_rows": config.holdout_rows,
        "development_rows": len(development_index),
        "test_rows": len(holdout_index),
        "achieved_test_fraction": len(holdout_index) / len(frame),
        "development_groups": int(frame.iloc[development_index]["Group_ID"].nunique()),
        "test_groups": int(frame.iloc[holdout_index]["Group_ID"].nunique()),
        "development_test_group_overlap": 0,
        "test_data_origin": sorted(frame.iloc[holdout_index]["Data_Origin"].unique()),
        "selection_uses_target": False,
    }
    return PrimarySplit(development_index, holdout_index, assignments, audit)


def create_development_split(
    frame: pd.DataFrame,
    primary: PrimarySplit,
    config: RunConfig,
) -> DevelopmentSplit:
    """Create exact 126/31 group-disjoint training/validation partitions."""
    validation_index = _exact_group_subset(
        frame,
        primary.development_index,
        config.validation_rows,
        config.random_state + 1,
        "development validation set",
    )
    training_index = np.setdiff1d(
        primary.development_index, validation_index, assume_unique=True
    )
    assert_disjoint_groups(
        frame.iloc[training_index]["Group_ID"],
        frame.iloc[validation_index]["Group_ID"],
        "training/validation split",
    )
    assert_disjoint_groups(
        frame.iloc[training_index]["Group_ID"],
        frame.iloc[primary.holdout_index]["Group_ID"],
        "training/test split",
    )
    assert_disjoint_groups(
        frame.iloc[validation_index]["Group_ID"],
        frame.iloc[primary.holdout_index]["Group_ID"],
        "validation/test split",
    )
    assignments = primary.assignments.copy()
    assignments.loc[training_index, "Development_Split"] = "training"
    assignments.loc[validation_index, "Development_Split"] = "validation"
    audit = {
        **primary.audit,
        "requested_validation_rows": config.validation_rows,
        "training_rows": len(training_index),
        "validation_rows": len(validation_index),
        "training_fraction_within_development": len(training_index)
        / len(primary.development_index),
        "validation_fraction_within_development": len(validation_index)
        / len(primary.development_index),
        "training_groups": int(frame.iloc[training_index]["Group_ID"].nunique()),
        "validation_groups": int(frame.iloc[validation_index]["Group_ID"].nunique()),
        "training_validation_group_overlap": 0,
        "training_test_group_overlap": 0,
        "validation_test_group_overlap": 0,
        "training_data_origin": sorted(frame.iloc[training_index]["Data_Origin"].unique()),
        "validation_data_origin": sorted(
            frame.iloc[validation_index]["Data_Origin"].unique()
        ),
    }
    return DevelopmentSplit(training_index, validation_index, assignments, audit)
