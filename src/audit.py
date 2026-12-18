"""Data-quality audit and explicitly controlled duplicate sensitivity handling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import FEATURES, PUBLISHED_PSO, SOURCE_COLUMNS, TARGET, RunConfig
from .provenance import sha256_file


def detect_adjacent_duplicate_block(
    values: np.ndarray, min_length: int = 5
) -> dict[str, int] | None:
    """Return the longest immediately repeated contiguous block, if present."""
    n_rows = len(values)
    for length in range(n_rows // 2, min_length - 1, -1):
        for start in range(0, n_rows - 2 * length + 1):
            first = values[start : start + length]
            second = values[start + length : start + 2 * length]
            if np.array_equal(first, second, equal_nan=True):
                return {
                    "first_source_row_start": start + 1,
                    "first_source_row_end": start + length,
                    "second_source_row_start": start + length + 1,
                    "second_source_row_end": start + 2 * length,
                    "block_length": length,
                }
    return None


def audit_and_prepare_dataset(
    identified: pd.DataFrame,
    config: RunConfig,
    pressure_input_unit_applied: str,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Audit all source rows, then apply only an explicitly requested sensitivity policy."""
    duplicate_subset = FEATURES + [TARGET]
    adjacent_block = detect_adjacent_duplicate_block(
        identified[duplicate_subset].to_numpy()
    )
    exact_extra_mask = identified.duplicated(duplicate_subset, keep="first")
    duplicate_rows = identified.loc[exact_extra_mask].copy()
    retained_lookup = (
        identified.loc[:, ["Source_Row_ID", *duplicate_subset]]
        .drop_duplicates(duplicate_subset, keep="first")
        .rename(columns={"Source_Row_ID": "Retained_Source_Row_ID"})
    )
    duplicate_rows = duplicate_rows.merge(
        retained_lookup,
        on=duplicate_subset,
        how="left",
        validate="many_to_one",
    )
    duplicate_rows["Cleaning_Decision"] = "Removed exact copy; first occurrence retained"

    feed_levels = sorted(identified["Feed_Rate_rpm"].unique().tolist())
    pressure_levels = sorted(identified["Pressure_kPa"].unique().tolist())
    observed_pairs = set(
        zip(identified["Feed_Rate_rpm"], identified["Pressure_kPa"])
    )
    missing_pairs = [
        {"Feed_Rate_rpm": feed, "Pressure_kPa": pressure}
        for feed in feed_levels
        for pressure in pressure_levels
        if (feed, pressure) not in observed_pairs
    ]

    missing_required = identified[FEATURES + [TARGET]].isna().sum()
    report: dict[str, Any] = {
        "input_file": str(config.input_path),
        "input_sha256": sha256_file(config.input_path),
        "input_bytes": config.input_path.stat().st_size,
        "input_rows": len(identified),
        "expected_source_rows": config.expected_source_rows,
        "input_columns_used": SOURCE_COLUMNS,
        "pressure_input_unit_requested": config.pressure_input_unit,
        "pressure_input_unit_applied": pressure_input_unit_applied,
        "pressure_unit_confirmed": config.pressure_unit_confirmed,
        "pressure_output_unit": "kPa",
        "missing_required_values": missing_required.to_dict(),
        "exact_duplicate_rows_beyond_first": int(
            identified.duplicated(duplicate_subset).sum()
        ),
        "exact_duplicate_groups": int(
            identified.loc[identified["Exact_Duplicate"], "Duplicate_Group_ID"].nunique()
        ),
        "rows_participating_in_duplicate_groups": int(
            identified["Exact_Duplicate"].sum()
        ),
        "unique_complete_observations": int(
            len(identified.drop_duplicates(duplicate_subset))
        ),
        "unique_input_conditions": int(identified["Condition_ID"].nunique()),
        "adjacent_duplicate_block": adjacent_block,
        "feed_levels": feed_levels,
        "pressure_levels_kPa": pressure_levels,
        "missing_feed_pressure_pairs": missing_pairs,
        "ranges": {
            column: {
                "min": float(identified[column].min()),
                "max": float(identified[column].max()),
            }
            for column in FEATURES + [TARGET]
        },
        "published_pso_available_rows": int(
            identified[PUBLISHED_PSO].notna().sum()
        ),
        "grouping_basis": str(identified["Grouping_Basis"].iloc[0]),
        "verified_run_id_available": bool(identified["Run_ID"].notna().all()),
        "data_origin_counts": identified["Data_Origin"].value_counts().to_dict(),
        "duplicate_policy": config.duplicate_policy,
    }

    if config.duplicate_policy != "drop-exact":
        raise ValueError("The supervisor-approved workflow requires strict drop-exact cleaning")
    analysis = identified.drop_duplicates(duplicate_subset, keep="first").copy()
    report["rows_removed_by_strict_deduplication"] = len(identified) - len(analysis)
    analysis = analysis.reset_index(drop=True)
    report["analysis_rows"] = len(analysis)

    condition_summary = (
        analysis.groupby(["Feed_Rate_rpm", "Pressure_kPa"], as_index=False)
        .agg(
            Rows=(TARGET, "size"),
            Unique_conditions=("Condition_ID", "nunique"),
            Mean_ammonia_ppm=(TARGET, "mean"),
            Minimum_ammonia_ppm=(TARGET, "min"),
            Maximum_ammonia_ppm=(TARGET, "max"),
        )
    )
    return analysis, report, duplicate_rows, condition_summary
