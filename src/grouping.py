"""Create stable source, condition and optional verified run identifiers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURES, TARGET, RunConfig


def _read_run_id_map(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Run-ID mapping file not found: {path}")
    if path.suffix.lower() == ".csv":
        mapping = pd.read_csv(path)
    elif path.suffix.lower() == ".xls":
        mapping = pd.read_excel(path, engine="xlrd")
    elif path.suffix.lower() == ".xlsx":
        mapping = pd.read_excel(path)
    else:
        raise ValueError("Run-ID mapping must be .csv, .xls, or .xlsx")
    required = {"Source_Row_ID", "Run_ID"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Run-ID mapping must contain {sorted(required)}")
    if mapping["Source_Row_ID"].duplicated().any():
        raise ValueError("Run-ID mapping contains duplicate Source_Row_ID values")
    if mapping["Run_ID"].isna().any():
        raise ValueError("Run-ID mapping contains missing Run_ID values")
    return mapping[["Source_Row_ID", "Run_ID"]].copy()


def add_group_identifiers(frame: pd.DataFrame, config: RunConfig) -> pd.DataFrame:
    """Add metadata identifiers without altering any measured value."""
    identified = frame.copy()
    identified.insert(
        0, "Source_Row_ID", np.arange(1, len(identified) + 1, dtype=int)
    )
    identified["Data_Origin"] = "Original"
    identified["Condition_ID"] = identified[FEATURES].apply(
        lambda row: (
            f"T={row['Temperature_C']:g}|F={row['Feed_Rate_rpm']:g}|"
            f"P={row['Pressure_kPa']:g}"
        ),
        axis=1,
    )
    identified["Condition_Replicate"] = (
        identified.groupby("Condition_ID").cumcount() + 1
    )

    duplicate_subset = FEATURES + [TARGET]
    identified["Exact_Duplicate"] = identified.duplicated(
        duplicate_subset, keep=False
    )
    duplicate_number = identified.groupby(duplicate_subset, sort=True).ngroup() + 1
    identified["Duplicate_Group_ID"] = np.where(
        identified["Exact_Duplicate"],
        pd.Series(duplicate_number).map(lambda value: f"DUP_{value:04d}"),
        "",
    )

    if config.grouping_basis == "run":
        if config.run_id_map is None:
            raise ValueError("Verified Run_ID grouping requires a mapping file")
        mapping = _read_run_id_map(config.run_id_map)
        identified = identified.merge(
            mapping, on="Source_Row_ID", how="left", validate="one_to_one"
        )
        if identified["Run_ID"].isna().any():
            missing = identified.loc[
                identified["Run_ID"].isna(), "Source_Row_ID"
            ].tolist()
            raise ValueError(f"Run-ID mapping does not cover source rows: {missing}")
        identified["Run_ID"] = identified["Run_ID"].astype(str)
        identified["Grouping_Basis"] = "Run_ID"
        identified["Group_ID"] = identified["Run_ID"]
    else:
        identified["Run_ID"] = pd.NA
        identified["Grouping_Basis"] = "Condition_ID"
        identified["Group_ID"] = identified["Condition_ID"]

    if identified["Source_Row_ID"].duplicated().any():
        raise RuntimeError("Source_Row_ID must remain unique")
    return identified
