"""Read and validate the immutable source dataset without writing to it."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PUBLISHED_PSO, SOURCE_COLUMNS, TARGET, RunConfig


@dataclass(frozen=True)
class LoadedDataset:
    """Validated source values and the pressure unit actually applied."""

    frame: pd.DataFrame
    pressure_input_unit_applied: str


def _read_tabular_source(path: Path, logger: logging.Logger) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".xls":
        return pd.read_excel(path, header=None, engine="xlrd")
    if suffix == ".xlsx":
        return pd.read_excel(path, header=None)
    if suffix == ".csv":
        csv_frame = pd.read_csv(path)
        required = {"Temperature_C", "Feed_Rate_rpm", TARGET}
        if not required.issubset(csv_frame.columns):
            raise ValueError(f"CSV must contain columns {sorted(required)}")
        pressure_name = next(
            (
                name
                for name in ["Pressure_raw", "Pressure_Pa", "Pressure_kPa"]
                if name in csv_frame
            ),
            None,
        )
        if pressure_name is None:
            raise ValueError(
                "CSV must include Pressure_raw, Pressure_Pa, or Pressure_kPa"
            )
        return pd.DataFrame(
            {
                "Temperature_C": csv_frame["Temperature_C"],
                "Feed_Rate_rpm": csv_frame["Feed_Rate_rpm"],
                "Pressure_raw": csv_frame[pressure_name],
                TARGET: csv_frame[TARGET],
                PUBLISHED_PSO: csv_frame.get(PUBLISHED_PSO, np.nan),
            }
        )
    raise ValueError("Input must be .xls, .xlsx, or .csv")


def load_source_dataset(config: RunConfig, logger: logging.Logger) -> LoadedDataset:
    """Load the source, enforce its schema and perform deterministic unit conversion."""
    source = config.input_path
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")

    raw = _read_tabular_source(source, logger)
    if source.suffix.lower() in {".xls", ".xlsx"}:
        if raw.shape[1] < 4:
            raise ValueError("Workbook must contain at least four columns")
        if raw.shape[1] > 5:
            logger.warning(
                "Workbook has %d columns; only the documented first five are used",
                raw.shape[1],
            )
        raw = raw.iloc[:, : min(raw.shape[1], 5)].copy()
        raw.columns = SOURCE_COLUMNS[: raw.shape[1]]
        if PUBLISHED_PSO not in raw:
            raw[PUBLISHED_PSO] = np.nan

    if len(raw) != config.expected_source_rows:
        raise ValueError(
            f"Expected {config.expected_source_rows} source observations, found {len(raw)}"
        )

    numeric_columns = [
        "Temperature_C",
        "Feed_Rate_rpm",
        "Pressure_raw",
        TARGET,
        PUBLISHED_PSO,
    ]
    for column in numeric_columns:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    required_columns = ["Temperature_C", "Feed_Rate_rpm", "Pressure_raw", TARGET]
    missing_required = raw[required_columns].isna().sum()
    if int(missing_required.sum()) > 0:
        raise ValueError(
            f"Missing or non-numeric required values: {missing_required.to_dict()}"
        )

    applied_unit = config.pressure_input_unit
    if applied_unit == "auto":
        applied_unit = "Pa" if float(raw["Pressure_raw"].median()) > 10_000 else "kPa"
        logger.warning("Pressure input unit inferred as %s from numeric scale", applied_unit)
    raw["Pressure_kPa"] = (
        raw["Pressure_raw"] / 1000.0
        if applied_unit == "Pa"
        else raw["Pressure_raw"]
    )
    return LoadedDataset(raw.reset_index(drop=True), applied_unit)
