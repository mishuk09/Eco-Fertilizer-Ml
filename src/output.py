"""Run-directory creation and transparent result serialization."""

from __future__ import annotations

import json
import logging
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


OUTPUT_SUBDIRECTORIES = [
    "data",
    "metrics",
    "predictions",
    "models",
    "figures",
    "interpretation",
]


def json_ready(value: Any) -> Any:
    """Convert scientific Python values into strict JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(path: Path, value: Any) -> None:
    """Write readable UTF-8 JSON without silently replacing an existing run."""
    path.write_text(
        json.dumps(json_ready(value), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def write_table(frame: pd.DataFrame, path: Path) -> None:
    """Save a research table without its transient pandas index."""
    frame.to_csv(path, index=False)


def prepare_run_directory(output_root: Path, run_name: str | None) -> Path:
    """Create a unique, non-overwriting output directory."""
    resolved_name = run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", resolved_name):
        raise ValueError(
            "run name may contain only letters, numbers, dot, underscore, and hyphen"
        )
    run_dir = output_root / resolved_name
    run_dir.mkdir(parents=True, exist_ok=False)
    for child in OUTPUT_SUBDIRECTORIES:
        (run_dir / child).mkdir()
    return run_dir


def configure_logging(run_dir: Path) -> logging.Logger:
    """Log to the terminal and the run directory."""
    logger = logging.getLogger("ammonia_ml")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def file_safe_name(name: str) -> str:
    """Convert a display label to a portable filename fragment."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
