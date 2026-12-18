"""Input immutability, environment metadata and limitation reporting."""

from __future__ import annotations

import hashlib
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

from .config import RunConfig


def sha256_file(path: Path) -> str:
    """Return a stable fingerprint without modifying the file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_limitations(data_report: dict[str, Any], config: RunConfig) -> dict[str, Any]:
    """Record known interpretation boundaries as data, not hidden prose."""
    limitations = [
        {
            "code": "RUN_ID_NOT_VERIFIED",
            "severity": "Major",
            "message": (
                "Experimental Run_ID is not verified; identical operating-condition "
                "groups are used. Generalisation to independent experimental runs is "
                "not established."
            ),
            "active": config.grouping_basis == "condition",
        },
        {
            "code": "PRESSURE_UNIT_ASSUMPTION",
            "severity": "Major",
            "message": (
                "Raw pressure is interpreted as Pa and converted to kPa. Final publication "
                "use requires confirmation from the laboratory protocol."
            ),
            "active": not config.pressure_unit_confirmed,
        },
        {
            "code": "SMALL_EXPERIMENTAL_DATASET",
            "severity": "Major",
            "message": (
                "The source contains 238 observations; strict exact-record cleaning "
                "retains 175 real observations for analysis."
            ),
            "active": True,
        },
        {
            "code": "RESTRICTED_FACTOR_LEVELS",
            "severity": "Major",
            "message": (
                "Feed rate has two observed levels and pressure has three; interpretation "
                "is limited to the recorded operating support."
            ),
            "active": True,
        },
        {
            "code": "POST_AUGMENTATION_VALIDATION_SPLIT",
            "severity": "Critical",
            "message": (
                "In this sensitivity experiment, augmentation is fitted to all real "
                "development observations before a shuffled 80/20 row split. Synthetic "
                "validation observations and their real parents may cross the split, so "
                "validation performance is not an independent generalisation estimate."
            ),
            "active": config.augmentation_enabled,
        },
        {
            "code": "STRICT_EXACT_DEDUPLICATION",
            "severity": "Information",
            "message": (
                "Supervisor-approved strict automatic deduplication removes subsequent "
                "copies matching temperature, feed rate, pressure and measured ammonia."
            ),
            "active": True,
        },
        {
            "code": "NO_EXTERNAL_VALIDATION",
            "severity": "Major",
            "message": "No independent external experimental dataset is available.",
            "active": True,
        },
        {
            "code": "PREDICTIVE_NOT_CAUSAL",
            "severity": "Major",
            "message": "Parameter importance describes predictive association, not causation.",
            "active": True,
        },
        {
            "code": "PUBLISHED_RSM_PSO_MSE_CONTEXT_ONLY",
            "severity": "Major",
            "message": (
                "The published best RSM-PSO MSE was obtained from the complete "
                "238-observation experiment and selected from 30 PSO runs. It is retained "
                "only as a historical, non-generalisation reference."
            ),
            "active": True,
        },
        {
            "code": "AUGMENTATION_DISABLED",
            "severity": "Information",
            "message": "The primary analysis uses original real observations only.",
            "active": not config.augmentation_enabled,
        },
    ]
    return {
        "limitations": [item for item in limitations if item["active"]],
        "full_run_gate_passed": bool(config.pressure_unit_confirmed),
        "publication_readiness": "Requires researcher and supervisor review",
        "publication_gate": (
            "The pressure unit must be confirmed. The documented grouping basis and its "
            "limitations must be retained in every thesis or publication report."
        ),
    }


def build_run_metadata(
    config: RunConfig,
    data_report: dict[str, Any],
    selection: dict[str, Any],
    augmentation: dict[str, Any],
) -> dict[str, Any]:
    """Build the complete environment and methodological provenance record."""
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": asdict(config),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
        "data_quality_summary": data_report,
        "model_selection_summary": selection,
        "augmentation_summary": augmentation,
        "methodological_notes": [
            "The locked 18-row real test partition is created before augmentation.",
            (
                "Augmentation is fitted to all 157 real development rows before a shuffled 80/20 training-validation split."
                if config.augmentation_enabled
                else "The real-only reference uses the exact group-disjoint 126/31 development split."
            ),
            (
                "Post-augmentation validation may contain synthetic observations and parent-related leakage; it is sensitivity evidence only."
                if config.augmentation_enabled
                else "The real-only validation partition contains 31 original observations and no training-group overlap."
            ),
            "The locked 18-row test partition is excluded from all model selection.",
            "Scaling is fitted inside model pipelines on active training data only.",
            "Test observations are original experimental data; augmented-strategy validation partitions are mixed.",
            "Only the published best RSM-PSO MSE is retained as a descriptive historical "
            "reference after evaluation of the five ML models.",
            "No negative prediction is silently clipped.",
            "Operating-condition interpretation is predictive rather than causal.",
        ],
    }
