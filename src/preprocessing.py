"""Model-specific, fold-local preprocessing definitions."""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def model_pipeline(model: Any, *, scale: bool = False) -> Pipeline:
    """Create a pipeline so learned scaling remains inside every CV fold."""
    steps: list[tuple[str, Any]] = []
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)
