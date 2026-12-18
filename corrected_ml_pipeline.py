#!/usr/bin/env python3
"""Backward-compatible entry point for the modular ML pipeline.

The authoritative implementation is maintained under ``src`` and is executed by
``app.py``. This compatibility entry point intentionally contains no duplicated
model implementation.
"""

from src.config import parse_args
from src.pipeline import run_pipeline


def main() -> int:
    """Parse configuration and execute one reproducible pipeline run."""
    return run_pipeline(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
