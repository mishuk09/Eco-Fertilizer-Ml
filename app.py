#!/usr/bin/env python3
"""Command-line entry point for the ammonia-emission research pipeline."""

from src.config import parse_args
from src.pipeline import run_pipeline


def main() -> int:
    """Parse configuration and execute one reproducible pipeline run."""
    return run_pipeline(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
