"""Published result retained for descriptive comparison after ML evaluation."""

from __future__ import annotations

from typing import Any


PUBLISHED_RSM_PSO_BEST_MSE = 0.09727
PUBLISHED_RSM_PSO_CITATION = (
    "Mohamad, N., Ab. Aziz, N. A., Ghazali, A. K., & Salleh, M. R. (2024). "
    "Improving ammonia emission model of urea fertilizer fluidized bed "
    "granulation system using particle swarm optimization for sustainable "
    "fertilizer manufacturing practice. Processes, 12(5), 1025. "
    "https://doi.org/10.3390/pr12051025"
)


def build_historical_mse_reference(
    selected_ml_model: str,
    selected_ml_holdout_mse: float,
) -> dict[str, Any]:
    """Describe the published MSE without fitting or evaluating a PSO model."""
    return {
        "comparison_stage": "After evaluation of all five machine-learning models",
        "selected_ml_model": selected_ml_model,
        "selected_ml_holdout_mse": selected_ml_holdout_mse,
        "published_method": "RSM-PSO ammonia-emission model",
        "published_best_mse": PUBLISHED_RSM_PSO_BEST_MSE,
        "published_result_context": (
            "Best MSE reported from 30 PSO runs using the complete 238-observation "
            "experimental dataset; rounded to 0.0973 in the paper's results table."
        ),
        "citation": PUBLISHED_RSM_PSO_CITATION,
        "implemented_or_refitted_in_current_study": False,
        "used_for_ml_model_selection": False,
        "directly_comparable_generalisation_estimate": False,
        "comparison_interpretation": (
            "Descriptive historical reference only. The published full-dataset best-run "
            "MSE and the current independent-holdout MSE use different evaluation designs; "
            "no percentage improvement or generalisation-superiority claim is calculated."
        ),
    }
