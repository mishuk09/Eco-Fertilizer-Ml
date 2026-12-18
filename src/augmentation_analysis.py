"""MLP hyperparameter summaries and implementation-derived augmentation costs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .augmentation import (
    CTGAN,
    EMPIRICAL_NOISE,
    GAN,
    MIDPOINT,
    RANDOM_INTERPOLATION,
    SMOGN,
)


METHOD_LABELS = {
    MIDPOINT: "Midpoint interpolation",
    RANDOM_INTERPOLATION: "Constrained random interpolation",
    EMPIRICAL_NOISE: "Empirically calibrated noise",
    SMOGN: "SMOGN-style sensitivity",
    GAN: "GAN 1:1",
    CTGAN: "CTGAN 1:1",
}


def augmentation_complexity_table() -> pd.DataFrame:
    """Return complexity expressions derived from the implemented code paths."""
    rows = [
        {
            "Augmentation_Method": METHOD_LABELS[MIDPOINT],
            "Implementation_Function": "_interpolated_rows",
            "Main_Operation": "Sorted grouping by fixed feed/pressure strata and adjacent-temperature midpoint construction",
            "Time_Complexity": "O(n log n + k d)",
            "Space_Complexity": "O(n d + k d)",
            "Variables": "n=input rows; d=joint numeric dimensions; k=eligible adjacent intervals",
            "Assumptions": "Pandas sort=True grouping dominates ordering; one row is emitted per eligible non-integer interval.",
        },
        {
            "Augmentation_Method": METHOD_LABELS[RANDOM_INTERPOLATION],
            "Implementation_Function": "_interpolated_rows",
            "Main_Operation": "Same sorted adjacent-temperature traversal as midpoint, with one bounded random convex weight per interval",
            "Time_Complexity": "O(n log n + k d)",
            "Space_Complexity": "O(n d + k d)",
            "Variables": "n=input rows; d=joint numeric dimensions; k=eligible adjacent intervals",
            "Assumptions": "Drawing a scalar U(0.25,0.75) weight is O(1); grouping and output construction dominate.",
        },
        {
            "Augmentation_Method": METHOD_LABELS[EMPIRICAL_NOISE],
            "Implementation_Function": "_empirical_noise_rows",
            "Main_Operation": "Grouped within-condition variance estimation followed by k sampled target perturbations",
            "Time_Complexity": "O(n d + k d)",
            "Space_Complexity": "O(n d + k d)",
            "Variables": "n=input rows; d=joint numeric dimensions; k=synthetic rows",
            "Assumptions": "Hash-based sort=False grouping is expected linear in n; clipping and record construction are linear in k.",
        },
        {
            "Augmentation_Method": METHOD_LABELS[SMOGN],
            "Implementation_Function": "_smogn_rows",
            "Main_Operation": "Rare-tail selection, repeated distance calculation, full candidate sorting and neighbour interpolation",
            "Time_Complexity": "O(n d + k(r d + r log r))",
            "Space_Complexity": "O(n d + r d + k d)",
            "Variables": "n=input rows; d=joint numeric dimensions; r=rare-tail rows; k=synthetic rows",
            "Assumptions": "For each synthetic row the implementation computes distances to a same-tail candidate set and calls argsort.",
        },
        {
            "Augmentation_Method": METHOD_LABELS[GAN],
            "Implementation_Function": "_gan_rows",
            "Main_Operation": "Dense generator/discriminator optimisation over E epochs, followed by k generator samples and bounded projection",
            "Time_Complexity": "O(E ceil(n/b) b(P_G+P_D) + k P_G + k d l)",
            "Space_Complexity": "O(n d + P_G + P_D + b d + k d)",
            "Variables": "E=epochs; b=batch size<=32; P_G/P_D=trainable network parameters; l=observed factor levels",
            "Assumptions": "Architecture is the implemented 8-32-32-d generator and d-32-16-1 discriminator; dense-layer forward/backward cost is proportional to parameter count.",
        },
        {
            "Augmentation_Method": METHOD_LABELS[CTGAN],
            "Implementation_Function": "_ctgan_rows (ctgan 0.12.1)",
            "Main_Operation": "CTGAN data transformation, conditional generator/discriminator training, sampling and bounded projection",
            "Time_Complexity": "O(T_transform(n,d) + E ceil(n/b) b(P_G+P_D) + k P_G + k d l)",
            "Space_Complexity": "O(S_transform(n,d) + P_G + P_D + b d_t + k d)",
            "Variables": "E=epochs; b=50; pac=5; d_t=transformed width; P_G/P_D=CTGAN network parameters; l=factor levels",
            "Assumptions": "The installed CTGAN 0.12.1 transformer cost is retained explicitly as T_transform/S_transform because transformed width depends on fitted continuous mixtures and discrete categories; configured generator/discriminator defaults are (256,256).",
        },
    ]
    return pd.DataFrame(rows)


def best_mlp_by_strategy(candidates: pd.DataFrame) -> pd.DataFrame:
    """Select the lowest-overall-validation-MSE MLP setting per strategy."""
    indices = candidates.groupby("Strategy", sort=False)["Validation_MSE"].idxmin()
    return candidates.loc[indices].reset_index(drop=True)


def create_mlp_hyperparameter_figures(
    candidates: pd.DataFrame,
    best: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create MLP tuning heatmaps and real/synthetic validation comparisons."""
    output_dir.mkdir(parents=True, exist_ok=True)
    strategy_order = list(dict.fromkeys(candidates["Strategy"].tolist()))
    architecture_order = ["50", "100", "50x50"]
    alpha_order = sorted(candidates["Alpha"].astype(float).unique())

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
    axes_flat = axes.ravel()
    for axis, strategy in zip(axes_flat, strategy_order):
        subset = candidates[candidates["Strategy"] == strategy].copy()
        subset["Hidden_Layer_Sizes"] = (
            subset["Hidden_Layer_Sizes"].astype(str).str.replace(".0", "", regex=False)
        )
        matrix = (
            subset.pivot(
                index="Hidden_Layer_Sizes", columns="Alpha", values="Validation_MSE"
            )
            .reindex(index=architecture_order, columns=alpha_order)
            .to_numpy(dtype=float)
        )
        image = axis.imshow(matrix, aspect="auto", cmap="viridis_r")
        axis.set_title(strategy.replace("_", " "), fontsize=10)
        axis.set_xticks(range(len(alpha_order)), [f"{value:g}" for value in alpha_order])
        axis.set_yticks(range(len(architecture_order)), architecture_order)
        axis.set_xlabel("Alpha")
        axis.set_ylabel("Hidden layers")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                if np.isfinite(value):
                    text_color = "white" if image.norm(value) > 0.55 else "black"
                    axis.text(
                        column,
                        row,
                        f"{value:.4f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color=text_color,
                    )
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Validation MSE")
    for axis in axes_flat[len(strategy_order):]:
        axis.axis("off")
    fig.suptitle("MLP hyperparameter response by analysis strategy", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "mlp_hyperparameter_heatmaps.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    labels = [value.replace("_", " ") for value in best["Strategy"]]
    positions = np.arange(len(best))
    width = 0.25
    fig, axis = plt.subplots(figsize=(15, 7))
    series = [
        ("Overall mixed validation", "Validation_MSE", -width),
        ("Real validation subset", "Validation_RealOnly_MSE", 0.0),
        ("Synthetic validation subset", "Validation_SyntheticOnly_MSE", width),
    ]
    for label, column, offset in series:
        values = pd.to_numeric(best[column], errors="coerce").to_numpy(dtype=float)
        axis.bar(positions + offset, values, width=width, label=label)
    axis.set_yscale("log")
    axis.set_xticks(positions, labels, rotation=28, ha="right")
    axis.set_ylabel("Validation MSE (log scale)")
    axis.set_title("Best MLP setting: overall, real-only and synthetic validation components")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "mlp_real_synthetic_validation_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
