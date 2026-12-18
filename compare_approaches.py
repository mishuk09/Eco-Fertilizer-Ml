#!/usr/bin/env python3
"""Compare real-only and six methods when validation is split after augmentation."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.augmentation import (
    CTGAN,
    EMPIRICAL_NOISE,
    GAN,
    MIDPOINT,
    RANDOM_INTERPOLATION,
    SMOGN,
)
from src.augmentation_analysis import (
    augmentation_complexity_table,
    best_mlp_by_strategy,
    create_mlp_hyperparameter_figures,
)
from src.config import parse_args
from src.pipeline import run_pipeline


STRATEGIES = [
    ("real_only", None, "Primary analysis"),
    ("midpoint_interpolation", MIDPOINT, "Principal augmentation analysis"),
    ("constrained_random_interpolation", RANDOM_INTERPOLATION, "Principal augmentation analysis"),
    ("empirically_calibrated_noise", EMPIRICAL_NOISE, "Secondary control"),
    ("smogn_sensitivity", SMOGN, "Rare-target sensitivity analysis"),
    ("gan_exploratory", GAN, "Exploratory generative analysis"),
    ("ctgan_exploratory", CTGAN, "Exploratory generative analysis"),
]


def _write_table_figure(frame: pd.DataFrame, path: Path) -> None:
    columns = [
        "Strategy", "Model", "Validation_MSE", "Validation_RMSE", "Validation_MAE",
        "Validation_R2", "Test_MSE", "Test_RMSE", "Test_MAE", "Test_R2",
    ]
    shown = frame[columns].copy()
    for column in columns[2:]:
        shown[column] = shown[column].map(lambda value: f"{float(value):.5f}")
    labels = [
        "Analysis", "Model", "Val. MSE", "Val. RMSE", "Val. MAE", "Val. R²",
        "Test MSE", "Test RMSE", "Test MAE", "Test R²",
    ]
    height = max(7.0, 0.34 * len(shown) + 1.8)
    fig, ax = plt.subplots(figsize=(18, height))
    ax.axis("off")
    table = ax.table(cellText=shown.values, colLabels=labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.0, 1.35)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#285980")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#EDF3F8")
    fig.suptitle("Post-augmentation-split model comparison", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_selected_figure(frame: pd.DataFrame, path: Path) -> None:
    shown = frame[["Strategy", "Model", "Validation_MSE", "Validation_MSE_Change_vs_Real_Only_Percent", "Test_MSE", "PostAug_Validation_Real_Rows", "PostAug_Validation_Synthetic_Rows"]].copy()
    shown["Validation_MSE"] = shown["Validation_MSE"].map(lambda value: f"{float(value):.6f}")
    shown["Validation_MSE_Change_vs_Real_Only_Percent"] = shown["Validation_MSE_Change_vs_Real_Only_Percent"].map(lambda value: f"{float(value):+.2f}%")
    shown["Test_MSE"] = shown["Test_MSE"].map(lambda value: f"{float(value):.6f}")
    fig, ax = plt.subplots(figsize=(14, 5.8))
    ax.axis("off")
    table = ax.table(
        cellText=shown.values,
        colLabels=["Analysis", "Selected model", "Validation MSE", "Apparent change", "Test MSE", "Val. real", "Val. synthetic"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.5)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#285980")
            cell.set_text_props(color="white", weight="bold")
        elif row == 1:
            cell.set_facecolor("#DDEBF7")
        elif row % 2 == 0:
            cell.set_facecolor("#F4F7FA")
    fig.suptitle("Selected model by analysis", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    base = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_name = base.run_name or f"post_augmentation_split_all_methods_{stamp}"
    suite_dir = base.output_root / "comparisons" / suite_name
    suite_dir.mkdir(parents=True, exist_ok=False)

    all_rows: list[pd.DataFrame] = []
    selected_rows: list[pd.Series] = []
    registry_rows: list[dict[str, object]] = []
    mlp_frames: list[pd.DataFrame] = []
    generation_cost_rows: list[dict[str, object]] = []
    strategy_timing_rows: list[dict[str, object]] = []
    for label, method, role in STRATEGIES:
        run_name = f"{suite_name}_{label}"
        config = replace(
            base,
            run_name=run_name,
            augmentation_enabled=method is not None,
            augmentation_method=method,
            replicate_structure_confirmed=True,
            measurement_variability_confirmed=True,
            smogn_rare_response_objective_confirmed=True,
            generative_model_sensitivity_confirmed=True,
            gan_epochs=(20 if base.quick else base.gan_epochs),
            ctgan_epochs=(5 if base.quick else base.ctgan_epochs),
        )
        status = run_pipeline(config)
        if status != 0:
            raise RuntimeError(f"Strategy failed: {label} (status {status})")
        run_dir = base.output_root / run_name
        comparison = pd.read_csv(run_dir / "metrics" / "model_comparison.csv")
        comparison.insert(0, "Strategy", label)
        comparison.insert(1, "Methodological_Role", role)
        comparison.insert(2, "Augmentation_Method", method or "none")
        all_rows.append(comparison)
        selected = comparison.sort_values("Validation_MSE").iloc[0].copy()
        selected["Run_Directory"] = str(run_dir)
        selected_rows.append(selected)
        mlp = pd.read_csv(run_dir / "metrics" / "mlp_hyperparameter_analysis.csv")
        mlp.insert(0, "Strategy", label)
        mlp.insert(1, "Methodological_Role", role)
        mlp.insert(2, "Augmentation_Method", method or "none")
        mlp_frames.append(mlp)
        timing = json.loads(
            (run_dir / "metrics" / "computational_timing.json").read_text(
                encoding="utf-8"
            )
        )
        strategy_timing_rows.append(
            {
                "Strategy": label,
                "Methodological_Role": role,
                **timing,
            }
        )
        if method is not None:
            status = json.loads((run_dir / "augmentation_status.json").read_text(encoding="utf-8"))
            generation_cost_rows.append(
                {
                    "Strategy": label,
                    "Augmentation_Method": method,
                    "Methodological_Role": role,
                    "Input_Real_Rows": status["augmentation_input_rows"],
                    "Predictor_Features": status["augmentation_predictor_features"],
                    "Joint_Dimensions_Including_Target": status[
                        "augmentation_joint_dimensions_including_target"
                    ],
                    "Synthetic_Rows_Generated": status["synthetic_rows_generated"],
                    "Generation_Seconds": status["augmentation_generation_seconds"],
                    "Generation_Cache_Status": status[
                        "augmentation_generation_cache_status"
                    ],
                    "GAN_Epochs": config.gan_epochs if method == GAN else pd.NA,
                    "CTGAN_Epochs": config.ctgan_epochs if method == CTGAN else pd.NA,
                }
            )
        registry_rows.append({
            "Strategy": label,
            "Augmentation_Method": method or "none",
            "Methodological_Role": role,
            "Validation_and_Test_Data": (
                "Validation is post-augmentation mixed; test is original real only"
                if method is not None
                else "Validation and test are original real only"
            ),
            "Selection_Metric": "Validation MSE",
            "Test_Used_For_Selection": False,
            "Methodological_Status": "Sensitivity experiment; not primary evidence",
        })

    all_models = pd.concat(all_rows, ignore_index=True)
    selected = pd.DataFrame(selected_rows).reset_index(drop=True)
    real_mse = float(selected.loc[selected["Strategy"] == "real_only", "Validation_MSE"].iloc[0])
    selected["Validation_MSE_Change_vs_Real_Only_Percent"] = (selected["Validation_MSE"] - real_mse) / real_mse * 100.0
    real_test_mse = float(selected.loc[selected["Strategy"] == "real_only", "Test_MSE"].iloc[0])
    selected["Test_MSE_Change_vs_Real_Only_Percent"] = (selected["Test_MSE"] - real_test_mse) / real_test_mse * 100.0
    selected["Strategy_Selection_Uses_Test"] = False
    selected["Test_Comparison_Status"] = "Descriptive only; strategy comparison is based on validation MSE"
    training_metric_columns = [
        "Strategy",
        "Methodological_Role",
        "Model",
        "SelectionTraining_MSE",
        "SelectionTraining_RMSE",
        "SelectionTraining_MAE",
        "SelectionTraining_R2",
        "SelectionTraining_RealOnly_MSE",
        "SelectionTraining_RealOnly_RMSE",
        "SelectionTraining_RealOnly_MAE",
        "SelectionTraining_RealOnly_R2",
        "SelectionTraining_SyntheticOnly_MSE",
        "SelectionTraining_SyntheticOnly_RMSE",
        "SelectionTraining_SyntheticOnly_MAE",
        "SelectionTraining_SyntheticOnly_R2",
        "FinalRefitTraining_MSE",
        "FinalRefitTraining_RMSE",
        "FinalRefitTraining_MAE",
        "FinalRefitTraining_R2",
        "FinalRefitTraining_RealOnly_MSE",
        "FinalRefitTraining_RealOnly_RMSE",
        "FinalRefitTraining_RealOnly_MAE",
        "FinalRefitTraining_RealOnly_R2",
        "FinalRefitTraining_SyntheticOnly_MSE",
        "FinalRefitTraining_SyntheticOnly_RMSE",
        "FinalRefitTraining_SyntheticOnly_MAE",
        "FinalRefitTraining_SyntheticOnly_R2",
        "Validation_MSE",
        "Validation_RMSE",
        "Validation_MAE",
        "Validation_R2",
        "Test_MSE",
        "Test_RMSE",
        "Test_MAE",
        "Test_R2",
    ]
    selected_training_metrics = selected[training_metric_columns].copy()
    mlp_candidates = pd.concat(mlp_frames, ignore_index=True)
    mlp_best = best_mlp_by_strategy(mlp_candidates)
    complexity = augmentation_complexity_table()
    generation_cost = pd.DataFrame(generation_cost_rows)
    strategy_timing = pd.DataFrame(strategy_timing_rows)
    model_timing_columns = [
        "Strategy",
        "Methodological_Role",
        "Model",
        "Hyperparameter_Candidates",
        "Hyperparameter_Search_Fit_Seconds",
        "Hyperparameter_Search_Training_Evaluation_Seconds",
        "Hyperparameter_Search_Validation_Evaluation_Seconds",
        "Selected_Validation_Prediction_Seconds",
        "Final_Refit_Fit_Seconds",
        "Test_Prediction_Seconds",
        "Model_Workflow_Seconds",
    ]
    model_timing = all_models[model_timing_columns].copy()

    all_models.to_csv(suite_dir / "all_models_all_strategies.csv", index=False)
    selected.to_csv(suite_dir / "selected_model_by_strategy.csv", index=False)
    selected.to_csv(suite_dir / "final_results.csv", index=False)
    selected_training_metrics.to_csv(
        suite_dir / "selected_model_training_metrics.csv", index=False
    )
    pd.DataFrame(registry_rows).to_csv(suite_dir / "methodology_registry.csv", index=False)
    mlp_candidates.to_csv(suite_dir / "mlp_hyperparameter_analysis.csv", index=False)
    mlp_best.to_csv(suite_dir / "mlp_best_hyperparameters_by_strategy.csv", index=False)
    complexity.to_csv(suite_dir / "augmentation_complexity.csv", index=False)
    generation_cost.to_csv(suite_dir / "augmentation_generation_cost.csv", index=False)
    strategy_timing.to_csv(suite_dir / "strategy_computational_timing.csv", index=False)
    model_timing.to_csv(suite_dir / "model_computational_timing.csv", index=False)
    with pd.ExcelWriter(suite_dir / "final_post_augmentation_split_comparison.xlsx") as writer:
        all_models.to_excel(writer, sheet_name="All models", index=False)
        selected.to_excel(writer, sheet_name="Selected by strategy", index=False)
        selected_training_metrics.to_excel(
            writer, sheet_name="Training metrics", index=False
        )
        pd.DataFrame(registry_rows).to_excel(writer, sheet_name="Methodology registry", index=False)
        mlp_candidates.to_excel(writer, sheet_name="MLP candidates", index=False)
        mlp_best.to_excel(writer, sheet_name="MLP best", index=False)
        complexity.to_excel(writer, sheet_name="Augmentation complexity", index=False)
        generation_cost.to_excel(writer, sheet_name="Generation cost", index=False)
        strategy_timing.to_excel(writer, sheet_name="Strategy timing", index=False)
        model_timing.to_excel(writer, sheet_name="Model timing", index=False)
    _write_table_figure(all_models, suite_dir / "all_models_all_strategies.png")
    _write_selected_figure(selected, suite_dir / "selected_model_by_strategy.png")
    create_mlp_hyperparameter_figures(mlp_candidates, mlp_best, suite_dir)

    lines = [
        "# Post-augmentation-split sensitivity comparison",
        "",
        "Every branch uses the same automatically deduplicated 175-row dataset and the same 18-row locked real test partition. The real-only reference uses the exact group-disjoint 126/31 development split from new-comparison. For each augmented strategy, all 157 real development rows are augmented first and the resulting pool is then split 80/20 by row. Consequently, augmented validation partitions contain synthetic observations and can be related to training rows. Their validation metrics are deliberately contamination-prone and are reported only to quantify the impact of this ordering. Locked-test metrics are descriptive and are not used for selection.",
        "",
        "Training metrics are diagnostic only and do not affect hyperparameter selection, model selection, validation scores, or locked-test evaluation.",
        "",
        "| Strategy | Role | Selected model | Selection-training MSE | Final-refit training MSE | Validation MSE | Apparent change vs real-only | Validation real | Validation synthetic | Test MSE | Test RMSE | Test MAE | Test R² |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in selected.iterrows():
        lines.append(f"| {row['Strategy']} | {row['Methodological_Role']} | {row['Model']} | {row['SelectionTraining_MSE']:.6f} | {row['FinalRefitTraining_MSE']:.6f} | {row['Validation_MSE']:.6f} | {row['Validation_MSE_Change_vs_Real_Only_Percent']:+.2f}% | {int(row['PostAug_Validation_Real_Rows'])} | {int(row['PostAug_Validation_Synthetic_Rows'])} | {row['Test_MSE']:.6f} | {row['Test_RMSE']:.6f} | {row['Test_MAE']:.6f} | {row['Test_R2']:.5f} |")
    lines.extend(["", "A negative apparent change denotes lower validation MSE, but the values are not directly comparable because each strategy has a different post-augmentation validation composition. No cross-strategy winner is selected from these contaminated validation metrics. The 18-row locked test remains original real data. Standard SMOTE is excluded because the outcome is continuous regression, not class imbalance."])
    (suite_dir / "COMPARISON_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    complexity_lines = [
        "# Implementation-derived augmentation complexity",
        "",
        "The expressions below are derived from the active code paths. They describe augmentation generation only, not downstream model fitting. Empirical generation time is reported separately because Big-O complexity and elapsed time answer different questions.",
        "",
        "| Method | Main operation | Time complexity | Space complexity |",
        "| --- | --- | --- | --- |",
    ]
    for _, row in complexity.iterrows():
        complexity_lines.append(
            f"| {row['Augmentation_Method']} | {row['Main_Operation']} | {row['Time_Complexity']} | {row['Space_Complexity']} |"
        )
    complexity_lines.extend(
        [
            "",
            "The CTGAN expression preserves the fitted transformation term explicitly because its transformed width depends on the mixtures and categories learned by ctgan 0.12.1. Cache status must be considered when interpreting measured generation time.",
        ]
    )
    (suite_dir / "AUGMENTATION_COMPLEXITY_REPORT.md").write_text(
        "\n".join(complexity_lines) + "\n", encoding="utf-8"
    )
    print(f"Comparison completed: {suite_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
