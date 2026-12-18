"""Training-only augmentation arm (supplementary analysis added 19 Nov 2026).

Unlike the post-augmentation-split branches, synthetic rows are generated ONLY from
the real training partition, so validation and test contain original observations
that never informed generation:

1. Reuse the pipeline's cleaning, primary 157/18 split and group-disjoint 126/31
   real-only development split (identical rows to the real-only branch).
2. For each of the six augmentation methods, generate synthetic rows from the 126
   training rows only; fit every grid candidate on 126 real + synthetic rows; select by
   validation MSE on the 31 real validation rows (no synthetic validation rows).
3. Final refit: regenerate from all 157 development rows with the same method and
   seed, refit the selected configuration on 157 real + synthetic rows, and
   predict the same 18 locked real test rows once.
4. A "real_only_check" arm (no synthetic rows) must reproduce the published
   real-only results; the script stops if it does not.

GAN and CTGAN (added 1 Dec 2026) are trained on the 126 training rows only. They
have no parent rows, so their leakage control is that the generator input is checked
to be exactly the 126 training rows. The four direct methods run first, so their
results and bootstrap intervals are identical to the 19 Nov run.

Usage:  python training_only_augmentation.py [path/to/data.xls or data.csv]
Output: outputs/corrected_ml/comparisons/training_only_augmentation_six_methods_20261201/
"""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.base import clone

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.audit import audit_and_prepare_dataset  # noqa: E402
from src.augmentation import (  # noqa: E402
    CTGAN, EMPIRICAL_NOISE, GAN, MIDPOINT, RANDOM_INTERPOLATION, SMOGN, generate_training_rows,
)
from src.config import FEATURES, TARGET, RunConfig  # noqa: E402
from src.data_loader import load_source_dataset  # noqa: E402
from src.evaluation import regression_metrics  # noqa: E402
from src.grouping import add_group_identifiers  # noqa: E402
from src.models import build_ml_model_specs  # noqa: E402
from src.splitting import create_development_split, create_primary_split  # noqa: E402
from src.training import _fit_validation_search  # noqa: E402

OUT = ROOT / "outputs" / "corrected_ml" / "comparisons" / "training_only_augmentation_six_methods_20261201"
METHODS = {
    "real_only_check": None,
    "midpoint_interpolation": MIDPOINT,
    "constrained_random_interpolation": RANDOM_INTERPOLATION,
    "empirically_calibrated_noise": EMPIRICAL_NOISE,
    "smogn_sensitivity": SMOGN,
    "gan_exploratory": GAN,
    "ctgan_exploratory": CTGAN,
}
PUBLISHED_REAL_ONLY = {"val_mse": 0.014134, "test_mse": 0.018823}  # Table 4.5 (scikit-learn 1.9.0)
PUBLISHED_STABLE = {"Random Forest": 0.026145, "Support Vector Regression": 0.020566, "Decision Tree": 0.025784}  # Table 4.6 real-only test MSE
N_BOOT, SEED = 10_000, 20261119


def make_config(input_path: Path) -> RunConfig:
    # Same settings as the documented real-only run (configuration.json).
    return RunConfig(
        input_path=input_path, output_root=OUT, run_name="training_only",
        pressure_input_unit="Pa", pressure_unit_confirmed=True, expected_source_rows=238,
        duplicate_policy="drop-exact", grouping_basis="condition", run_id_map=None,
        holdout_rows=18, validation_rows=31, post_augmentation_validation_fraction=0.2,
        random_state=42, n_jobs=-1, permutation_repeats=100, temperature_grid_points=101,
        augmentation_enabled=False, augmentation_method=None, synthetic_ratio=1.0,
        replicate_structure_confirmed=True, measurement_variability_confirmed=True,
        smogn_rare_response_objective_confirmed=True, generative_model_sensitivity_confirmed=True,
        gan_epochs=300, ctgan_epochs=300, quick=False, with_shap=False,
    )


def real_rows(frame: pd.DataFrame, index) -> pd.DataFrame:
    rows = frame.iloc[index][["Source_Row_ID", *FEATURES, TARGET]].copy()
    rows["Data_Origin"] = "Original"
    return rows.set_index("Source_Row_ID", drop=False)


def augment(rows: pd.DataFrame, method: str | None, config: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    if method is None:
        return rows.reset_index(drop=True), pd.DataFrame()
    X = rows[FEATURES].copy()
    X.index = rows["Source_Row_ID"].astype(str)
    synthetic = generate_training_rows(X, rows[TARGET].to_numpy(), method, config.random_state,
                                       synthetic_ratio=config.synthetic_ratio,
                                       gan_epochs=config.gan_epochs, ctgan_epochs=config.ctgan_epochs)
    synth = synthetic[FEATURES + [TARGET]].copy()
    synth["Data_Origin"] = "Synthetic"
    combined = pd.concat([rows[FEATURES + [TARGET, "Data_Origin"]].reset_index(drop=True), synth],
                         ignore_index=True)
    return combined, synthetic


def parent_ids(synthetic: pd.DataFrame) -> set[str]:
    ids: set[str] = set()
    for column in ["Parent_Source_Row_ID", "Neighbour_Source_Row_ID",
                   "Parent_Source_Row_IDs_Left", "Parent_Source_Row_IDs_Right"]:
        if column in synthetic:
            for value in synthetic[column].dropna().astype(str):
                ids.update(part for part in value.split("|") if part)
    return ids


def main() -> None:
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sources" / "data.xls"
    config = make_config(input_path)
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("training_only")
    loaded = load_source_dataset(config, logger)
    identified = add_group_identifiers(loaded.frame, config)
    frame, *_ = audit_and_prepare_dataset(identified, config, loaded.pressure_input_unit_applied)
    primary = create_primary_split(frame, config)
    development = create_development_split(frame, primary, config)
    train_real = real_rows(frame, development.training_index)
    valid_real = real_rows(frame, development.validation_index)
    dev_real = real_rows(frame, primary.development_index)
    test_real = real_rows(frame, primary.holdout_index)
    assert (len(train_real), len(valid_real), len(dev_real), len(test_real)) == (126, 31, 157, 18)
    specs = build_ml_model_specs(config)

    rows, preds, provenance = [], [], []
    for strategy, method in METHODS.items():
        train_pool, train_synth = augment(train_real, method, config)
        if method is not None:  # lineage: generation used training rows only
            used = parent_ids(train_synth)
            leaked = used & set(valid_real["Source_Row_ID"].astype(str)) | used & set(test_real["Source_Row_ID"].astype(str))
            assert not leaked, f"{strategy}: synthetic parents from validation/test {leaked}"
            assert train_synth.attrs["augmentation_input_rows"] == len(train_real), f"{strategy}: generator input was not the 126 training rows"
        final_pool, final_synth = augment(dev_real, method, config)
        for model_name, (estimator, grid) in specs.items():
            best, params, val_metrics, *_ = _fit_validation_search(
                model_name, estimator, grid, train_pool, valid_real.reset_index(drop=True), logger)
            final = clone(estimator).set_params(**params)
            final.fit(final_pool[FEATURES], final_pool[TARGET])
            prediction = final.predict(test_real[FEATURES])
            test_metrics = regression_metrics(test_real[TARGET].to_numpy(), prediction)
            rows.append({
                "Strategy": strategy, "Model": model_name,
                "Parameters": json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}),
                "Training_Real_Rows": len(train_real), "Training_Synthetic_Rows": len(train_synth),
                "Validation_Real_Rows": len(valid_real), "Validation_Synthetic_Rows": 0,
                "FinalRefit_Real_Rows": len(dev_real), "FinalRefit_Synthetic_Rows": len(final_synth),
                **{f"Validation_{k}": v for k, v in val_metrics.items() if k in ("MSE", "RMSE", "MAE", "R2")},
                **{f"Test_{k}": v for k, v in test_metrics.items() if k in ("N", "MSE", "RMSE", "MAE", "R2")},
            })
            for sid, actual, predicted in zip(test_real["Source_Row_ID"], test_real[TARGET], prediction):
                preds.append({"Strategy": strategy, "Model": model_name, "Source_Row_ID": int(sid),
                              "Actual": actual, "Predicted": predicted, "Squared_Error": (actual - predicted) ** 2})
        provenance.append({"Strategy": strategy, "Selection_Synthetic_Rows": len(train_synth),
                           "FinalRefit_Synthetic_Rows": len(final_synth)})

    results = pd.DataFrame(rows)
    selected = results.loc[results.groupby("Strategy")["Validation_MSE"].idxmin()].set_index("Strategy")
    check = selected.loc["real_only_check"]
    # Environment check: Random Forest, SVR and Decision Tree are numerically stable across
    # scikit-learn versions and must reproduce the published real-only results exactly.
    # MLP (L-BFGS) and KNN can differ slightly between versions, so every comparison below
    # uses the real-only reference re-computed in THIS environment ("real_only_check").
    stable = results[(results.Strategy == "real_only_check") & results.Model.isin(list(PUBLISHED_STABLE))]
    for _, row in stable.iterrows():
        if abs(row["Test_MSE"] - PUBLISHED_STABLE[row["Model"]]) > 5e-7:
            raise SystemExit(f"Pipeline reproduction failed for {row['Model']}: {row['Test_MSE']}")
    import sklearn
    environment = {"scikit-learn": sklearn.__version__, "numpy": np.__version__,
                   "real_only_reference_model": check["Model"],
                   "real_only_reference_validation_MSE": float(check["Validation_MSE"]),
                   "real_only_reference_test_MSE": float(check["Test_MSE"]),
                   "matches_published_real_only_MLP": bool(abs(check["Test_MSE"] - PUBLISHED_REAL_ONLY["test_mse"]) < 5e-7)}

    p = pd.DataFrame(preds)
    reference = p[(p.Strategy == "real_only_check") & (p.Model == "Multi-Layer Perceptron")].set_index("Source_Row_ID")
    groups = frame.set_index("Source_Row_ID").loc[reference.index, "Group_ID"].to_numpy()
    rng = np.random.default_rng(SEED)
    unique_groups = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in unique_groups}
    paired = []
    for strategy in [s for s in METHODS if s != "real_only_check"]:
        model = selected.loc[strategy, "Model"]
        current = p[(p.Strategy == strategy) & (p.Model == model)].set_index("Source_Row_ID").loc[reference.index]
        d = (current["Squared_Error"] - reference["Squared_Error"]).to_numpy()
        boots = [np.concatenate([d[members[g]] for g in rng.choice(unique_groups, len(unique_groups))]).mean()
                 for _ in range(N_BOOT)]
        nonzero = d[d != 0]
        paired.append({
            "Strategy": strategy, "Selected_Model": model,
            "Validation_MSE": selected.loc[strategy, "Validation_MSE"],
            "Validation_Change_vs_RealOnly_pct": 100 * (selected.loc[strategy, "Validation_MSE"] / check["Validation_MSE"] - 1),
            "Test_MSE": selected.loc[strategy, "Test_MSE"],
            "Test_Change_vs_RealOnly_pct": 100 * (selected.loc[strategy, "Test_MSE"] / check["Test_MSE"] - 1),
            "Mean_SE_difference_vs_RealOnly": d.mean(),
            "Bootstrap95_low": np.percentile(boots, 2.5), "Bootstrap95_high": np.percentile(boots, 97.5),
            "N_lower_error_of_18": int((d < 0).sum()),
            "Sign_test_p": binomtest(int((nonzero < 0).sum()), len(nonzero), 0.5).pvalue,
            "Wilcoxon_p": wilcoxon(d).pvalue,
        })

    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "all_models_training_only.csv", index=False, float_format="%.6g")
    selected.reset_index().to_csv(OUT / "selected_model_training_only.csv", index=False, float_format="%.6g")
    pd.DataFrame(paired).to_csv(OUT / "paired_vs_real_only.csv", index=False, float_format="%.6g")
    p.to_csv(OUT / "test_predictions_training_only.csv", index=False, float_format="%.6g")
    pd.DataFrame(provenance).to_csv(OUT / "synthetic_counts.csv", index=False)
    (OUT / "environment.json").write_text(json.dumps(environment, indent=2))
    print(environment)
    print(selected[["Model", "Validation_MSE", "Test_MSE", "Test_RMSE", "Test_MAE", "Test_R2",
                    "Training_Synthetic_Rows", "FinalRefit_Synthetic_Rows"]].round(6).to_string())
    print(pd.DataFrame(paired).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
