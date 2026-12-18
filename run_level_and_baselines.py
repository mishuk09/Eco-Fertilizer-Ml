"""Matched statistical baselines and leave-one-run-out evaluation (added 12 Dec 2026).

This script adds two analyses to the published workflow. It does not change or
replace any existing script or result.

Part A - matched baselines on the published locked split
    The published RSM-PSO model of Mohamad et al. (2024) was fitted to and
    evaluated on all 238 readings (MSE 0.09727, in-sample). Here the same quadratic
    response-surface form is refitted by ordinary least squares (OLS) under the
    same protocol as the machine-learning models:
      * validation: fit on the 126 training rows, score the 31 validation rows;
      * test: fit on the 157 development rows, predict the 18 locked test rows once.
    A first-order linear regression is added as the simplest reference. Neither
    baseline has hyperparameters, so validation is reported but not used for
    selection. The five real-only models are recomputed with the published code
    and checked against the published results, then compared with the baselines on
    the same 18 rows (group bootstrap, sign count, Wilcoxon).
    Sanity checks: the published PSO predictions stored in the source file must
    reproduce MSE 0.09727 on all 238 readings, and OLS on the same 238 readings
    (same quadratic form) must give an in-sample MSE no larger than that.

Part B - leave-one-run-out (LORO)
    Each of the five experimental runs (one feed-rate / pressure combination each)
    is held out in turn. Inside the four training runs, hyperparameters are chosen
    by an inner leave-one-run-out over those four runs (pooled inner MSE), the
    chosen configuration is refitted on the four runs and predicts the held-out run
    once. Every cleaned observation is predicted exactly once.
      * real-only: five models with the unchanged grids, the quadratic RSM and the
        linear baseline; MLP repeated with seeds 42-46 (seed sensitivity). The
        real-only results must reproduce the archived 22 Nov 2026 run-level analysis.
      * split-then-augment (code name: training-only), optional: synthetic rows are
        generated only from the runs used for fitting - from three runs for each
        inner validation fit and from the four training runs for the final refit.
        The held-out run never informs generation, selection or fitting.
    Run labels are assigned from the original reading order before exact-duplicate
    removal; because every run has its own feed-rate / pressure combination, exact
    duplicates cannot span runs.

Usage (from the repository root):
    python run_level_and_baselines.py --baselines          # Part A, about 1 minute
    python run_level_and_baselines.py --loro                # Part B real-only + reference check, ~5-10 min
    python run_level_and_baselines.py --loro-augment        # Part B split-then-augment, 4 direct methods
    python run_level_and_baselines.py --summarize           # tables, figure and SUMMARY.md
Each part is saved in its own sub-folder and skipped if it is already complete.
Completed files are never overwritten (AGENTS.md); an incomplete sub-folder stops
the script so that it can be inspected and renamed by hand.
Output: outputs/corrected_ml/comparisons/run_level_and_baselines_20261212/
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import platform
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.audit import audit_and_prepare_dataset  # noqa: E402
from src.augmentation import (  # noqa: E402
    EMPIRICAL_NOISE, MIDPOINT, RANDOM_INTERPOLATION, SMOGN,
)
from src.config import FEATURES, PUBLISHED_PSO, TARGET  # noqa: E402
from src.data_loader import load_source_dataset  # noqa: E402
from src.evaluation import regression_metrics  # noqa: E402
from src.grouping import add_group_identifiers  # noqa: E402
from src.models import build_ml_model_specs  # noqa: E402
from src.splitting import create_development_split, create_primary_split  # noqa: E402
from src.training import _fit_validation_search  # noqa: E402
from training_only_augmentation import augment, make_config, parent_ids, real_rows  # noqa: E402

COMPARISONS = ROOT / "outputs" / "corrected_ml" / "comparisons"
OUT_NAME = "run_level_and_baselines_20261212"
PUBLISHED_REAL_ONLY = (ROOT / "outputs" / "corrected_ml" / "post_aug_complete_documentation_20260930_real_only"
                       / "metrics" / "model_comparison.csv")
PUBLISHED_SKLEARN = "1.9.0"
PUBLISHED_RSM_PSO_MSE = 0.09727

# Experimental runs in the original reading order (source rows, 1-based, inclusive).
# The script checks that feed rate and pressure are constant inside each run and change
# exactly at these boundaries, so the map is verified against the data on every run.
RUNS = [
    ("R1_6rpm_200kPa", 1, 80, 6, 200),
    ("R2_4rpm_400kPa", 81, 119, 4, 400),
    ("R3_6rpm_400kPa", 120, 159, 6, 400),
    ("R4_4rpm_600kPa", 160, 198, 4, 600),
    ("R5_6rpm_600kPa", 199, 238, 6, 600),
]

RSM = "Quadratic RSM (OLS)"
LINEAR = "Linear regression (OLS)"
MLP = "Multi-Layer Perceptron"
ML_MODELS = ("Random Forest", "K-Nearest Neighbors", "Decision Tree", "Support Vector Regression", MLP)
STABLE = ("Random Forest", "Decision Tree", "Support Vector Regression", RSM, LINEAR)
MLP_SEEDS = [42, 43, 44, 45, 46]
DIRECT = {
    "midpoint_interpolation": MIDPOINT,
    "constrained_random_interpolation": RANDOM_INTERPOLATION,
    "empirically_calibrated_noise": EMPIRICAL_NOISE,
    "smogn_sensitivity": SMOGN,
}
N_BOOT, BOOT_SEED = 10_000, 20261212

# Archived run-level results (post-augmentation-split-comparison-code,
# outputs/corrected_ml/comparisons/run_level_evaluation_20261122, scikit-learn 1.9.0).
ARCHIVE_LORO_MSE = {
    "Random Forest": 0.0332062, "Decision Tree": 0.0388038, "K-Nearest Neighbors": 0.0479949,
    RSM: 0.0892287, "Support Vector Regression": 0.132942, MLP: 1.43888,
}
ARCHIVE_MLP_SEEDS = {42: 1.43888, 43: 0.248398, 44: 0.561317, 45: 0.306271, 46: 0.345785}


# --------------------------------------------------------------------------- helpers
def baseline_specs() -> dict:
    """Same quadratic pipeline as the archived run-level script, plus a first-order model."""
    rsm = Pipeline([("scale", StandardScaler()), ("poly", PolynomialFeatures(degree=2)),
                    ("model", LinearRegression())])
    linear = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
    return {RSM: (rsm, {}), LINEAR: (linear, {})}


def candidates(grid: dict) -> list[dict]:
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def readable(params: dict) -> str:
    return json.dumps({k.replace("model__", ""): (list(v) if isinstance(v, tuple) else v)
                       for k, v in params.items()})


def matches(value: float, reference: float) -> bool:
    return abs(value - reference) <= max(6e-7, 1e-5 * abs(reference))  # published values are rounded


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    if path.exists():
        raise SystemExit(f"Refusing to overwrite {path}")
    frame.to_csv(path, index=False, float_format="%.8g")


def save_json(obj: dict, path: Path) -> None:
    if path.exists():
        raise SystemExit(f"Refusing to overwrite {path}")
    path.write_text(json.dumps(obj, indent=2, default=str))


def start_block(out: Path, name: str) -> Path | None:
    """Return a fresh folder for this part, or None if the part is already complete."""
    folder = out / name
    if (folder / "done.json").exists():
        print(f"{name}: already complete, skipped ({folder})")
        return None
    if folder.exists():
        raise SystemExit(f"{folder} exists but is incomplete. Rename it (do not delete results) and run again.")
    folder.mkdir(parents=True)
    return folder


def environment() -> dict:
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "strict_reference_check": sklearn.__version__ == PUBLISHED_SKLEARN}


def group_bootstrap(d: np.ndarray, groups: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in unique}
    boots = [np.concatenate([d[members[g]] for g in rng.choice(unique, len(unique))]).mean()
             for _ in range(N_BOOT)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# --------------------------------------------------------------------------- data
def load_data(input_path: Path, out: Path):
    """Return config, condition-grouped frame, run-grouped frame and the raw 238 source rows."""
    config = make_config(input_path)
    config = replace(config, output_root=out)
    logger = logging.getLogger("run_level_and_baselines")
    loaded = load_source_dataset(config, logger)
    source = loaded.frame.copy()
    source.insert(0, "Source_Row_ID", np.arange(1, len(source) + 1))

    # Run map from the reading order, verified against the recorded settings.
    if RUNS[-1][2] != len(source) or RUNS[0][1] != 1:
        raise SystemExit(f"Run boundaries do not cover the {len(source)} source rows")
    run_id = pd.Series(index=source.index, dtype=object)
    for name, first, last, feed, pressure in RUNS:
        rows = source["Source_Row_ID"].between(first, last)
        block = source.loc[rows]
        if not (np.allclose(block["Feed_Rate_rpm"], feed) and np.allclose(block["Pressure_kPa"], pressure)):
            raise SystemExit(f"{name}: rows {first}-{last} are not all {feed} rpm / {pressure} kPa")
        run_id[rows] = name
    setting = source["Feed_Rate_rpm"].astype(str) + "|" + source["Pressure_kPa"].astype(str)
    changes = (np.flatnonzero(setting.to_numpy()[1:] != setting.to_numpy()[:-1]) + 2).tolist()
    if changes != [r[1] for r in RUNS[1:]]:
        raise SystemExit(f"Feed-rate/pressure changes at source rows {changes}, not at the run boundaries")
    source["Run_ID"] = run_id.astype(str)

    map_path = out / "run_id_map.csv"
    run_map = source[["Source_Row_ID", "Run_ID"]]
    if map_path.exists():
        if not pd.read_csv(map_path).equals(run_map.reset_index(drop=True)):
            raise SystemExit(f"{map_path} differs from the verified run map")
    else:
        out.mkdir(parents=True, exist_ok=True)
        run_map.to_csv(map_path, index=False)

    frames = {}
    for basis, cfg in (("condition", config),
                       ("run", replace(config, grouping_basis="run", run_id_map=map_path))):
        identified = add_group_identifiers(loaded.frame, cfg)
        frames[basis], *_ = audit_and_prepare_dataset(identified, cfg, loaded.pressure_input_unit_applied)
    condition, run = frames["condition"], frames["run"]
    # Same strict deduplication under both groupings (AGENTS.md: size derived in code).
    if sorted(condition["Source_Row_ID"]) != sorted(run["Source_Row_ID"]):
        raise SystemExit("Deduplication differs between condition and run grouping")
    per_run = run.groupby("Run_ID")[["Feed_Rate_rpm", "Pressure_kPa"]].nunique()
    if (per_run != 1).any().any():
        raise SystemExit("A run contains more than one feed-rate/pressure combination")
    return config, condition, run, source


# --------------------------------------------------------------------------- Part A
def part_baselines(config, frame, source, out: Path) -> None:
    folder = start_block(out, "A_baselines_locked_split")
    if folder is None:
        return
    started = time.time()
    logger = logging.getLogger("baselines")
    primary = create_primary_split(frame, config)
    development = create_development_split(frame, primary, config)
    train, valid = real_rows(frame, development.training_index), real_rows(frame, development.validation_index)
    dev, test = real_rows(frame, primary.development_index), real_rows(frame, primary.holdout_index)
    assert len(test) == config.holdout_rows and len(dev) + len(test) == len(frame)
    assert len(train) + len(valid) == len(dev)
    locked = set(test["Source_Row_ID"])
    assert not locked & set(dev["Source_Row_ID"]), "locked test rows inside development data"

    rows, preds = [], []
    specs = build_ml_model_specs(config)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for name, (estimator, grid) in specs.items():
            _, params, val, *_ = _fit_validation_search(name, estimator, grid, train.reset_index(drop=True),
                                                        valid.reset_index(drop=True), logger)
            final = clone(estimator).set_params(**params).fit(dev[FEATURES], dev[TARGET])
            pred = final.predict(test[FEATURES])
            rows.append({"Model": name, "Type": "machine learning", "Parameters": readable(params),
                         "Validation_MSE": val["MSE"], "Validation_R2": val["R2"],
                         **{f"Test_{k}": v for k, v in regression_metrics(test[TARGET], pred).items()}})
            preds += [{"Model": name, "Source_Row_ID": int(s), "Actual": a, "Predicted": p}
                      for s, a, p in zip(test["Source_Row_ID"], test[TARGET], pred)]
    for name, (estimator, _) in baseline_specs().items():
        val_pred = clone(estimator).fit(train[FEATURES], train[TARGET]).predict(valid[FEATURES])
        final = clone(estimator).fit(dev[FEATURES], dev[TARGET])
        pred = final.predict(test[FEATURES])
        val = regression_metrics(valid[TARGET], val_pred)
        rank = int(np.linalg.matrix_rank(final[:-1].transform(dev[FEATURES])))
        n_terms = final[:-1].transform(dev[FEATURES]).shape[1]
        rows.append({"Model": name, "Type": "statistical baseline", "Parameters": f"design rank {rank} of {n_terms} terms",
                     "Validation_MSE": val["MSE"], "Validation_R2": val["R2"],
                     **{f"Test_{k}": v for k, v in regression_metrics(test[TARGET], pred).items()}})
        preds += [{"Model": name, "Source_Row_ID": int(s), "Actual": a, "Predicted": p}
                  for s, a, p in zip(test["Source_Row_ID"], test[TARGET], pred)]
    # Historical reference only: published PSO predictions (fitted on all 238 readings, test rows included).
    pso = source.set_index("Source_Row_ID").loc[test["Source_Row_ID"], PUBLISHED_PSO].to_numpy()
    rows.append({"Model": "Published RSM-PSO [18] (fitted on all 238 rows)", "Type": "historical, not held out",
                 "Parameters": "published coefficients", "Validation_MSE": np.nan, "Validation_R2": np.nan,
                 **{f"Test_{k}": v for k, v in regression_metrics(test[TARGET], pso).items()}})
    results = pd.DataFrame(rows)
    p = pd.DataFrame(preds)
    p["Squared_Error"] = (p["Actual"] - p["Predicted"]) ** 2

    # Reference check: recomputed real-only models must reproduce the published results.
    env = environment()
    published = pd.read_csv(PUBLISHED_REAL_ONLY).set_index("Model")
    checks = []
    for _, r in results[results["Type"] == "machine learning"].iterrows():
        for metric in ("Validation_MSE", "Test_MSE"):
            ref = float(published.loc[r["Model"], metric])
            required = env["strict_reference_check"] or r["Model"] in STABLE
            checks.append({"Model": r["Model"], "Metric": metric, "This_Run": r[metric], "Published": ref,
                           "Match": matches(r[metric], ref), "Required": required})
    checks = pd.DataFrame(checks)

    # Sanity checks on all 238 readings (in-sample, as in the published study).
    full = []
    y_all = source[TARGET].to_numpy()
    full.append({"Check": "Published PSO predictions, all source rows (in-sample)", "Rows": len(source),
                 "MSE": float(np.mean((y_all - source[PUBLISHED_PSO]) ** 2)), "Expected": PUBLISHED_RSM_PSO_MSE})
    for label, data in (("all source rows", source), ("deduplicated rows", frame)):
        est = clone(baseline_specs()[RSM][0]).fit(data[FEATURES], data[TARGET])
        full.append({"Check": f"Quadratic OLS refit, {label} (in-sample)", "Rows": len(data),
                     "MSE": float(mean_squared_error(data[TARGET], est.predict(data[FEATURES]))),
                     "Expected": "<= published PSO value" if label == "all source rows" else ""})
    full = pd.DataFrame(full)
    pso_ok = matches(full.loc[0, "MSE"], PUBLISHED_RSM_PSO_MSE) or abs(full.loc[0, "MSE"] - PUBLISHED_RSM_PSO_MSE) < 5e-5
    ols_ok = full.loc[1, "MSE"] <= full.loc[0, "MSE"] + 1e-12

    # Paired comparisons on the 18 locked rows: each baseline vs each real-only model.
    groups = frame.set_index("Source_Row_ID").loc[test["Source_Row_ID"], "Group_ID"].to_numpy()
    se = p.pivot(index="Source_Row_ID", columns="Model", values="Squared_Error").loc[test["Source_Row_ID"]]
    paired = []
    for base in (RSM, LINEAR):
        for model in ML_MODELS:
            d = (se[model] - se[base]).to_numpy()   # negative: ML lower error than the baseline
            low, high = group_bootstrap(d, groups, BOOT_SEED)
            nonzero = d[d != 0]
            paired.append({"Baseline": base, "Model": model, "Baseline_Test_MSE": se[base].mean(),
                           "Model_Test_MSE": se[model].mean(), "Mean_SE_Difference": d.mean(),
                           "Change_vs_Baseline_pct": 100 * (se[model].mean() / se[base].mean() - 1),
                           "Bootstrap95_low": low, "Bootstrap95_high": high,
                           "Rows_Model_Lower_of_18": int((d < 0).sum()),
                           "Sign_test_p": binomtest(int((nonzero < 0).sum()), len(nonzero), 0.5).pvalue if len(nonzero) else np.nan,
                           "Wilcoxon_p": wilcoxon(d).pvalue if len(nonzero) else np.nan})

    save_csv(results, folder / "locked_split_all_models.csv")
    save_csv(p, folder / "locked_test_predictions.csv")
    save_csv(pd.DataFrame(paired), folder / "paired_ml_vs_baselines.csv")
    save_csv(full, folder / "full_data_sanity_checks.csv")
    save_csv(checks, folder / "reference_check.csv")
    passed = bool(checks.loc[checks.Required, "Match"].all()) and pso_ok and ols_ok
    print(results[["Model", "Validation_MSE", "Test_MSE", "Test_R2"]].round(6).to_string(index=False))
    print(full.to_string(index=False))
    print(f"Reference check: {int(checks.Match.sum())}/{len(checks)} match "
          f"({int(checks[checks.Required].Match.sum())}/{int(checks.Required.sum())} required)")
    if not passed and not config.quick:
        save_json({"passed": False, **env}, folder / "FAILED.json")
        raise SystemExit("Part A checks FAILED - see reference_check.csv / full_data_sanity_checks.csv")
    save_json({"passed": passed, "quick_test": config.quick, "seconds": round(time.time() - started, 1), **env},
              folder / "done.json")
    print(f"Part A complete ({time.time() - started:.0f} s): {folder}")


# --------------------------------------------------------------------------- Part B
def loro(frame, estimator, grid, runs, config, method=None, seed=None, pools=None):
    """Nested leave-one-run-out. method=None is real-only; otherwise split-then-augment."""
    groups = frame["Run_ID"].to_numpy()
    y = frame[TARGET].to_numpy()
    predictions = np.full(len(frame), np.nan)
    folds = []
    for held_out in runs:
        inner_runs = [r for r in runs if r != held_out]
        best = None
        for params in candidates(grid):
            model = clone(estimator).set_params(**params)
            if seed is not None:
                model.set_params(model__random_state=seed)
            inner_pred, inner_obs = [], []
            for inner in inner_runs:
                pool = pools[(held_out, inner)]
                valid = frame[groups == inner]
                model.fit(pool[FEATURES], pool[TARGET])
                inner_pred.append(model.predict(valid[FEATURES]))
                inner_obs.append(valid[TARGET].to_numpy())
            score = mean_squared_error(np.concatenate(inner_obs), np.concatenate(inner_pred))
            if best is None or score < best[0]:
                best = (score, params)
        final = clone(estimator).set_params(**best[1])
        if seed is not None:
            final.set_params(model__random_state=seed)
        pool = pools[(held_out, None)]
        final.fit(pool[FEATURES], pool[TARGET])
        test = groups == held_out
        predictions[test] = final.predict(frame.loc[test, FEATURES])
        m = regression_metrics(y[test], predictions[test])
        folds.append({"Held_Out_Run": held_out, "Refit_Real_Rows": int((pool["Data_Origin"] == "Original").sum()),
                      "Refit_Synthetic_Rows": int((pool["Data_Origin"] != "Original").sum()),
                      "Held_Out_Rows": int(test.sum()), "Selected_Parameters": readable(best[1]),
                      "Inner_LORO_MSE": best[0],
                      **{f"Held_Out_{k}": m[k] for k in ("MSE", "RMSE", "MAE", "R2")}})
    assert not np.isnan(predictions).any(), "every row must be predicted exactly once"
    return predictions, folds


def build_pools(frame, runs, config, method):
    """Training pools for every inner fit and final refit; synthetic rows from the fitting runs only."""
    groups = frame["Run_ID"].to_numpy()
    pools, info = {}, []
    for held_out in runs:
        for inner in [r for r in runs if r != held_out] + [None]:
            fit_runs = [r for r in runs if r not in (held_out, inner)]
            positions = np.flatnonzero(np.isin(groups, fit_runs))
            rows = real_rows(frame, positions)
            pool, synthetic = augment(rows, method, config)
            if method is not None:
                used = parent_ids(synthetic)
                outside = used - set(rows["Source_Row_ID"].astype(str))
                if outside:
                    raise RuntimeError(f"{method}: synthetic parents outside the fitting runs: {sorted(outside)[:5]}")
                if synthetic.attrs["augmentation_input_rows"] != len(rows):
                    raise RuntimeError(f"{method}: generator input was not the fitting runs")
            excluded = set(frame.loc[np.isin(groups, [held_out, inner]), "Source_Row_ID"])
            assert not excluded & set(rows["Source_Row_ID"]), "held-out rows entered a training pool"
            pools[(held_out, inner)] = pool
            info.append({"Held_Out_Run": held_out, "Inner_Validation_Run": inner or "final refit",
                         "Fitting_Runs": "|".join(fit_runs), "Real_Rows": len(rows),
                         "Synthetic_Rows": int((pool["Data_Origin"] != "Original").sum())})
    return pools, pd.DataFrame(info)


def run_loro_strategy(label, frame, runs, config, specs, method, folder, seeds=False):
    pools, pool_info = build_pools(frame, runs, config, method)
    y = frame[TARGET].to_numpy()
    summary, fold_rows, pred_rows = [], [], []
    for name, (estimator, grid) in specs.items():
        t0 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            predictions, folds = loro(frame, estimator, grid, runs, config, method, pools=pools)
        pooled = regression_metrics(y, predictions)
        fold_mse = [f["Held_Out_MSE"] for f in folds]
        summary.append({"Strategy": label, "Model": name, "N": pooled["N"], "LORO_MSE": pooled["MSE"],
                        "LORO_RMSE": pooled["RMSE"], "LORO_MAE": pooled["MAE"], "LORO_R2": pooled["R2"],
                        "Run_MSE_Min": min(fold_mse), "Run_MSE_Max": max(fold_mse),
                        "Negative_Predictions": pooled["Negative_Predictions"], "Candidates": len(candidates(grid)),
                        "Convergence_Warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
                        "Seconds": round(time.time() - t0, 1)})
        fold_rows += [{"Strategy": label, "Model": name, **f} for f in folds]
        pred_rows += [{"Strategy": label, "Model": name, "Source_Row_ID": int(s), "Run_ID": r,
                       "Actual": a, "Predicted": p, "Squared_Error": (a - p) ** 2}
                      for s, r, a, p in zip(frame["Source_Row_ID"], frame["Run_ID"], y, predictions)]
        print(f"  {label:<34} {name:<26} LORO MSE {pooled['MSE']:.5f}  R2 {pooled['R2']:.3f}  ({time.time() - t0:.0f} s)",
              flush=True)
    # Per-fold model selection among the five ML models (lowest inner LORO MSE), as in the main analysis.
    folds_df = pd.DataFrame(fold_rows)
    preds_df = pd.DataFrame(pred_rows)
    ml = folds_df[folds_df.Model.isin(ML_MODELS)]
    chosen = ml.loc[ml.groupby("Held_Out_Run")["Inner_LORO_MSE"].idxmin(), ["Held_Out_Run", "Model"]]
    sel = preds_df.merge(chosen.rename(columns={"Held_Out_Run": "Run_ID"}), on=["Run_ID", "Model"])
    sel_metrics = regression_metrics(sel["Actual"], sel["Predicted"])
    summary.append({"Strategy": label, "Model": "Selected (per fold)", "N": sel_metrics["N"],
                    "LORO_MSE": sel_metrics["MSE"], "LORO_RMSE": sel_metrics["RMSE"], "LORO_MAE": sel_metrics["MAE"],
                    "LORO_R2": sel_metrics["R2"],
                    "Selected_Models": "|".join(f"{r}:{m}" for r, m in zip(chosen.Held_Out_Run, chosen.Model))})
    save_csv(pd.DataFrame(summary), folder / "loro_summary.csv")
    save_csv(folds_df, folder / "loro_folds.csv")
    save_csv(preds_df, folder / "loro_predictions.csv")
    save_csv(pool_info, folder / "training_pools.csv")
    return pd.DataFrame(summary), pools


def part_loro(config, frame, out: Path) -> None:
    folder = start_block(out, "B1_loro_real_only")
    if folder is None:
        return
    started = time.time()
    runs = sorted(frame["Run_ID"].unique())
    sizes = frame["Run_ID"].value_counts().sort_index().to_dict()
    print(f"LORO on {len(frame)} cleaned observations; runs: {sizes}")
    specs = dict(build_ml_model_specs(config))
    specs.update(baseline_specs())
    summary, pools = run_loro_strategy("real_only", frame, runs, config, specs, None, folder)

    y = frame[TARGET].to_numpy()
    seed_rows = []
    estimator, grid = specs[MLP]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for seed in MLP_SEEDS:
            pred, folds = loro(frame, estimator, grid, runs, config, None, seed=seed, pools=pools)
            m = regression_metrics(y, pred)
            seed_rows.append({"Seed": seed, "LORO_MSE": m["MSE"], "LORO_MAE": m["MAE"], "LORO_R2": m["R2"],
                              **{f"MSE_{f['Held_Out_Run']}": f["Held_Out_MSE"] for f in folds}})
            print(f"  MLP seed {seed}: LORO MSE {m['MSE']:.5f}", flush=True)
    seeds = pd.DataFrame(seed_rows)

    env = environment()
    checks = []
    by_model = summary.set_index("Model")
    for model, ref in ARCHIVE_LORO_MSE.items():
        value = float(by_model.loc[model, "LORO_MSE"])
        checks.append({"Item": f"LORO MSE {model}", "This_Run": value, "Archived": ref,
                       "Match": matches(value, ref), "Required": env["strict_reference_check"] or model in STABLE})
    for seed, ref in ARCHIVE_MLP_SEEDS.items():
        value = float(seeds.set_index("Seed").loc[seed, "LORO_MSE"])
        checks.append({"Item": f"MLP seed {seed}", "This_Run": value, "Archived": ref,
                       "Match": matches(value, ref), "Required": env["strict_reference_check"]})
    checks = pd.DataFrame(checks)
    save_csv(seeds, folder / "mlp_seed_sensitivity.csv")
    save_csv(checks, folder / "reference_check.csv")
    print(checks.to_string(index=False))
    if not checks.loc[checks.Required, "Match"].all() and not config.quick:
        save_json({"passed": False, **env}, folder / "FAILED.json")
        raise SystemExit("LORO reference check FAILED - see reference_check.csv")
    save_json({"passed": bool(checks.loc[checks.Required, "Match"].all()), "quick_test": config.quick, "run_sizes": sizes, "seconds": round(time.time() - started, 1), **env},
              folder / "done.json")
    print(f"Part B1 complete ({time.time() - started:.0f} s): {folder}")


def part_loro_augment(config, frame, out: Path, methods: list[str]) -> None:
    if not (out / "B1_loro_real_only" / "done.json").exists():
        raise SystemExit("Run --loro first: the real-only LORO reference must pass before augmentation")
    runs = sorted(frame["Run_ID"].unique())
    specs = build_ml_model_specs(config)
    for name in methods:
        folder = start_block(out, f"B2_loro_split_then_augment_{name}")
        if folder is None:
            continue
        started = time.time()
        run_loro_strategy(f"split_then_augment:{name}", frame, runs, config, specs, DIRECT[name], folder)
        save_json({"seconds": round(time.time() - started, 1), **environment()}, folder / "done.json")
        print(f"{name} complete ({time.time() - started:.0f} s)")


# --------------------------------------------------------------------------- summary
def part_summarize(out: Path) -> None:
    folder = out / "summary"
    if folder.exists():
        raise SystemExit(f"{folder} already exists; rename it to rebuild the summary")
    folder.mkdir(parents=True)
    lines = ["# Matched baselines and leave-one-run-out evaluation", ""]
    a = out / "A_baselines_locked_split"
    if (a / "done.json").exists():
        res = pd.read_csv(a / "locked_split_all_models.csv")
        full = pd.read_csv(a / "full_data_sanity_checks.csv")
        paired = pd.read_csv(a / "paired_ml_vs_baselines.csv")
        lines += ["## A. Locked split (157 development / 18 locked test)", "",
                  "| Model | Type | Validation MSE | Test MSE | Test R² |", "| --- | --- | --- | --- | --- |"]
        for r in res.itertuples():
            v = "—" if pd.isna(r.Validation_MSE) else f"{r.Validation_MSE:.6f}"
            lines.append(f"| {r.Model} | {r.Type} | {v} | {r.Test_MSE:.6f} | {r.Test_R2:.4f} |")
        lines += ["", "Full-data sanity checks (in-sample, all readings):", ""]
        lines += [f"- {r.Check}: MSE {r.MSE:.6f} ({r.Rows} rows)" for r in full.itertuples()]
        lines += ["", "Paired comparison with the quadratic RSM on the 18 locked rows "
                  "(negative = lower error than RSM; 95% group-bootstrap CI):", "",
                  "| Model | Test MSE | Change vs RSM | 95% CI of mean SE difference | Rows lower of 18 | Wilcoxon p |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for r in paired[paired.Baseline == RSM].itertuples():
            lines.append(f"| {r.Model} | {r.Model_Test_MSE:.6f} | {r.Change_vs_Baseline_pct:+.1f}% | "
                         f"[{r.Bootstrap95_low:.4f}, {r.Bootstrap95_high:.4f}] | {r.Rows_Model_Lower_of_18} | {r.Wilcoxon_p:.4f} |")
        lines.append("")
    summaries = [pd.read_csv(p / "loro_summary.csv") for p in sorted(out.glob("B*_loro_*"))
                 if (p / "done.json").exists()]
    if summaries:
        s = pd.concat(summaries, ignore_index=True)
        real = s[s.Strategy == "real_only"].set_index("Model")
        lines += ["## B. Leave-one-run-out (each run held out once)", "",
                  "| Model | LORO MSE | RMSE | R² | Run MSE range | vs RSM |", "| --- | --- | --- | --- | --- | --- |"]
        rsm = real.loc[RSM, "LORO_MSE"]
        for model, r in real.sort_values("LORO_MSE").iterrows():
            rng = "" if pd.isna(r.get("Run_MSE_Min")) else f"{r.Run_MSE_Min:.4f}–{r.Run_MSE_Max:.4f}"
            lines.append(f"| {model} | {r.LORO_MSE:.6f} | {r.LORO_RMSE:.4f} | {r.LORO_R2:.4f} | {rng} | "
                         f"{100 * (r.LORO_MSE / rsm - 1):+.1f}% |")
        if "Selected_Models" in real.columns and pd.notna(real.loc["Selected (per fold)", "Selected_Models"]):
            lines += ["", f"Per-fold selection (real-only): {real.loc['Selected (per fold)', 'Selected_Models']}"]
        b1 = out / "B1_loro_real_only"
        seeds = pd.read_csv(b1 / "mlp_seed_sensitivity.csv")
        lines += ["", "MLP seed sensitivity (LORO MSE): " +
                  ", ".join(f"{r.Seed}: {r.LORO_MSE:.4f}" for r in seeds.itertuples())]
        folds = pd.read_csv(b1 / "loro_folds.csv")
        wide = folds.pivot(index="Model", columns="Held_Out_Run", values="Held_Out_MSE")
        wins = (wide.lt(wide.loc[RSM], axis=1)).sum(axis=1)
        lines += ["", "Runs (of 5) in which each model had lower held-out MSE than the RSM: " +
                  ", ".join(f"{m}: {int(wins[m])}" for m in ML_MODELS)]
        aug = s[s.Strategy != "real_only"]
        if len(aug):
            lines += ["", "Split-then-augment under LORO (change vs real-only LORO MSE, same model):", "",
                      "| Method | " + " | ".join(ML_MODELS) + " | Selected |", "| --- |" + " --- |" * (len(ML_MODELS) + 1)]
            for strategy, sub in aug.groupby("Strategy", sort=False):
                sub = sub.set_index("Model")
                cells = [f"{100 * (sub.loc[m, 'LORO_MSE'] / real.loc[m, 'LORO_MSE'] - 1):+.1f}%"
                         for m in list(ML_MODELS) + ["Selected (per fold)"]]
                lines.append(f"| {strategy.split(':', 1)[1]} | " + " | ".join(cells) + " |")
        plot_loro(s, folder / "loro_comparison.png")
        save_csv(s, folder / "loro_all_strategies.csv")
    (folder / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {folder}")


def plot_loro(s: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = [m for m in list(ML_MODELS) + [RSM, LINEAR] if m in set(s.Model)]
    strategies = list(dict.fromkeys(s.Strategy))
    colours = ["#1f4e79", "#e07b39", "#7aa95c", "#b54b4b", "#8064a2"]
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(models) + 1.8))
    for k, strategy in enumerate(strategies):
        sub = s[s.Strategy == strategy].set_index("Model")
        ys = [i + (k - (len(strategies) - 1) / 2) * 0.12 for i in range(len(models))]
        xs = [sub.loc[m, "LORO_MSE"] if m in sub.index else np.nan for m in models]
        ax.scatter(xs, ys, s=36, color=colours[k % len(colours)], label=strategy.replace("split_then_augment:", "STA: "),
                   zorder=3)
    ax.axvline(PUBLISHED_RSM_PSO_MSE, color="#777777", ls="--", lw=1)
    ax.text(PUBLISHED_RSM_PSO_MSE, len(models) - 0.3, " published RSM-PSO (in-sample)", fontsize=8, color="#555555")
    ax.set_yticks(range(len(models)), models)
    ax.set_xscale("log")
    ax.set_xlabel("Leave-one-run-out MSE (ppm², log scale)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baselines", action="store_true", help="Part A: matched baselines on the locked split")
    parser.add_argument("--loro", action="store_true", help="Part B1: real-only LORO with reference check")
    parser.add_argument("--loro-augment", action="store_true", help="Part B2: split-then-augment under LORO")
    parser.add_argument("--methods", nargs="+", choices=list(DIRECT), default=list(DIRECT))
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--input", type=Path, default=ROOT / "sources" / "data.xls")
    parser.add_argument("--quick", action="store_true", help="small grids, separate test folder (not for results)")
    args = parser.parse_args()
    if not (args.baselines or args.loro or args.loro_augment or args.summarize):
        parser.error("choose at least one of --baselines, --loro, --loro-augment, --summarize")
    logging.basicConfig(level=logging.WARNING)
    out = COMPARISONS / (OUT_NAME + ("_quick_test" if args.quick else ""))
    if args.baselines or args.loro or args.loro_augment:
        config, condition, run, source = load_data(args.input, out)
        if args.quick:
            config = replace(config, quick=True)
        if args.baselines:
            part_baselines(config, condition, source, out)
        if args.loro:
            part_loro(config, run, out)
        if args.loro_augment:
            part_loro_augment(config, run, out, args.methods)
    if args.summarize:
        part_summarize(out)


if __name__ == "__main__":
    main()
