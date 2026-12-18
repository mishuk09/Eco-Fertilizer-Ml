"""Repeated group-aware splits: stability check for the split-order comparison (added Dec 2026).

The published analysis evaluates every strategy on one locked test set of 18 real
observations. This script asks whether its conclusions depend on that single split.
It repeats the whole procedure over many different group-aware splits of the 157
DEVELOPMENT observations only. The 18 locked test observations are never used.

Each repetition r (split seeds 20261210 + r for the internal test and
20261210 + 1000 + r for validation):

1. Internal test: 18 development observations from complete operating-condition
   groups (same size as the locked test set). The remaining 139 observations are
   split into 111 training and 28 validation observations (complete groups,
   about 20% validation, as in the primary 126/31 split).
2. real-only: fit every grid candidate on the 111 real rows, select by validation
   MSE on the 28 real rows, refit on the 139 real rows, predict the internal test.
3. split-then-augment (code name: training-only): synthetic rows are generated from
   the 111 training rows only; selection on the 28 real validation rows; final refit
   on the 139 real rows plus synthetic rows regenerated from those 139 rows.
4. augment-then-split (code name: post-split): synthetic rows are generated from
   the 139 rows, the combined pool is split 80:20 at random (seed 42), selection uses
   the mixed validation partition, and the final refit uses the whole pool.
5. Each strategy's selected model (lowest validation MSE among the five models) is
   compared with the selected real-only model on the same internal test rows.

Everything else is identical to the published code: the same cleaning, grouping,
five models, grids (149 configurations), augmentation functions and random_state 42
for models and generators. Only the split changes between repetitions, and nothing
is carried from one repetition to the next. The analysis is descriptive: internal
test sets overlap between repetitions, so repetitions are not independent samples.

Main run: four direct methods (midpoint, constrained random, empirical noise,
SMOGN-style) x 50 repetitions. GAN and CTGAN run separately over repetitions 1-10
(same splits), because they were clearly inferior on the locked test set and their
generator training dominates the computational cost.

Usage (from the repository root):
    python repeated_group_splits.py --reference-check        # step 1: must pass
    python repeated_group_splits.py --repeats 50             # step 2: main run
    python repeated_group_splits.py --include-generative --repeats 10   # step 3
    python repeated_group_splits.py --summarize              # rebuild the summaries

The runs are resumable: each finished repetition is saved in its own rep_XX folder and
skipped when the command is started again. Completed files are never overwritten
(the script stops instead), in line with AGENTS.md.
Output: outputs/corrected_ml/comparisons/repeated_group_splits_20261210/
"""
from __future__ import annotations

import argparse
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
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.audit import audit_and_prepare_dataset  # noqa: E402
from src.augmentation import (  # noqa: E402
    CTGAN, EMPIRICAL_NOISE, GAN, MIDPOINT, RANDOM_INTERPOLATION, SMOGN,
)
from src.config import FEATURES, TARGET  # noqa: E402
from src.data_loader import load_source_dataset  # noqa: E402
from src.evaluation import regression_metrics  # noqa: E402
from src.grouping import add_group_identifiers  # noqa: E402
from src.models import build_ml_model_specs  # noqa: E402
from src.splitting import (  # noqa: E402
    PrimarySplit, _exact_group_subset, assert_disjoint_groups, create_development_split,
    create_primary_split,
)
from src.training import (  # noqa: E402
    _fit_validation_search, build_post_augmentation_pool, split_post_augmentation_pool,
)
from training_only_augmentation import augment, make_config, parent_ids, real_rows  # noqa: E402

OUT = ROOT / "outputs" / "corrected_ml" / "comparisons" / "repeated_group_splits_20261210"
COMPARISONS = ROOT / "outputs" / "corrected_ml" / "comparisons"
PUBLISHED_POST_SPLIT = ROOT / "outputs" / "corrected_ml" / "post_aug_complete_documentation_20260930_{}" / "metrics" / "model_comparison.csv"
PUBLISHED_TRAINING_ONLY = COMPARISONS / "training_only_augmentation_six_methods_20261201" / "all_models_training_only.csv"

BASE_SEED = 20261210
INTERNAL_TEST_ROWS, VALIDATION_ROWS = 18, 28
DIRECT = {
    "midpoint_interpolation": MIDPOINT,
    "constrained_random_interpolation": RANDOM_INTERPOLATION,
    "empirically_calibrated_noise": EMPIRICAL_NOISE,
    "smogn_sensitivity": SMOGN,
}
GENERATIVE = {"gan_exploratory": GAN, "ctgan_exploratory": CTGAN}
PROTOCOLS = ("split_then_augment", "augment_then_split")
# Numerically stable across scikit-learn versions (RF, SVR, DT reproduced exactly before).
STABLE_MODELS = ("Random Forest", "Support Vector Regression", "Decision Tree")
PUBLISHED_SKLEARN = "1.9.0"


# --------------------------------------------------------------------------- data
def load_frame(input_path: Path):
    config = make_config(input_path)
    logger = logging.getLogger("repeated_group_splits")
    loaded = load_source_dataset(config, logger)
    identified = add_group_identifiers(loaded.frame, config)
    frame, *_ = audit_and_prepare_dataset(identified, config, loaded.pressure_input_unit_applied)
    primary = create_primary_split(frame, config)  # the published locked split (seed 42)
    # Sizes are derived by the cleaning code (AGENTS.md: do not hard-code the cleaned sample size).
    assert len(primary.holdout_index) == config.holdout_rows
    assert len(primary.development_index) + len(primary.holdout_index) == len(frame)
    return config, frame, primary


def repetition_split(frame, primary, r):
    """Internal test / training / validation positions for repetition r (locked test excluded)."""
    development = primary.development_index
    internal_test = _exact_group_subset(frame, development, INTERNAL_TEST_ROWS, BASE_SEED + r,
                                        f"internal test (repetition {r})")
    inner = np.setdiff1d(development, internal_test, assume_unique=True)
    validation = _exact_group_subset(frame, inner, VALIDATION_ROWS, BASE_SEED + 1000 + r,
                                     f"validation (repetition {r})")
    training = np.setdiff1d(inner, validation, assume_unique=True)
    locked = set(primary.holdout_index.tolist())
    for name, index in (("internal test", internal_test), ("validation", validation), ("training", training)):
        if locked & set(index.tolist()):
            raise RuntimeError(f"Repetition {r}: locked test rows entered the {name} partition")
    groups = frame["Group_ID"]
    assert_disjoint_groups(groups.iloc[training], groups.iloc[validation], "training/validation")
    assert_disjoint_groups(groups.iloc[training], groups.iloc[internal_test], "training/internal test")
    assert_disjoint_groups(groups.iloc[validation], groups.iloc[internal_test], "validation/internal test")
    assert len(internal_test) == INTERNAL_TEST_ROWS and len(validation) == VALIDATION_ROWS
    assert len(training) + len(validation) + len(internal_test) == len(development)
    return training, validation, internal_test


# --------------------------------------------------------------------------- fitting
def fit_all_models(specs, train_pool, valid_rows, refit_pool, test_rows, logger):
    """Validation-based selection for the five models, refit, predict the test rows once."""
    rows, preds = [], []
    for model_name, (estimator, grid) in specs.items():
        _, params, val_metrics, *_ = _fit_validation_search(
            model_name, estimator, grid, train_pool.reset_index(drop=True),
            valid_rows.reset_index(drop=True), logger)
        final = clone(estimator).set_params(**params)
        final.fit(refit_pool[FEATURES], refit_pool[TARGET])
        prediction = final.predict(test_rows[FEATURES])
        test_metrics = regression_metrics(test_rows[TARGET].to_numpy(), prediction)
        rows.append({
            "Model": model_name,
            "Parameters": json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}),
            "Training_Rows": len(train_pool),
            "Training_Synthetic_Rows": int((train_pool["Data_Origin"] != "Original").sum()),
            "Validation_Rows": len(valid_rows),
            "Validation_Synthetic_Rows": int((valid_rows["Data_Origin"] != "Original").sum()),
            "Refit_Rows": len(refit_pool),
            "Refit_Synthetic_Rows": int((refit_pool["Data_Origin"] != "Original").sum()),
            **{f"Validation_{k}": v for k, v in val_metrics.items() if k in ("MSE", "RMSE", "MAE", "R2")},
            **{f"Test_{k}": v for k, v in test_metrics.items() if k in ("N", "MSE", "RMSE", "MAE", "R2")},
        })
        for sid, actual, predicted in zip(test_rows["Source_Row_ID"], test_rows[TARGET], prediction):
            preds.append({"Model": model_name, "Source_Row_ID": int(sid), "Actual": actual,
                          "Predicted": predicted, "Squared_Error": (actual - predicted) ** 2})
    return rows, preds


def run_strategy(kind, method, config, specs, frame, train_idx, valid_idx, test_idx, logger):
    """One strategy on one split. kind: real_only | split_then_augment | augment_then_split."""
    started = time.perf_counter()
    train_real = real_rows(frame, train_idx)
    valid_real = real_rows(frame, valid_idx)
    test_real = real_rows(frame, test_idx)
    inner_idx = np.sort(np.concatenate([train_idx, valid_idx]))
    inner_real = real_rows(frame, inner_idx)
    info = {"generation_seconds": 0.0, "generator_cache": "not_applicable"}
    if kind == "real_only":
        train_pool, valid_rows, refit_pool = train_real, valid_real, inner_real
    elif kind == "split_then_augment":
        train_pool, train_synth = augment(train_real, method, config)
        used = parent_ids(train_synth)
        outside = used - set(train_real["Source_Row_ID"].astype(str))
        if outside:
            raise RuntimeError(f"{method}: synthetic parents outside the training rows: {sorted(outside)[:5]}")
        if train_synth.attrs["augmentation_input_rows"] != len(train_real):
            raise RuntimeError(f"{method}: generator input was not the {len(train_real)} training rows")
        refit_pool, refit_synth = augment(inner_real, method, config)
        valid_rows = valid_real
        info = {"generation_seconds": float(train_synth.attrs.get("generation_seconds", 0.0))
                + float(refit_synth.attrs.get("generation_seconds", 0.0)),
                "generator_cache": f"{train_synth.attrs.get('generation_cache_status')}|{refit_synth.attrs.get('generation_cache_status')}"}
    elif kind == "augment_then_split":
        cfg = replace(config, augmentation_enabled=True, augmentation_method=method)
        pseudo = PrimarySplit(inner_idx, test_idx, pd.DataFrame(), {})
        pool, synthetic = build_post_augmentation_pool(frame, pseudo, cfg)
        if synthetic.attrs.get("augmentation_input_rows") != len(inner_idx):
            raise RuntimeError(f"{method}: post-split generator input was not the {len(inner_idx)} inner rows")
        tr, va = split_post_augmentation_pool(pool, cfg)
        train_pool, valid_rows, refit_pool = pool.iloc[tr].copy(), pool.iloc[va].copy(), pool
        info = {"generation_seconds": float(synthetic.attrs.get("generation_seconds", 0.0)),
                "generator_cache": str(synthetic.attrs.get("generation_cache_status"))}
    else:
        raise ValueError(kind)
    rows, preds = fit_all_models(specs, train_pool, valid_rows, refit_pool, test_real, logger)
    info["strategy_seconds"] = time.perf_counter() - started
    return rows, preds, info


def run_block(label, strategies, config, specs, frame, train_idx, valid_idx, test_idx, logger):
    """Run a list of (protocol, method_name, method) and return tidy frames."""
    all_rows, all_preds, timing = [], [], []
    for protocol, method_name, method in strategies:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            rows, preds, info = run_strategy(protocol, method, config, specs, frame,
                                             train_idx, valid_idx, test_idx, logger)
        n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        for row in rows:
            row.update({"Protocol": protocol, "Method": method_name})
        for pred in preds:
            pred.update({"Protocol": protocol, "Method": method_name})
        all_rows += rows
        all_preds += preds
        timing.append({"Protocol": protocol, "Method": method_name, "Convergence_Warnings": n_conv, **info})
        print(f"    {label}: {protocol:<20} {method_name:<34} {info['strategy_seconds']:7.1f} s", flush=True)
    order = ["Protocol", "Method", "Model"]
    results = pd.DataFrame(all_rows)
    results = results[order + [c for c in results.columns if c not in order]]
    return results, pd.DataFrame(all_preds), pd.DataFrame(timing)


# --------------------------------------------------------------------------- reference check
def reference_check(config, specs, frame, primary, logger):
    """Run the same functions on the PUBLISHED split; stable models must match the published outputs."""
    dev = create_development_split(frame, primary, config)
    strategies = [("real_only", "real_only", None)]
    strategies += [("split_then_augment", n, m) for n, m in DIRECT.items()]
    strategies += [("augment_then_split", n, m) for n, m in DIRECT.items()]
    print("Reference check on the published split (126 training / 31 validation / 18 locked test)")
    results, _, _ = run_block("reference", strategies, config, specs, frame,
                              dev.training_index, dev.validation_index, primary.holdout_index, logger)
    published_to = pd.read_csv(PUBLISHED_TRAINING_ONLY)
    import sklearn
    # In the published environment (scikit-learn 1.9.0) MLP and KNN must also match exactly.
    strict = sklearn.__version__ == PUBLISHED_SKLEARN
    checks = []
    for _, row in results.iterrows():
        if row["Protocol"] == "augment_then_split" or row["Protocol"] == "real_only":
            name = "real_only" if row["Protocol"] == "real_only" else row["Method"]
            pub = pd.read_csv(str(PUBLISHED_POST_SPLIT).format(name))
            pub_row = pub[pub["Model"] == row["Model"]].iloc[0]
            source = f"post_aug_complete_documentation_20260930_{name}"
        else:
            pub_row = published_to[(published_to.Strategy == row["Method"]) & (published_to.Model == row["Model"])].iloc[0]
            source = "training_only_augmentation_six_methods_20261201"
        for metric in ("Validation_MSE", "Test_MSE"):
            mine, published = float(row[metric]), float(pub_row[metric])
            # training-only CSV is stored with 6 significant digits
            tolerance = max(5e-7, 1e-5 * abs(published))
            checks.append({"Protocol": row["Protocol"], "Method": row["Method"], "Model": row["Model"],
                           "Metric": metric, "This_Run": mine, "Published": published, "Source": source,
                           "Abs_Difference": abs(mine - published), "Match": abs(mine - published) <= tolerance,
                           "Required": row["Model"] in STABLE_MODELS or strict})
    checks = pd.DataFrame(checks)
    OUT.mkdir(parents=True, exist_ok=True)
    checks.to_csv(OUT / "reference_check.csv", index=False, float_format="%.8g")
    required = checks[checks.Required]
    passed = bool(required.Match.all())
    report = {"passed": passed, "required_checks": int(len(required)), "required_matches": int(required.Match.sum()),
              "other_checks": int((~checks.Required).sum()), "other_matches": int(checks[~checks.Required].Match.sum()),
              "strict_all_models": strict,
              "note": ("All five models must match (published scikit-learn version)." if strict else
                       "RF, SVR and DT must match exactly; MLP and KNN may differ between scikit-learn versions "
                       f"(published results used {PUBLISHED_SKLEARN})."),
              **environment()}
    (OUT / "reference_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not passed:
        print(checks[checks.Required & ~checks.Match].to_string(index=False))
        raise SystemExit("Reference check FAILED: the repeated-split code does not reproduce the published results.")
    print("Reference check PASSED.")


# --------------------------------------------------------------------------- repetitions
def run_repetitions(config, specs, frame, primary, logger, repeats, generative):
    if not (OUT / "reference_check.json").exists() or not json.loads((OUT / "reference_check.json").read_text())["passed"]:
        raise SystemExit("Run `python repeated_group_splits.py --reference-check` first; it must pass.")
    methods = GENERATIVE if generative else DIRECT
    prefix = "generative" if generative else "main"
    strategies = [] if generative else [("real_only", "real_only", None)]
    strategies += [(p, n, m) for p in PROTOCOLS for n, m in methods.items()]
    OUT.mkdir(parents=True, exist_ok=True)
    run_started = time.perf_counter()
    for r in range(1, repeats + 1):
        folder = OUT / f"rep_{r:02d}"
        done = folder / f"{prefix}_done.json"
        if done.exists():
            print(f"Split {r}/{repeats}: already done, skipped", flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        rep_started = time.perf_counter()
        train_idx, valid_idx, test_idx = repetition_split(frame, primary, r)
        print(f"Split {r}/{repeats} (seed {BASE_SEED + r}); elapsed {(time.perf_counter() - run_started) / 60:.1f} min", flush=True)
        if generative and not (folder / "main_done.json").exists():
            # the generative run needs the real-only reference on the same split
            strategies_r = [("real_only", "real_only", None)] + strategies
        else:
            strategies_r = strategies
        results, preds, timing = run_block(f"rep {r:02d}", strategies_r, config, specs, frame,
                                           train_idx, valid_idx, test_idx, logger)
        split = pd.DataFrame({"Source_Row_ID": frame.iloc[np.concatenate([train_idx, valid_idx, test_idx])]["Source_Row_ID"].astype(int).to_numpy(),
                              "Group_ID": frame.iloc[np.concatenate([train_idx, valid_idx, test_idx])]["Group_ID"].to_numpy(),
                              "Partition": ["training"] * len(train_idx) + ["validation"] * len(valid_idx) + ["internal_test"] * len(test_idx)})
        for name, table in ((f"{prefix}_results.csv", results), (f"{prefix}_test_predictions.csv", preds),
                            (f"{prefix}_timing.csv", timing), ("split_assignment.csv", split)):
            path = folder / name
            if path.exists() and name != "split_assignment.csv":
                raise SystemExit(f"Refusing to overwrite {path}")
            if not path.exists():
                table.to_csv(path, index=False, float_format="%.10g")
        done.write_text(json.dumps({"repetition": r, "seconds": time.perf_counter() - rep_started,
                                    "split_seed": BASE_SEED + r, "validation_seed": BASE_SEED + 1000 + r,
                                    **environment()}, indent=2))
    print(f"Finished {prefix} run in {(time.perf_counter() - run_started) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------- summary
def _load(prefix):
    res, pred, tim = [], [], []
    for folder in sorted(OUT.glob("rep_*")):
        if not (folder / f"{prefix}_done.json").exists():
            continue
        r = int(folder.name.split("_")[1])
        for store, name in ((res, "results"), (pred, "test_predictions"), (tim, "timing")):
            table = pd.read_csv(folder / f"{prefix}_{name}.csv")
            table.insert(0, "Repetition", r)
            store.append(table)
    if not res:
        return None, None, None
    return pd.concat(res), pd.concat(pred), pd.concat(tim)


def summarize():
    main = _load("main")
    gen = _load("generative")
    if main[0] is None:
        raise SystemExit("No finished main repetitions to summarize.")
    results = pd.concat([t for t in (main[0], gen[0]) if t is not None], ignore_index=True)
    preds = pd.concat([t for t in (main[1], gen[1]) if t is not None], ignore_index=True)
    timing = pd.concat([t for t in (main[2], gen[2]) if t is not None], ignore_index=True)
    # keep one real-only result per repetition (main run first)
    results = results.drop_duplicates(["Repetition", "Protocol", "Method", "Model"])
    preds = preds.drop_duplicates(["Repetition", "Protocol", "Method", "Model", "Source_Row_ID"])
    results.to_csv(OUT / "all_repetitions_all_models.csv", index=False, float_format="%.10g")
    timing.to_csv(OUT / "all_repetitions_timing.csv", index=False, float_format="%.6g")

    idx = results.groupby(["Repetition", "Protocol", "Method"])["Validation_MSE"].idxmin()
    selected = results.loc[idx].reset_index(drop=True)
    ref = selected[selected.Protocol == "real_only"].set_index("Repetition")
    rows = []
    for _, s in selected[selected.Protocol != "real_only"].iterrows():
        r = s.Repetition
        base = ref.loc[r]
        cur = preds[(preds.Repetition == r) & (preds.Protocol == s.Protocol) & (preds.Method == s.Method) & (preds.Model == s.Model)].set_index("Source_Row_ID")
        bas = preds[(preds.Repetition == r) & (preds.Protocol == "real_only") & (preds.Model == base.Model)].set_index("Source_Row_ID").loc[cur.index]
        d = (cur.Squared_Error - bas.Squared_Error).to_numpy()
        rows.append({"Repetition": r, "Protocol": s.Protocol, "Method": s.Method, "Selected_Model": s.Model,
                     "RealOnly_Model": base.Model, "Validation_MSE": s.Validation_MSE, "RealOnly_Validation_MSE": base.Validation_MSE,
                     "Validation_Change_pct": 100 * (s.Validation_MSE / base.Validation_MSE - 1),
                     "Test_MSE": s.Test_MSE, "RealOnly_Test_MSE": base.Test_MSE,
                     "Test_Change_pct": 100 * (s.Test_MSE / base.Test_MSE - 1),
                     "Mean_SE_Difference": d.mean(), "N_Lower_Error_of_18": int((d < 0).sum())})
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT / "selected_vs_real_only_by_repetition.csv", index=False, float_format="%.10g")

    def q(x, p):
        return float(np.percentile(x, p))
    summary = []
    for (protocol, method), g in paired.groupby(["Protocol", "Method"]):
        summary.append({"Protocol": protocol, "Method": method, "Repetitions": len(g),
                        "Validation_Change_pct_median": g.Validation_Change_pct.median(),
                        "Validation_Change_pct_p5": q(g.Validation_Change_pct, 5), "Validation_Change_pct_p95": q(g.Validation_Change_pct, 95),
                        "Test_Change_pct_median": g.Test_Change_pct.median(),
                        "Test_Change_pct_p5": q(g.Test_Change_pct, 5), "Test_Change_pct_p95": q(g.Test_Change_pct, 95),
                        "Share_Test_Better_than_RealOnly": float((g.Test_MSE < g.RealOnly_Test_MSE).mean()),
                        "Share_Validation_Better_than_RealOnly": float((g.Validation_MSE < g.RealOnly_Validation_MSE).mean()),
                        "Median_Mean_SE_Difference": g.Mean_SE_Difference.median()})
    pd.DataFrame(summary).to_csv(OUT / "summary_by_protocol_and_method.csv", index=False, float_format="%.6g")

    # split-order effect within the same repetition and method
    wide = paired.pivot_table(index=["Repetition", "Method"], columns="Protocol", values=["Validation_Change_pct", "Test_Change_pct"])
    if ("Validation_Change_pct", "augment_then_split") in wide and ("Validation_Change_pct", "split_then_augment") in wide:
        order = pd.DataFrame({
            "Validation_Change_pct_augment_then_split": wide[("Validation_Change_pct", "augment_then_split")],
            "Validation_Change_pct_split_then_augment": wide[("Validation_Change_pct", "split_then_augment")],
            "Test_Change_pct_augment_then_split": wide[("Test_Change_pct", "augment_then_split")],
            "Test_Change_pct_split_then_augment": wide[("Test_Change_pct", "split_then_augment")]}).reset_index()
        order["Validation_Gain_Larger_Under_Augment_Then_Split"] = (
            order.Validation_Change_pct_augment_then_split < order.Validation_Change_pct_split_then_augment)
        order.to_csv(OUT / "split_order_effect_by_repetition.csv", index=False, float_format="%.6g")
        order.groupby("Method").agg(
            Repetitions=("Repetition", "size"),
            Share_Validation_Gain_Larger_Under_Augment_Then_Split=("Validation_Gain_Larger_Under_Augment_Then_Split", "mean"),
            Median_Validation_Change_augment_then_split=("Validation_Change_pct_augment_then_split", "median"),
            Median_Validation_Change_split_then_augment=("Validation_Change_pct_split_then_augment", "median"),
        ).reset_index().to_csv(OUT / "split_order_effect_summary.csv", index=False, float_format="%.6g")

    # real-only model stability
    ro = results[results.Protocol == "real_only"]
    rank = ro.assign(Test_Rank=ro.groupby("Repetition")["Test_MSE"].rank(method="min"))
    model_summary = rank.groupby("Model").agg(
        Repetitions=("Repetition", "size"), Test_MSE_median=("Test_MSE", "median"),
        Test_MSE_p5=("Test_MSE", lambda x: q(x, 5)), Test_MSE_p95=("Test_MSE", lambda x: q(x, 95)),
        Share_Lowest_Test_MSE=("Test_Rank", lambda x: float((x == 1).mean())),
        Mean_Test_Rank=("Test_Rank", "mean")).reset_index()

    chosen = selected[selected.Protocol == "real_only"]["Model"].value_counts(normalize=True)
    model_summary["Share_Selected_By_Validation"] = model_summary.Model.map(chosen).fillna(0.0)
    model_summary.to_csv(OUT / "real_only_model_stability.csv", index=False, float_format="%.6g")
    timing.groupby(["Protocol", "Method"]).agg(
        Runs=("strategy_seconds", "size"), Median_Strategy_Seconds=("strategy_seconds", "median"),
        Median_Generation_Seconds=("generation_seconds", "median"),
        Total_Convergence_Warnings=("Convergence_Warnings", "sum")).reset_index().to_csv(
        OUT / "timing_summary.csv", index=False, float_format="%.6g")
    _figure(paired)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(model_summary.round(4).to_string(index=False))


def _figure(paired):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    labels = {"midpoint_interpolation": "Midpoint", "constrained_random_interpolation": "Constrained random",
              "empirically_calibrated_noise": "Empirical noise", "smogn_sensitivity": "SMOGN-style",
              "gan_exploratory": "GAN", "ctgan_exploratory": "CTGAN"}
    methods = [m for m in labels if m in set(paired.Method)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200, sharey=False)
    for ax, column, title in zip(axes, ("Validation_Change_pct", "Test_Change_pct"),
                                 ("Validation MSE change vs real-only (%)", "Internal-test MSE change vs real-only (%)")):
        data, positions, colours = [], [], []
        for i, m in enumerate(methods):
            for j, (p, c) in enumerate((("augment_then_split", "#F58518"), ("split_then_augment", "#4C78A8"))):
                v = paired[(paired.Method == m) & (paired.Protocol == p)][column]
                if len(v):
                    data.append(v.to_numpy()); positions.append(i * 3 + j); colours.append(c)
        box = ax.boxplot(data, positions=positions, widths=0.8, patch_artist=True, showfliers=True)
        for patch, c in zip(box["boxes"], colours):
            patch.set_facecolor(c); patch.set_alpha(0.75)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks([i * 3 + 0.5 for i in range(len(methods))])
        ax.set_xticklabels([labels[m] for m in methods], rotation=20)
        ax.set_title(title, fontsize=10)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color="#F58518", label="Augment-then-split"), Patch(color="#4C78A8", label="Split-then-augment")],
                   fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "repeated_split_change_boxplot.png", bbox_inches="tight")
    plt.close(fig)


def environment():
    import sklearn
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reference-check", action="store_true")
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument("--include-generative", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--input", type=Path, default=ROOT / "sources" / "data.xls",
                        help="source data (default: sources/data.xls)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("repeated_group_splits")
    config, frame, primary = load_frame(args.input)
    specs = build_ml_model_specs(config)
    if args.reference_check:
        reference_check(config, specs, frame, primary, logger)
    if args.repeats:
        run_repetitions(config, specs, frame, primary, logger, args.repeats, args.include_generative)
        summarize()
    elif args.summarize:
        summarize()
    elif not args.reference_check:
        parser.print_help()


if __name__ == "__main__":
    main()
