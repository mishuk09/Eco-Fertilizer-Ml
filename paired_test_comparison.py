"""Paired locked-test comparison of each selected augmented model against the real-only MLP.

Post-hoc analysis added during thesis revision (18 Nov 2026); GAN and CTGAN added on
1 Dec 2026. For every strategy the model compared is the one selected by validation MSE
(read from selected_model_by_strategy.csv): the MLP for the four direct methods, Random
Forest for GAN and SVR for CTGAN. GAN and CTGAN run after the four direct methods, so the
four earlier results, including their bootstrap intervals, are unchanged. It reads only the saved
test predictions of already-frozen models and does not influence model selection.

For each strategy: d_i = SE_aug,i - SE_real,i over the 18 locked-test observations.
Reported: mean d, 95% bootstrap interval resampling the 16 Group_IDs (10,000 resamples,
seed 20261118), number of observations where the augmented model had lower error,
exact two-sided sign test and Wilcoxon signed-rank test.

Usage:  python paired_test_comparison.py
Output: outputs/corrected_ml/comparisons/paired_test_comparison_six_methods_20261201/paired_comparison.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs" / "corrected_ml"
PREFIX = "post_aug_complete_documentation_20260930_"
STRATEGIES = {
    "midpoint_interpolation": "Midpoint interpolation",
    "constrained_random_interpolation": "Constrained random interpolation",
    "empirically_calibrated_noise": "Empirically calibrated noise",
    "smogn_sensitivity": "SMOGN-style",
    "gan_exploratory": "GAN",
    "ctgan_exploratory": "CTGAN",
}
SELECTED = BASE / "comparisons" / "post_aug_complete_documentation_20260930" / "selected_model_by_strategy.csv"
OUT = BASE / "comparisons" / "paired_test_comparison_six_methods_20261201"
N_BOOT, SEED = 10_000, 20261118


def load(strategy: str, model: str = "Multi-Layer Perceptron") -> pd.DataFrame:
    df = pd.read_csv(BASE / f"{PREFIX}{strategy}" / "predictions" / "test_predictions.csv")
    df = df[(df["Model"] == model) & (df["Evaluation_Stage"] == "locked_real_test")]
    assert len(df) == 18, f"{strategy}/{model}: expected 18 locked-test rows, found {len(df)}"
    return df.set_index("Source_Row_ID").sort_index()


def main() -> None:
    selected = pd.read_csv(SELECTED).set_index("Strategy")["Model"]
    assert selected["real_only"] == "Multi-Layer Perceptron"
    real = load("real_only")
    rng = np.random.default_rng(SEED)
    rows = []
    for key, label in STRATEGIES.items():
        model = selected[key]
        aug = load(key, model)
        assert list(aug.index) == list(real.index), f"test rows differ for {key}"
        d = (aug["Squared_Error"] - real["Squared_Error"]).to_numpy()
        groups = real["Group_ID"].to_numpy()
        ug = np.unique(groups)
        idx = {g: np.where(groups == g)[0] for g in ug}
        boots = np.empty(N_BOOT)
        for b in range(N_BOOT):
            pick = rng.choice(ug, size=len(ug), replace=True)
            boots[b] = np.concatenate([d[idx[g]] for g in pick]).mean()
        nz = d[d != 0]
        rows.append({
            "Strategy": label,
            "Selected_Model": model,
            "Real_only_test_MSE": real["Squared_Error"].mean(),
            "Augmented_test_MSE": aug["Squared_Error"].mean(),
            "Mean_SE_difference_aug_minus_real": d.mean(),
            "Bootstrap95_low": np.percentile(boots, 2.5),
            "Bootstrap95_high": np.percentile(boots, 97.5),
            "N_test": len(d),
            "N_groups": len(ug),
            "N_augmented_lower_error": int((d < 0).sum()),
            "Sign_test_p": binomtest(int((nz < 0).sum()), len(nz), 0.5).pvalue,
            "Wilcoxon_p": wilcoxon(d).pvalue,
        })
    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "paired_comparison.csv", index=False, float_format="%.6g")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
