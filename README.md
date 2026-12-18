# Ammonia emission prediction with machine learning and data augmentation

Code for the study *Comparative Evaluation of Machine Learning Models with Data
Augmentation for Ammonia Emission Prediction in Urea Fertilizer Manufacturing*.

Five models (Random Forest, Decision Tree, K-Nearest Neighbours, Support Vector
Regression and Multi-Layer Perceptron) predict ammonia concentration (ppm) from inlet
temperature, binder feed rate and atomization pressure in a laboratory-scale
fluidized-bed urea granulator. The project compares training on real data only with
six data-augmentation methods, and tests whether the apparent augmentation gains
come from leakage between the training and validation data.

## Data

- `sources/data.xls`: the previously published 238-row source dataset (read-only).
- Exact duplicate rows are removed in code (238 -> 175 real observations).
- A group-aware split by operating condition reserves 18 observations as a
  **locked real test set**. The remaining 157 observations form the development set.
  The flowchart value of 161 is arithmetically inconsistent with 175 - 18 and is
  therefore corrected to 157.
- For the real-only reference, the development set is split group-disjointly into
  126 training and 31 validation observations.
- The 18 locked test observations are never used for synthetic generation, model
  selection or refitting.

## The three analyses

| Analysis | Synthetic rows generated from | Validation data | Script |
|---|---|---|---|
| 1. Real-only (primary benchmark) | none | 31 real rows | `compare_approaches.py` |
| 2. Post-split augmentation (6 methods) | all 157 development rows, **before** the 80/20 train/validation split | mixed real + synthetic | `compare_approaches.py`, paired tests in `paired_test_comparison.py` |
| 3. Training-only augmentation (6 methods) | the 126 training rows only, **after** the split | 31 real rows | `training_only_augmentation.py` |

In every analysis the model is selected by validation MSE, refitted on the full
development pool and evaluated **once** on the same 18 locked real test rows.
Each augmented model is then compared with the real-only model by paired tests on the
18 test rows (group bootstrap 95% interval, sign test and Wilcoxon test).

### Augmentation methods

1. Within-stratum midpoint interpolation.
2. Constrained random interpolation.
3. Empirically calibrated noise.
4. SMOGN-inspired rare-target sensitivity.
5. GAN 1:1 exploratory analysis.
6. CTGAN 1:1 exploratory analysis.

### Analysis 2: post-split augmentation (workflow)

1. Read the immutable 238-row source workbook.
2. Remove 63 exact extra copies automatically, retaining 175 real observations.
3. Reserve 18 complete operating-condition groups as the locked real test set.
4. Generate synthetic rows from all 157 real development rows, combine the real and
   generated rows, and apply a reproducible shuffled 80/20 row split to form training
   and validation partitions.
5. Select hyperparameters and a model by MSE on that validation partition.
6. Refit the selected configuration on the complete real-plus-synthetic development
   pool and evaluate once on the 18-row locked real test set.

**Scientific status.** Because augmentation is fitted before the training/validation
split, validation rows can be synthetic, duplicated, or derived from real observations
that later appear in training. GAN and CTGAN are also trained on the complete
development data before validation rows are designated. Their validation performance
is therefore not an independent generalisation estimate. The code records validation
origin counts, exact train-validation overlaps, traceable parent leakage where
available, and the unavoidable pre-split generation exposure.

The comparison run also creates an MLP-only hyperparameter analysis across all
strategies (three hidden-layer structures and three alpha values), heatmaps,
overall/real/synthetic validation-component figures, and implementation-derived
time- and space-complexity tables for the six generators with measured generation
time, input size, output size and GAN/CTGAN cache status.

### Analysis 3: training-only augmentation

1. Use the same cleaning, 157/18 split and 126/31 real split as the real-only branch.
2. Generate synthetic rows from the 126 training rows only; validate every candidate
   on the 31 real validation rows.
3. Leakage guards: the script stops if any synthetic row has a parent in the
   validation or test rows, or if a generator (including GAN/CTGAN) received anything
   other than the 126 training rows.
4. Final refit: regenerate synthetic rows from all 157 development rows and evaluate
   once on the 18 locked test rows.
5. A `real_only_check` branch must reproduce the published real-only results; the
   script stops if it does not.

## Project structure

```
sources/data.xls                 source data (read-only)
src/                             shared pipeline: loading, cleaning, grouping, splitting,
                                 augmentation, models, training, evaluation, figures
tests/                           automated pipeline-invariant tests
compare_approaches.py            Analyses 1 and 2 (real-only + 6 post-split methods)
paired_test_comparison.py        paired tests for the six post-split methods
training_only_augmentation.py    Analysis 3 with its own paired tests
app.py, corrected_ml_pipeline.py single-strategy pipeline entry points
outputs/corrected_ml/            all results
```

## Requirements

Tested with Python 3.14.6, numpy 2.5.1, pandas 2.3.3, scikit-learn 1.9.0,
matplotlib 3.11.1, joblib 1.6.0, torch 2.14.0 (CPU) and ctgan 0.12.1.

```powershell
python -m pip install -r requirements.txt scipy
```

(`scipy` is used by the paired tests but is not listed in `requirements.txt`.)

## How to run

Open a terminal in the project folder:

```powershell
cd "C:\Mishuk\MMU\FInal evaluation\post-augmentation-split-comparison-code-original"
```

There is no single command; run the steps below in order. Step 3 is independent
and can be run on its own.

**Step 0: check the pipeline (automated tests)**

```powershell
python -m unittest discover -s tests -v
```

**Step 1: real-only and post-split augmentation (Analyses 1 and 2)**

```powershell
python compare_approaches.py --confirm-pressure-unit --run-name post_augmentation_split_full_YYYYMMDD
```

Use a new `--run-name` each time (for example, today's date). The script refuses to
run if that output folder already exists. Results are written to
`outputs/corrected_ml/comparisons/<run-name>/` and
`outputs/corrected_ml/<run-name>_<strategy>/`. This is the longest step.

**Step 2: paired tests for the six post-split methods**

```powershell
python paired_test_comparison.py
```

Reads the saved test predictions of the reference run
`outputs/corrected_ml/post_aug_complete_documentation_20260930_*` and compares the
validation-selected model of each strategy (MLP for the four direct methods, RF for GAN,
SVR for CTGAN) with the real-only MLP. Writes
`outputs/corrected_ml/comparisons/paired_test_comparison_six_methods_20261201/paired_comparison.csv`.
The earlier four-method output is kept in `paired_test_comparison_20261118/`.

**Step 3: training-only augmentation with paired tests (Analysis 3)**

```powershell
python training_only_augmentation.py
```

Writes `outputs/corrected_ml/comparisons/training_only_augmentation_six_methods_20261201/`.
The earlier four-method run is kept in `training_only_augmentation_20261119/`.

> Steps 2 and 3 have fixed output folder names, so running them again overwrites
> their own previous output. Copy the folder first if you need to keep it.

## Reference results (locked test set, 18 observations)

| Strategy | Post-split: model / test MSE | Training-only: model / test MSE |
|---|---|---|
| Real-only | MLP / 0.018823 | MLP / 0.018823 (check) |
| Midpoint interpolation | MLP / 0.017329 | MLP / 0.016548 |
| Constrained random interpolation | MLP / 0.017810 | MLP / 0.017257 |
| Empirically calibrated noise | MLP / 0.017326 | RF / 0.027824 |
| SMOGN-style | MLP / 0.017121 | MLP / 0.015990 |
| GAN | RF / 0.176259 | RF / 0.192799 |
| CTGAN | SVR / 0.072204 | DT / 0.164959 |

A rerun on 27 Nov 2026 reproduced the September results exactly (maximum difference
1.1e-12). The six-method training-only run (1 Dec 2026) reproduced the four direct
methods of the 19 Nov run exactly; under training-only generation the GAN and CTGAN
were significantly worse than the real-only MLP (paired bootstrap intervals above
zero; Wilcoxon p = 0.0028 and 0.0003).

## Safeguards

- `sources/` is read-only input material.
- Every pipeline run creates a new output directory; existing outputs are not
  overwritten.
- The 18-row locked test set stays group-disjoint from the development data and is
  excluded from augmentation and model selection.
- Final performance is reported on real locked-test observations only.
