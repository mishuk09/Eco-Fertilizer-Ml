# Post-augmentation-split sensitivity comparison

Every branch uses the same automatically deduplicated 175-row dataset and the same 18-row locked real test partition. The real-only reference uses the exact group-disjoint 126/31 development split from new-comparison. For each augmented strategy, all 157 real development rows are augmented first and the resulting pool is then split 80/20 by row. Consequently, augmented validation partitions contain synthetic observations and can be related to training rows. Their validation metrics are deliberately contamination-prone and are reported only to quantify the impact of this ordering. Locked-test metrics are descriptive and are not used for selection.

Training metrics are diagnostic only and do not affect hyperparameter selection, model selection, validation scores, or locked-test evaluation.

| Strategy | Role | Selected model | Selection-training MSE | Final-refit training MSE | Validation MSE | Apparent change vs real-only | Validation real | Validation synthetic | Test MSE | Test RMSE | Test MAE | Test R² |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real_only | Primary analysis | Multi-Layer Perceptron | 0.003336 | 0.003679 | 0.014134 | +0.00% | 31 | 0 | 0.018823 | 0.137198 | 0.114845 | 0.95015 |
| midpoint_interpolation | Principal augmentation analysis | Multi-Layer Perceptron | 0.000929 | 0.001799 | 0.005148 | -63.57% | 31 | 18 | 0.017329 | 0.131639 | 0.109812 | 0.95410 |
| constrained_random_interpolation | Principal augmentation analysis | Multi-Layer Perceptron | 0.001367 | 0.002134 | 0.004819 | -65.90% | 31 | 18 | 0.017810 | 0.133454 | 0.111147 | 0.95283 |
| empirically_calibrated_noise | Secondary control | Multi-Layer Perceptron | 0.008045 | 0.008146 | 0.008130 | -42.48% | 35 | 28 | 0.017326 | 0.131627 | 0.102527 | 0.95411 |
| smogn_sensitivity | Rare-target sensitivity analysis | Multi-Layer Perceptron | 0.002573 | 0.002319 | 0.004575 | -67.63% | 35 | 28 | 0.017121 | 0.130848 | 0.115789 | 0.95465 |
| gan_exploratory | Exploratory generative analysis | Random Forest | 0.037398 | 0.041598 | 0.217166 | +1436.49% | 35 | 28 | 0.176259 | 0.419832 | 0.286997 | 0.53316 |
| ctgan_exploratory | Exploratory generative analysis | Support Vector Regression | 0.437818 | 0.412314 | 0.276465 | +1856.04% | 35 | 28 | 0.072204 | 0.268709 | 0.219247 | 0.80876 |

A negative apparent change denotes lower validation MSE, but the values are not directly comparable because each strategy has a different post-augmentation validation composition. No cross-strategy winner is selected from these contaminated validation metrics. The 18-row locked test remains original real data. Standard SMOTE is excluded because the outcome is continuous regression, not class imbalance.
