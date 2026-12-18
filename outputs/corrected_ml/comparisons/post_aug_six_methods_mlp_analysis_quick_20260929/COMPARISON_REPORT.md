# Post-augmentation-split sensitivity comparison

Every branch uses the same automatically deduplicated 175-row dataset and the same 18-row locked real test partition. The real-only reference uses the exact group-disjoint 126/31 development split from new-comparison. For each augmented strategy, all 157 real development rows are augmented first and the resulting pool is then split 80/20 by row. Consequently, augmented validation partitions contain synthetic observations and can be related to training rows. Their validation metrics are deliberately contamination-prone and are reported only to quantify the impact of this ordering. Locked-test metrics are descriptive and are not used for selection.

| Strategy | Role | Selected model | Validation MSE | Apparent change vs real-only | Validation real | Validation synthetic | Test MSE | Test RMSE | Test MAE | Test R² |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real_only | Primary analysis | Random Forest | 0.014356 | +0.00% | 31 | 0 | 0.024622 | 0.156915 | 0.129123 | 0.93479 |
| midpoint_interpolation | Principal augmentation analysis | Multi-Layer Perceptron | 0.005148 | -64.14% | 31 | 18 | 0.017329 | 0.131639 | 0.109812 | 0.95410 |
| constrained_random_interpolation | Principal augmentation analysis | Multi-Layer Perceptron | 0.004819 | -66.43% | 31 | 18 | 0.017810 | 0.133454 | 0.111147 | 0.95283 |
| empirically_calibrated_noise | Secondary control | Multi-Layer Perceptron | 0.009313 | -35.13% | 35 | 28 | 0.021784 | 0.147593 | 0.116801 | 0.94230 |
| smogn_sensitivity | Rare-target sensitivity analysis | Multi-Layer Perceptron | 0.004650 | -67.61% | 35 | 28 | 0.018668 | 0.136633 | 0.118760 | 0.95056 |
| gan_exploratory | Exploratory generative analysis | Multi-Layer Perceptron | 0.028114 | +95.83% | 35 | 28 | 0.063576 | 0.252143 | 0.154020 | 0.83161 |
| ctgan_exploratory | Exploratory generative analysis | K-Nearest Neighbors | 0.391670 | +2628.30% | 35 | 28 | 0.181783 | 0.426360 | 0.324415 | 0.51853 |

A negative apparent change denotes lower validation MSE, but the values are not directly comparable because each strategy has a different post-augmentation validation composition. No cross-strategy winner is selected from these contaminated validation metrics. The 18-row locked test remains original real data. Standard SMOTE is excluded because the outcome is continuous regression, not class imbalance.
