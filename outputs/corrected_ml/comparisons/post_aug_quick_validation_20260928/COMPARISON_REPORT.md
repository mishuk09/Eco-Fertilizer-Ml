# Post-augmentation-split sensitivity comparison

Every branch uses the same automatically deduplicated 175-row dataset and the same 18-row locked real test partition. For each augmented strategy, all 157 real development rows are augmented first and the resulting pool is then split 80/20 by row. Consequently, augmented validation partitions contain synthetic observations and can be related to training rows. Validation metrics are deliberately contamination-prone and are reported only to quantify the impact of this ordering. Locked-test metrics are descriptive and are not used for selection.

| Strategy | Role | Selected model | Validation MSE | Apparent change vs real-only | Validation real | Validation synthetic | Test MSE | Test RMSE | Test MAE | Test R² |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real_only | Primary analysis | Multi-Layer Perceptron | 0.007212 | +0.00% | 32 | 0 | 0.016405 | 0.128081 | 0.107581 | 0.95655 |
| midpoint_interpolation | Principal augmentation analysis | Multi-Layer Perceptron | 0.005148 | -28.61% | 31 | 18 | 0.017329 | 0.131639 | 0.109812 | 0.95410 |
| constrained_random_interpolation | Principal augmentation analysis | Multi-Layer Perceptron | 0.004819 | -33.17% | 31 | 18 | 0.017810 | 0.133454 | 0.111147 | 0.95283 |
| empirically_calibrated_noise | Secondary control | Multi-Layer Perceptron | 0.009313 | +29.13% | 35 | 28 | 0.021784 | 0.147593 | 0.116801 | 0.94230 |
| random_duplication | Secondary control | Multi-Layer Perceptron | 0.003875 | -46.26% | 35 | 28 | 0.017163 | 0.131009 | 0.105282 | 0.95454 |
| bootstrap_resampling | Secondary control | Multi-Layer Perceptron | 0.002342 | -67.53% | 35 | 28 | 0.016687 | 0.129179 | 0.102540 | 0.95580 |
| smogn_sensitivity | Rare-target sensitivity analysis | Multi-Layer Perceptron | 0.004650 | -35.52% | 35 | 28 | 0.018668 | 0.136633 | 0.118760 | 0.95056 |
| gan_exploratory | Exploratory generative analysis | Multi-Layer Perceptron | 0.028114 | +289.83% | 35 | 28 | 0.063576 | 0.252143 | 0.154020 | 0.83161 |
| ctgan_exploratory | Exploratory generative analysis | K-Nearest Neighbors | 0.391670 | +5330.95% | 35 | 28 | 0.181783 | 0.426360 | 0.324415 | 0.51853 |

A negative apparent change denotes lower validation MSE, but the values are not directly comparable because each strategy has a different post-augmentation validation composition. No cross-strategy winner is selected from these contaminated validation metrics. The 18-row locked test remains original real data. Standard SMOTE is excluded because the outcome is continuous regression, not class imbalance.
