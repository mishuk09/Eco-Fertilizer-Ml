# Matched baselines and leave-one-run-out evaluation

## A. Locked split (157 development / 18 locked test)

| Model | Type | Validation MSE | Test MSE | Test R² |
| --- | --- | --- | --- | --- |
| Random Forest | machine learning | 0.014503 | 0.026145 | 0.9308 |
| K-Nearest Neighbors | machine learning | 0.031805 | 0.022686 | 0.9399 |
| Decision Tree | machine learning | 0.024671 | 0.025784 | 0.9317 |
| Support Vector Regression | machine learning | 0.020554 | 0.020566 | 0.9455 |
| Multi-Layer Perceptron | machine learning | 0.014134 | 0.018823 | 0.9501 |
| Quadratic RSM (OLS) | statistical baseline | 0.133278 | 0.046364 | 0.8772 |
| Linear regression (OLS) | statistical baseline | 0.432377 | 0.439960 | -0.1653 |
| Published RSM-PSO [18] (fitted on all 238 rows) | historical, not held out | — | 0.088274 | 0.7662 |

Full-data sanity checks (in-sample, all readings):

- Published PSO predictions, all source rows (in-sample): MSE 0.097272 (238 rows)
- Quadratic OLS refit, all source rows (in-sample): MSE 0.066088 (238 rows)
- Quadratic OLS refit, deduplicated rows (in-sample): MSE 0.065894 (175 rows)

Paired comparison with the quadratic RSM on the 18 locked rows (negative = lower error than RSM; 95% group-bootstrap CI):

| Model | Test MSE | Change vs RSM | 95% CI of mean SE difference | Rows lower of 18 | Wilcoxon p |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.026145 | -43.6% | [-0.0401, 0.0000] | 10 | 0.3038 |
| K-Nearest Neighbors | 0.022686 | -51.1% | [-0.0467, -0.0009] | 11 | 0.1540 |
| Decision Tree | 0.025784 | -44.4% | [-0.0461, 0.0065] | 12 | 0.1187 |
| Support Vector Regression | 0.020566 | -55.6% | [-0.0488, -0.0033] | 10 | 0.1674 |
| Multi-Layer Perceptron | 0.018823 | -59.4% | [-0.0469, -0.0080] | 10 | 0.1187 |

## B. Leave-one-run-out (each run held out once)

| Model | LORO MSE | RMSE | R² | Run MSE range | vs RSM |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.033206 | 0.1822 | 0.9198 | 0.0238–0.0369 | -62.8% |
| Selected (per fold) | 0.033206 | 0.1822 | 0.9198 |  | -62.8% |
| Decision Tree | 0.038804 | 0.1970 | 0.9063 | 0.0281–0.0535 | -56.5% |
| K-Nearest Neighbors | 0.047995 | 0.2191 | 0.8841 | 0.0378–0.0516 | -46.2% |
| Quadratic RSM (OLS) | 0.089229 | 0.2987 | 0.7846 | 0.0686–0.1288 | +0.0% |
| Support Vector Regression | 0.132942 | 0.3646 | 0.6790 | 0.0461–0.3731 | +49.0% |
| Linear regression (OLS) | 0.410030 | 0.6403 | 0.0101 | 0.3101–0.4895 | +359.5% |
| Multi-Layer Perceptron | 1.438875 | 1.1995 | -2.4739 | 0.0666–5.4490 | +1512.6% |

Per-fold selection (real-only): R1_6rpm_200kPa:Random Forest|R2_4rpm_400kPa:Random Forest|R3_6rpm_400kPa:Random Forest|R4_4rpm_600kPa:Random Forest|R5_6rpm_600kPa:Random Forest

MLP seed sensitivity (LORO MSE): 42: 1.4389, 43: 0.2484, 44: 0.5613, 45: 0.3063, 46: 0.3458

Runs (of 5) in which each model had lower held-out MSE than the RSM: Random Forest: 5, K-Nearest Neighbors: 5, Decision Tree: 5, Support Vector Regression: 3, Multi-Layer Perceptron: 1

Split-then-augment under LORO (change vs real-only LORO MSE, same model):

| Method | Random Forest | K-Nearest Neighbors | Decision Tree | Support Vector Regression | Multi-Layer Perceptron | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| constrained_random_interpolation | +1.0% | +3.6% | -2.3% | +163.5% | -40.9% | +1.0% |
| empirically_calibrated_noise | +6.1% | +4.3% | +11.8% | -8.5% | +45.6% | +6.1% |
| midpoint_interpolation | +8.2% | +14.4% | -4.2% | +149.2% | -26.0% | +8.2% |
| smogn_sensitivity | +1.5% | +28.4% | -13.4% | -9.7% | -86.3% | +1.5% |