# Model report

Trained 2026-12-08T21:14:26Z on 93 deals announced 2018-10-10 to 2025-12-21.

## Out-of-sample accuracy (repeated 5-fold CV, 20 repeats)

| Model | MAE (premium points) | Median abs. error | R² (log premium) |
|---|---|---|---|
| Always predict the median | 23.8 ± 0.4 | 15.6 | -0.08 |
| Median of the target's sector | 20.7 ± 0.5 | 14.1 | 0.18 |
| OLS regression | 19.4 ± 0.5 | 14.2 | 0.32 |
| Gradient boosting | 21.6 ± 0.8 | 15.0 | 0.19 |

## OLS coefficients (target: log(1 + premium); HC3 robust standard errors)

| Term | Coef | Std err | p | Effect on (1+premium) |
|---|---|---|---|---|
| const | 0.415 | 0.061 | 0.000 | +51.5% |
| sector_biopharma | 0.093 | 0.050 | 0.066 | +9.7% |
| sector_healthcare | -0.064 | 0.053 | 0.228 | -6.2% |
| sector_other | 0.076 | 0.072 | 0.290 | +7.9% |
| buyer_financial | -0.090 | 0.048 | 0.063 | -8.6% |
| consideration_stock | -0.263 | 0.085 | 0.002 | -23.1% |
| consideration_mixed | -0.058 | 0.062 | 0.353 | -5.6% |
| has_cvr | 0.131 | 0.077 | 0.091 | +14.0% |
| log_value_c | -0.043 | 0.012 | 0.000 | -4.2% |
| high_rate_era | -0.054 | 0.052 | 0.294 | -5.3% |

In-sample R² 0.45 (adjusted 0.39).
Prediction band: 10th-90th percentile of out-of-fold errors, -0.208 to +0.191 in log points.
CV folds where a rare category was missing from training: 0 of 100.
