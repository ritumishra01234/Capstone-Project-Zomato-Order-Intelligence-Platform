# Part B Stage 1 — ETA regression

## Problem framing
Predict delivery_time_min (regression) at order time. Metric: RMSE in minutes. Baseline: training-set mean.
Baseline test RMSE: 14.750. Target: at least 30% lower (at most 10.325).

## Final model
Chosen by lowest 5-fold CV RMSE on the training set: **lasso** `{"alpha": 0.0031622776601683794}`.
CV RMSE 4.803; validation RMSE 4.794; test RMSE 4.926, MAE 3.535, R² 0.888.
Reduction against baseline: 66.6% — target met.
SHA-256: `dfea108e9523d351ed529a6d7875c07ce7d9fc3f9d196f192af40f6b40cd513d`; size 3,766 bytes. Never load a joblib file from an untrusted source.

## Feature engineering and leakage register
Restaurant frequency counts use no target, so they are computed once on the whole training set and stored inside the pipeline.

| Excluded column | Reason |
|---|---|
| order_id | identifier |
| customer_id | identifier |
| city | kept back for segment audit |
| delivery_time_min | target |
| cancelled | outcome known only later |
| refund_issued | recorded after the outcome |
| order_ts (raw) | replaced by hour features |
| restaurant_id (raw) | replaced by frequency count |
| is_value_outlier | audit flag only |

prep_time_min: kept, assuming the kitchen quotes a preparation time before the ETA is shown.
rider_load: kept, assuming a rider is assigned before the ETA is shown.

## Linear model
Design-matrix rank with intercept: 28; columns + 1: 28.

| Feature | Coefficient | Meaning |
|---|---|---|
| cat__weather_heavy_rain | 14.094 | +14.09 min compared with the baseline weather=clear |
| num__distance_km | 10.991 | +1 SD (2.71 units) changes ETA by +10.99 min, other features held fixed |
| cat__weather_rain | 6.014 | +6.01 min compared with the baseline weather=clear |

distance_km, distance_band and the rain interaction overlap, so read their coefficients together.

## k-nearest neighbours (5-fold CV)

| k | CV RMSE |
|---|---|
| 3 | 7.746 |
| 5 | 7.367 |
| 7 | 7.215 |
| 9 | 7.176 |
| 11 | 7.149 |
| 13 | 7.155 |
| 15 | 7.153 |
| 17 | 7.163 |
| 19 | 7.163 |
| 21 | 7.176 |
| 23 | 7.206 |
| 25 | 7.239 |
| 27 | 7.268 |
| 29 | 7.296 |
| 31 | 7.322 |

## Regularisation grid

| alpha | Ridge CV | Lasso CV | ElasticNet CV |
|---|---|---|---|
| 0.0001 | 4.804 | 4.804 | 4.804 |
| 0.0005623 | 4.804 | 4.804 | 4.804 |
| 0.003162 | 4.804 | 4.803 | 4.806 |
| 0.01778 | 4.804 | 4.804 | 4.849 |
| 0.1 | 4.804 | 4.856 | 5.177 |
| 0.5623 | 4.804 | 5.580 | 6.265 |
| 3.162 | 4.804 | 8.322 | 10.480 |
| 17.78 | 4.808 | 14.555 | 14.359 |
| 100 | 4.875 | 14.555 | 14.555 |

Best alpha: Ridge 0.5623, Lasso 0.003162, ElasticNet 0.0005623.
Lasso sets 3 coefficients to zero: num__hour_sin, num__hour_cos, cat__cuisine_Pizza.
Lasso's L1 penalty has corners at zero, so solutions can land exactly there; Ridge's smooth L2 penalty only shrinks.

## Random forest and XGBoost
Random forest R²: out-of-bag 0.865, validation 0.862. XGBoost best iteration: 238.

| Rank | Impurity importance | Permutation importance |
|---|---|---|
| 1 | num__distance_km (0.682) | num__distance_km (10.195) |
| 2 | num__prep_time_min (0.156) | num__prep_time_min (3.708) |
| 3 | num__distance_rain_interaction (0.060) | num__distance_rain_interaction (1.568) |
| 4 | num__rider_load (0.025) | num__rider_load (0.710) |
| 5 | num__peak_hour (0.024) | num__peak_hour (0.701) |

The rankings can differ because impurity importance favours features with many split points and shares credit between correlated ones.

## Residuals and segments (test set)
Residual (actual minus predicted): mean -0.044, standard deviation 4.926 minutes.

| City | Orders | RMSE | Residual SD |
|---|---|---|---|
| Bengaluru | 518 | 4.631 | 4.631 |
| Delhi | 450 | 4.740 | 4.739 |
| Hyderabad | 426 | 4.956 | 4.956 |
| Mumbai | 525 | 4.832 | 4.832 |
| Pune | 473 | 5.460 | 5.447 |

| Distance band | Orders | RMSE | Residual SD |
|---|---|---|---|
| short (<=3 km) | 950 | 3.615 | 3.615 |
| medium (3 to 7 km) | 1021 | 4.204 | 4.198 |
| long (>7 km) | 330 | 5.581 | 5.578 |
| distance missing | 91 | 13.789 | 13.767 |

Error spread grows with distance (SD 3.61, 4.20, 5.58), so show a time range that reflects it.
Half of the estimates are within 2.8 minutes of the actual time.
Limitations: the data is synthetic. The least reliable segment is distance missing (RMSE 13.79).
