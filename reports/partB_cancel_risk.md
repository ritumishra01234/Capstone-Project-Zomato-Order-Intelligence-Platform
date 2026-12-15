# Part B Stage 2 — Cancellation risk

## Framing and imbalance
Positive class: cancelled = 1.

| Set | Completed (0) | Cancelled (1) | Positive rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

A 'never cancelled' dummy has accuracy 0.9344; no-skill PR-AUC is 0.0656.
Accuracy rewards predicting the majority class, and ROC-AUC can look good while most flags are wrong. PR-AUC measures how well the rare cancelled orders are found, so it is preferred.

## Leakage audit
Logistic regression with refund_issued and delivery_time_min added: test ROC-AUC 0.9979.
Both are known only after the order ends, so they are excluded everywhere below.

| Excluded column | Reason |
|---|---|
| refund_issued | recorded after the outcome |
| delivery_time_min | known only after delivery |
| cancelled | target |
| order_id, customer_id | identifiers |
| city | kept back for segment audit |

prep_time_min and rider_load are kept, assuming the kitchen quote and rider assignment exist at order time.

## Logistic regression at threshold 0.5 (test)

| Case | Precision | Recall | F1 | Confusion matrix [[TN, FP], [FN, TP]] | Cost INR/1,000 |
|---|---|---|---|---|---|
| a_logistic | 0.692 | 0.115 | 0.197 | [[2227, 8], [139, 18]] | 7023.41 |
| b_logistic_weighted | 0.168 | 0.732 | 0.273 | [[1664, 571], [42, 115]] | 5687.71 |

Class predictions are the probabilities cut at 0.5:

| order_id | predict | predict_proba |
|---|---|---|
| 100376 | 0 | 0.0213 |
| 105045 | 0 | 0.2686 |
| 105272 | 0 | 0.0054 |
| 104708 | 0 | 0.0056 |
| 101619 | 0 | 0.4975 |

## Five approaches (stratified 5-fold CV, mean over folds, threshold 0.5)

| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC SD | ROC-AUC |
|---|---|---|---|---|---|---|
| a_logistic | 0.4896 | 0.0511 | 0.0920 | 0.2871 | 0.0351 | 0.7921 |
| b_logistic_weighted | 0.1576 | 0.7029 | 0.2574 | 0.2799 | 0.0347 | 0.7898 |
| c_logistic_smote | 0.1592 | 0.6981 | 0.2592 | 0.2813 | 0.0347 | 0.7891 |
| d_random_forest | 0.3556 | 0.1726 | 0.2316 | 0.2443 | 0.0275 | 0.7705 |
| e_xgboost | 0.1630 | 0.6646 | 0.2616 | 0.2676 | 0.0266 | 0.7803 |

Chosen by mean PR-AUC: **a_logistic**. Its lead over c_logistic_smote is 0.0058, less than one fold standard deviation, so this is a near-tie.

## Decision tree and pruning

| Tree | Train PR-AUC | Test PR-AUC | Gap |
|---|---|---|---|
| unpruned | 1.0000 | 0.0798 | 0.9202 |
| pruned | 0.2033 | 0.2071 | -0.0038 |

Pruning parameters (chosen by CV on training data): {'max_depth': 4, 'min_samples_leaf': 50}.
Root Gini by hand 0.122292 equals the library value.
Thresholds are in original units; weights are [completed, cancelled] training orders in each leaf.

```
|--- distance_km <= 8.27
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_log <= 6.98
|   |   |   |--- rider_load <= 2.50
|   |   |   |   |--- weights: [3617.00, 61.00] class: 0
|   |   |   |--- rider_load >  2.50
|   |   |   |   |--- weights: [1564.00, 82.00] class: 0
|   |   |--- order_value_log >  6.98
|   |   |   |--- rider_load <= 3.50
|   |   |   |   |--- weights: [1423.00, 92.00] class: 0
|   |   |   |--- rider_load >  3.50
|   |   |   |   |--- weights: [220.00, 44.00] class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 4.50
|   |   |   |--- order_value_log <= 7.05
|   |   |   |   |--- weights: [1181.00, 102.00] class: 0
|   |   |   |--- order_value_log >  7.05
|   |   |   |   |--- weights: [232.00, 64.00] class: 0
|   |   |--- rider_load >  4.50
|   |   |   |--- weights: [55.00, 37.00] class: 0
|--- distance_km >  8.27
|   |--- rider_load <= 2.50
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= 1013.50
|   |   |   |   |--- weights: [285.00, 22.00] class: 0
|   |   |   |--- order_value_inr >  1013.50
|   |   |   |   |--- weights: [104.00, 23.00] class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- weights: [75.00, 24.00] class: 0
|   |--- rider_load >  2.50
|   |   |--- order_value_log <= 6.37
|   |   |   |--- distance_km <= 10.09
|   |   |   |   |--- weights: [44.00, 6.00] class: 0
|   |   |   |--- distance_km >  10.09
|   |   |   |   |--- weights: [39.00, 11.00] class: 0
|   |   |--- order_value_log >  6.37
|   |   |   |--- hour <= 14.50
|   |   |   |   |--- weights: [40.00, 13.00] class: 0
|   |   |   |--- hour >  14.50
|   |   |   |   |--- weights: [63.00, 45.00] class: 0
```

## Threshold by business cost
INR 120 per missed cancellation and INR 15 per unnecessary call. Sweep 0.05 to 0.95 on out-of-fold predictions gives threshold **0.11** (training cost 5472.93).
Test PR-AUC 0.3563; ROC-AUC 0.8110.

| Case | Precision | Recall | F1 | Confusion matrix [[TN, FP], [FN, TP]] | Cost INR/1,000 |
|---|---|---|---|---|---|
| threshold 0.11 | 0.233 | 0.592 | 0.334 | [[1928, 307], [64, 93]] | 5135.87 |
| threshold 0.50 | 0.692 | 0.115 | 0.197 | [[2227, 8], [139, 18]] | 7023.41 |

Human-call threshold 0.35: first threshold where out-of-fold precision reaches 0.5.

## SHAP explanation (XGBoost)
XGBoost uses scale_pos_weight, so its scores are not calibrated probabilities.

| Feature | Mean absolute SHAP |
|---|---|
| rider_load | 0.4154 |
| distance_km | 0.3905 |
| payment_mode_cod | 0.3838 |
| order_value_inr | 0.3693 |
| promo_used | 0.2007 |

### Order 107570 (highest risk)
Base value +0.0004; raw margin +2.7016; model score 0.937.

| Feature | Contribution (log-odds) |
|---|---:|
| distance_km=10.66 | +0.7303 |
| weather_heavy_rain=1 | +0.6611 |
| payment_mode_cod=1 | +0.4821 |

For operations: a distance of 10.66 km raises the risk; weather being heavy rain raises the risk; payment mode being cod raises the risk.

### Order 101065 (median risk)
Base value +0.0004; raw margin -0.7384; model score 0.323.

| Feature | Contribution (log-odds) |
|---|---:|
| rider_load=4.0 | +0.4895 |
| distance_km=2.41 | -0.4853 |
| hour=10.0 | -0.3287 |

For operations: a rider load of 4 orders raises the risk; a distance of 2.41 km lowers the risk; an order hour of 10:00 lowers the risk.

### Order 110665 (lowest risk)
Base value +0.0004; raw margin -3.3400; model score 0.034.

| Feature | Contribution (log-odds) |
|---|---:|
| rider_load=0.0 | -0.9254 |
| promo_used=1.0 | -0.6967 |
| distance_km=1.57 | -0.6451 |

For operations: a rider load of 0 orders lowers the risk; using a promo code lowers the risk; a distance of 1.57 km lowers the risk.
