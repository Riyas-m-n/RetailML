# 90-Day Customer Value Prediction

## Project objective

Estimate each customer's expected revenue over a future 90-day period using historical retail purchasing behaviour.

This is a short-term customer revenue prediction proxy, not actual lifetime value or profit prediction.

## Dataset and target design

- Source: UCI Online Retail II.
- Eligible customers: 5,128.
- Observation period: purchases before 1 August 2011.
- Prediction window: 1 August 2011 to 29 October 2011, inclusive.
- Target: positive merchandise revenue during the prediction window.
- Training customers: 4,102.
- Test customers: 1,026.
- Customer overlap between splits: zero.

## Modelling approach

A two-stage expected-revenue architecture was selected.

1. Random Forest classifier estimates the probability of a future purchase.
2. XGBoost regressor estimates revenue conditional on positive future revenue.
3. Expected revenue combines purchase probability and conditional revenue.

Expected revenue = purchase probability × conditional revenue.

The revenue regressor was trained only on positive-revenue training customers. Missing feature values were imputed inside the model pipeline. The revenue target was log-transformed during regression training.

## Final test results

| Metric | Two-stage model | Zero baseline |
|---|---:|---:|
| MAE | 335.31 | 399.97 |
| RMSE | 1310.90 | 1917.47 |
| WAPE | 83.83% | 100.00% |
| R² | 0.5113 | -0.0455 |

### Purchase classification

- ROC-AUC: 0.8074
- PR-AUC: 0.7394

### Aggregate revenue

- Actual test revenue: 410,372.40
- Predicted test revenue: 413,663.05
- Actual positive-revenue customers: 385
- Test customers: 1,026

## Error analysis

The model's WAPE is 83.83%, indicating substantial customer-level prediction errors despite its close aggregate revenue estimate.

Among 641 customers with zero actual future revenue, the model predicted 90,920.21 in aggregate expected revenue.

Among 385 customers with positive actual future revenue, actual revenue was 410,372.40 while predicted expected revenue was 322,742.84.

The model tends to underestimate some high-spending customers and overestimate some customers who make no future purchases.

## Feature importance

Historical monetary value and total quantity are the strongest features in the conditional revenue model.

Recency is the strongest feature in the purchase classifier.

Feature importance indicates predictive contribution, not causality.

## Business interpretation

The model can be explored for customer prioritisation, retention campaign planning and identifying customers with potentially higher future revenue.

Predictions should not be treated as guaranteed revenue or used as precise financial valuations. Expected-value estimates should be considered alongside uncertainty and business context.

## Limitations

- Only a limited historical observation period is available.
- The dataset contains a highly skewed revenue distribution.
- Large customer-level spending spikes are difficult to predict.
- The random customer split evaluates unseen customers from the same historical period, not future calendar periods.
- No profit, margin, acquisition cost or marketing cost data is available.
- This is a portfolio prototype, not a production-validated financial system.

## Artifacts

- `clv_final_test_predictions.csv`
- `clv_final_test_comparison.csv`
- `clv_final_feature_importance.csv`
- `clv_customer_group_summary.csv`
- `clv_actual_vs_predicted.png`
- `clv_prediction_error_distribution.png`
- `clv_revenue_feature_importance.png`
- `clv_purchase_feature_importance.png`
