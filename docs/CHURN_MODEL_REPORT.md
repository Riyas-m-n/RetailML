# Customer Retention and Inactivity Prediction Report

## 1. Project objective

This module develops a machine learning model to identify customers who may
become inactive based on historical purchasing behaviour.

## 2. Dataset and target definition

- Source: UCI Online Retail II
- Observation cutoff: 1 October 2011
- Prediction window: 1 October 2011 to 1 December 2011
- Customer records: 5,422
- Training records: 4,337
- Test records: 1,085

Target definition:

- `churn = 1`: No qualifying purchase during the two-month prediction window.
- `churn = 0`: At least one qualifying purchase during that window.

This represents a two-month inactivity proxy, not confirmed permanent churn.

## 3. Model development

Models evaluated:

- Dummy Classifier
- Logistic Regression
- Random Forest
- XGBoost

Random Forest was selected for threshold tuning.

Customer ID was excluded from predictive features. Missing values were
handled within the model pipeline.

The final classification threshold is **0.2915**, selected using
validation F1 score.

## 4. Test-set performance

| Metric | Result |
|---|---:|
| Accuracy | 70.88% |
| Precision (inactive class) | 70.29% |
| Recall (inactive class) | 93.44% |
| F1 score (inactive class) | 80.23% |
| ROC-AUC | 0.7795 |
| PR-AUC | 0.8457 |

### Confusion matrix

| Actual / Predicted | Retained (0) | Inactive (1) |
|---|---:|---:|
| Retained (0) | 128 | 271 |
| Inactive (1) | 45 | 641 |

The selected threshold prioritizes identifying inactive customers.
It detects 641 of 686 inactive customers, but also incorrectly flags
271 retained customers.

## 5. Feature importance

Permutation importance was calculated using average precision on the
held-out test set, with 10 repetitions.

| Feature | Mean importance | Standard deviation |
|---|---:|---:|
| recency_days | 0.10667 | 0.00872 |
| unique_products | 0.01624 | 0.00400 |
| total_monetary | 0.00652 | 0.00435 |
| average_days_between_purchases | 0.00576 | 0.00364 |
| total_quantity | 0.00543 | 0.00349 |
| active_days | 0.00424 | 0.00225 |
| frequency | 0.00323 | 0.00346 |
| average_order_value | 0.00270 | 0.00442 |
| customer_tenure_days | 0.00210 | 0.00380 |

![Customer inactivity feature importance](../reports/figures/churn_feature_importance.png)

### Key finding

Recency is the strongest individual predictive feature, with importance
of approximately 0.1067. The next highest feature, unique products,
has importance of approximately 0.0162.

This suggests that time since the last purchase is particularly informative
for predicting two-month inactivity in this dataset.

Permutation importance measures predictive contribution under this
evaluation setup. It does not establish causation, and correlated features
may share predictive information.

## 6. Business recommendations

1. Prioritize customers with high recency values for re-engagement analysis.
2. Use product diversity to support personalized recommendations.
3. Combine predicted inactivity with historical monetary value to prioritize
   retention resources.
4. Monitor false positives to avoid unnecessary customer contact.
5. Evaluate campaign outcomes before claiming that interventions reduce churn.

## 7. Limitations

- Only one historical observation cutoff and prediction window were used.
- Two-month inactivity is a proxy, not confirmed permanent churn.
- A single temporal snapshot does not establish performance across seasons.
- The threshold reflects validation F1 optimization, not a measured business
  cost function.
- Historical patterns may not represent current retail behaviour.
- Model explanations indicate predictive associations, not causality.

## 8. Future improvements

- Evaluate multiple historical observation and prediction windows.
- Perform time-based backtesting.
- Compare thresholds using business costs.
- Add SHAP explainability.
- Monitor prediction quality and data drift.

## 9. Conclusion

The Random Forest model achieved an F1 score of approximately 0.80 for
the inactivity class on the held-out test set, with recall of approximately
93.4% at the selected threshold.

Recency emerged as the dominant predictive feature.

The results demonstrate a customer inactivity prediction prototype.
Further temporal validation and business testing are required before
production use.
