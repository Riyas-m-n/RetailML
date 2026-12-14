from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "reports/metrics"
FIGURES = ROOT / "reports/figures"
DOCS = ROOT / "docs"

FIGURES.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

pred = pd.read_csv(METRICS / "clv_final_test_predictions.csv")
importance = pd.read_csv(METRICS / "clv_final_feature_importance.csv")
comparison = pd.read_csv(METRICS / "clv_final_test_comparison.csv")

# 1. Actual vs predicted revenue
plt.figure(figsize=(9, 6))
plt.scatter(
    pred["future_90d_revenue"],
    pred["predicted_expected_revenue"],
    alpha=0.45
)
limit = max(
    pred["future_90d_revenue"].max(),
    pred["predicted_expected_revenue"].max()
)
plt.plot([0, limit], [0, limit], linestyle="--")
plt.xlabel("Actual 90-day revenue")
plt.ylabel("Predicted expected revenue")
plt.title("Actual vs Predicted Customer Revenue")
plt.tight_layout()
plt.savefig(FIGURES / "clv_actual_vs_predicted.png", dpi=160)
plt.close()

# 2. Prediction error distribution
errors = (
    pred["predicted_expected_revenue"]
    - pred["future_90d_revenue"]
)

plt.figure(figsize=(9, 6))
plt.hist(errors, bins=50)
plt.axvline(0, linestyle="--")
plt.xlabel("Prediction error")
plt.ylabel("Number of customers")
plt.title("Customer Revenue Prediction Error Distribution")
plt.tight_layout()
plt.savefig(FIGURES / "clv_prediction_error_distribution.png", dpi=160)
plt.close()

# 3. Revenue feature importance
top = importance.nlargest(10, "revenue_regressor_importance")
top = top.sort_values("revenue_regressor_importance")

plt.figure(figsize=(9, 6))
plt.barh(
    top["feature"],
    top["revenue_regressor_importance"]
)
plt.xlabel("Feature importance")
plt.title("XGBoost Revenue Model — Feature Importance")
plt.tight_layout()
plt.savefig(FIGURES / "clv_revenue_feature_importance.png", dpi=160)
plt.close()

# 4. Purchase classifier feature importance
top_purchase = importance.nlargest(
    10, "purchase_classifier_importance"
).sort_values("purchase_classifier_importance")

plt.figure(figsize=(9, 6))
plt.barh(
    top_purchase["feature"],
    top_purchase["purchase_classifier_importance"]
)
plt.xlabel("Feature importance")
plt.title("Random Forest Purchase Model — Feature Importance")
plt.tight_layout()
plt.savefig(FIGURES / "clv_purchase_feature_importance.png", dpi=160)
plt.close()

# 5. Customer group summary
pred["actual_group"] = pred["future_90d_revenue"].gt(0).map({
    True: "Positive revenue",
    False: "Zero revenue"
})

groups = pred.groupby("actual_group").agg(
    customers=("customer_id", "count"),
    actual_revenue=("future_90d_revenue", "sum"),
    predicted_revenue=("predicted_expected_revenue", "sum")
)

groups.to_csv(METRICS / "clv_customer_group_summary.csv")

model = comparison.loc[
    comparison["model"] == "Random_Forest_XGBoost"
].iloc[0]

report = f"""# 90-Day Customer Value Prediction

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
| MAE | {model['MAE']:.2f} | {comparison.iloc[1]['MAE']:.2f} |
| RMSE | {model['RMSE']:.2f} | {comparison.iloc[1]['RMSE']:.2f} |
| WAPE | {model['WAPE_percent']:.2f}% | 100.00% |
| R² | {model['R2']:.4f} | {comparison.iloc[1]['R2']:.4f} |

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
"""

(DOCS / "CLV_MODEL_REPORT.md").write_text(report, encoding="utf-8")

print("CLV REPORT CREATED")
print("Documentation:", DOCS / "CLV_MODEL_REPORT.md")
print("\nGenerated figures:")
for path in sorted(FIGURES.glob("clv_*.png")):
    print(path.name)
print("\nCustomer group summary:")
print(groups.round(2).to_string())
