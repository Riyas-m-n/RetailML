from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

predictions = pd.read_csv(
    ROOT / "reports/metrics/clv_final_test_predictions.csv"
)

classifier = joblib.load(
    ROOT / "models/clv_final_purchase_classifier.joblib"
)

regressor = joblib.load(
    ROOT / "models/clv_final_revenue_regressor.joblib"
)

# Prediction error analysis
predictions["error"] = (
    predictions["predicted_expected_revenue"]
    - predictions["future_90d_revenue"]
)

predictions["absolute_error"] = predictions["error"].abs()

print("OVERALL ERROR ANALYSIS")
print(predictions[
    ["future_90d_revenue", "predicted_expected_revenue", "error"]
].describe().round(2))

print("\nZERO VS POSITIVE REVENUE CUSTOMERS")
predictions["actual_group"] = np.where(
    predictions["future_90d_revenue"] > 0,
    "Positive revenue",
    "Zero revenue"
)

group_summary = predictions.groupby("actual_group").agg(
    customers=("customer_id", "count"),
    actual_revenue=("future_90d_revenue", "sum"),
    predicted_revenue=("predicted_expected_revenue", "sum"),
    mean_absolute_error=("absolute_error", "mean"),
    mean_prediction=("predicted_expected_revenue", "mean")
).round(2)

print(group_summary.to_string())

print("\nLARGEST PREDICTION ERRORS")
print(
    predictions.nlargest(10, "absolute_error")[
        [
            "customer_id",
            "future_90d_revenue",
            "predicted_expected_revenue",
            "error"
        ]
    ].round(2).to_string(index=False)
)

# Feature importance from both fitted models
features = [
    "total_quantity",
    "historical_monetary",
    "unique_products",
    "active_days",
    "total_transactions",
    "average_order_value",
    "maximum_order_value",
    "minimum_order_value",
    "recency_days",
    "customer_tenure_days",
    "average_days_between_purchases"
]

classifier_importance = (
    classifier.named_steps["model"].feature_importances_
)

regressor_importance = (
    regressor.named_steps["model"].feature_importances_
)

importance = pd.DataFrame({
    "feature": features,
    "purchase_classifier_importance": classifier_importance,
    "revenue_regressor_importance": regressor_importance
})

importance = importance.sort_values(
    "revenue_regressor_importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.round(4).to_string(index=False))

# Save analysis artifacts
METRICS = ROOT / "reports/metrics"
METRICS.mkdir(parents=True, exist_ok=True)

group_summary.to_csv(
    METRICS / "clv_test_customer_group_analysis.csv"
)

importance.to_csv(
    METRICS / "clv_final_feature_importance.csv",
    index=False
)

print("\nAnalysis files saved.")
