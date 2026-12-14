from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "data/processed/clv_dataset.parquet")

target = df["future_90d_revenue"]

print("TARGET DISTRIBUTION")
print("Skewness:", round(target.skew(), 3))
print("Kurtosis:", round(target.kurt(), 3))
print("Positive target skewness:", round(target[target > 0].skew(), 3))

print("\nTARGET PERCENTILES")
print(target.quantile([0, .25, .50, .75, .90, .95, .99, 1]).round(2))

print("\nCUSTOMER GROUPS")
df["value_group"] = np.where(target == 0, "Zero",
    np.where(target <= target[target > 0].median(), "Low", "High"))

print(df["value_group"].value_counts())

print("\nHISTORICAL FEATURE CORRELATIONS WITH FUTURE REVENUE")
features = [
    "total_quantity",
    "historical_monetary",
    "unique_products",
    "active_days",
    "total_transactions",
    "average_order_value",
    "recency_days",
    "customer_tenure_days",
    "average_days_between_purchases"
]

print(
    df[features + ["future_90d_revenue"]]
    .corr(numeric_only=True)["future_90d_revenue"]
    .drop("future_90d_revenue")
    .sort_values(ascending=False)
    .round(3)
    .to_string()
)

print("\nMISSING VALUE CHECK")
print(df[features].isna().sum().to_string())
