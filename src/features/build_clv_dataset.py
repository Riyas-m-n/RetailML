from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data/processed/sales.parquet"
OUTPUT = ROOT / "data/processed/clv_dataset.parquet"

CUTOFF = pd.Timestamp("2011-08-01")
TARGET_END = pd.Timestamp("2011-10-30")

df = pd.read_parquet(INPUT)
df["invoice_date"] = pd.to_datetime(df["invoice_date"])

# Exclude records without customer identity
df = df.dropna(subset=["customer_id"]).copy()

# Observation and prediction periods
historical = df[df["invoice_date"] < CUTOFF].copy()

future = df[
    (df["invoice_date"] >= CUTOFF) &
    (df["invoice_date"] < TARGET_END)
].copy()

# Customer-level historical features
historical["invoice_date_only"] = historical["invoice_date"].dt.date

customer = historical.groupby("customer_id").agg(
    first_purchase=("invoice_date", "min"),
    last_purchase=("invoice_date", "max"),
    total_quantity=("quantity", "sum"),
    historical_monetary=("line_revenue", "sum"),
    unique_products=("stock_code", "nunique"),
    active_days=("invoice_date_only", "nunique"),
    total_transactions=("invoice_no", "nunique"),
    average_order_value=("line_revenue", "mean"),
    maximum_order_value=("line_revenue", "max"),
    minimum_order_value=("line_revenue", "min")
).reset_index()

# Additional derived features
reference_date = CUTOFF

customer["recency_days"] = (
    reference_date - customer["last_purchase"]
).dt.days

customer["customer_tenure_days"] = (
    customer["last_purchase"] - customer["first_purchase"]
).dt.days

customer["frequency"] = customer["total_transactions"]

# Average time between distinct purchase days
purchase_days = (
    historical.groupby("customer_id")["invoice_date_only"]
    .nunique()
)

purchase_span = (
    historical.groupby("customer_id")["invoice_date"]
    .agg(lambda x: (x.max() - x.min()).total_seconds() / 86400)
)

customer["average_days_between_purchases"] = np.where(
    purchase_days > 1,
    purchase_span / (purchase_days - 1),
    np.nan
)

# Future 90-day revenue target
future_target = (
    future.groupby("customer_id")["line_revenue"]
    .sum()
    .rename("future_90d_revenue")
)

customer = customer.merge(
    future_target,
    on="customer_id",
    how="left"
)

customer["future_90d_revenue"] = (
    customer["future_90d_revenue"].fillna(0)
)

# Validation
assert customer["customer_id"].is_unique
assert customer["future_90d_revenue"].notna().all()
assert (customer["future_90d_revenue"] >= 0).all()

customer.to_parquet(OUTPUT, index=False)

print("CLV DATASET CREATED")
print("Customers:", len(customer))
print("Columns:", len(customer.columns))
print("Missing values:")
print(customer.isna().sum().to_string())

print("\nTARGET SUMMARY")
print(customer["future_90d_revenue"].describe().round(2).to_string())

print("\nTARGET DISTRIBUTION")
print("Zero future revenue:", (customer["future_90d_revenue"] == 0).sum())
print("Positive future revenue:", (customer["future_90d_revenue"] > 0).sum())

print("\nRevenue reconciliation:")
print("Customer target total:", round(customer["future_90d_revenue"].sum(), 2))
print("Future revenue for eligible customers:",
      round(future[future["customer_id"].isin(customer["customer_id"])]["line_revenue"].sum(), 2))

print("\nSaved:", OUTPUT)


