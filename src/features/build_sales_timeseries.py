from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data" / "processed" / "sales.parquet"
OUTPUT_PATH = ROOT / "data" / "processed" / "daily_sales.parquet"


# Load sales transactions
sales = pd.read_parquet(INPUT_PATH)

sales["invoice_date"] = pd.to_datetime(sales["invoice_date"])

print("Source transaction records:", len(sales))
print("Source columns:", sales.columns.tolist())


# Aggregate transactions by calendar day
daily_sales = (
    sales
    .set_index("invoice_date")
    .resample("D")
    .agg(
        daily_revenue=("line_revenue", "sum"),
        total_quantity=("quantity", "sum"),
        total_invoices=("invoice_no", "nunique"),
        unique_customers=("customer_id", "nunique")
    )
)


# Fill dates without transactions
daily_sales = daily_sales.fillna(0)

daily_sales.index.name = "date"
daily_sales = daily_sales.reset_index()


# Validation
assert not daily_sales.empty
assert daily_sales["date"].is_monotonic_increasing
assert daily_sales["date"].is_unique
assert daily_sales.isnull().sum().sum() == 0

source_revenue = sales["line_revenue"].sum()
aggregated_revenue = daily_sales["daily_revenue"].sum()

assert abs(source_revenue - aggregated_revenue) < 0.01


# Save processed time-series dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
daily_sales.to_parquet(OUTPUT_PATH, index=False)


# Summary
print("\nDAILY SALES DATASET CREATED")
print("Daily records:", len(daily_sales))
print("Start date:", daily_sales["date"].min())
print("End date:", daily_sales["date"].max())

print("\nREVENUE SUMMARY")
print(daily_sales["daily_revenue"].describe())

print("\nTOTAL REVENUE RECONCILIATION")
print(f"Source revenue:     {source_revenue:,.2f}")
print(f"Aggregated revenue: {aggregated_revenue:,.2f}")
print(f"Difference:         {source_revenue - aggregated_revenue:.8f}")

print("\nMissing values:")
print(daily_sales.isnull().sum())

print("\nSaved to:", OUTPUT_PATH)
