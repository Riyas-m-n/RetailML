from pathlib import Path
import pandas as pd

ROOT = Path.cwd()
df = pd.read_parquet(ROOT / "data/processed/sales.parquet")

df["invoice_date"] = pd.to_datetime(df["invoice_date"])

cutoff = pd.Timestamp("2011-08-01")
target_end = pd.Timestamp("2011-10-30 23:59:59")

historical = df[df["invoice_date"] < cutoff]
future = df[
    (df["invoice_date"] >= cutoff) &
    (df["invoice_date"] <= target_end)
]

historical_customers = set(historical["customer_id"].dropna().unique())
future_customers = set(future["customer_id"].dropna().unique())

print("OBSERVATION WINDOW")
print("Start:", historical["invoice_date"].min())
print("End:", historical["invoice_date"].max())
print("Rows:", len(historical))
print("Historical customers:", len(historical_customers))

print("\nPREDICTION WINDOW")
print("Start:", future["invoice_date"].min())
print("End:", future["invoice_date"].max())
print("Rows:", len(future))
print("Future customers:", len(future_customers))

print("\nCUSTOMER OVERLAP")
print("Eligible customers:", len(historical_customers))
print("Customers with future purchases:", len(historical_customers & future_customers))
print("Customers without future purchases:", len(historical_customers - future_customers))

print("\nTARGET REVENUE")
print("Total future revenue:", round(future["line_revenue"].sum(), 2))
print("Future revenue for eligible customers:",
      round(future[future["customer_id"].isin(historical_customers)]["line_revenue"].sum(), 2))
