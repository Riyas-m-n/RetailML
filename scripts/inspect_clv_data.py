from pathlib import Path
import pandas as pd

ROOT = Path.cwd()
df = pd.read_parquet(ROOT / "data/processed/sales.parquet")

df["invoice_date"] = pd.to_datetime(df["invoice_date"])

print("DATASET OVERVIEW")
print("Rows:", len(df))
print("Date range:", df["invoice_date"].min(), "to", df["invoice_date"].max())

print("\nMONTHLY REVENUE")
monthly = (
    df.set_index("invoice_date")["line_revenue"]
      .resample("ME")
      .sum()
)
print(monthly.to_string())

print("\nUNIQUE CUSTOMERS BY MONTH")
customers = (
    df.set_index("invoice_date")
      .resample("ME")["customer_id"]
      .nunique()
)
print(customers.to_string())
