from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data" / "processed" / "sales.parquet"

df = pd.read_parquet(path)

print("DATASET SHAPE:", df.shape)
print("\nCOLUMNS:")
print(df.columns.tolist())

required = ["customer_id", "stock_code", "invoice_no", "quantity", "line_revenue"]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

print("\nMISSING VALUES:")
print(df[required].isna().sum())

interactions = df.dropna(subset=["customer_id", "stock_code", "invoice_no"]).copy()

interactions["customer_id"] = interactions["customer_id"].astype(str)
interactions["stock_code"] = interactions["stock_code"].astype(str)

print("\nRECOMMENDATION DATA OVERVIEW")
print("Valid transaction rows:", len(interactions))
print("Unique customers:", interactions["customer_id"].nunique())
print("Unique products:", interactions["stock_code"].nunique())
print("Unique invoices:", interactions["invoice_no"].nunique())
print("Unique customer-product pairs:",
      interactions[["customer_id", "stock_code"]].drop_duplicates().shape[0])

print("\nTOP 10 PRODUCTS:")
print(interactions.groupby("stock_code")["quantity"]
      .sum().sort_values(ascending=False).head(10))

print("\nTOP 10 CUSTOMERS BY DISTINCT PRODUCTS:")
print(interactions.groupby("customer_id")["stock_code"]
      .nunique().sort_values(ascending=False).head(10))

print("\nINSPECTION COMPLETED")