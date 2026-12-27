import pandas as pd

from retailml_config import PROCESSED_DATA_DIR

customer = pd.read_parquet(PROCESSED_DATA_DIR / "customer_features.parquet")
product = pd.read_parquet(PROCESSED_DATA_DIR / "product_features.parquet")

print("========== CUSTOMER VALIDATION ==========")
print("Rows:", len(customer))
print("Unique IDs:", customer["customer_id"].nunique())
print("Duplicate IDs:", customer["customer_id"].duplicated().sum())
print("Negative recency:", (customer["recency_days"] < 0).sum())
print("Non-positive monetary:", (customer["total_monetary"] <= 0).sum())

print("\n========== PRODUCT VALIDATION ==========")
print("Rows:", len(product))
print("Unique product codes:", product["stock_code"].nunique())
print("Duplicate product codes:", product["stock_code"].duplicated().sum())
print("Non-positive invoice counts:", (product["unique_invoices"] <= 0).sum())
print("Negative units:", (product["total_units_sold"] < 0).sum())
print("Negative revenue:", (product["total_revenue"] < 0).sum())

print("\n========== MISSING VALUES ==========")
print("Customer missing values:", customer.isna().sum().sum())
print("Product missing values:", product.isna().sum().sum())

print("\n========== DATASET FILES ==========")
print("customer_features.parquet: OK")
print("product_features.parquet: OK")
