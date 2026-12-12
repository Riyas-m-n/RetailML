import pandas as pd

df = pd.read_parquet(
    "data/processed/customer_features.parquet"
)

rfm = df[
    ["customer_id", "recency_days", "frequency", "total_monetary"]
].copy()

print("========== RFM DATASET ==========")
print("Shape:", rfm.shape)
print("\nMissing values:")
print(rfm.isna().sum())

print("\nDescriptive statistics:")
print(
    rfm[["recency_days", "frequency", "total_monetary"]]
    .describe()
    .round(2)
)

print("\nSkewness:")
print(
    rfm[["recency_days", "frequency", "total_monetary"]]
    .skew()
    .round(2)
)

print("\nCustomer examples:")
print(rfm.head(10).to_string(index=False))
