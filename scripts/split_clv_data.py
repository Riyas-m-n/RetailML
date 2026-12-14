from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/clv_dataset.parquet"
TRAIN_OUTPUT = ROOT / "data/processed/clv_train.parquet"
TEST_OUTPUT = ROOT / "data/processed/clv_test.parquet"

df = pd.read_parquet(INPUT)

# Stratification label: whether customer generated future revenue
df["purchased_future"] = (
    df["future_90d_revenue"] > 0
).astype(int)

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["purchased_future"]
)

train_df = train_df.copy()
test_df = test_df.copy()

# Validation
assert set(train_df["customer_id"]).isdisjoint(
    set(test_df["customer_id"])
)
assert len(train_df) + len(test_df) == len(df)
assert train_df["customer_id"].is_unique
assert test_df["customer_id"].is_unique

train_df.to_parquet(TRAIN_OUTPUT, index=False)
test_df.to_parquet(TEST_OUTPUT, index=False)

print("CLV TRAIN/TEST SPLIT")
print("Total customers:", len(df))
print("Training customers:", len(train_df))
print("Testing customers:", len(test_df))

print("\nTRAINING TARGET DISTRIBUTION")
print(train_df["purchased_future"].value_counts().to_string())
print(
    (train_df["purchased_future"].value_counts(normalize=True) * 100)
    .round(2).to_string()
)

print("\nTEST TARGET DISTRIBUTION")
print(test_df["purchased_future"].value_counts().to_string())
print(
    (test_df["purchased_future"].value_counts(normalize=True) * 100)
    .round(2).to_string()
)

print("\nPOSITIVE REVENUE CUSTOMERS")
print("Train:", (train_df["future_90d_revenue"] > 0).sum())
print("Test:", (test_df["future_90d_revenue"] > 0).sum())

print("\nCustomer overlap:", len(
    set(train_df["customer_id"]) & set(test_df["customer_id"])
))

print("\nSplit validation passed.")
print("Saved:", TRAIN_OUTPUT)
print("Saved:", TEST_OUTPUT)
