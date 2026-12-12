
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "churn_dataset.parquet"

df = pd.read_parquet(DATA_PATH)

print("DATASET SHAPE:", df.shape)

print("\nDATA TYPES:")
print(df.dtypes)

print("\nNUMERICAL FEATURE SUMMARY:")
print(df.drop(columns=["customer_id", "churn"]).describe().round(2).T)

print("\nTARGET DISTRIBUTION:")
print(df["churn"].value_counts())

print("\nMISSING VALUES:")
print(df.isna().sum())

print("\nDUPLICATE CUSTOMER IDS:")
print(df["customer_id"].duplicated().sum())

print("\nFEATURE CORRELATION WITH CHURN:")
print(
    df.drop(columns=["customer_id"])
      .corr(numeric_only=True)["churn"]
      .sort_values(ascending=False)
      .round(3)
)
