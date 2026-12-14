from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data" / "processed" / "daily_sales.parquet"
OUTPUT_PATH = ROOT / "data" / "processed" / "forecasting_features.parquet"


df = pd.read_parquet(INPUT_PATH)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Calendar features
df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_month"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# Historical revenue lags
for lag in [1, 7, 14, 28]:
    df[f"lag_{lag}"] = df["daily_revenue"].shift(lag)

# Historical rolling averages
df["rolling_mean_7"] = (
    df["daily_revenue"].shift(1).rolling(window=7).mean()
)

df["rolling_mean_28"] = (
    df["daily_revenue"].shift(1).rolling(window=28).mean()
)

# Remove rows without sufficient historical observations
features = df.dropna().reset_index(drop=True)

# Validation
assert features.isnull().sum().sum() == 0
assert features["date"].is_monotonic_increasing
assert features["date"].is_unique

# Save
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
features.to_parquet(OUTPUT_PATH, index=False)

print("FORECASTING FEATURE DATASET CREATED")
print("Original daily records:", len(df))
print("Usable forecasting records:", len(features))
print("Removed initial rows:", len(df) - len(features))

print("\nFeature columns:")
print(features.columns.tolist())

print("\nDate range:")
print("Start:", features["date"].min())
print("End:", features["date"].max())

print("\nMissing values:")
print(features.isnull().sum())

print("\nSample:")
print(features.head(3).to_string(index=False))

print("\nSaved to:", OUTPUT_PATH)
