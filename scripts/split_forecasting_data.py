from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "forecasting_features.parquet"

df = pd.read_parquet(INPUT_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

split_idx = int(len(df) * 0.80)

train = df.iloc[:split_idx].copy()
test = df.iloc[split_idx:].copy()

assert train["date"].max() < test["date"].min()
assert len(train) + len(test) == len(df)

print("CHRONOLOGICAL FORECASTING SPLIT")
print("=" * 45)
print("Total records:", len(df))
print("Training records:", len(train))
print("Testing records:", len(test))

print("\nTraining period:")
print("Start:", train["date"].min().date())
print("End:", train["date"].max().date())

print("\nTesting period:")
print("Start:", test["date"].min().date())
print("End:", test["date"].max().date())

print("\nTarget statistics:")
print("Training mean revenue:", round(train["daily_revenue"].mean(), 2))
print("Testing mean revenue:", round(test["daily_revenue"].mean(), 2))
print("Training zero-revenue days:", int((train["daily_revenue"] == 0).sum()))
print("Testing zero-revenue days:", int((test["daily_revenue"] == 0).sum()))

print("\nChronological split validation passed.")

