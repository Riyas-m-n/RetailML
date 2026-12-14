from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "processed" / "daily_sales.parquet"
FIGURE_DIR = ROOT / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(INPUT_PATH)
df["date"] = pd.to_datetime(df["date"])


# Basic analysis
print("\nDATASET OVERVIEW")
print("Total days:", len(df))
print("Zero-revenue days:", (df["daily_revenue"] == 0).sum())
print("Positive-revenue days:", (df["daily_revenue"] > 0).sum())

print("\nWEEKDAY REVENUE")
df["weekday"] = df["date"].dt.day_name()

weekday_summary = (
    df.groupby("weekday")["daily_revenue"]
    .agg(["mean", "median", "sum", "count"])
)

weekday_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

weekday_summary = weekday_summary.reindex(weekday_order)
print(weekday_summary.round(2))


# Monthly aggregation
monthly = (
    df.set_index("date")["daily_revenue"]
    .resample("MS")
    .sum()
)

print("\nMONTHLY REVENUE")
print(monthly.round(2).to_string())

print("\nHIGHEST REVENUE MONTH")
print(monthly.idxmax(), monthly.max())

print("\nLOWEST REVENUE MONTH")
print(monthly.idxmin(), monthly.min())


# Plot 1: Daily revenue
plt.figure(figsize=(13, 5))
plt.plot(df["date"], df["daily_revenue"])
plt.title("Daily Retail Revenue")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "daily_revenue_trend.png", dpi=300)
plt.close()


# Plot 2: Monthly revenue
plt.figure(figsize=(13, 5))
plt.plot(monthly.index, monthly.values, marker="o")
plt.title("Monthly Retail Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "monthly_revenue_trend.png", dpi=300)
plt.close()


# Plot 3: Average revenue by weekday
plt.figure(figsize=(9, 5))
weekday_summary["mean"].plot(kind="bar")
plt.title("Average Daily Revenue by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Average Revenue")
plt.xticks(rotation=35)
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "weekday_revenue_pattern.png", dpi=300)
plt.close()


print("\nEDA CHARTS SAVED")
print("1. daily_revenue_trend.png")
print("2. monthly_revenue_trend.png")
print("3. weekday_revenue_pattern.png")
