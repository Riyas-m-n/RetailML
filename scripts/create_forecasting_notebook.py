from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "05_sales_forecasting.ipynb"

nb = nbf.v4.new_notebook()
cells = []

def markdown(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

markdown("""# Module 5 — Retail Sales Forecasting

## Objective
Forecast daily retail revenue using historical transaction data and machine learning.

Models evaluated:
- Previous-day naive baseline
- Previous-week seasonal naive baseline
- XGBoost
- LightGBM

**Evaluation strategy:** Chronological 80/20 split with rolling one-day-ahead predictions.
""")

markdown("## 1. Load the datasets and inspect daily sales")
code("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if not (ROOT / "data").exists():
    ROOT = ROOT.parent

daily = pd.read_parquet(ROOT / "data/processed/daily_sales.parquet")
features = pd.read_parquet(ROOT / "data/processed/forecasting_features.parquet")

daily["date"] = pd.to_datetime(daily["date"])
features["date"] = pd.to_datetime(features["date"])

print("Daily records:", len(daily))
print("Forecasting records:", len(features))
print("Date range:", daily["date"].min(), "to", daily["date"].max())
print("Total revenue:", round(daily["daily_revenue"].sum(), 2))
display(daily.head())
""")

markdown("## 2. Daily and monthly revenue trends")
code("""plt.figure(figsize=(14, 5))
plt.plot(daily["date"], daily["daily_revenue"])
plt.title("Daily Retail Revenue")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.tight_layout()
plt.show()

monthly = daily.set_index("date")["daily_revenue"].resample("ME").sum()
monthly.plot(figsize=(14, 5), title="Monthly Retail Revenue")
plt.ylabel("Revenue")
plt.tight_layout()
plt.show()
""")

markdown("## 3. Weekday revenue patterns")
code("""daily["weekday"] = daily["date"].dt.day_name()
weekday_summary = daily.groupby("weekday")["daily_revenue"].agg(
    ["mean", "median", "sum", "count"]
)
weekday_summary
""")

markdown("## 4. Forecasting feature engineering")
code("""feature_columns = [
    "day_of_week", "day_of_month", "month", "is_weekend",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28"
]

target = "daily_revenue"

print("Features:", feature_columns)
print("Missing values:", features[feature_columns + [target]].isnull().sum().sum())
display(features[["date", target] + feature_columns].head())
""")

markdown("## 5. Chronological train/test split")
code("""split_idx = int(len(features) * 0.80)

train = features.iloc[:split_idx].copy()
test = features.iloc[split_idx:].copy()

assert train["date"].max() < test["date"].min()

print("Training observations:", len(train))
print("Testing observations:", len(test))
print("Training period:", train["date"].min(), "to", train["date"].max())
print("Testing period:", test["date"].min(), "to", test["date"].max())
""")

markdown("## 6. Baseline model evaluation")
code("""baseline = pd.read_csv(ROOT / "reports/metrics/forecast_baseline_comparison.csv")
baseline
""")

markdown("## 7. XGBoost and LightGBM evaluation")
code("""model_results = pd.read_csv(ROOT / "reports/metrics/forecast_model_comparison.csv")
model_results
""")

markdown("## 8. Actual versus predicted revenue")
code("""predictions = pd.read_csv(
    ROOT / "reports/metrics/forecast_predictions.csv",
    parse_dates=["date"]
)

plt.figure(figsize=(15, 6))
plt.plot(predictions["date"], predictions["actual_revenue"], label="Actual")
plt.plot(predictions["date"], predictions["xgboost_prediction"], label="XGBoost")
plt.plot(predictions["date"], predictions["lightgbm_prediction"], label="LightGBM")
plt.title("Actual vs Predicted Daily Revenue")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.legend()
plt.tight_layout()
plt.show()
""")

markdown("## 9. Feature importance")
code("""importance = pd.read_csv(
    ROOT / "reports/metrics/forecast_feature_importance.csv"
)

display(importance.sort_values(
    ["model", "importance"], ascending=[True, False]
))

for model_name, group in importance.groupby("model"):
    group = group.sort_values("importance")
    plt.figure(figsize=(9, 5))
    plt.barh(group["feature"], group["importance"])
    plt.title(f"{model_name} Feature Importance")
    plt.tight_layout()
    plt.show()
""")

markdown("## 10. Weekday forecasting performance")
code("""weekday_performance = pd.read_csv(
    ROOT / "reports/metrics/forecast_weekday_performance.csv"
)
weekday_performance
""")

markdown("## 11. Forecast error analysis")
code("""for model_name in ["xgboost", "lightgbm"]:
    prediction_col = f"{model_name}_prediction"
    error = predictions[prediction_col] - predictions["actual_revenue"]

    print(f"\\n{model_name.upper()}")
    print("Mean error:", round(error.mean(), 2))
    print("MAE:", round(error.abs().mean(), 2))
    print("Maximum absolute error:", round(error.abs().max(), 2))

print("\\nLargest XGBoost errors:")
predictions["absolute_error"] = (
    predictions["xgboost_prediction"] - predictions["actual_revenue"]
).abs()

display(predictions.nlargest(10, "absolute_error"))
""")

markdown("""## 12. Business interpretation

- XGBoost achieved the best MAE and WAPE among the evaluated models.
- LightGBM achieved the lowest RMSE.
- Both machine learning models outperformed the seasonal naive baseline.
- Weekend and historical revenue patterns were important predictors.
- Large unexpected revenue spikes remain difficult to predict.

## 13. Limitations

1. Only around two years of historical data are available.
2. Annual seasonal patterns cannot be established confidently.
3. Evaluation uses one chronological holdout period.
4. The method is rolling one-day-ahead forecasting, not a fixed long-horizon forecast.
5. Historical performance does not guarantee future accuracy.

## Conclusion

XGBoost is retained as the primary forecasting candidate based on MAE and WAPE. LightGBM remains a comparison model. Further rolling-origin validation is recommended before operational deployment.
""")

nb.cells = cells
nb.metadata = {
    "kernelspec": {
        "display_name": "Python (retailml)",
        "language": "python",
        "name": "python3"
    }
}

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NOTEBOOK_PATH)

print("NOTEBOOK CREATED")
print("Path:", NOTEBOOK_PATH)
print("Cells:", len(cells))
