from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

baseline = pd.read_csv(ROOT / "reports/metrics/forecast_baseline_comparison.csv")
models = pd.read_csv(ROOT / "reports/metrics/forecast_model_comparison.csv")
weekday = pd.read_csv(ROOT / "reports/metrics/forecast_weekday_performance.csv")
importance = pd.read_csv(ROOT / "reports/metrics/forecast_feature_importance.csv")

report_path = ROOT / "docs/SALES_FORECASTING_REPORT.md"
report_path.parent.mkdir(parents=True, exist_ok=True)

def markdown_table(df):
    return df.to_string(index=False)

best = models.sort_values("WAPE_percent").iloc[0]

report = f"""# RetailML — Daily Sales Forecasting Report

## 1. Objective

Develop and evaluate machine learning models to forecast daily retail revenue using historical transaction data.

## 2. Dataset

- Source: UCI Online Retail II
- Original positive merchandise transactions: 1,037,466
- Daily observations: 739
- Forecasting observations after lag engineering: 711
- Training observations: 568
- Testing observations: 143
- Training period: 2009-12-29 to 2011-07-19
- Testing period: 2011-07-20 to 2011-12-09

No-transaction days were retained with zero revenue.

## 3. Feature Engineering

Features used:

- Calendar: day of week, day of month, month, weekend indicator.
- Lag features: 1, 7, 14 and 28 days.
- Rolling averages: 7 and 28 days, calculated using previous observations only.

Same-day quantity, invoice and customer counts were excluded to prevent information leakage.

## 4. Validation Strategy

Chronological 80/20 split.

Evaluation uses rolling one-day-ahead predictions. Actual revenue from earlier test days is available when forecasting subsequent test days.

This is not a fixed multi-day forecast made entirely at the beginning of the test period.

## 5. Model Comparison

### Baselines

{markdown_table(baseline.round(4))}

### Machine Learning Models

{markdown_table(models.round(4))}

## 6. Key Findings

- Best WAPE model: {best['model']}.
- Best WAPE: {best['WAPE_percent']:.2f}%.
- Seasonal naive baseline WAPE: 34.43%.
- Both machine learning models improved upon the seasonal naive baseline.
- XGBoost achieved lower MAE and WAPE.
- LightGBM achieved lower RMSE.
- Both models showed an overall tendency to underpredict revenue.
- Large revenue spikes were difficult to predict.

## 7. Feature Importance

### XGBoost

Weekend indicator was the most important feature, followed by the seven-day rolling average and weekday.

### LightGBM

Historical lag and rolling features had substantial split importance.

Importance measures differ between the two algorithms and should not be compared directly.

## 8. Weekday Analysis

{markdown_table(weekday.round(2))}

Saturday WAPE is undefined because the test-period actual revenue total for Saturday is zero.

## 9. Limitations

1. Only approximately two years of historical data are available.
2. Only one chronological train/test split was evaluated.
3. Annual seasonality cannot be established reliably from two annual cycles.
4. Exceptional revenue spikes were underpredicted.
5. This evaluation represents rolling one-day-ahead forecasting, not long-horizon forecasting.
6. Historical performance does not guarantee future performance.

## 10. Conclusion

XGBoost is selected as the primary forecasting candidate based on MAE and WAPE, while LightGBM is retained for comparison.

Both outperform the seasonal naive benchmark on the selected test period.

Further evaluation across multiple rolling time windows and additional historical data would be required before considering operational deployment.
"""

report_path.write_text(report, encoding="utf-8")

print("FORECASTING REPORT CREATED")
print("Path:", report_path)
print("Primary model:", best["model"])
print("Best WAPE:", round(best["WAPE_percent"], 2), "%")
print("Report size:", report_path.stat().st_size, "bytes")
