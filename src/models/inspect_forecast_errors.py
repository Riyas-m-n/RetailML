from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "reports" / "metrics" / "forecast_predictions.csv"

df = pd.read_csv(INPUT, parse_dates=["date"])

for model in ["xgboost", "lightgbm"]:
    prediction_col = f"{model}_prediction"
    error_col = f"{model}_error"

    df[error_col] = df[prediction_col] - df["actual_revenue"]
    df[f"{model}_absolute_error"] = df[error_col].abs()

    print(f"\n{model.upper()} — TOP 10 LARGEST ERRORS")
    print(
        df.nlargest(10, f"{model}_absolute_error")[
            ["date", "actual_revenue", prediction_col, error_col]
        ].to_string(index=False, float_format=lambda x: f"{x:,.2f}")
    )

print("\nHIGH-REVENUE TEST DAYS (ACTUAL REVENUE ABOVE 100,000)")
high_days = df[df["actual_revenue"] > 100000].copy()

if high_days.empty:
    print("No days above this threshold.")
else:
    print(
        high_days[
            ["date", "actual_revenue", "xgboost_prediction", "lightgbm_prediction"]
        ].to_string(index=False, float_format=lambda x: f"{x:,.2f}")
    )

print("\nZERO-REVENUE TEST DAYS")
zero_days = df[df["actual_revenue"] == 0]
print("Count:", len(zero_days))
print("Average XGBoost prediction:", round(zero_days["xgboost_prediction"].mean(), 2))
print("Average LightGBM prediction:", round(zero_days["lightgbm_prediction"].mean(), 2))
