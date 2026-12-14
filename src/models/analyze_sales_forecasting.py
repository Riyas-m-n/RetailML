from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS = ROOT / "reports" / "metrics" / "forecast_predictions.csv"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
METRIC_DIR = ROOT / "reports" / "metrics"

FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PREDICTIONS, parse_dates=["date"])
df["day_of_week"] = df["date"].dt.day_name()

# Feature importance
feature_names = [
    "day_of_week", "day_of_month", "month", "is_weekend",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28"
]

importance_results = []

for model_name in ["xgboost", "lightgbm"]:
    model = joblib.load(MODEL_DIR / f"{model_name}_sales_forecaster.joblib")

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
        "model": model_name.upper()
    }).sort_values("importance", ascending=False)

    importance_results.append(importance)

importance_df = pd.concat(importance_results, ignore_index=True)
importance_df.to_csv(METRIC_DIR / "forecast_feature_importance.csv", index=False)

print("FEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

# Error analysis
for model_name in ["xgboost", "lightgbm"]:
    prediction_col = model_name + "_prediction"
    error_col = model_name + "_error"

    df[error_col] = df[prediction_col] - df["actual_revenue"]

    print(f"\n{model_name.upper()} ERROR ANALYSIS")
    print("Mean error:", round(df[error_col].mean(), 2))
    print("Mean absolute error:", round(df[error_col].abs().mean(), 2))
    print("Largest absolute error:", round(df[error_col].abs().max(), 2))

# Weekday performance
weekday_results = []

for model_name in ["xgboost", "lightgbm"]:
    prediction_col = model_name + "_prediction"

    for weekday, group in df.groupby("day_of_week"):
        actual = group["actual_revenue"].to_numpy()
        predicted = group[prediction_col].to_numpy()

        wape = (
            np.abs(actual - predicted).sum()
            / np.abs(actual).sum() * 100
            if np.abs(actual).sum() > 0 else np.nan
        )

        weekday_results.append({
            "model": model_name.upper(),
            "weekday": weekday,
            "observations": len(group),
            "MAE": np.abs(actual - predicted).mean(),
            "WAPE_percent": wape
        })

weekday_df = pd.DataFrame(weekday_results)
weekday_df.to_csv(METRIC_DIR / "forecast_weekday_performance.csv", index=False)

print("\nWEEKDAY PERFORMANCE")
print(weekday_df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

# Actual versus predicted chart
plt.figure(figsize=(14, 6))
plt.plot(df["date"], df["actual_revenue"], label="Actual", linewidth=1.5)
plt.plot(df["date"], df["xgboost_prediction"], label="XGBoost", alpha=0.8)
plt.plot(df["date"], df["lightgbm_prediction"], label="LightGBM", alpha=0.8)
plt.title("Daily Revenue: Actual vs Forecast")
plt.xlabel("Date")
plt.ylabel("Daily Revenue")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "forecast_actual_vs_predicted.png", dpi=150)
plt.close()

# Feature importance chart
for model_name, group in importance_df.groupby("model"):
    group = group.sort_values("importance")

    plt.figure(figsize=(9, 6))
    plt.barh(group["feature"], group["importance"])
    plt.title(f"{model_name} Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{model_name.lower()}_forecast_feature_importance.png", dpi=150)
    plt.close()

print("\nAnalysis files saved.")
