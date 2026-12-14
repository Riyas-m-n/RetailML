from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "forecasting_features.parquet"
OUTPUT_PATH = ROOT / "reports" / "metrics" / "forecast_baseline_comparison.csv"

df = pd.read_parquet(INPUT_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

split_idx = int(len(df) * 0.80)
test = df.iloc[split_idx:].copy()

actual = test["daily_revenue"].to_numpy()

forecasts = {
    "Naive_Lag_1": test["lag_1"].to_numpy(),
    "Seasonal_Naive_Lag_7": test["lag_7"].to_numpy()
}

results = []

for model_name, predicted in forecasts.items():
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    wape = np.abs(actual - predicted).sum() / np.abs(actual).sum() * 100

    results.append({
        "model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_percent": wape
    })

results_df = pd.DataFrame(results).sort_values("MAE")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT_PATH, index=False)

print("BASELINE FORECAST COMPARISON")
print("=" * 50)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
print("\nTest observations:", len(test))
print("Results saved:", OUTPUT_PATH)
