from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data" / "processed" / "forecasting_features.parquet"
METRICS_PATH = ROOT / "reports" / "metrics" / "forecast_model_comparison.csv"
PREDICTIONS_PATH = ROOT / "reports" / "metrics" / "forecast_predictions.csv"
MODEL_DIR = ROOT / "models"

df = pd.read_parquet(INPUT_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Only use features available before the forecast date.
feature_columns = [
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28"
]

target = "daily_revenue"

split_idx = int(len(df) * 0.80)
train = df.iloc[:split_idx].copy()
test = df.iloc[split_idx:].copy()

X_train = train[feature_columns]
y_train = train[target]
X_test = test[feature_columns]
y_test = test[target]

models = {
    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    ),
    "LightGBM": LGBMRegressor(
        n_estimators=300,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2,
        verbosity=-1,
        random_state=42,
        n_jobs=-1
    )
}

results = []
prediction_data = pd.DataFrame({
    "date": test["date"].values,
    "actual_revenue": y_test.values,
    "seasonal_naive_lag_7": test["lag_7"].values
})

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)
    predictions = np.maximum(model.predict(X_test), 0)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    wape = (
        np.abs(y_test.to_numpy() - predictions).sum()
        / np.abs(y_test.to_numpy()).sum()
    ) * 100

    results.append({
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_percent": wape
    })

    prediction_data[name.lower() + "_prediction"] = predictions

    joblib.dump(model, MODEL_DIR / f"{name.lower()}_sales_forecaster.joblib")

    print(f"{name} MAE: {mae:,.2f}")
    print(f"{name} RMSE: {rmse:,.2f}")
    print(f"{name} WAPE: {wape:.2f}%")

results_df = pd.DataFrame(results)
results_df.to_csv(METRICS_PATH, index=False)
prediction_data.to_csv(PREDICTIONS_PATH, index=False)

print("\nMODEL COMPARISON")
print("=" * 55)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

print("\nTraining records:", len(train))
print("Testing records:", len(test))
print("Features used:", feature_columns)
print("\nMetrics saved:", METRICS_PATH)
print("Predictions saved:", PREDICTIONS_PATH)
print("Models saved:", MODEL_DIR)

