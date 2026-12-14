from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/processed/clv_train.parquet"
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "reports/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(TRAIN_PATH)

FEATURES = [
    "total_quantity",
    "historical_monetary",
    "unique_products",
    "active_days",
    "total_transactions",
    "average_order_value",
    "maximum_order_value",
    "minimum_order_value",
    "recency_days",
    "customer_tenure_days",
    "average_days_between_purchases"
]

# Reproduce the same internal validation split as Stage 1
train_idx, val_idx = train_test_split(
    df.index,
    test_size=0.20,
    random_state=42,
    stratify=df["purchased_future"]
)

train_part = df.loc[train_idx]
val_part = df.loc[val_idx]

# Stage 2 uses only customers with positive future revenue
train_positive = train_part[
    train_part["future_90d_revenue"] > 0
]

val_positive = val_part[
    val_part["future_90d_revenue"] > 0
]

X_train = train_positive[FEATURES]
X_val = val_positive[FEATURES]

y_train = np.log1p(train_positive["future_90d_revenue"])
y_val = val_positive["future_90d_revenue"].to_numpy()

models = {
    "Random_Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ),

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

# Median baseline calculated only from positive training customers
median_baseline = float(
    train_positive["future_90d_revenue"].median()
)

baseline_prediction = np.full(
    len(y_val), median_baseline
)

results.append({
    "model": "Median_Baseline",
    "MAE": mean_absolute_error(y_val, baseline_prediction),
    "RMSE": np.sqrt(mean_squared_error(y_val, baseline_prediction)),
    "WAPE_percent": (
        np.abs(y_val - baseline_prediction).sum()
        / np.abs(y_val).sum() * 100
    ),
    "R2": r2_score(y_val, baseline_prediction)
})

for name, regressor in models.items():

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", regressor)
    ])

    pipeline.fit(X_train, y_train)

    # Convert predictions back to original revenue scale
    log_predictions = pipeline.predict(X_val)
    predictions = np.maximum(np.expm1(log_predictions), 0)

    results.append({
        "model": name,
        "MAE": mean_absolute_error(y_val, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_val, predictions)),
        "WAPE_percent": (
            np.abs(y_val - predictions).sum()
            / np.abs(y_val).sum() * 100
        ),
        "R2": r2_score(y_val, predictions)
    })

    joblib.dump(
        pipeline,
        MODEL_DIR / f"clv_revenue_{name.lower()}.joblib"
    )

results_df = pd.DataFrame(results).sort_values("MAE")

results_df.to_csv(
    METRICS_DIR / "clv_revenue_model_comparison.csv",
    index=False
)

print("POSITIVE REVENUE REGRESSION RESULTS")
print(results_df.round(4).to_string(index=False))

print("\nTRAINING POSITIVE CUSTOMERS:", len(train_positive))
print("VALIDATION POSITIVE CUSTOMERS:", len(val_positive))
print("MEDIAN BASELINE:", round(median_baseline, 2))

print("\nRegression models saved:", len(models))
print("Metrics saved.")
