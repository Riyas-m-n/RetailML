from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[2]

df = pd.read_parquet(ROOT / "data/processed/clv_train.parquet")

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

# Reproduce the exact validation split used during training
train_idx, val_idx = train_test_split(
    df.index,
    test_size=0.20,
    random_state=42,
    stratify=df["purchased_future"]
)

train = df.loc[train_idx]
validation = df.loc[val_idx].copy()

X_val = validation[FEATURES]
y_val = validation["future_90d_revenue"].to_numpy()

# Load the best conditional revenue model
revenue_model = joblib.load(
    ROOT / "models/clv_revenue_random_forest.joblib"
)

conditional_revenue = np.maximum(
    np.expm1(revenue_model.predict(X_val)),
    0
)

classifiers = {
    "XGBoost": "clv_purchase_xgboost.joblib",
    "Random_Forest": "clv_purchase_random_forest.joblib",
    "Logistic_Regression": "clv_purchase_logistic_regression.joblib"
}

predictions = {}

for name, filename in classifiers.items():
    model = joblib.load(ROOT / "models" / filename)

    purchase_probability = model.predict_proba(X_val)[:, 1]

    expected_revenue = (
        purchase_probability * conditional_revenue
    )

    predictions[name] = expected_revenue

# Baselines calculated using training data only
predictions["Zero_Baseline"] = np.zeros(len(validation))

predictions["Training_Mean_Baseline"] = np.full(
    len(validation),
    train["future_90d_revenue"].mean()
)

results = []

for name, pred in predictions.items():
    results.append({
        "model": name,
        "MAE": mean_absolute_error(y_val, pred),
        "RMSE": np.sqrt(mean_squared_error(y_val, pred)),
        "WAPE_percent": (
            np.abs(y_val - pred).sum()
            / np.abs(y_val).sum() * 100
        ),
        "R2": r2_score(y_val, pred)
    })

results_df = pd.DataFrame(results).sort_values("MAE")

output_dir = ROOT / "reports/metrics"
output_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    output_dir / "clv_combined_validation_comparison.csv",
    index=False
)

prediction_df = validation[
    ["customer_id", "future_90d_revenue"]
].copy()

for name, pred in predictions.items():
    prediction_df[f"predicted_{name.lower()}"] = pred

prediction_df.to_csv(
    output_dir / "clv_combined_validation_predictions.csv",
    index=False
)

print("COMBINED EXPECTED REVENUE RESULTS")
print(results_df.round(4).to_string(index=False))

print("\nVALIDATION CUSTOMERS:", len(validation))
print("ACTUAL REVENUE:", round(y_val.sum(), 2))
print("ACTUAL MEAN:", round(y_val.mean(), 2))

for name in classifiers:
    print(
        f"{name} predicted total:",
        round(predictions[name].sum(), 2)
    )

print("\nValidation predictions saved.")
