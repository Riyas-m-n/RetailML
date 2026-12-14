from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    average_precision_score
)
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]

train = pd.read_parquet(ROOT / "data/processed/clv_train.parquet")
test = pd.read_parquet(ROOT / "data/processed/clv_test.parquet")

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

X_train = train[FEATURES]
X_test = test[FEATURES]

y_purchase = train["purchased_future"]
y_revenue = train["future_90d_revenue"]

# Stage 1: Random Forest purchase classifier
classifier = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

classifier.fit(X_train, y_purchase)

# Stage 2: XGBoost conditional revenue regressor
positive_train = train[train["future_90d_revenue"] > 0]

regressor_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    ))
])

regressor_pipeline.fit(
    positive_train[FEATURES],
    np.log1p(positive_train["future_90d_revenue"])
)

# Predictions
purchase_probability = classifier.predict_proba(X_test)[:, 1]

conditional_revenue = np.maximum(
    np.expm1(regressor_pipeline.predict(X_test)),
    0
)

expected_revenue = purchase_probability * conditional_revenue

actual_revenue = test["future_90d_revenue"].to_numpy()
actual_purchase = test["purchased_future"].to_numpy()

# Classification metrics
purchase_metrics = {
    "ROC_AUC": roc_auc_score(actual_purchase, purchase_probability),
    "PR_AUC": average_precision_score(actual_purchase, purchase_probability)
}

# Combined revenue metrics
revenue_metrics = {
    "MAE": mean_absolute_error(actual_revenue, expected_revenue),
    "RMSE": np.sqrt(mean_squared_error(actual_revenue, expected_revenue)),
    "WAPE_percent": (
        np.abs(actual_revenue - expected_revenue).sum()
        / np.abs(actual_revenue).sum() * 100
    ),
    "R2": r2_score(actual_revenue, expected_revenue)
}

# Zero baseline
zero_prediction = np.zeros(len(test))

zero_metrics = {
    "MAE": mean_absolute_error(actual_revenue, zero_prediction),
    "RMSE": np.sqrt(mean_squared_error(actual_revenue, zero_prediction)),
    "WAPE_percent": 100.0,
    "R2": r2_score(actual_revenue, zero_prediction)
}

# Save final models
MODEL_DIR = ROOT / "models"
joblib.dump(classifier, MODEL_DIR / "clv_final_purchase_classifier.joblib")
joblib.dump(regressor_pipeline, MODEL_DIR / "clv_final_revenue_regressor.joblib")

# Save predictions
output = test[["customer_id", "future_90d_revenue"]].copy()
output["actual_purchase"] = actual_purchase
output["purchase_probability"] = purchase_probability
output["predicted_conditional_revenue"] = conditional_revenue
output["predicted_expected_revenue"] = expected_revenue

METRICS_DIR = ROOT / "reports/metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)

output.to_csv(
    METRICS_DIR / "clv_final_test_predictions.csv",
    index=False
)

comparison = pd.DataFrame([
    {"model": "Random_Forest_XGBoost", **revenue_metrics},
    {"model": "Zero_Baseline", **zero_metrics}
])

comparison.to_csv(
    METRICS_DIR / "clv_final_test_comparison.csv",
    index=False
)

print("TEST PURCHASE CLASSIFICATION")
for metric, value in purchase_metrics.items():
    print(metric, round(value, 4))

print("\nTEST REVENUE PREDICTION")
print(comparison.round(4).to_string(index=False))

print("\nTEST REVENUE SUMMARY")
print("Actual total:", round(actual_revenue.sum(), 2))
print("Predicted total:", round(expected_revenue.sum(), 2))
print("Actual positive customers:", int((actual_revenue > 0).sum()))
print("Predicted average:", round(expected_revenue.mean(), 2))

print("\nFinal models and predictions saved.")
