from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score
)

from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/processed/clv_train.parquet"
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "reports/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_parquet(TRAIN_PATH)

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

X = train[FEATURES]
y = train["purchased_future"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

positive_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Dummy": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DummyClassifier(strategy="most_frequent"))
    ]),

    "Logistic_Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random_Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=positive_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ))
    ])
}

results = []
validation_predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)

    probability = model.predict_proba(X_val)[:, 1]
    prediction = (probability >= 0.5).astype(int)

    validation_predictions[name] = probability

    results.append({
        "model": name,
        "accuracy": accuracy_score(y_val, prediction),
        "precision": precision_score(y_val, prediction, zero_division=0),
        "recall": recall_score(y_val, prediction, zero_division=0),
        "f1": f1_score(y_val, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_val, probability),
        "pr_auc": average_precision_score(y_val, probability)
    })

    joblib.dump(
        model,
        MODEL_DIR / f"clv_purchase_{name.lower()}.joblib"
    )

results_df = pd.DataFrame(results).sort_values(
    "pr_auc", ascending=False
)

results_df.to_csv(
    METRICS_DIR / "clv_purchase_model_comparison.csv",
    index=False
)

print("PURCHASE CLASSIFICATION RESULTS")
print(results_df.round(4).to_string(index=False))

print("\nValidation customers:", len(y_val))
print("Positive class:", int(y_val.sum()))
print("Negative class:", int((y_val == 0).sum()))

print("\nSaved model files:", len(models))
print("Metrics saved.")
