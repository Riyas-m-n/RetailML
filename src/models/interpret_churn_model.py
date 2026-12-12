from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, classification_report


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "churn_dataset.parquet"
MODEL_PATH = ROOT / "models" / "churn_random_forest.joblib"
CONFIG_PATH = ROOT / "configs" / "churn_threshold.json"

OUTPUT_PATH = ROOT / "reports" / "metrics" / "churn_feature_importance.csv"


# Load data, model and threshold
df = pd.read_parquet(DATA_PATH)
model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

threshold = config["threshold"]


# Prepare features and target
X = df.drop(columns=["customer_id", "churn"])
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Predictions using tuned threshold
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)


# Classification evaluation
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, predictions))


# Permutation importance on held-out test data
importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="average_precision",
    n_repeats=10,
    random_state=42,
    n_jobs=1
)


# Feature importance results
importance_df = pd.DataFrame({
    "feature": X_test.columns,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std
})

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
importance_df.to_csv(OUTPUT_PATH, index=False)


print("\nPERMUTATION FEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

print(f"\nResults saved to: {OUTPUT_PATH}")
