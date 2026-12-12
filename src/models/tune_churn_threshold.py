
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "churn_dataset.parquet"
MODEL_PATH = ROOT / "models" / "churn_random_forest.joblib"
THRESHOLD_PATH = ROOT / "models" / "churn_threshold.json"
METRICS_PATH = ROOT / "reports" / "metrics" / "churn_tuned_metrics.csv"

RANDOM_STATE = 42


def main():

    df = pd.read_parquet(DATA_PATH)

    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]

    # Preserve the original test set.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Create validation data only from the training portion.
    X_subtrain, X_val, y_subtrain, y_val = train_test_split(
        X_train, y_train,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    def create_model():
        return Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),
            ("model", RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])

    # Train on sub-training data.
    validation_model = create_model()
    validation_model.fit(X_subtrain, y_subtrain)

    val_probabilities = validation_model.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_val, val_probabilities
    )

    # Select threshold with the highest validation F1.
    f1_values = (
        2 * precision[:-1] * recall[:-1] /
        (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = f1_values.argmax()
    best_threshold = float(thresholds[best_index])

    print("BEST VALIDATION THRESHOLD:", round(best_threshold, 4))
    print("VALIDATION F1:", round(float(f1_values[best_index]), 4))

    # Retrain using the complete original training set.
    final_model = create_model()
    final_model.fit(X_train, y_train)

    test_probabilities = final_model.predict_proba(X_test)[:, 1]

    default_predictions = (test_probabilities >= 0.5).astype(int)
    tuned_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    results = []

    for name, predictions in [
        ("Default threshold 0.5", default_predictions),
        ("Tuned threshold", tuned_predictions)
    ]:

        metrics = {
            "approach": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(y_test, test_probabilities),
            "pr_auc": average_precision_score(
                y_test, test_probabilities
            )
        }

        results.append(metrics)

        print("\n" + "=" * 50)
        print(name)
        print("=" * 50)
        print(pd.Series(metrics).to_string())

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        print("\nClassification Report:")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))

    # Save final model and threshold.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_model, MODEL_PATH)

    with open(THRESHOLD_PATH, "w") as file:
        json.dump({
            "threshold": best_threshold,
            "selection_metric": "validation_f1",
            "random_state": RANDOM_STATE
        }, file, indent=4)

    results_df = pd.DataFrame(results)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(METRICS_PATH, index=False)

    print("\nSaved model:", MODEL_PATH)
    print("Saved threshold:", THRESHOLD_PATH)
    print("Saved metrics:", METRICS_PATH)


if __name__ == "__main__":
    main()
