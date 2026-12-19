
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

from retailml_config import ROOT, PROCESSED_DATA_DIR, MODELS_DIR, METRICS_DIR

RANDOM_STATE = 42
DATA_PATH = PROCESSED_DATA_DIR / "amazon_electronics_sentiment_deduplicated.csv"

def main():
    df = pd.read_csv(DATA_PATH)

    X = df["review_text"].fillna("").astype(str)
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("Dataset rows:", len(df))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("\nTraining label distribution:")
    print(y_train.value_counts().sort_index())

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }

    results = []
    fitted_models = {}

    for name, classifier in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=100000,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            ("classifier", classifier),
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
            scores = pipeline.predict_proba(X_test)[:, 1]
        else:
            scores = pipeline.decision_function(X_test)

        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, scores),
            "pr_auc": average_precision_score(y_test, scores),
        }

        results.append(metrics)
        fitted_models[name] = pipeline

        print(pd.Series(metrics).to_string())
        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, predictions))

    results_df = pd.DataFrame(results).sort_values("f1", ascending=False)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        METRICS_DIR / "sentiment_model_comparison.csv",
        index=False,
    )

    best_name = results_df.iloc[0]["model"]
    joblib.dump(
        fitted_models[best_name],
        MODELS_DIR / "sentiment_best_model.joblib",
    )

    metadata = {
        "best_model": best_name,
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "dataset_rows": len(df),
        "label_mapping": {"negative": 0, "positive": 1},
        "sampling_note": (
            "First 50,000 records from the source Electronics JSONL file; "
            "not a random sample of the full source dataset."
        ),
    }

    with open(
        MODELS_DIR / "sentiment_model_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=4)

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))
    print("\nBest model:", best_name)
    print("Saved model:", MODELS_DIR / "sentiment_best_model.joblib")

if __name__ == "__main__":
    main()
