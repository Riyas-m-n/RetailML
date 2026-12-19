
import json
import joblib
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

from retailml_config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    METRICS_DIR,
)

RANDOM_STATE = 42
DATA_PATH = PROCESSED_DATA_DIR / "amazon_electronics_sentiment_deduplicated.csv"


def build_pipeline(classifier):
    return Pipeline([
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


def get_scores(model, X):
    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)


def calculate_metrics(model_name, model, X, y):
    predictions = model.predict(X)
    scores = get_scores(model, X)

    return {
        "model": model_name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": average_precision_score(y, scores),
    }


def main():
    df = pd.read_csv(DATA_PATH)

    X = df["review_text"].fillna("").astype(str)
    y = df["label"].astype(int)

    # 70% train, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 15% validation, 15% test
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print("Dataset:", len(df))
    print("Training:", len(X_train))
    print("Validation:", len(X_valid))
    print("Testing:", len(X_test))

    classifiers = {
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

    validation_results = []
    trained_models = {}

    for name, classifier in classifiers.items():
        print(f"\nTraining {name}")

        model = build_pipeline(classifier)
        model.fit(X_train, y_train)

        metrics = calculate_metrics(
            name, model, X_valid, y_valid
        )

        validation_results.append(metrics)
        trained_models[name] = model

        print(pd.Series(metrics).to_string())

    validation_df = pd.DataFrame(validation_results)
    validation_df = validation_df.sort_values(
        "f1", ascending=False
    )

    best_name = validation_df.iloc[0]["model"]
    best_model = trained_models[best_name]

    print("\nVALIDATION COMPARISON")
    print(validation_df.to_string(index=False))
    print("\nSelected model:", best_name)

    # Evaluate selected model only once on the untouched test set
    test_metrics = calculate_metrics(
        best_name, best_model, X_test, y_test
    )

    predictions = best_model.predict(X_test)

    print("\nFINAL TEST METRICS")
    print(pd.Series(test_metrics).to_string())

    print("\nFinal classification report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    print("\nFinal confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    validation_df.to_csv(
        METRICS_DIR / "sentiment_validation_comparison.csv",
        index=False,
    )

    pd.DataFrame([test_metrics]).to_csv(
        METRICS_DIR / "sentiment_final_test_metrics.csv",
        index=False,
    )

    joblib.dump(
        best_model,
        MODELS_DIR / "sentiment_validated_best_model.joblib",
    )

    metadata = {
        "best_model": best_name,
        "random_state": RANDOM_STATE,
        "split": {
            "training": 0.70,
            "validation": 0.15,
            "testing": 0.15,
        },
        "dataset_rows": len(df),
        "training_rows": len(X_train),
        "validation_rows": len(X_valid),
        "testing_rows": len(X_test),
        "selection_metric": "validation_f1",
        "final_test_evaluated_once": True,
        "label_mapping": {
            "negative": 0,
            "positive": 1,
        },
    }

    with open(
        MODELS_DIR / "sentiment_validation_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nValidated model saved successfully.")


if __name__ == "__main__":
    main()
