
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from retailml_config import MODELS_DIR, METRICS_DIR, PROCESSED_DATA_DIR

DATA_PATH = PROCESSED_DATA_DIR / "amazon_electronics_sentiment_deduplicated.csv"
MODEL_PATH = MODELS_DIR / "sentiment_validated_best_model.joblib"



def main():
    df = pd.read_csv(DATA_PATH)

    X = df["review_text"].fillna("").astype(str)
    y = df["label"].astype(int)

    # Reproduce the exact original evaluation split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )

    model = joblib.load(MODEL_PATH)
    predictions = model.predict(X_test)

    results = pd.DataFrame({
        "review": X_test.values,
        "actual": y_test.values,
        "predicted": predictions,
    })

    results["actual_label"] = results["actual"].map({
        0: "Negative", 1: "Positive"
    })
    results["predicted_label"] = results["predicted"].map({
        0: "Negative", 1: "Positive"
    })

    errors = results[results["actual"] != results["predicted"]].copy()

    false_positives = errors[
        (errors["actual"] == 0) & (errors["predicted"] == 1)
    ]

    false_negatives = errors[
        (errors["actual"] == 1) & (errors["predicted"] == 0)
    ]

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    errors.to_csv(
        METRICS_DIR / "sentiment_misclassified_reviews.csv",
        index=False,
    )

    print("Test reviews:", len(results))
    print("Correct predictions:", len(results) - len(errors))
    print("Total misclassified:", len(errors))
    print("False positives:", len(false_positives))
    print("False negatives:", len(false_negatives))

    print("\nFALSE POSITIVE EXAMPLES")
    print(false_positives["review"].head(5).to_string(index=False))

    print("\nFALSE NEGATIVE EXAMPLES")
    print(false_negatives["review"].head(5).to_string(index=False))

    print("\nMisclassified reviews saved successfully.")


if __name__ == "__main__":
    main()
