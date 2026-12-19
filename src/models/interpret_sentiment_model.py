
import joblib
import pandas as pd

from retailml_config import MODELS_DIR, METRICS_DIR

MODEL_PATH = MODELS_DIR / "sentiment_validated_best_model.joblib"


def main():
    model = joblib.load(MODEL_PATH)

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]

    importance = pd.DataFrame({
        "word_or_phrase": feature_names,
        "coefficient": coefficients,
    })

    positive_words = importance.nlargest(30, "coefficient")
    negative_words = importance.nsmallest(30, "coefficient")

    print("\nTOP 30 POSITIVE WORDS / PHRASES")
    print(positive_words.to_string(index=False))

    print("\nTOP 30 NEGATIVE WORDS / PHRASES")
    print(negative_words.to_string(index=False))

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    positive_words.to_csv(
        METRICS_DIR / "sentiment_top_positive_features.csv",
        index=False,
    )

    negative_words.to_csv(
        METRICS_DIR / "sentiment_top_negative_features.csv",
        index=False,
    )

    print("\nTotal TF-IDF features:", len(feature_names))
    print("Model interpretation files saved.")


if __name__ == "__main__":
    main()
