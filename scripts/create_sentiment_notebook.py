
from pathlib import Path
import inspect
import nbformat as nbf

from retailml_config import ROOT, NOTEBOOKS_DIR


def md(text):
    return nbf.v4.new_markdown_cell(inspect.cleandoc(text))


def code(text):
    return nbf.v4.new_code_cell(inspect.cleandoc(text))


cells = [
    md("""
    # Module 9 — Customer Review Sentiment Analysis

    ## Objective

    Build a machine-learning model that classifies customer product reviews
    as positive or negative using review text.

    This module uses an Amazon Electronics review dataset as a separate NLP
    dataset. It is not joined to Online Retail II because the datasets do not
    share compatible customer or product identifiers.

    **Approach:** TF-IDF text features, Logistic Regression, Linear SVM,
    validation-based model selection, final test evaluation, interpretation,
    and error analysis.
    """),

    md("""
    ## 1. Dataset and sampling

    Source: Amazon Reviews 2023 — McAuley-Lab.

    The collected file contains the first 50,000 records encountered in the
    Electronics JSONL source file. It is a contiguous sample, not a random
    sample of the complete source dataset.

    The modeling dataset was filtered to remove neutral three-star reviews
    and reviews without usable text. Conflicting duplicate-text groups were
    removed, and exact duplicate review texts were deduplicated before
    splitting.
    """),

    code("""
    import json
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from IPython.display import display, Image
    from pathlib import Path

    from retailml_config import ROOT

    DATA_PATH = ROOT / "data" / "processed" / "amazon_electronics_sentiment_deduplicated.csv"
    METRICS_DIR = ROOT / "reports" / "metrics"
    FIGURES_DIR = ROOT / "reports" / "figures"
    MODEL_PATH = ROOT / "models" / "sentiment_validated_best_model.joblib"
    METADATA_PATH = ROOT / "models" / "sentiment_validation_metadata.json"

    df = pd.read_csv(DATA_PATH)
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    display(df.head())
    """),

    code("""
    print("Missing values:")
    display(df.isna().sum())

    print("\\nSentiment distribution:")
    display(df["label"].value_counts().rename(index={0: "Negative", 1: "Positive"}))

    print("\\nSentiment percentages:")
    display(
        (df["label"].value_counts(normalize=True) * 100)
        .rename(index={0: "Negative", 1: "Positive"})
        .round(2)
    )
    """),

    code("""
    df["text_length"] = df["review_text"].fillna("").astype(str).str.len()

    print("Review text length summary:")
    display(df["text_length"].describe().round(2))

    plt.figure(figsize=(9, 5))
    plt.hist(df["text_length"].clip(upper=2000), bins=50)
    plt.title("Review Text Length Distribution (capped at 2,000 characters)")
    plt.xlabel("Number of characters")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.show()
    """),

    md("""
    ## 2. Sentiment label construction

    Rating-derived binary labels were used:

    - Ratings 1–2: negative (`0`)
    - Ratings 4–5: positive (`1`)
    - Rating 3: neutral, excluded

    These labels represent customer ratings, not independent human
    annotations of the review text. A review's wording may therefore
    disagree with its assigned sentiment label.
    """),

    md("""
    ## 3. Text representation and model selection

    TF-IDF converts review text into numerical features. The configuration
    used up to 100,000 features, unigrams and bigrams, a minimum document
    frequency of 2, and sublinear term frequency.

    The dataset was split using stratified sampling:

    - 70% training
    - 15% validation
    - 15% final test

    Logistic Regression and Linear SVM were trained on the training set.
    Model selection used validation F1. The final test set was kept
    untouched until the selected model was evaluated.
    """),

    code("""
    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)

    print(json.dumps(metadata, indent=2))
    """),

    code("""
    validation = pd.read_csv(METRICS_DIR / "sentiment_validation_comparison.csv")
    display(validation)

    plt.figure(figsize=(8, 5))
    plt.bar(validation["model"], validation["f1"])
    plt.title("Validation F1 — Model Comparison")
    plt.ylabel("F1 score")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()
    """),

    code("""
    final_metrics = pd.read_csv(METRICS_DIR / "sentiment_final_test_metrics.csv")
    display(final_metrics)
    """),

    code("""
    selected = final_metrics.iloc[0]

    print("Selected model:", selected["model"])
    print(f"Test accuracy:  {selected['accuracy']:.4f}")
    print(f"Test precision: {selected['precision']:.4f}")
    print(f"Test recall:    {selected['recall']:.4f}")
    print(f"Test F1:        {selected['f1']:.4f}")
    print(f"Test ROC-AUC:   {selected['roc_auc']:.4f}")
    print(f"Test PR-AUC:    {selected['pr_auc']:.4f}")
    """),

    md("""
    ## 4. Model interpretation

    The selected Linear SVM is a linear text classifier. Its learned
    coefficients indicate which TF-IDF terms are associated with each
    predicted class.

    Positive coefficients are associated with positive predictions;
    negative coefficients are associated with negative predictions.
    These are model associations, not proof of causation.
    """),

    code("""
    positive_features = pd.read_csv(
        METRICS_DIR / "sentiment_top_positive_features.csv"
    )
    negative_features = pd.read_csv(
        METRICS_DIR / "sentiment_top_negative_features.csv"
    )

    print("Top positive features")
    display(positive_features.head(20))

    print("Top negative features")
    display(negative_features.head(20))
    """),

    code("""
    figure_path = FIGURES_DIR / "sentiment_feature_importance.png"

    if figure_path.exists():
        display(Image(filename=str(figure_path)))
    else:
        print("Feature importance figure not found:", figure_path)
    """),

    md("""
    ## 5. Error analysis

    The final test set contains 6,758 reviews. The saved error-analysis
    output identifies cases where model predictions disagree with the
    rating-derived labels.

    - False positive: actual negative, predicted positive.
    - False negative: actual positive, predicted negative.

    These cases help identify ambiguity, mixed opinions, context, and
    possible disagreement between review wording and star ratings.
    """),

    code("""
    errors = pd.read_csv(METRICS_DIR / "sentiment_misclassified_reviews.csv")

    print("Misclassified reviews:", len(errors))
    print("\\nActual versus predicted labels:")
    display(pd.crosstab(errors["actual_label"], errors["predicted_label"]))

    print("\\nFalse positive examples:")
    display(errors[errors["predicted"] == 1][
        ["review", "actual_label", "predicted_label"]
    ].head(5))

    print("\\nFalse negative examples:")
    display(errors[errors["predicted"] == 0][
        ["review", "actual_label", "predicted_label"]
    ].head(5))
    """),

    md("""
    ## 6. Business interpretation

    Potential applications include:

    - Summarizing positive and negative customer feedback.
    - Identifying recurring dissatisfaction themes.
    - Supporting product and customer-experience analysis.
    - Prioritizing reviews for further manual investigation.

    The model should be treated as a review-triage aid, not as a substitute
    for reading customer feedback or understanding the full context.
    """),

    md("""
    ## 7. Limitations

    1. The collected 50,000 records are the first records in the source file,
       not a random sample of all Electronics reviews.
    2. Sentiment labels are derived from star ratings, not human text
       annotation.
    3. Neutral three-star reviews were excluded.
    4. The dataset is imbalanced toward positive reviews.
    5. Exact duplicate review texts were removed, but near-duplicates may
       remain.
    6. The test split is drawn from the deduplicated collected sample.
       Results do not establish performance on all Amazon reviews or other
       product categories.
    7. High test scores do not eliminate the need for external validation.
    """),

    md("""
    ## 8. Conclusion

    Linear SVM was selected using validation F1 and achieved a final test
    F1 of approximately 0.9787 on the held-out test split.

    The model demonstrates strong classification performance on this
    collected dataset. Its limitations—especially rating-derived labels,
    sample selection, class imbalance, and ambiguous reviews—must be
    considered before applying it to new review populations.
    """),
]

notebook = nbf.v4.new_notebook()
notebook.cells = cells
notebook.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.10"},
}

NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
output_path = NOTEBOOKS_DIR / "09_customer_review_sentiment_analysis.ipynb"
nbf.write(notebook, output_path)

print("Notebook created:", output_path)
print("Total cells:", len(notebook.cells))
