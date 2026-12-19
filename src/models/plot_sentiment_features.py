
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from retailml_config import METRICS_DIR, FIGURES_DIR


def main():
    positive_path = METRICS_DIR / "sentiment_top_positive_features.csv"
    negative_path = METRICS_DIR / "sentiment_top_negative_features.csv"

    positive = pd.read_csv(positive_path).head(20)
    negative = pd.read_csv(negative_path).head(20)

    combined = pd.concat([negative, positive]).sort_values("coefficient")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 10))

    plt.barh(
        combined["word_or_phrase"],
        combined["coefficient"],
    )

    plt.axvline(0, linewidth=0.8)
    plt.title("Most Influential TF-IDF Features — Linear SVM")
    plt.xlabel("SVM coefficient")
    plt.ylabel("Word / Phrase")
    plt.tight_layout()

    output = FIGURES_DIR / "sentiment_feature_importance.png"
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved visualization:", output)


if __name__ == "__main__":
    main()
