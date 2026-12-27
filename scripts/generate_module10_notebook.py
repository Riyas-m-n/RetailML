import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "10_deep_learning_sentiment.ipynb"

def markdown(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True)
    }

def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True)
    }

cells = [
    markdown("""# Module 10: Deep Learning for Customer Review Sentiment Analysis

This notebook reviews the Bidirectional LSTM experiment and compares it with the TF-IDF Linear SVM baseline from Module 9.

**This is a results and analysis notebook. It does not retrain the model or require PyTorch.**
"""),
    markdown("""## 1. Load saved experiment artifacts

The notebook reads the saved training metadata, training history, test metrics, confusion matrix, and predictions.
"""),
    code("""import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path.cwd()

metrics = json.loads(
    (ROOT / "reports/metrics/bilstm_test_metrics.json").read_text(encoding="utf-8")
)

training = json.loads(
    (ROOT / "models/bilstm_sentiment/training_metadata.json").read_text(encoding="utf-8")
)

sequence = json.loads(
    (ROOT / "models/bilstm_sentiment/sequence_metadata.json").read_text(encoding="utf-8")
)

history = pd.read_csv(ROOT / "reports/metrics/bilstm_training_history.csv")
confusion = pd.read_csv(ROOT / "reports/metrics/bilstm_confusion_matrix.csv")
predictions = pd.read_csv(ROOT / "reports/metrics/bilstm_test_predictions.csv")

print("Artifacts loaded successfully.")
print("Test samples:", metrics["test_samples"])
"""),
    markdown("## 2. Dataset and sequence preparation"),
    code("""display(pd.Series(sequence, name="Value").to_frame())
"""),
    markdown("## 3. Model architecture and training configuration"),
    code("""display(pd.Series(training, name="Value").to_frame())
"""),
    markdown("## 4. Training history"),
    code("""display(history)

plt.figure(figsize=(9, 4))
plt.plot(history["epoch"], history["train_loss"], label="Training loss")
plt.plot(history["epoch"], history["validation_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("BiLSTM Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 4))
plt.plot(history["epoch"], history["validation_f1"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Validation F1")
plt.title("Validation F1 Across Epochs")
plt.tight_layout()
plt.show()
"""),
    markdown("## 5. Final BiLSTM test results"),
    code("""display(pd.Series(metrics, name="Score").to_frame())
"""),
    markdown("## 6. Confusion matrix"),
    code("""display(confusion)
print("Total test predictions:", len(predictions))
print("Confusion matrix total:", confusion.select_dtypes(include="number").to_numpy().sum())
"""),
    markdown("## 7. Prediction examples"),
    code("""display(predictions.head(10))
"""),
    markdown("""## 8. Comparison with the Module 9 Linear SVM

Both models were evaluated on the same 6,758-review test split. The SVM uses its standard decision rule; the BiLSTM uses a probability threshold of 0.5.
"""),
    code("""comparison = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
    "Linear SVM": [0.9633, 0.9782, 0.9792, 0.9787, 0.9851, 0.9971],
    "BiLSTM": [
        metrics["test_accuracy"],
        metrics["test_precision"],
        metrics["test_recall"],
        metrics["test_f1"],
        metrics["test_roc_auc"],
        metrics["test_pr_auc"],
    ],
})

display(comparison)

comparison.set_index("Metric").plot(kind="bar", figsize=(10, 5))
plt.title("Linear SVM vs BiLSTM Test Performance")
plt.ylabel("Score")
plt.ylim(0.90, 1.01)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
"""),
    markdown("""## 9. Findings and conclusion

- The Linear SVM outperformed the BiLSTM across all six reported test metrics.
- The BiLSTM achieved a test F1-score of approximately 0.9705.
- The Linear SVM achieved a test F1-score of approximately 0.9787.
- The BiLSTM showed strong positive-class performance but comparatively weaker negative-class performance.
- Greater model complexity did not improve performance on this dataset.

**Conclusion:** Retain both experiments, with TF-IDF Linear SVM as the preferred sentiment classifier based on the current test results.

## 10. Limitations

- Labels were derived from star ratings rather than manual annotation.
- Neutral three-star reviews were excluded.
- The source sample consists of the first 50,000 records, not a random sample of the full dataset.
- The dataset is imbalanced toward positive reviews.
- BiLSTM classification used a fixed threshold of 0.5.
- Results may not generalize to other datasets or product categories.

See `docs/DEEP_LEARNING_SENTIMENT_REPORT.md` for the detailed experiment report.
""")
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python (retailml)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, indent=2), encoding="utf-8")

print("Notebook created:", OUTPUT)
print("Cells:", len(cells))
