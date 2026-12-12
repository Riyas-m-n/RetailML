from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

IMPORTANCE_PATH = ROOT / "reports" / "metrics" / "churn_feature_importance.csv"
CONFIG_PATH = ROOT / "configs" / "churn_threshold.json"

FIGURE_PATH = ROOT / "reports" / "figures" / "churn_feature_importance.png"
REPORT_PATH = ROOT / "docs" / "CHURN_MODEL_REPORT.md"


importance = pd.read_csv(IMPORTANCE_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

threshold = config["threshold"]

FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)


# Create chart
plot_data = importance.sort_values("importance_mean", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(
    plot_data["feature"],
    plot_data["importance_mean"],
    xerr=plot_data["importance_std"],
    capsize=3
)

plt.title("Customer Inactivity Prediction - Feature Importance")
plt.xlabel("Decrease in Average Precision After Feature Shuffling")
plt.ylabel("Features")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight")
plt.close()


# Generate Markdown table without tabulate
importance_table = [
    "| Feature | Mean importance | Standard deviation |",
    "|---|---:|---:|"
]

for _, row in importance.iterrows():
    importance_table.append(
        f"| {row['feature']} | {row['importance_mean']:.5f} | "
        f"{row['importance_std']:.5f} |"
    )

importance_table = "\n".join(importance_table)


report = f"""# Customer Retention and Inactivity Prediction Report

## 1. Project objective

This module develops a machine learning model to identify customers who may
become inactive based on historical purchasing behaviour.

## 2. Dataset and target definition

- Source: UCI Online Retail II
- Observation cutoff: 1 October 2011
- Prediction window: 1 October 2011 to 1 December 2011
- Customer records: 5,422
- Training records: 4,337
- Test records: 1,085

Target definition:

- `churn = 1`: No qualifying purchase during the two-month prediction window.
- `churn = 0`: At least one qualifying purchase during that window.

This represents a two-month inactivity proxy, not confirmed permanent churn.

## 3. Model development

Models evaluated:

- Dummy Classifier
- Logistic Regression
- Random Forest
- XGBoost

Random Forest was selected for threshold tuning.

Customer ID was excluded from predictive features. Missing values were
handled within the model pipeline.

The final classification threshold is **{threshold:.4f}**, selected using
validation F1 score.

## 4. Test-set performance

| Metric | Result |
|---|---:|
| Accuracy | 70.88% |
| Precision (inactive class) | 70.29% |
| Recall (inactive class) | 93.44% |
| F1 score (inactive class) | 80.23% |
| ROC-AUC | 0.7795 |
| PR-AUC | 0.8457 |

### Confusion matrix

| Actual / Predicted | Retained (0) | Inactive (1) |
|---|---:|---:|
| Retained (0) | 128 | 271 |
| Inactive (1) | 45 | 641 |

The selected threshold prioritizes identifying inactive customers.
It detects 641 of 686 inactive customers, but also incorrectly flags
271 retained customers.

## 5. Feature importance

Permutation importance was calculated using average precision on the
held-out test set, with 10 repetitions.

{importance_table}

![Customer inactivity feature importance](../reports/figures/churn_feature_importance.png)

### Key finding

Recency is the strongest individual predictive feature, with importance
of approximately 0.1067. The next highest feature, unique products,
has importance of approximately 0.0162.

This suggests that time since the last purchase is particularly informative
for predicting two-month inactivity in this dataset.

Permutation importance measures predictive contribution under this
evaluation setup. It does not establish causation, and correlated features
may share predictive information.

## 6. Business recommendations

1. Prioritize customers with high recency values for re-engagement analysis.
2. Use product diversity to support personalized recommendations.
3. Combine predicted inactivity with historical monetary value to prioritize
   retention resources.
4. Monitor false positives to avoid unnecessary customer contact.
5. Evaluate campaign outcomes before claiming that interventions reduce churn.

## 7. Limitations

- Only one historical observation cutoff and prediction window were used.
- Two-month inactivity is a proxy, not confirmed permanent churn.
- A single temporal snapshot does not establish performance across seasons.
- The threshold reflects validation F1 optimization, not a measured business
  cost function.
- Historical patterns may not represent current retail behaviour.
- Model explanations indicate predictive associations, not causality.

## 8. Future improvements

- Evaluate multiple historical observation and prediction windows.
- Perform time-based backtesting.
- Compare thresholds using business costs.
- Add SHAP explainability.
- Monitor prediction quality and data drift.

## 9. Conclusion

The Random Forest model achieved an F1 score of approximately 0.80 for
the inactivity class on the held-out test set, with recall of approximately
93.4% at the selected threshold.

Recency emerged as the dominant predictive feature.

The results demonstrate a customer inactivity prediction prototype.
Further temporal validation and business testing are required before
production use.
"""

REPORT_PATH.write_text(report, encoding="utf-8")

print("Churn report generated successfully.")
print(f"Report: {REPORT_PATH}")
print(f"Chart: {FIGURE_PATH}")
print(f"Threshold: {threshold:.4f}")
print(f"Features documented: {len(importance)}")
print("\nTop three features:")
print(importance.head(3).to_string(index=False))
