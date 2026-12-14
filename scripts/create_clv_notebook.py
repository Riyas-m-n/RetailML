from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []

def markdown(source):
    cells.append(nbf.v4.new_markdown_cell(source))

def code(source):
    cells.append(nbf.v4.new_code_cell(source))

markdown("""# Module 6 — 90-Day Customer Value Prediction

## RetailML: Retail Intelligence & Predictive Analytics Platform

**Objective:** Estimate expected customer revenue over a future 90-day period using historical purchasing behaviour.

This module implements a two-stage machine learning approach:

1. Random Forest estimates the probability of a future purchase.
2. XGBoost estimates revenue conditional on a positive purchase.
3. Expected revenue combines both predictions.

This is a short-term customer revenue prediction proxy, not actual lifetime value or profit prediction.
""")

markdown("""## 1. Imports and project paths

Load the prepared dataset, final model outputs, evaluation metrics and feature importance artifacts.
""")

code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / "data").exists():
    ROOT = ROOT.parent

DATA = ROOT / "data/processed"
METRICS = ROOT / "reports/metrics"
FIGURES = ROOT / "reports/figures"

print("Project root:", ROOT)
""")

markdown("""## 2. Target definition and observation design

- Observation cutoff: 1 August 2011.
- Historical features: purchases before 1 August 2011.
- Prediction window: 1 August 2011 to 29 October 2011, inclusive.
- Target: positive merchandise revenue during the 90-day prediction window.
- Customers without historical qualifying purchases are excluded.

The target is future revenue, not profit or permanent customer lifetime value.
""")

code("""clv = pd.read_parquet(DATA / "clv_dataset.parquet")
train = pd.read_parquet(DATA / "clv_train.parquet")
test = pd.read_parquet(DATA / "clv_test.parquet")

print("Customers:", len(clv))
print("Features and target:", clv.shape[1])
print("Training customers:", len(train))
print("Test customers:", len(test))
print("Customer overlap:", len(set(train.customer_id) & set(test.customer_id)))

display(clv.head())
""")

markdown("""## 3. Target distribution

The target contains many zero-revenue customers and a highly skewed positive-revenue distribution.
""")

code("""target_summary = clv["future_90d_revenue"].describe()
display(target_summary.to_frame("future_90d_revenue"))

target_counts = clv["future_90d_revenue"].gt(0).value_counts()
display(target_counts.rename(index={False: "Zero revenue", True: "Positive revenue"}).to_frame("customers"))

plt.figure(figsize=(8, 5))
plt.hist(clv["future_90d_revenue"], bins=50)
plt.xlabel("Future 90-day revenue")
plt.ylabel("Customers")
plt.title("Future Revenue Distribution")
plt.tight_layout()
plt.show()
""")

markdown("""## 4. Train/test split

A stratified customer-level 80/20 split was used with random state 42.

The test set contains 1,026 customers and was kept separate from model selection and training.
""")

code("""for name, frame in [("Training", train), ("Testing", test)]:
    print(f"\\n{name} target distribution")
    print(frame["purchased_future"].value_counts())
    print((frame["purchased_future"].value_counts(normalize=True) * 100).round(2))

assert len(set(train.customer_id) & set(test.customer_id)) == 0
assert len(train) + len(test) == len(clv)
print("\\nSplit validation passed.")
""")

markdown("""## 5. Two-stage modelling architecture

### Stage 1 — Purchase classification
Random Forest estimates the probability that a customer makes a qualifying purchase during the target period.

### Stage 2 — Conditional revenue regression
XGBoost estimates revenue for customers with positive future revenue. The target is log-transformed during training and transformed back for predictions.

### Expected revenue
Expected revenue is calculated by multiplying purchase probability by predicted conditional revenue.

The final pipeline is evaluated on all test customers, including those with zero actual future revenue.
""")

markdown("""## 6. Purchase classification performance

Final test-set classification metrics:
- ROC-AUC: 0.8074
- PR-AUC: 0.7394
""")

code("""from sklearn.metrics import roc_auc_score, average_precision_score

predictions = pd.read_csv(METRICS / "clv_final_test_predictions.csv")

y_true = predictions["actual_purchase"]
probabilities = predictions["purchase_probability"]

print("ROC-AUC:", round(roc_auc_score(y_true, probabilities), 4))
print("PR-AUC:", round(average_precision_score(y_true, probabilities), 4))
""")

markdown("""## 7. Final expected-revenue evaluation

The final selected combination is Random Forest purchase classification and XGBoost conditional revenue regression.

The untouched test-set results are compared against a zero-revenue baseline.
""")

code("""comparison = pd.read_csv(METRICS / "clv_final_test_comparison.csv")
display(comparison.round(4))
""")

markdown("""### Aggregate revenue comparison

Actual test revenue was 410,372.40. Predicted expected revenue was 413,663.05.

The aggregate prediction is close to the observed total, but this does not imply that individual customer predictions are equally accurate.
""")

code("""actual_total = predictions["future_90d_revenue"].sum()
predicted_total = predictions["predicted_expected_revenue"].sum()

print("Actual test revenue:", round(actual_total, 2))
print("Predicted test revenue:", round(predicted_total, 2))
print("Actual positive-revenue customers:", int((predictions["future_90d_revenue"] > 0).sum()))
print("Test customers:", len(predictions))
print("Aggregate percentage difference:", round((predicted_total / actual_total - 1) * 100, 2), "%")
""")

markdown("""## 8. Customer-level error analysis

The overall WAPE is 83.83%. This indicates substantial customer-level prediction errors despite the close aggregate revenue estimate.
""")

code("""predictions["error"] = (
    predictions["predicted_expected_revenue"]
    - predictions["future_90d_revenue"]
)
predictions["absolute_error"] = predictions["error"].abs()

display(
    predictions[
        ["future_90d_revenue", "predicted_expected_revenue", "error", "absolute_error"]
    ].describe().round(2)
)
""")

markdown("""### Zero-revenue versus positive-revenue customers

The model predicts positive expected revenue for some customers who ultimately make no purchase. This is a natural consequence of probabilistic expected-value estimation.
""")

code("""predictions["actual_group"] = np.where(
    predictions["future_90d_revenue"] > 0,
    "Positive revenue",
    "Zero revenue"
)

group_summary = predictions.groupby("actual_group").agg(
    customers=("customer_id", "count"),
    actual_revenue=("future_90d_revenue", "sum"),
    predicted_revenue=("predicted_expected_revenue", "sum"),
    mean_absolute_error=("absolute_error", "mean"),
    mean_prediction=("predicted_expected_revenue", "mean")
).round(2)

display(group_summary)
""")

markdown("""### Largest individual prediction errors

Large customer spending spikes remain difficult to estimate accurately.
""")

code("""display(
    predictions.nlargest(10, "absolute_error")[
        [
            "customer_id",
            "future_90d_revenue",
            "predicted_expected_revenue",
            "error"
        ]
    ].round(2)
)
""")

markdown("""## 9. Feature importance

Feature importance describes how the fitted models use available features. It does not establish causal relationships.
""")

code("""importance = pd.read_csv(METRICS / "clv_final_feature_importance.csv")
display(importance.sort_values(
    "revenue_regressor_importance", ascending=False
).round(4))
""")

markdown("""### Revenue regressor feature importance

Historical monetary value and total quantity are the leading features.
""")

code("""display(Image(filename=str(FIGURES / "clv_revenue_feature_importance.png")))
""")

markdown("""### Purchase classifier feature importance

Recency is the strongest feature in the purchase classifier.
""")

code("""display(Image(filename=str(FIGURES / "clv_purchase_feature_importance.png")))
""")

markdown("""## 10. Visual evaluation
""")

code("""display(Image(filename=str(FIGURES / "clv_actual_vs_predicted.png")))
display(Image(filename=str(FIGURES / "clv_prediction_error_distribution.png")))
""")

markdown("""## 11. Business interpretation

Potential applications:
- Prioritising customers for retention campaigns.
- Identifying customers with potentially higher future revenue.
- Supporting customer segmentation and campaign planning.
- Providing an additional signal for customer relationship management.

Predicted values are estimates, not guaranteed future revenue.
""")

markdown("""## 12. Limitations

1. The dataset covers a limited historical period.
2. Revenue is highly skewed, with large customer-level spending spikes.
3. Individual prediction errors remain substantial.
4. The random customer split evaluates unseen customers from the same historical period, not a later calendar period.
5. No profit margin, acquisition cost or marketing expenditure data is available.
6. The model estimates short-term revenue, not actual lifetime value.
7. Feature importance does not establish causation.

This is a portfolio prototype and has not been validated for production financial decisions.
""")

markdown("""## 13. Final conclusion

The two-stage Random Forest + XGBoost model outperformed the zero-revenue baseline on the untouched test set.

**Final test results:**
- MAE: 335.31
- RMSE: 1,310.90
- WAPE: 83.83%
- R²: 0.5113
- Purchase ROC-AUC: 0.8074
- Purchase PR-AUC: 0.7394

The model produced a close aggregate revenue estimate, but individual customer predictions remain uncertain. The results demonstrate a complete customer revenue modelling workflow, including target construction, classification, conditional regression, expected-value estimation, evaluation and error analysis.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.10"
    }
}

output = NOTEBOOK_DIR / "06_customer_value_prediction.ipynb"
nbf.write(nb, output)

print("Notebook created:", output)
print("Total cells:", len(cells))
