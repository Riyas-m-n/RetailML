from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""# 04 — Customer Segmentation

## RetailML: Retail Intelligence & Predictive Analytics Platform

**Module:** Customer Segmentation  
**Method:** RFM Analysis + K-Means Clustering  
**Dataset:** UCI Online Retail II

### Objectives
- Understand customer purchasing behavior using RFM.
- Examine feature transformations and scaling.
- Evaluate different cluster counts.
- Analyze the final three customer segments.
- Translate customer segments into business recommendations.

This is a historical behavioral segmentation prototype, not a live customer classification system.
"""))

cells.append(nbf.v4.new_code_cell("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

ROOT = Path.cwd()
if ROOT.name.lower() == "notebooks":
    ROOT = ROOT.parent

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "reports" / "metrics"

customers = pd.read_parquet(DATA_DIR / "customer_features.parquet")
scaled = pd.read_parquet(DATA_DIR / "rfm_scaled.parquet")
segments = pd.read_parquet(DATA_DIR / "customer_segments.parquet")
evaluation = pd.read_csv(METRICS_DIR / "clustering_evaluation.csv")
segment_summary = pd.read_csv(METRICS_DIR / "customer_segment_summary.csv")

print("Customer records:", len(customers))
print("Scaled records:", len(scaled))
print("Segmented records:", len(segments))
print("\\nData loaded successfully.")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 1. RFM Analysis

RFM represents:
- **Recency:** Days since the customer's last purchase.
- **Frequency:** Number of distinct invoices.
- **Monetary:** Total recorded merchandise revenue.

These features help distinguish recent, frequent and high-spending customers.
"""))

cells.append(nbf.v4.new_code_cell("""rfm_columns = ["recency_days", "frequency", "total_monetary"]

display(customers[rfm_columns].describe().round(2))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

for ax, column in zip(axes, rfm_columns):
    sns.histplot(customers[column], bins=40, kde=True, ax=ax)
    ax.set_title(column.replace("_", " ").title())

plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. Log Transformation and Scaling

Frequency and monetary values were strongly right-skewed. We applied `log1p` to the RFM variables and then standardized them using `StandardScaler`.

The fitted scaler is saved so that the same transformation can be reused when preparing future customer records.
"""))

cells.append(nbf.v4.new_code_cell("""log_rfm = np.log1p(customers[rfm_columns])

print("Skewness after log transformation:")
display(log_rfm.skew().round(2))

print("\\nScaled feature statistics:")
display(scaled[[
    "recency_scaled",
    "frequency_scaled",
    "monetary_scaled"
]].describe().round(3))

scaler = joblib.load(MODEL_DIR / "rfm_scaler.joblib")
print("\\nSaved scaler loaded successfully.")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. Cluster Evaluation

We evaluated cluster counts from 2 through 10.

Metrics:
- **Inertia:** Within-cluster sum of squared distances; lower values indicate tighter clusters.
- **Silhouette Score:** Higher values indicate better separation.
- **Davies-Bouldin Score:** Lower values indicate better separation.
- **Calinski-Harabasz Score:** Higher values generally indicate more distinct clusters.

The two-cluster solution achieved the strongest statistical scores. We also considered whether additional clusters provide more useful business distinctions.
"""))

cells.append(nbf.v4.new_code_cell("""display(evaluation.round(4))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].plot(evaluation["clusters"], evaluation["inertia"], marker="o")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of clusters")
axes[0].set_ylabel("Inertia")

axes[1].plot(
    evaluation["clusters"],
    evaluation["silhouette_score"],
    marker="o"
)
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of clusters")
axes[1].set_ylabel("Silhouette score")

plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. Comparing 2, 3 and 4 Clusters

The three-cluster solution provides a useful balance between statistical separation and business interpretability.

The selected model distinguishes:
1. Inactive / Low-value customers.
2. Regular customers.
3. High-value Active customers.

The labels describe observed historical behavior, not confirmed customer lifecycle status.
"""))

cells.append(nbf.v4.new_code_cell("""comparison = evaluation[evaluation["clusters"].isin([2, 3, 4])]
display(comparison.round(4))

profile_comparison = customers[
    ["customer_id", "recency_days", "frequency", "total_monetary"]
].copy()

profile_comparison["cluster_3"] = segments["cluster"].values

display(
    profile_comparison.groupby("cluster_3").agg(
        customers=("customer_id", "count"),
        avg_recency=("recency_days", "mean"),
        median_recency=("recency_days", "median"),
        avg_frequency=("frequency", "mean"),
        median_frequency=("frequency", "median"),
        avg_monetary=("total_monetary", "mean"),
        median_monetary=("total_monetary", "median")
    ).round(2)
)
"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Final Customer Segments

The saved K-Means model assigns each of the 5,862 identified customers to one of three segments.
"""))

cells.append(nbf.v4.new_code_cell("""display(segment_summary)

plt.figure(figsize=(9, 5))
sns.barplot(
    data=segment_summary,
    x="segment",
    y="customers"
)
plt.title("Customer Count by Segment")
plt.xlabel("Customer segment")
plt.ylabel("Number of customers")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 3, figsize=(16, 5))

metrics = [
    ("avg_recency", "Average Recency (days)"),
    ("avg_frequency", "Average Purchase Frequency"),
    ("avg_monetary", "Average Monetary Value")
]

for ax, (column, title) in zip(axes, metrics):
    sns.barplot(
        data=segment_summary,
        x="segment",
        y=column,
        ax=ax
    )
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=70)

plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 6. Segment Interpretation and Business Recommendations

### Inactive / Low-value
- Largest segment by customer count.
- High average recency and low purchase frequency.
- Consider carefully targeted re-engagement campaigns.
- Investigate whether these customers have permanently stopped purchasing.

### Regular Customers
- Moderate recency and repeat purchase behavior.
- Encourage repeat purchases through relevant recommendations and loyalty incentives.
- Monitor changes in purchase frequency.

### High-value Active
- Most recent and frequent purchasing group.
- Maintain engagement and provide suitable loyalty benefits.
- Monitor their purchasing patterns for signs of declining activity.

These are proposed business actions, not measured campaign outcomes.
"""))

cells.append(nbf.v4.new_markdown_cell("""## 7. Model Validation

We verify that every identified customer has exactly one segment assignment and that the expected model artifacts exist.
"""))

cells.append(nbf.v4.new_code_cell("""assert len(segments) == len(customers)
assert segments["customer_id"].is_unique
assert segments["cluster"].notna().all()
assert segments["segment"].notna().all()
assert segments["cluster"].nunique() == 3

assert (segments["cluster"].value_counts().sort_index().values ==
        segment_summary.sort_values("cluster")["customers"].values).all()

model = joblib.load(MODEL_DIR / "customer_segmentation_model.joblib")

print("Customer count:", len(segments))
print("Unique customer IDs:", segments["customer_id"].nunique())
print("Clusters:", segments["cluster"].nunique())
print("Model:", type(model).__name__)
print("\\nAll segmentation validation checks passed.")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 8. Limitations

- The dataset represents a historical observation period ending in December 2011.
- Missing customer IDs were excluded from customer-level segmentation.
- K-Means is sensitive to feature representation and cluster assumptions.
- Cluster labels are descriptive interpretations rather than verified business lifecycle states.
- The three-cluster model is a portfolio prototype, not a production deployment.
- Monetary values retain the dataset's recorded units; currency has not been independently verified.

## Conclusion

The RetailML customer segmentation module successfully transformed transaction-level data into customer-level RFM features and identified three interpretable behavioral groups using K-Means.

**Result:** 5,862 customers segmented into three groups, with a silhouette score of 0.3492.
"""))

nb.cells = cells
nb.metadata = {
    "kernelspec": {
        "display_name": "Python (RetailML)",
        "language": "python",
        "name": "retailml"
    },
    "language_info": {
        "name": "python"
    }
}

output_path = NOTEBOOK_DIR / "04_customer_segmentation.ipynb"
nbf.write(nb, output_path)

print("Notebook created:", output_path)
print("Total cells:", len(nb.cells))
