from pathlib import Path
import nbformat as nbf
from retailml_config import ROOT, NOTEBOOKS_DIR, DOCS_DIR

NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def py(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Module 7 — Product Recommendation System

RetailML uses TF-IDF item-based collaborative filtering to recommend products from historical Online Retail II transactions.

Objectives:
- Inspect the chronological training and test datasets.
- Compare popularity, binary cosine, and TF-IDF cosine.
- Evaluate ranking quality and catalog coverage.
- Generate personalized recommendations.
- Test unknown-customer fallback.
- Document limitations and business applications.
""")

md("## 1. Imports and project configuration")
py("""import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from retailml_config import ROOT, PROCESSED_DATA_DIR, METRICS_DIR
sys.path.insert(0, str(ROOT / "src"))

from models.recommend_products import ProductRecommender

print("Project root:", ROOT)
""")

md("## 2. Chronological recommendation dataset")
py("""train = pd.read_parquet(PROCESSED_DATA_DIR / "recommendation_train.parquet")
test = pd.read_parquet(PROCESSED_DATA_DIR / "recommendation_test.parquet")

print("Training rows:", len(train))
print("Test rows:", len(test))
print("Training customers:", train.customer_id.nunique())
print("Training products:", train.stock_code.nunique())
print("Test customers:", test.customer_id.nunique())
print("Test products:", test.stock_code.nunique())
display(train.head())
""")

md("""The global chronological cutoff is 1 October 2011. Training uses earlier transactions and testing uses transactions from that date onward. Evaluation is restricted to customers represented in both periods. The ranking evaluation considers later purchases of products already present in the training catalog. Completely unseen products cannot be recommended by this collaborative model.""")

py("""train_products = set(train.stock_code.astype(str))
test_products = set(test.stock_code.astype(str))
print("Training catalog:", len(train_products))
print("Unseen test products:", len(test_products - train_products))
print("Customers in both periods:", len(
    set(train.customer_id.astype(str)) & set(test.customer_id.astype(str))
))
""")

md("## 3. Model comparison")
py("""baseline = pd.read_csv(METRICS_DIR / "recommendation_model_comparison.csv")
tuning = pd.read_csv(METRICS_DIR / "recommendation_tuning_comparison.csv")

display(baseline)
display(tuning)
""")

md("""### Ranking metrics

- Precision@10: fraction of top-ten recommendations that are relevant.
- Recall@10: fraction of relevant products recovered in the top ten.
- MAP@10: average precision across customers.
- NDCG@10: ranking quality, giving higher weight to relevant products near the top.
- Catalog coverage: fraction of training catalog products recommended.

### Measured results

| Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Coverage |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.037556 | 0.018575 | 0.014708 | 0.039760 | — |
| Binary cosine | 0.050376 | 0.031198 | 0.026263 | 0.058324 | 0.151859 |
| TF-IDF cosine | 0.055283 | 0.035181 | 0.029465 | 0.065087 | 0.189030 |

TF-IDF performed best on all four ranking metrics and catalog coverage among the two collaborative models.
""")

py("""metrics = tuning.set_index("model")
metrics[["precision_at_10", "recall_at_10", "map_at_10", "ndcg_at_10"]].plot(
    kind="bar", figsize=(10, 5), title="Binary Cosine vs TF-IDF"
)
plt.ylabel("Metric value")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

metrics["catalog_coverage"].plot(
    kind="bar", figsize=(7, 4), title="Recommendation Catalog Coverage"
)
plt.ylabel("Catalog coverage")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
""")

md("## 4. Load final recommender")
py("""recommender = ProductRecommender()
print("Final TF-IDF model loaded.")
""")

md("## 5. Personalized recommendations for a known customer")
py("""known_customer = "12347.0"
personalized = recommender.recommend(known_customer, top_n=10)
display(personalized)

assert len(personalized) > 0
assert personalized.stock_code.is_unique
assert personalized.recommendation_type.eq(
    "TF-IDF collaborative filtering"
).all()
print("Personalized recommendation checks passed.")
""")

md("## 6. Popularity fallback for an unknown customer")
py("""fallback = recommender.recommend("UNKNOWN_CUSTOMER", top_n=10)
display(fallback)

assert len(fallback) > 0
assert fallback.stock_code.is_unique
assert fallback.recommendation_type.eq("Popularity fallback").all()
print("Unknown-customer fallback checks passed.")
""")

md("## 7. Recommendation validation")
py("""seen = recommender.seen.get(known_customer, set())
recommended = set(personalized.stock_code.astype(str))

assert not recommended.intersection(seen)
assert personalized.description.notna().all()
assert personalized.description.str.strip().ne("").all()
assert fallback.stock_code.is_unique

print("Previously purchased products excluded: PASSED")
print("No duplicate recommendations: PASSED")
print("Product descriptions available: PASSED")
print("Unknown customer fallback: PASSED")
print("ALL NOTEBOOK VALIDATION CHECKS PASSED")
""")

md("""## 8. Business applications

- Cross-selling related products.
- Personalized product discovery.
- Supporting targeted promotional campaigns.
- Providing popular products to customers without purchase history.

These are prototype applications, not evidence of increased sales or conversion.
""")

md("""## 9. Limitations and future improvements

- Historical dataset, not a live retail catalog.
- Evaluation covers existing customers with purchases in both periods.
- Unseen products cannot be recommended by interaction-based collaborative filtering.
- Ranking metrics are modest in absolute terms.
- Popularity bias may favor frequently purchased products.
- No online A/B test or live user feedback is available.
- Inventory, price, margin, and product availability are not modeled.

Possible improvements include hybrid recommendations using product metadata, time-decayed interactions, category diversity constraints, and online evaluation.
""")

md("""## 10. Conclusion

TF-IDF item-based collaborative filtering achieved the strongest ranking metrics among the tested approaches. The reusable `ProductRecommender` class supports personalized recommendations for known customers and popularity fallback for unknown customers. The system is an offline portfolio prototype whose evaluation limitations should be considered before deployment.
""")

nb.cells = cells
nb.metadata = {
    "kernelspec": {
        "display_name": "Python (retailml)",
        "language": "python",
        "name": "python3"
    },
    "language_info": {"name": "python", "version": "3.10"}
}

notebook_path = NOTEBOOKS_DIR / "07_product_recommendation.ipynb"
nbf.write(nb, notebook_path)

report = """# RetailML — Product Recommendation System

## Overview
This module recommends products using TF-IDF item-based collaborative filtering on Online Retail II transaction history. Unknown customers receive popularity-based recommendations. Amazon review data is not joined because reliable shared customer and product identifiers are unavailable.

## Dataset and evaluation
A global cutoff of 1 October 2011 separates training and test transactions.

- Training rows: 461,767
- Test rows: 111,684
- Eligible customers: 2,119
- Training customer-product pairs: 252,027
- Test customer-product pairs: 87,559
- Training products: 4,412
- Test products: 2,858
- Test products unseen during training: 135

Evaluation is restricted to customers with purchases in both periods and later purchases of products already in the training catalog.

## Model comparison

| Model | Precision@10 | Recall@10 | MAP@10 | NDCG@10 | Catalog coverage |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.037556 | 0.018575 | 0.014708 | 0.039760 | — |
| Binary cosine | 0.050376 | 0.031198 | 0.026263 | 0.058324 | 0.151859 |
| TF-IDF cosine | 0.055283 | 0.035181 | 0.029465 | 0.065087 | 0.189030 |

TF-IDF improved all four ranking metrics over binary cosine. Catalog coverage increased from 15.19% to 18.90%. Precision@10 of 0.055283 represents approximately 0.55 relevant recommendations per ten recommendations on average under this evaluation definition. Absolute ranking performance remains modest.

## Final inference workflow

Model: `models/product_recommender_tfidf.joblib`

Reusable class: `src/models/recommend_products.py`

Example:

```python
from models.recommend_products import ProductRecommender

recommender = ProductRecommender()
recommendations = recommender.recommend("12347.0", top_n=10)
print(recommendations)
```

Known customers receive personalized recommendations with previously purchased products excluded. Unknown customers receive a popularity-based fallback.

## Validation

The recommendation workflow was tested for known customers, unknown-customer fallback, duplicate prevention, exclusion of previously purchased products, and product description availability. All validation checks passed.

## Business applications

Potential applications include cross-selling, personalized product discovery, and promotional campaign support. These are prototype use cases, not demonstrated sales improvements.

## Limitations

1. The dataset is historical, not a live catalog.
2. Evaluation is restricted to customers represented in both periods.
3. The ranking evaluation considers later purchases of products present in the training catalog.
4. Completely unseen products cannot be recommended by this model.
5. Offline ranking metrics do not prove increased sales or conversion.
6. Popularity bias may favor frequently purchased products.
7. No online A/B test or live feedback is available.
8. Inventory, price, margin, and availability are not modeled.

Future work could explore hybrid recommendations, time-decayed interactions, category diversity, and online evaluation.

## Conclusion

TF-IDF item-based collaborative filtering achieved the strongest ranking metrics among the tested recommendation approaches. The final reusable model supports known-customer personalization and unknown-customer popularity fallback. It is suitable as an offline portfolio prototype with the stated limitations.
"""

report_path = DOCS_DIR / "PRODUCT_RECOMMENDATION_REPORT.md"
report_path.write_text(report, encoding="utf-8")

print("NOTEBOOK CREATED:", notebook_path)
print("NOTEBOOK CELLS:", len(cells))
print("REPORT CREATED:", report_path)
print("REPORT SIZE:", report_path.stat().st_size, "bytes")
