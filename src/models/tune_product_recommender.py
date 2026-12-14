from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfTransformer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "metrics"
MODELS = ROOT / "models"

train = pd.read_parquet(DATA / "recommendation_train.parquet")
test = pd.read_parquet(DATA / "recommendation_test.parquet")

customers = sorted(train["customer_id"].astype(str).unique())
products = sorted(train["stock_code"].astype(str).unique())

customer_to_idx = {v: i for i, v in enumerate(customers)}
product_to_idx = {v: i for i, v in enumerate(products)}

train["customer_id"] = train["customer_id"].astype(str)
train["stock_code"] = train["stock_code"].astype(str)
test["customer_id"] = test["customer_id"].astype(str)
test["stock_code"] = test["stock_code"].astype(str)

train["customer_idx"] = train["customer_id"].map(customer_to_idx)
train["product_idx"] = train["stock_code"].map(product_to_idx)

matrix = csr_matrix(
    (
        np.ones(len(train), dtype=np.float32),
        (train["customer_idx"], train["product_idx"])
    ),
    shape=(len(customers), len(products))
)
matrix.data[:] = 1.0

train_seen = {
    customer: set(group["stock_code"])
    for customer, group in train.groupby("customer_id")
}

ground_truth = {}
for customer, group in test.groupby("customer_id"):
    relevant = set(group["stock_code"]) - train_seen.get(customer, set())
    relevant &= set(products)
    if relevant:
        ground_truth[customer] = relevant

def evaluate_similarity(similarity, name):
    rows = []
    all_recommendations = []

    for customer, relevant in ground_truth.items():
        user_idx = customer_to_idx[customer]
        scores = (matrix[user_idx] @ similarity).toarray().ravel()

        scores[matrix[user_idx].indices] = -np.inf
        ranked = np.argsort(-scores, kind="stable")[:10]
        recs = [products[i] for i in ranked if np.isfinite(scores[i])]

        hits = np.array([int(p in relevant) for p in recs])
        precision = hits.sum() / 10
        recall = hits.sum() / len(relevant)

        ap = 0.0
        hit_count = 0
        dcg = 0.0

        for rank, hit in enumerate(hits, start=1):
            if hit:
                hit_count += 1
                ap += hit_count / rank
                dcg += 1 / np.log2(rank + 1)

        ap /= min(len(relevant), 10)
        idcg = sum(
            1 / np.log2(rank + 1)
            for rank in range(1, min(len(relevant), 10) + 1)
        )
        ndcg = dcg / idcg if idcg else 0

        rows.append((precision, recall, ap, ndcg))
        all_recommendations.extend(recs)

    values = np.array(rows)

    return {
        "model": name,
        "customers_evaluated": len(rows),
        "precision_at_10": values[:, 0].mean(),
        "recall_at_10": values[:, 1].mean(),
        "map_at_10": values[:, 2].mean(),
        "ndcg_at_10": values[:, 3].mean(),
        "catalog_coverage": len(set(all_recommendations)) / len(products)
    }

# Model 1: Standard binary cosine.
standard_similarity = cosine_similarity(
    matrix.T, dense_output=False
).tocsr()

# Model 2: TF-IDF weighted cosine.
tfidf_matrix = TfidfTransformer(
    norm="l2",
    use_idf=True,
    smooth_idf=True,
    sublinear_tf=False
).fit_transform(matrix)

tfidf_similarity = cosine_similarity(
    tfidf_matrix.T, dense_output=False
).tocsr()

results = [
    evaluate_similarity(standard_similarity, "Binary_Cosine"),
    evaluate_similarity(tfidf_similarity, "TFIDF_Cosine")
]

comparison = pd.DataFrame(results)
REPORTS.mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    REPORTS / "recommendation_tuning_comparison.csv",
    index=False
)

print("RECOMMENDATION MODEL TUNING")
print(comparison.to_string(index=False))
print("\nSaved: reports/metrics/recommendation_tuning_comparison.csv")