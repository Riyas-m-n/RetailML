from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "metrics"
MODELS = ROOT / "models"

train = pd.read_parquet(DATA / "recommendation_train.parquet")
test = pd.read_parquet(DATA / "recommendation_test.parquet")

# Build customer and product index mappings using training data only.
customers = sorted(train["customer_id"].astype(str).unique())
products = sorted(train["stock_code"].astype(str).unique())

customer_to_idx = {v: i for i, v in enumerate(customers)}
product_to_idx = {v: i for i, v in enumerate(products)}

train["customer_idx"] = train["customer_id"].astype(str).map(customer_to_idx)
train["product_idx"] = train["stock_code"].astype(str).map(product_to_idx)

# Binary interaction matrix.
matrix = csr_matrix(
    (
        np.ones(len(train), dtype=np.float32),
        (train["customer_idx"], train["product_idx"])
    ),
    shape=(len(customers), len(products))
)

matrix.data[:] = 1.0

# Test ground truth: only new products not already purchased in training.
test["customer_id"] = test["customer_id"].astype(str)
test["stock_code"] = test["stock_code"].astype(str)

train_seen = {
    customer: set(group["stock_code"].astype(str))
    for customer, group in train.groupby("customer_id")
}

ground_truth = {}
for customer, group in test.groupby("customer_id"):
    seen = train_seen.get(customer, set())
    relevant = set(group["stock_code"]) - seen
    relevant = relevant.intersection(product_to_idx.keys())
    if relevant:
        ground_truth[customer] = relevant

print("CUSTOMERS WITH EVALUABLE NEW PRODUCTS:", len(ground_truth))

# Popularity baseline: number of distinct customers purchasing each product.
popularity = (
    train.groupby("stock_code")["customer_id"]
    .nunique()
    .sort_values(ascending=False)
)

popular_indices = [
    product_to_idx[p]
    for p in popularity.index
    if p in product_to_idx
]

# Item-item cosine similarity.
item_similarity = cosine_similarity(
    matrix.T,
    dense_output=False
).tocsr()

print("Interaction matrix:", matrix.shape)
print("Interaction density:", round(matrix.nnz / (matrix.shape[0] * matrix.shape[1]), 4))
print("Item similarity matrix:", item_similarity.shape)

def recommend_popular(customer, k=10):
    seen = train_seen.get(customer, set())
    result = []
    for idx in popular_indices:
        product = products[idx]
        if product not in seen:
            result.append(product)
        if len(result) == k:
            break
    return result

def recommend_collaborative(customer, k=10):
    if customer not in customer_to_idx:
        return recommend_popular(customer, k)

    user_idx = customer_to_idx[customer]
    scores = (matrix[user_idx] @ item_similarity).toarray().ravel()

    seen_indices = matrix[user_idx].indices
    scores[seen_indices] = -np.inf

    # Stable descending ranking.
    ranked = np.argsort(-scores, kind="stable")
    return [products[i] for i in ranked[:k] if np.isfinite(scores[i])]

def ranking_metrics(recommendations, relevant, k=10):
    recs = recommendations[:k]
    hits = [1 if item in relevant else 0 for item in recs]

    precision = sum(hits) / k
    recall = sum(hits) / len(relevant)

    ap = 0.0
    hit_count = 0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            hit_count += 1
            ap += hit_count / rank
    ap /= min(len(relevant), k)

    dcg = sum(
        hit / np.log2(rank + 1)
        for rank, hit in enumerate(hits, start=1)
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(
        1 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    ndcg = dcg / idcg if idcg else 0.0

    return precision, recall, ap, ndcg

results = []
prediction_rows = []

for model_name, recommender in [
    ("Popularity", recommend_popular),
    ("Item_Collaborative_Filtering", recommend_collaborative)
]:
    metric_values = []

    for customer, relevant in ground_truth.items():
        recommendations = recommender(customer, 10)
        metrics = ranking_metrics(recommendations, relevant, 10)
        metric_values.append(metrics)

        for rank, product in enumerate(recommendations, start=1):
            prediction_rows.append({
                "model": model_name,
                "customer_id": customer,
                "rank": rank,
                "stock_code": product
            })

    metric_array = np.array(metric_values)
    results.append({
        "model": model_name,
        "customers_evaluated": len(metric_values),
        "precision_at_10": metric_array[:, 0].mean(),
        "recall_at_10": metric_array[:, 1].mean(),
        "map_at_10": metric_array[:, 2].mean(),
        "ndcg_at_10": metric_array[:, 3].mean()
    })

metrics = pd.DataFrame(results)
predictions = pd.DataFrame(prediction_rows)

REPORTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

metrics.to_csv(REPORTS / "recommendation_model_comparison.csv", index=False)
predictions.to_csv(REPORTS / "recommendation_top10_predictions.csv", index=False)

# Save the item similarity model and its index mappings.
from joblib import dump

dump({
    "item_similarity": item_similarity,
    "customers": customers,
    "products": products,
    "train_seen": train_seen,
    "popularity_indices": popular_indices
}, MODELS / "item_recommender.joblib")

print("\nMODEL COMPARISON")
print(metrics.to_string(index=False))

print("\nSAVED:")
print("reports/metrics/recommendation_model_comparison.csv")
print("reports/metrics/recommendation_top10_predictions.csv")
print("models/item_recommender.joblib")
print("\nRECOMMENDATION MODEL TRAINING COMPLETED")