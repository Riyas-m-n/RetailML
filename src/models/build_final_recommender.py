from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity
from joblib import dump

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports" / "metrics"

train = pd.read_parquet(DATA / "recommendation_train.parquet")

customers = sorted(train["customer_id"].astype(str).unique())
products = sorted(train["stock_code"].astype(str).unique())

customer_to_idx = {v: i for i, v in enumerate(customers)}
product_to_idx = {v: i for i, v in enumerate(products)}

train["customer_id"] = train["customer_id"].astype(str)
train["stock_code"] = train["stock_code"].astype(str)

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

tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True)
tfidf_matrix = tfidf.fit_transform(matrix)

similarity = cosine_similarity(
    tfidf_matrix.T,
    dense_output=False
).tocsr()

seen = {
    customer: set(group["stock_code"])
    for customer, group in train.groupby("customer_id")
}

popularity = (
    train.groupby("stock_code")["customer_id"]
    .nunique()
    .sort_values(ascending=False)
)

popular_products = popularity.index.tolist()

sales = pd.read_parquet(DATA / "sales.parquet")
sales["stock_code"] = sales["stock_code"].astype(str)

product_catalog = (
    sales.dropna(subset=["description"])
    .groupby("stock_code")["description"]
    .agg(lambda values: values.mode().iloc[0]
         if not values.mode().empty else "Unknown product")
    .to_dict()
)

def recommend(customer_id, top_n=10):
    customer_id = str(customer_id)
    already_seen = seen.get(customer_id, set())

    if customer_id not in customer_to_idx:
        candidates = [
            p for p in popular_products if p not in already_seen
        ]
        return [
            {
                "stock_code": p,
                "description": product_catalog.get(p, "Unknown product"),
                "score": None,
                "recommendation_type": "Popularity fallback"
            }
            for p in candidates[:top_n]
        ]

    idx = customer_to_idx[customer_id]
    scores = (matrix[idx] @ similarity).toarray().ravel()
    scores[matrix[idx].indices] = -np.inf

    ranked = np.argsort(-scores, kind="stable")
    recommendations = []

    for product_idx in ranked:
        if len(recommendations) >= top_n:
            break

        score = scores[product_idx]
        if not np.isfinite(score) or score <= 0:
            continue

        product = products[product_idx]

        recommendations.append({
            "stock_code": product,
            "description": product_catalog.get(product, "Unknown product"),
            "score": round(float(score), 6),
            "recommendation_type": "TF-IDF collaborative filtering"
        })

    return recommendations

bundle = {
    "model_type": "TF-IDF Item-Based Collaborative Filtering",
    "similarity": similarity,
    "customers": customers,
    "products": products,
    "customer_to_idx": customer_to_idx,
    "product_to_idx": product_to_idx,
    "seen_products": seen,
    "popular_products": popular_products,
    "product_catalog": product_catalog
}

MODELS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

dump(bundle, MODELS / "product_recommender_tfidf.joblib")

# Demonstrate recommendations for five customers.
sample_customers = customers[:5]
sample_rows = []

for customer in sample_customers:
    for rank, item in enumerate(recommend(customer, 10), start=1):
        sample_rows.append({
            "customer_id": customer,
            "rank": rank,
            **item
        })

sample_df = pd.DataFrame(sample_rows)
sample_df.to_csv(
    REPORTS / "sample_product_recommendations.csv",
    index=False
)

print("FINAL RECOMMENDER CREATED")
print("Model:", bundle["model_type"])
print("Customers:", len(customers))
print("Products:", len(products))
print("Similarity matrix:", similarity.shape)
print("Similarity non-zero values:", similarity.nnz)
print("Sample customers:", len(sample_customers))
print("Sample recommendations:", len(sample_df))

print("\nSAMPLE PERSONALIZED RECOMMENDATIONS")
print(sample_df.to_string(index=False))

print("\nMODEL SAVED: models/product_recommender_tfidf.joblib")
print("SAMPLES SAVED: reports/metrics/sample_product_recommendations.csv")