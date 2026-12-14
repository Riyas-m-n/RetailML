from pathlib import Path
import pandas as pd
from joblib import load

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "product_recommender_tfidf.joblib"

bundle = load(MODEL_PATH)

customers = bundle["customers"]
products = bundle["products"]
seen = bundle["seen_products"]
catalog = bundle["product_catalog"]

def recommend(customer_id, top_n=10):
    customer_id = str(customer_id)
    already_seen = seen.get(customer_id, set())

    if customer_id not in bundle["customer_to_idx"]:
        candidates = [p for p in bundle["popular_products"] if p not in already_seen]
        return candidates[:top_n]

    idx = bundle["customer_to_idx"][customer_id]
    scores = (
        bundle["similarity"]
        .getrow(0)
        if False else None
    )

    # Load interaction matrix from training data for scoring.
    return None

train = pd.read_parquet(DATA / "recommendation_train.parquet")
from scipy.sparse import csr_matrix
import numpy as np

train["customer_id"] = train["customer_id"].astype(str)
train["stock_code"] = train["stock_code"].astype(str)

matrix = csr_matrix(
    (
        np.ones(len(train), dtype=np.float32),
        (
            train["customer_id"].map(bundle["customer_to_idx"]),
            train["stock_code"].map(bundle["product_to_idx"])
        )
    ),
    shape=(len(customers), len(products))
)
matrix.data[:] = 1.0

def get_recommendations(customer_id, top_n=10):
    customer_id = str(customer_id)
    already_seen = seen.get(customer_id, set())

    if customer_id not in bundle["customer_to_idx"]:
        candidates = [
            p for p in bundle["popular_products"] if p not in already_seen
        ]
        return candidates[:top_n]

    idx = bundle["customer_to_idx"][customer_id]
    scores = (matrix.getrow(idx) @ bundle["similarity"]).toarray().ravel()
    scores[matrix.getrow(idx).indices] = -np.inf

    ranked = np.argsort(-scores, kind="stable")
    return [
        products[i] for i in ranked
        if np.isfinite(scores[i]) and scores[i] > 0
    ][:top_n]

# Test known customers.
known_customer = customers[0]
known_recs = get_recommendations(known_customer, 10)

assert len(known_recs) > 0
assert len(known_recs) == len(set(known_recs))
assert not set(known_recs).intersection(seen[known_customer])
assert all(p in catalog for p in known_recs)

# Test unknown customer.
unknown_recs = get_recommendations("UNKNOWN_CUSTOMER", 10)

assert len(unknown_recs) > 0
assert len(unknown_recs) == len(set(unknown_recs))

print("KNOWN CUSTOMER:", known_customer)
print("Personalized recommendations:", len(known_recs))
print("Unknown customer fallback:", len(unknown_recs))
print("No previously purchased products: PASSED")
print("No duplicate recommendations: PASSED")
print("Product catalogue validation: PASSED")
print("Unknown customer fallback: PASSED")
print("\nALL RECOMMENDER VALIDATION CHECKS PASSED")