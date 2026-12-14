import numpy as np
import pandas as pd
from joblib import load
from scipy.sparse import csr_matrix

from retailml_config import MODELS_DIR, PROCESSED_DATA_DIR


MODEL_PATH = MODELS_DIR / "product_recommender_tfidf.joblib"
TRAIN_PATH = PROCESSED_DATA_DIR / "recommendation_train.parquet"


class ProductRecommender:

    def __init__(self):
        self.bundle = load(MODEL_PATH)

        train = pd.read_parquet(TRAIN_PATH)
        train["customer_id"] = train["customer_id"].astype(str)
        train["stock_code"] = train["stock_code"].astype(str)

        self.customers = self.bundle["customers"]
        self.products = self.bundle["products"]
        self.seen = self.bundle["seen_products"]
        self.catalog = self.bundle["product_catalog"]
        self.similarity = self.bundle["similarity"]
        self.customer_to_idx = self.bundle["customer_to_idx"]
        self.product_to_idx = self.bundle["product_to_idx"]
        self.popular_products = self.bundle["popular_products"]

        rows = train["customer_id"].map(self.customer_to_idx).to_numpy()
        cols = train["stock_code"].map(self.product_to_idx).to_numpy()

        self.interaction_matrix = csr_matrix(
            (
                np.ones(len(train), dtype=np.float32),
                (rows, cols)
            ),
            shape=(len(self.customers), len(self.products))
        )
        self.interaction_matrix.data[:] = 1.0

    def recommend(self, customer_id, top_n=10):

        if top_n <= 0:
            raise ValueError("top_n must be greater than zero.")

        customer_id = str(customer_id)
        already_seen = self.seen.get(customer_id, set())

        if customer_id not in self.customer_to_idx:
            ranked_products = self.popular_products
            recommendation_type = "Popularity fallback"
        else:
            idx = self.customer_to_idx[customer_id]
            customer_vector = self.interaction_matrix.getrow(idx)

            scores = (
                customer_vector @ self.similarity
            ).toarray().ravel()

            scores[customer_vector.indices] = -np.inf

            ranked_indices = np.argsort(-scores, kind="stable")

            ranked_products = [
                self.products[i]
                for i in ranked_indices
                if np.isfinite(scores[i]) and scores[i] > 0
            ]

            recommendation_type = "TF-IDF collaborative filtering"

        results = []

        for product in ranked_products:
            if product in already_seen:
                continue

            results.append({
                "stock_code": product,
                "description": self.catalog.get(product, "Unknown product"),
                "recommendation_type": recommendation_type
            })

            if len(results) >= top_n:
                break

        return pd.DataFrame(results)


if __name__ == "__main__":

    recommender = ProductRecommender()

    known_customer = "12347.0"
    unknown_customer = "UNKNOWN_CUSTOMER"

    print("\nKNOWN CUSTOMER RECOMMENDATIONS")
    print(recommender.recommend(known_customer, 10).to_string(index=False))

    print("\nUNKNOWN CUSTOMER FALLBACK")
    print(recommender.recommend(unknown_customer, 10).to_string(index=False))