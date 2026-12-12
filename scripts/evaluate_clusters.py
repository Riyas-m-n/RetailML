from pathlib import Path
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "processed" / "rfm_scaled.parquet"
OUTPUT_PATH = ROOT / "reports" / "metrics" / "clustering_evaluation.csv"

def evaluate_clusters():
    df = pd.read_parquet(INPUT_PATH)

    feature_columns = [
        "recency_scaled",
        "frequency_scaled",
        "monetary_scaled"
    ]

    X = df[feature_columns]

    results = []

    for k in range(2, 11):
        print(f"Evaluating {k} clusters...")

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=20
        )

        labels = model.fit_predict(X)

        results.append({
            "clusters": k,
            "inertia": model.inertia_,
            "silhouette_score": silhouette_score(X, labels),
            "davies_bouldin_score": davies_bouldin_score(X, labels),
            "calinski_harabasz_score": calinski_harabasz_score(X, labels)
        })

    evaluation = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    evaluation.to_csv(OUTPUT_PATH, index=False)

    print("\n========== CLUSTER EVALUATION ==========")
    print(evaluation.round(4).to_string(index=False))
    print("\nSaved:", OUTPUT_PATH)

if __name__ == "__main__":
    evaluate_clusters()
