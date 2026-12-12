from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]

customers = pd.read_parquet(
    ROOT / "data" / "processed" / "customer_features.parquet"
)

scaled = pd.read_parquet(
    ROOT / "data" / "processed" / "rfm_scaled.parquet"
)

features = [
    "recency_scaled",
    "frequency_scaled",
    "monetary_scaled"
]

X = scaled[features]

for k in [2, 3, 4]:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    labels = model.fit_predict(X)

    result = customers[
        ["customer_id", "recency_days", "frequency", "total_monetary"]
    ].copy()

    result["cluster"] = labels

    profile = result.groupby("cluster").agg(
        customers=("customer_id", "count"),
        avg_recency=("recency_days", "mean"),
        median_recency=("recency_days", "median"),
        avg_frequency=("frequency", "mean"),
        median_frequency=("frequency", "median"),
        avg_monetary=("total_monetary", "mean"),
        median_monetary=("total_monetary", "median")
    ).round(2)

    print(f"\n{'=' * 20} K = {k} {'=' * 20}")
    print(profile.to_string())

