from pathlib import Path
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[2]

scaled_path = ROOT / "data" / "processed" / "rfm_scaled.parquet"
customer_path = ROOT / "data" / "processed" / "customer_features.parquet"

OUTPUT_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "reports" / "metrics"

scaled = pd.read_parquet(scaled_path)
customers = pd.read_parquet(customer_path)

features = [
    "recency_scaled",
    "frequency_scaled",
    "monetary_scaled"
]

X = scaled[features]

model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=20
)

labels = model.fit_predict(X)

result = customers[
    ["customer_id", "recency_days", "frequency", "total_monetary"]
].copy()

result["cluster"] = labels

segment_names = {
    0: "Inactive_Low_Value",
    1: "Regular_Customers",
    2: "High_Value_Active"
}

result["segment"] = result["cluster"].map(segment_names)

summary = result.groupby(
    ["cluster", "segment"]
).agg(
    customers=("customer_id", "count"),
    avg_recency=("recency_days", "mean"),
    avg_frequency=("frequency", "mean"),
    avg_monetary=("total_monetary", "mean"),
    median_monetary=("total_monetary", "median")
).round(2).reset_index()

score = silhouette_score(X, labels)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

result.to_parquet(
    OUTPUT_DIR / "customer_segments.parquet",
    index=False
)

summary.to_csv(
    METRICS_DIR / "customer_segment_summary.csv",
    index=False
)

joblib.dump(
    model,
    MODEL_DIR / "customer_segmentation_model.joblib"
)

assert len(result) == len(customers)
assert result["customer_id"].is_unique
assert result["cluster"].notna().all()
assert result["segment"].notna().all()

print("Customer segmentation completed.")
print("Customers assigned:", len(result))
print("Number of clusters:", result["cluster"].nunique())
print("Silhouette score:", round(score, 4))

print("\nSegment summary:")
print(summary.to_string(index=False))

print("\nSaved customer segments and model successfully.")
