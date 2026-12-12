from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "data" / "processed" / "customer_features.parquet"
OUTPUT_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

def prepare_rfm():
    customers = pd.read_parquet(INPUT_PATH)

    features = customers[
        ["recency_days", "frequency", "total_monetary"]
    ].copy()

    if features.isna().any().any():
        raise ValueError("RFM features contain missing values.")

    if (features <= 0).any().any():
        raise ValueError("RFM features must be positive for log1p.")

    # Reduce right skew without removing high-value customers.
    log_features = np.log1p(features)

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(log_features)

    scaled = pd.DataFrame(
        scaled_values,
        columns=[
            "recency_scaled",
            "frequency_scaled",
            "monetary_scaled"
        ],
        index=customers.index
    )

    processed = pd.concat(
        [customers[["customer_id"]], scaled],
        axis=1
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    processed.to_parquet(
        OUTPUT_DIR / "rfm_scaled.parquet",
        index=False
    )

    joblib.dump(
        scaler,
        MODEL_DIR / "rfm_scaler.joblib"
    )

    print("RFM preprocessing completed.")
    print("Customers:", len(processed))
    print("\nTransformed skewness:")
    print(log_features.skew().round(2))
    print("\nScaled feature statistics:")
    print(scaled.describe().round(3))
    print("\nSaved:", OUTPUT_DIR / "rfm_scaled.parquet")
    print("Scaler saved:", MODEL_DIR / "rfm_scaler.joblib")

if __name__ == "__main__":
    prepare_rfm()
