from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from retailml_config import PROCESSED_DATA_DIR, MODELS_DIR, METRICS_DIR

INPUT = PROCESSED_DATA_DIR / "anomaly_transaction_features.parquet"
RANDOM_STATE = 42
TRAIN_SAMPLE_SIZE = 200_000
CONTAMINATION = 0.02
N_ESTIMATORS = 200

ADMIN_CODES = {"ADJUST", "ADJUST2", "AMAZONFEE", "BANK CHARGES", "POST"}

FEATURES = [
    "log_quantity",
    "log_unit_price",
    "log_line_revenue",
    "log_invoice_total_revenue",
    "log_invoice_total_quantity",
    "invoice_line_count",
    "invoice_unique_products",
    "product_median_price",
    "product_price_std",
    "product_transaction_count",
    "customer_transaction_count",
    "customer_invoice_count",
    "customer_median_quantity",
    "customer_mean_quantity",
    "customer_median_line_revenue",
    "customer_mean_line_revenue",
    "log_customer_total_revenue",
    "price_vs_product_median",
    "absolute_price_deviation",
    "invoice_hour",
    "invoice_weekday",
    "invoice_month",
    "is_anonymous_customer",
]

IQR_FEATURES = [
    "log_quantity",
    "log_unit_price",
    "log_line_revenue",
    "log_invoice_total_revenue",
    "price_vs_product_median",
]


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing {INPUT}. Run scripts/build_anomaly_dataset.py first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading anomaly feature dataset...")
    df = pd.read_parquet(INPUT)
    original_rows = len(df)

    # Keep administrative events available in the separate operational dataset.
    admin_mask = df["stock_code"].astype(str).str.upper().isin(ADMIN_CODES)
    model_df = df.loc[~admin_mask].copy()

    model_df["is_anonymous_customer"] = model_df["customer_id"].isna().astype("int8")

    missing_features = [c for c in FEATURES if c not in model_df.columns]
    if missing_features:
        raise ValueError(f"Missing model features: {missing_features}")

    X = model_df[FEATURES].replace([np.inf, -np.inf], np.nan)
    for col in FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # A reproducible sample keeps training practical on a local machine.
    sample_size = min(TRAIN_SAMPLE_SIZE, len(X))
    train_sample = X.sample(n=sample_size, random_state=RANDOM_STATE)

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("isolation_forest", IsolationForest(
                n_estimators=N_ESTIMATORS,
                contamination=CONTAMINATION,
                max_samples="auto",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]
    )

    print(f"Rows in source dataset: {original_rows:,}")
    print(f"Administrative rows excluded from model: {int(admin_mask.sum()):,}")
    print(f"Rows eligible for model: {len(X):,}")
    print(f"Training sample: {sample_size:,}")
    print("Training Isolation Forest...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(train_sample)

    print("Scoring eligible transactions...")
    predictions = model.predict(X)
    anomaly_scores = -model.decision_function(X)

    scored = model_df[
        ["invoice_no", "stock_code", "description", "invoice_date",
         "customer_id", "country", "quantity", "unit_price", "line_revenue"]
    ].copy()
    scored["isolation_forest_score"] = anomaly_scores
    scored["isolation_forest_anomaly"] = (predictions == -1).astype("int8")

    # IQR baseline: flag a row if any selected feature exceeds its 1.5-IQR fence.
    iqr_flags = pd.Series(False, index=X.index)
    iqr_details = {}
    for col in IQR_FEATURES:
        values = X[col]
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        flag = values.lt(lower) | values.gt(upper)
        iqr_flags |= flag.fillna(False)
        iqr_details[col] = {
            "q1": float(q1),
            "q3": float(q3),
            "lower_fence": float(lower),
            "upper_fence": float(upper),
            "flagged_rows": int(flag.sum()),
        }

    scored["iqr_anomaly"] = iqr_flags.astype("int8")

    if_flags = scored["isolation_forest_anomaly"].astype(bool)
    iqr_flags = scored["iqr_anomaly"].astype(bool)
    union_count = int((if_flags | iqr_flags).sum())
    intersection_count = int((if_flags & iqr_flags).sum())

    comparison = pd.DataFrame([
        {
            "method": "IQR_baseline",
            "rows_evaluated": len(scored),
            "anomalies_flagged": int(iqr_flags.sum()),
            "anomaly_rate_percent": float(iqr_flags.mean() * 100),
        },
        {
            "method": "Isolation_Forest",
            "rows_evaluated": len(scored),
            "anomalies_flagged": int(if_flags.sum()),
            "anomaly_rate_percent": float(if_flags.mean() * 100),
        },
        {
            "method": "Union_of_methods",
            "rows_evaluated": len(scored),
            "anomalies_flagged": union_count,
            "anomaly_rate_percent": float(union_count / len(scored) * 100),
        },
    ])

    comparison_path = METRICS_DIR / "anomaly_model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    # Save a manageable review file rather than a million-row CSV.
    review = scored.nlargest(5000, "isolation_forest_score")
    review_path = METRICS_DIR / "anomaly_top5000_transactions.csv"
    review.to_csv(review_path, index=False)

    model_path = MODELS_DIR / "isolation_forest_transactions.joblib"
    joblib.dump(
        {
            "pipeline": model,
            "features": FEATURES,
            "iqr_features": IQR_FEATURES,
            "contamination": CONTAMINATION,
            "training_sample_size": sample_size,
            "random_state": RANDOM_STATE,
            "excluded_admin_codes": sorted(ADMIN_CODES),
        },
        model_path,
    )

    summary = {
        "source_rows": int(original_rows),
        "administrative_rows_excluded": int(admin_mask.sum()),
        "model_rows": int(len(scored)),
        "training_sample_size": int(sample_size),
        "isolation_forest_anomalies": int(if_flags.sum()),
        "isolation_forest_anomaly_rate_percent": round(float(if_flags.mean() * 100), 4),
        "iqr_anomalies": int(iqr_flags.sum()),
        "iqr_anomaly_rate_percent": round(float(iqr_flags.mean() * 100), 4),
        "overlap_between_methods": intersection_count,
        "union_anomalies": union_count,
        "iqr_feature_details": iqr_details,
    }
    summary_path = METRICS_DIR / "anomaly_detection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nANOMALY DETECTION RESULTS")
    print(comparison.to_string(index=False))
    print(f"\nOverlap between methods: {intersection_count:,}")
    print(f"Model saved: {model_path}")
    print(f"Comparison saved: {comparison_path}")
    print(f"Top anomaly review file: {review_path}")
    print(f"Summary saved: {summary_path}")
    print("\nNOTE: Anomaly flags indicate unusual patterns, not confirmed fraud or errors.")


if __name__ == "__main__":
    main()
