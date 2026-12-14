from pathlib import Path
import numpy as np
import pandas as pd

from retailml_config import PROCESSED_DATA_DIR

SOURCE = PROCESSED_DATA_DIR / "transactions_classified.parquet"
SALES_SOURCE = PROCESSED_DATA_DIR / "sales.parquet"

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing input: {SOURCE}")

    df = pd.read_parquet(SOURCE)
    required = {
        "invoice_no", "stock_code", "quantity", "invoice_date",
        "unit_price", "customer_id", "line_revenue", "transaction_type"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Keep non-merchandise events separate for operational review.
    merchandise = df.loc[
        df["transaction_type"].eq("Positive merchandise transaction")
    ].copy()
    operational = df.loc[
        ~df["transaction_type"].eq("Positive merchandise transaction")
    ].copy()

    # Invoice-level context.
    invoice_stats = merchandise.groupby("invoice_no", dropna=False).agg(
        invoice_line_count=("stock_code", "size"),
        invoice_total_quantity=("quantity", "sum"),
        invoice_total_revenue=("line_revenue", "sum"),
        invoice_unique_products=("stock_code", "nunique"),
    ).reset_index()

    # Product-level price context.
    product_stats = merchandise.groupby("stock_code", dropna=False).agg(
        product_median_price=("unit_price", "median"),
        product_mean_price=("unit_price", "mean"),
        product_price_std=("unit_price", "std"),
        product_transaction_count=("stock_code", "size"),
    ).reset_index()

    # Customer-level behaviour; anonymous transactions remain unassigned.
    customer_rows = merchandise.loc[merchandise["customer_id"].notna()]
    customer_stats = customer_rows.groupby("customer_id").agg(
        customer_transaction_count=("invoice_no", "size"),
        customer_invoice_count=("invoice_no", "nunique"),
        customer_median_quantity=("quantity", "median"),
        customer_mean_quantity=("quantity", "mean"),
        customer_median_line_revenue=("line_revenue", "median"),
        customer_mean_line_revenue=("line_revenue", "mean"),
        customer_total_revenue=("line_revenue", "sum"),
    ).reset_index()

    features = merchandise.merge(invoice_stats, on="invoice_no", how="left")
    features = features.merge(product_stats, on="stock_code", how="left")
    features = features.merge(customer_stats, on="customer_id", how="left")

    # Numeric, non-negative transforms reduce the influence of extreme skew.
    features["log_quantity"] = np.log1p(features["quantity"].clip(lower=0))
    features["log_unit_price"] = np.log1p(features["unit_price"].clip(lower=0))
    features["log_line_revenue"] = np.log1p(
        features["line_revenue"].abs().clip(lower=0)
    )
    features["log_invoice_total_revenue"] = np.log1p(
        features["invoice_total_revenue"].abs().clip(lower=0)
    )
    features["log_invoice_total_quantity"] = np.log1p(
        features["invoice_total_quantity"].clip(lower=0)
    )
    features["log_customer_total_revenue"] = np.log1p(
        features["customer_total_revenue"].clip(lower=0)
    )

    # Relative price deviation is useful for identifying unusual product prices.
    denominator = features["product_median_price"].replace(0, np.nan)
    features["price_vs_product_median"] = (
        features["unit_price"] / denominator
    )
    features["absolute_price_deviation"] = (
        features["unit_price"] - features["product_median_price"]
    ).abs()

    # Calendar context, derived only from the transaction timestamp.
    dates = pd.to_datetime(features["invoice_date"], errors="coerce")
    features["invoice_hour"] = dates.dt.hour
    features["invoice_weekday"] = dates.dt.dayofweek
    features["invoice_month"] = dates.dt.month

    id_columns = [
        "invoice_no", "stock_code", "description", "invoice_date",
        "customer_id", "country", "source_sheet", "transaction_type"
    ]
    feature_columns = [
        "quantity", "unit_price", "line_revenue",
        "invoice_line_count", "invoice_total_quantity",
        "invoice_total_revenue", "invoice_unique_products",
        "product_median_price", "product_mean_price",
        "product_price_std", "product_transaction_count",
        "customer_transaction_count", "customer_invoice_count",
        "customer_median_quantity", "customer_mean_quantity",
        "customer_median_line_revenue", "customer_mean_line_revenue",
        "customer_total_revenue", "log_quantity", "log_unit_price",
        "log_line_revenue", "log_invoice_total_revenue",
        "log_invoice_total_quantity", "log_customer_total_revenue",
        "price_vs_product_median", "absolute_price_deviation",
        "invoice_hour", "invoice_weekday", "invoice_month",
    ]
    output_columns = [c for c in id_columns + feature_columns if c in features.columns]
    features = features[output_columns]

    feature_path = PROCESSED_DATA_DIR / "anomaly_transaction_features.parquet"
    operational_path = PROCESSED_DATA_DIR / "anomaly_operational_events.parquet"
    customer_path = PROCESSED_DATA_DIR / "anomaly_customer_profiles.parquet"

    features.to_parquet(feature_path, index=False)
    operational.to_parquet(operational_path, index=False)
    customer_stats.to_parquet(customer_path, index=False)

    print("ANOMALY DATASETS CREATED")
    print("Merchandise feature rows:", len(features))
    print("Feature columns:", len(features.columns))
    print("Operational event rows:", len(operational))
    print("Customer profiles:", len(customer_stats))
    print("Missing customer IDs in merchandise:", int(features["customer_id"].isna().sum()))
    print("Feature dataset:", feature_path)
    print("Operational dataset:", operational_path)
    print("Customer profiles:", customer_path)

    numeric_features = features[feature_columns].select_dtypes(include="number")
    print("\nNUMERIC FEATURE MISSING COUNTS")
    print(numeric_features.isna().sum().to_string())

if __name__ == "__main__":
    main()
