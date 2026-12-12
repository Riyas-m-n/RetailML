from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data" / "processed" / "sales.parquet"
OUTPUT_PATH = ROOT / "data" / "processed" / "churn_dataset.parquet"

CUTOFF = pd.Timestamp("2011-10-01")
PREDICTION_END = pd.Timestamp("2011-12-01")

def build_churn_dataset():

    sales = pd.read_parquet(INPUT_PATH)
    sales["invoice_date"] = pd.to_datetime(sales["invoice_date"])

    # Separate historical and future transactions.
    historical = sales[
        (sales["invoice_date"] < CUTOFF) &
        sales["customer_id"].notna()
    ].copy()

    future = sales[
        (sales["invoice_date"] >= CUTOFF) &
        (sales["invoice_date"] < PREDICTION_END) &
        sales["customer_id"].notna()
    ].copy()

    historical["purchase_date"] = historical["invoice_date"].dt.normalize()

    # Aggregate invoice-level spending.
    orders = historical.groupby(
        ["customer_id", "invoice_no"],
        as_index=False
    ).agg(
        order_value=("line_revenue", "sum"),
        order_date=("invoice_date", "min")
    )

    # Customer-level historical features.
    features = historical.groupby("customer_id").agg(
        first_purchase=("invoice_date", "min"),
        last_purchase=("invoice_date", "max"),
        total_quantity=("quantity", "sum"),
        total_monetary=("line_revenue", "sum"),
        unique_products=("stock_code", "nunique"),
        active_days=("purchase_date", "nunique")
    )

    frequency = orders.groupby("customer_id").size()
    average_order_value = orders.groupby("customer_id")["order_value"].mean()

    purchase_dates = (
        orders.assign(order_day=orders["order_date"].dt.normalize())
        .groupby("customer_id")["order_day"]
        .agg(lambda x: x.drop_duplicates().sort_values().diff().dt.days.mean())
    )

    features["frequency"] = frequency
    features["average_order_value"] = average_order_value
    features["average_days_between_purchases"] = purchase_dates

    features["recency_days"] = (
        CUTOFF - features["last_purchase"].dt.normalize()
    ).dt.days

    features["customer_tenure_days"] = (
        CUTOFF - features["first_purchase"].dt.normalize()
    ).dt.days

    # Future data is used only to create the target label.
    future_customers = set(future["customer_id"].unique())

    features["churn"] = (
        ~features.index.isin(future_customers)
    ).astype("int8")

    features = features.reset_index()

    # Remove timestamps: retain numerical model features only.
    features = features.drop(
        columns=["first_purchase", "last_purchase"]
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUTPUT_PATH, index=False)

    print("Churn dataset created.")
    print("Customers:", len(features))
    print("\nTarget distribution:")
    print(features["churn"].value_counts().sort_index())

    print("\nTarget percentages:")
    print(
        (features["churn"].value_counts(normalize=True) * 100)
        .sort_index()
        .round(2)
    )

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nMissing values:")
    print(features.isna().sum())

    print("\nChurn dataset saved:", OUTPUT_PATH)

    assert features["customer_id"].is_unique
    assert features["churn"].isin([0, 1]).all()
    assert len(features) == 5422

if __name__ == "__main__":
    build_churn_dataset()
