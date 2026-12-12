from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data" / "processed" / "sales.parquet"
OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "metrics"


def build_customer_features(df):
    # Only customers with identifiable customer IDs
    data = df.dropna(subset=["customer_id"]).copy()

    data["customer_id"] = data["customer_id"].astype("int64")

    # Invoice-level aggregation
    invoices = (
        data.groupby(["customer_id", "invoice_no"], as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            invoice_revenue=("line_revenue", "sum"),
            invoice_quantity=("quantity", "sum"),
        )
    )

    # Customer-level aggregation
    reference_date = data["invoice_date"].max().normalize() + pd.Timedelta(days=1)

    customers = (
        data.groupby("customer_id")
        .agg(
            first_purchase=("invoice_date", "min"),
            last_purchase=("invoice_date", "max"),
            total_quantity=("quantity", "sum"),
            total_monetary=("line_revenue", "sum"),
            unique_products=("stock_code", "nunique"),
            active_days=("invoice_date", lambda x: x.dt.date.nunique()),
            total_transactions=("invoice_no", "nunique"),
        )
        .reset_index()
    )

    invoice_metrics = (
        invoices.groupby("customer_id")
        .agg(
            frequency=("invoice_no", "nunique"),
            average_order_value=("invoice_revenue", "mean"),
            maximum_order_value=("invoice_revenue", "max"),
            minimum_order_value=("invoice_revenue", "min"),
        )
        .reset_index()
    )

    customers = customers.merge(
        invoice_metrics,
        on="customer_id",
        how="left"
    )

    customers["recency_days"] = (
        reference_date - customers["last_purchase"].dt.normalize()
    ).dt.days

    customers["customer_tenure_days"] = (
        customers["last_purchase"] - customers["first_purchase"]
    ).dt.days

    # Average interval between distinct purchase dates
    purchase_intervals = (
        data.assign(purchase_date=data["invoice_date"].dt.normalize())
        [["customer_id", "purchase_date"]]
        .drop_duplicates()
        .sort_values(["customer_id", "purchase_date"])
    )

    purchase_intervals["days_between_purchases"] = (
        purchase_intervals.groupby("customer_id")["purchase_date"]
        .diff()
        .dt.days
    )

    average_intervals = (
        purchase_intervals.groupby("customer_id")
        ["days_between_purchases"]
        .mean()
        .rename("average_days_between_purchases")
        .reset_index()
    )

    customers = customers.merge(
        average_intervals,
        on="customer_id",
        how="left"
    )

    return customers


def main():
    print("Loading sales dataset...")
    sales = pd.read_parquet(INPUT_PATH)

    print("Building customer features...")
    customers = build_customer_features(sales)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "customer_features.parquet"
    customers.to_parquet(output_path, index=False)

    print("\n========== CUSTOMER FEATURE RESULTS ==========")
    print("Identified customers:", len(customers))
    print("Feature columns:", len(customers.columns))
    print("\nFeature names:")
    print(customers.columns.tolist())

    print("\nSample:")
    print(customers.head().to_string(index=False))

    print("\nMissing values:")
    print(customers.isna().sum().to_string())

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()

