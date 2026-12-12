from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "data" / "processed" / "sales.parquet"
OUTPUT_PATH = ROOT / "data" / "processed" / "product_features.parquet"


def build_product_features(df):
    data = df.dropna(subset=["stock_code"]).copy()

    products = (
        data.groupby("stock_code")
        .agg(
            description=("description", "first"),
            total_units_sold=("quantity", "sum"),
            total_revenue=("line_revenue", "sum"),
            unique_invoices=("invoice_no", "nunique"),
            unique_customers=("customer_id", "nunique"),
            unique_countries=("country", "nunique"),
            average_unit_price=("unit_price", "mean"),
            first_sale=("invoice_date", "min"),
            last_sale=("invoice_date", "max"),
        )
        .reset_index()
    )

    products["average_revenue_per_invoice"] = (
        products["total_revenue"] / products["unique_invoices"]
    )

    return products


def main():
    print("Loading sales dataset...")
    sales = pd.read_parquet(INPUT_PATH)

    print("Building product features...")
    products = build_product_features(sales)

    products.to_parquet(OUTPUT_PATH, index=False)

    print("\n========== PRODUCT FEATURE RESULTS ==========")
    print("Unique products:", len(products))
    print("Feature columns:", len(products.columns))

    print("\nTop 10 products by revenue:")
    print(
        products.nlargest(10, "total_revenue")[
            ["stock_code", "description", "total_units_sold",
             "total_revenue", "unique_invoices", "unique_customers"]
        ].to_string(index=False)
    )

    print("\nMissing values:")
    print(products.isna().sum().to_string())

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
