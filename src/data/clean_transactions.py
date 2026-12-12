
from pathlib import Path
import pandas as pd


# Project paths
ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data" / "interim" / "online_retail_combined.parquet"
OUTPUT_DIR = ROOT / "data" / "processed"


def classify_transactions(df):
    """Classify transactions without deleting or modifying source records."""

    result = df.copy()

    description = (
        result["description"]
        .fillna("")
        .str.strip()
        .str.lower()
    )

    invoice = result["invoice_no"].fillna("").str.upper()
    stock_code = result["stock_code"].fillna("").str.upper()

    # Classification priority matters.
    conditions = [
        description.eq(""),
        (stock_code == "B") | description.str.contains(
            "adjust bad debt", regex=False
        ),
        (stock_code == "POST") | description.str.contains(
            "postage", regex=False
        ),
        (stock_code == "M") | (description == "manual"),
        result["unit_price"] < 0,
        (result["unit_price"] == 0) & (result["quantity"] < 0),
        (result["unit_price"] == 0) & (result["quantity"] > 0),
        invoice.str.startswith("C") | (result["quantity"] < 0),
        (result["quantity"] > 0) & (result["unit_price"] > 0),
    ]

    categories = [
        "Missing description",
        "Bad debt adjustment",
        "Postage",
        "Manual charge",
        "Negative price adjustment",
        "Zero-value negative adjustment",
        "Zero-value positive adjustment",
        "Cancellation or return",
        "Positive merchandise transaction",
    ]

    result["transaction_type"] = "Other"

    for condition, category in zip(conditions, categories):
        mask = (
            (result["transaction_type"] == "Other")
            & condition
        )
        result.loc[mask, "transaction_type"] = category

    return result


def run_pipeline():

    print("Loading source dataset...")
    df = pd.read_parquet(INPUT_PATH)

    original_revenue = df["line_revenue"].sum()

    print(f"Source records: {len(df):,}")

    print("\nClassifying transactions...")
    classified = classify_transactions(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save complete classified dataset.
    classified.to_parquet(
        OUTPUT_DIR / "transactions_classified.parquet",
        index=False
    )

    # Create separate analytical datasets.
    datasets = {
        "sales": classified[
            classified["transaction_type"]
            == "Positive merchandise transaction"
        ],

        "returns_adjustments": classified[
            classified["transaction_type"].isin([
                "Cancellation or return",
                "Zero-value negative adjustment",
                "Zero-value positive adjustment",
                "Negative price adjustment",
                "Bad debt adjustment",
            ])
        ],

        "charges": classified[
            classified["transaction_type"].isin([
                "Postage",
                "Manual charge",
            ])
        ],

        "missing_descriptions": classified[
            classified["transaction_type"]
            == "Missing description"
        ],
    }

    print("\nSaving analytical datasets...")

    for name, data in datasets.items():
        output_path = OUTPUT_DIR / f"{name}.parquet"

        data.to_parquet(output_path, index=False)

        print(f"{name}: {len(data):,} records saved")

    # Classification summary
    summary = (
        classified.groupby("transaction_type", observed=True)
        .agg(
            records=("invoice_no", "size"),
            revenue=("line_revenue", "sum")
        )
        .sort_values("records", ascending=False)
    )

    print("\n========== CLASSIFICATION SUMMARY ==========")
    print(summary.to_string())

    # Validation
    classified_revenue = classified["line_revenue"].sum()

    print("\n========== DATA VALIDATION ==========")
    print(f"Original records: {len(df):,}")
    print(f"Classified records: {len(classified):,}")
    print(f"Original revenue: {original_revenue:,.2f}")
    print(f"Classified revenue: {classified_revenue:,.2f}")
    print(
        f"Revenue difference: "
        f"{original_revenue - classified_revenue:,.6f}"
    )

    if len(df) != len(classified):
        raise ValueError("Record count validation failed.")

    if abs(original_revenue - classified_revenue) > 0.01:
        raise ValueError("Revenue reconciliation failed.")

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    run_pipeline()
