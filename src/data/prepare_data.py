from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORKBOOK = ROOT / "data" / "raw" / "online_retail_II.xlsx"
INTERIM = ROOT / "data" / "interim"
METRICS = ROOT / "reports" / "metrics"

INTERIM.mkdir(parents=True, exist_ok=True)
METRICS.mkdir(parents=True, exist_ok=True)

if not WORKBOOK.exists():
    raise FileNotFoundError(f"Workbook not found: {WORKBOOK}")

print("Loading both worksheets...")
sheets = pd.read_excel(WORKBOOK, sheet_name=None, engine="openpyxl")

frames = []

for sheet_name, frame in sheets.items():
    print(f"Loaded {sheet_name}: {len(frame):,} rows")

    # Standardize column names
    frame.columns = (
        frame.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    frame = frame.rename(columns={
        "invoice": "invoice_no",
        "stockcode": "stock_code",
        "invoicedate": "invoice_date",
        "price": "unit_price",
        "customer_id": "customer_id"
    })

    frame["source_sheet"] = sheet_name
    frames.append(frame)

print("\nCombining worksheets...")
df = pd.concat(frames, ignore_index=True)

# Identifiers must be strings, not numeric values.
# This preserves mixed invoice numbers and stock codes.
df["invoice_no"] = df["invoice_no"].astype("string")
df["stock_code"] = df["stock_code"].astype("string")

expected = [
    "invoice_no", "stock_code", "description", "quantity",
    "invoice_date", "unit_price", "customer_id", "country",
    "source_sheet"
]

missing_columns = [c for c in expected if c not in df.columns]
if missing_columns:
    raise ValueError(f"Unexpected workbook structure. Missing: {missing_columns}")

# Convert dates and calculate transaction-line revenue.
# No rows are deleted.
df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
df["line_revenue"] = df["quantity"] * df["unit_price"]

# Normalize all remaining mixed object columns for Parquet compatibility.
# Preserve missing values using pandas nullable string dtype.
for column in df.select_dtypes(include=["object"]).columns:
    df[column] = df[column].astype("string")


print("Generating data-quality report...")

invoice_text = df["invoice_no"].astype("string").str.strip()

summary = {
    "total_rows": int(len(df)),
    "total_columns": int(len(df.columns)),
    "duplicate_rows": int(df.duplicated().sum()),
    "missing_customer_ids": int(df["customer_id"].isna().sum()),
    "missing_descriptions": int(df["description"].isna().sum()),
    "missing_invoice_dates": int(df["invoice_date"].isna().sum()),
    "cancellation_invoice_rows": int(invoice_text.str.startswith("C", na=False).sum()),
    "negative_quantity_rows": int((df["quantity"] < 0).sum()),
    "negative_price_rows": int((df["unit_price"] < 0).sum()),
    "zero_quantity_rows": int((df["quantity"] == 0).sum()),
    "net_revenue": float(df["line_revenue"].sum()),
    "positive_line_revenue": float(df.loc[df["line_revenue"] > 0, "line_revenue"].sum()),
    "negative_line_revenue": float(df.loc[df["line_revenue"] < 0, "line_revenue"].sum()),
    "earliest_invoice_date": str(df["invoice_date"].min()),
    "latest_invoice_date": str(df["invoice_date"].max()),
    "worksheet_counts": {
        str(k): int(v) for k, v in df["source_sheet"].value_counts().items()
    }
}

# Column-level diagnostics
quality = pd.DataFrame({
    "column": df.columns,
    "data_type": [str(df[c].dtype) for c in df.columns],
    "missing_count": [int(df[c].isna().sum()) for c in df.columns],
    "missing_percentage": [
        round(float(df[c].isna().mean() * 100), 2) for c in df.columns
    ],
    "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns]
})

# Save reports
quality.to_csv(METRICS / "data_quality_by_column.csv", index=False)

with open(METRICS / "data_quality_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)

# Save combined dataset
output = INTERIM / "online_retail_combined.parquet"
print("\nSaving combined Parquet dataset...")
df.to_parquet(output, index=False, compression="snappy")

print("\n========== RETAILML DATA PROFILE ==========")
for key, value in summary.items():
    print(f"{key}: {value}")

print("\nColumn quality:")
print(quality.to_string(index=False))

print(f"\nParquet saved: {output}")
print(f"Parquet size: {output.stat().st_size / (1024**2):.2f} MB")
print("\nRETAILML DATA INTEGRATION SUCCESSFUL!")



