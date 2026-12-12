from pathlib import Path
from datetime import datetime
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "interim" / "online_retail_combined.parquet"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "metrics"

REPORTS.mkdir(parents=True, exist_ok=True)

print("Loading datasets...")
source = pd.read_parquet(RAW)
classified = pd.read_parquet(PROCESSED / "transactions_classified.parquet")

dataset_files = {
    "sales": "sales.parquet",
    "returns_adjustments": "returns_adjustments.parquet",
    "charges": "charges.parquet",
    "missing_descriptions": "missing_descriptions.parquet",
}

dataset_counts = {
    name: len(pd.read_parquet(PROCESSED / filename))
    for name, filename in dataset_files.items()
}

summary = (
    classified.groupby("transaction_type", dropna=False)
    .agg(
        records=("invoice_no", "size"),
        revenue=("line_revenue", "sum")
    )
    .reset_index()
)

summary["revenue"] = summary["revenue"].round(2)
summary.to_csv(REPORTS / "classification_summary.csv", index=False)

original_revenue = float(source["line_revenue"].sum())
classified_revenue = float(classified["line_revenue"].sum())

expected_counts = {
    "sales": int((classified["transaction_type"] == "Positive merchandise transaction").sum()),
    "returns_adjustments": int(classified["transaction_type"].isin([
        "Cancellation or return",
        "Zero-value negative adjustment",
        "Zero-value positive adjustment",
        "Negative price adjustment",
        "Bad debt adjustment",
    ]).sum()),
    "charges": int(classified["transaction_type"].isin([
        "Postage", "Manual charge"
    ]).sum()),
    "missing_descriptions": int((classified["transaction_type"] == "Missing description").sum()),
}

checks = {
    "source_and_classified_row_counts_match": len(source) == len(classified),
    "revenue_reconciliation_passed": abs(original_revenue - classified_revenue) < 0.01,
    "analytical_datasets_cover_all_records": sum(dataset_counts.values()) == len(classified),
    "analytical_dataset_counts_match_classification": dataset_counts == expected_counts,
}

report = {
    "generated_at": datetime.now().astimezone().isoformat(),
    "project": "RetailML",
    "source_dataset": {
        "rows": len(source),
        "columns": len(source.columns),
        "missing_customer_ids": int(source["customer_id"].isna().sum()),
        "missing_descriptions": int(source["description"].isna().sum()),
        "exact_duplicate_rows": int(source.duplicated().sum()),
        "date_start": str(source["invoice_date"].min()),
        "date_end": str(source["invoice_date"].max()),
        "revenue": round(original_revenue, 2),
    },
    "classified_dataset": {
        "rows": len(classified),
        "revenue": round(classified_revenue, 2),
        "transaction_summary": {
            str(row["transaction_type"]): {
                "records": int(row["records"]),
                "revenue": float(row["revenue"])
            }
            for _, row in summary.iterrows()
        },
    },
    "analytical_dataset_counts": dataset_counts,
    "expected_dataset_counts": expected_counts,
    "revenue_difference": round(original_revenue - classified_revenue, 6),
    "validation_checks": checks,
    "overall_status": "PASSED" if all(checks.values()) else "FAILED",
}

with open(REPORTS / "validation_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4, ensure_ascii=False)

print("\n========== VALIDATION RESULTS ==========")
for name, passed in checks.items():
    print(f"{name}: {'PASSED' if passed else 'FAILED'}")

print("\nAnalytical datasets:")
for name, count in dataset_counts.items():
    print(f"{name}: {count:,}")

print(f"\nReport saved: {REPORTS / 'validation_report.json'}")
print(f"Classification CSV saved: {REPORTS / 'classification_summary.csv'}")
print(f"\nOVERALL STATUS: {report['overall_status']}")

if not all(checks.values()):
    raise SystemExit("Data validation failed. Review the report.")
