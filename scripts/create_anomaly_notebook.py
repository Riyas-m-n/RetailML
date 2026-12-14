from pathlib import Path
import inspect
import json
import pandas as pd
import nbformat as nbf

from retailml_config import ROOT, PROCESSED_DATA_DIR, METRICS_DIR, DOCS_DIR, NOTEBOOKS_DIR

def md(text):
    return nbf.v4.new_markdown_cell(inspect.cleandoc(text))

def code(text):
    return nbf.v4.new_code_cell(inspect.cleandoc(text))

def main():
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    comparison_path = METRICS_DIR / "anomaly_model_comparison.csv"
    summary_path = METRICS_DIR / "anomaly_detection_summary.json"
    top_path = METRICS_DIR / "anomaly_top5000_transactions.csv"
    if not all(p.exists() for p in [comparison_path, summary_path, top_path]):
        raise FileNotFoundError("Run scripts/train_anomaly_models.py successfully before generating the notebook.")

    comparison = pd.read_csv(comparison_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    top = pd.read_csv(top_path)

    cells = [
        md("""# Module 8 — Retail Transaction Anomaly Detection

        ## Objective
        Identify unusual merchandise transaction patterns using an IQR statistical baseline and Isolation Forest. These flags are for investigation and do not establish fraud, error, or misconduct.

        ## Data and modelling decisions
        - Source: classified Online Retail II transactions.
        - Merchandise feature rows: 1,037,466 before the small administrative-code exclusion.
        - Administrative stock codes are excluded from the merchandise model and retained separately.
        - Isolation Forest is trained on a reproducible 200,000-row sample and scores the eligible population.
        - Missing customer-level features are imputed inside the model pipeline; anonymous transactions are explicitly identified.
        - Original source data and duplicates are preserved."""),
        code("""import json
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        from retailml_config import PROCESSED_DATA_DIR, METRICS_DIR, MODELS_DIR
        from IPython.display import display

        comparison = pd.read_csv(METRICS_DIR / "anomaly_model_comparison.csv")
        summary = json.loads((METRICS_DIR / "anomaly_detection_summary.json").read_text(encoding="utf-8"))
        top = pd.read_csv(METRICS_DIR / "anomaly_top5000_transactions.csv")
        features = pd.read_parquet(PROCESSED_DATA_DIR / "anomaly_transaction_features.parquet")
        print("Feature dataset:", features.shape)
        print("Top review sample:", top.shape)
        display(comparison)"""),
        md("## 1. Dataset coverage and feature inspection"),
        code("""print("Date range:", features.invoice_date.min(), "to", features.invoice_date.max())
        print("Missing customer share:", round(features.customer_id.isna().mean() * 100, 2), "%")
        display(features[["quantity", "unit_price", "line_revenue", "invoice_total_quantity",
                          "invoice_total_revenue", "price_vs_product_median"]].describe(
                              percentiles=[.5, .95, .99, .999]).round(2))"""),
        md("## 2. Model configuration and saved artefacts"),
        code("""print(json.dumps({k: v for k, v in summary.items() if k != "iqr_feature_details"}, indent=2))
        import joblib
        bundle = joblib.load(MODELS_DIR / "isolation_forest_transactions.joblib")
        print("Features used:", len(bundle["features"]))
        print("Contamination:", bundle["contamination"])
        print("Training sample:", bundle["training_sample_size"])"""),
        md("## 3. IQR baseline versus Isolation Forest"),
        code("""display(comparison)
        ax = comparison.set_index("method")["anomalies_flagged"].plot(kind="bar", figsize=(9, 4))
        ax.set_title("Transactions flagged by method")
        ax.set_ylabel("Flagged transactions")
        ax.set_xlabel("")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.show()"""),
        md("""### Interpretation
        IQR uses an OR rule across five transformed features, so it flags a transaction when any one feature crosses its 1.5-IQR fence. This produces a broad review set and is not directly comparable to a calibrated fraud rate.

        Isolation Forest uses a configured contamination of 2%; the resulting flag rate is therefore expected to be close to 2%. This is a modelling setting, not an estimate of the true prevalence of bad transactions."""),
        md("## 4. Inspect the highest-scoring transactions"),
        code("""display(top.head(25)[["invoice_no", "stock_code", "description", "quantity", "unit_price",
                                "line_revenue", "customer_id", "isolation_forest_score", "iqr_anomaly"]])"""),
        md("## 5. Concentration by customer and product"),
        code("""customer_concentration = top.groupby("customer_id").agg(
            flagged_rows=("invoice_no", "size"),
            average_score=("isolation_forest_score", "mean"),
            maximum_score=("isolation_forest_score", "max")
        ).sort_values("flagged_rows", ascending=False)
        display(customer_concentration.head(15).round(4))

        product_concentration = top.groupby(["stock_code", "description"]).agg(
            flagged_rows=("invoice_no", "size"),
            average_score=("isolation_forest_score", "mean")
        ).sort_values("flagged_rows", ascending=False)
        display(product_concentration.head(15).round(4))"""),
        code("""customer_concentration.head(10)["flagged_rows"].sort_values().plot(
            kind="barh", figsize=(8, 4), title="Flagged rows in top-5,000 sample by customer")
        plt.xlabel("Rows in top-5,000 review sample")
        plt.tight_layout()
        plt.show()"""),
        md("## 6. Duplicate-like rows in the review sample"),
        code("""duplicate_key = ["invoice_no", "stock_code", "quantity", "unit_price", "customer_id"]
        duplicate_rate = top.duplicated(subset=duplicate_key).mean() * 100
        print(f"Duplicate-like rate in top-5,000 sample: {duplicate_rate:.2f}%")
        print("These matching keys are candidates for review, not proof of erroneous duplication.")
        print("The original records are preserved; no automatic deletion is performed.")"""),
        md("""## 7. Business interpretation
        - Repeated high scores for a customer may indicate wholesale or otherwise distinctive purchasing behaviour.
        - Repeated flags for a popular product do not automatically make the product defective.
        - Very high price-to-product-median ratios can identify price anomalies worth checking against product and invoice context.
        - Anonymous transactions cannot use customer-history features and are handled through imputation plus an anonymous-customer indicator."""),
        md("""## 8. Limitations
        1. The dataset has no verified anomaly/fraud labels, so precision, recall and ROC-AUC against ground truth cannot be calculated.
        2. The 2% Isolation Forest contamination is a chosen review threshold, not a measured anomaly prevalence.
        3. The model is trained on a random sample of 200,000 rows; the whole eligible population is scored.
        4. Customer and product concentration can reflect legitimate high-volume behaviour.
        5. Exact matching transaction keys do not prove a duplicate is invalid.
        6. IQR and Isolation Forest flag unusualness, not fraud or misconduct."""),
        md("""## Conclusion
        Isolation Forest provides a manageable prioritization list of unusual transactions for human review. IQR is retained as a transparent statistical baseline, but its current OR-based rule flags a much larger share of records. Any operational use should include review outcomes and domain-owner feedback before thresholds are changed.""")
    ]

    notebook = nbf.v4.new_notebook()
    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python (retailml)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"}
    }
    notebook_path = NOTEBOOKS_DIR / "08_anomaly_detection.ipynb"
    nbf.write(notebook, notebook_path)

    iqr = comparison.loc[comparison.method.eq("IQR_baseline")].iloc[0]
    iso = comparison.loc[comparison.method.eq("Isolation_Forest")].iloc[0]
    union = comparison.loc[comparison.method.eq("Union_of_methods")].iloc[0]
    duplicate_rate = top.duplicated(
        subset=["invoice_no", "stock_code", "quantity", "unit_price", "customer_id"]
    ).mean() * 100
    top_customers = top.groupby("customer_id").size().sort_values(ascending=False).head(5)
    top_products = top.groupby(["stock_code", "description"]).size().sort_values(ascending=False).head(5)

    report = f"""# RetailML — Transaction Anomaly Detection Report

## 1. Objective
Identify unusual retail merchandise transactions for investigation using a statistical IQR baseline and Isolation Forest. An anomaly flag is not proof of fraud, error, or misconduct.

## 2. Data
- Source feature rows: {summary['source_rows']:,}
- Administrative-code rows excluded from the merchandise model: {summary['administrative_rows_excluded']:,}
- Eligible merchandise rows scored: {summary['model_rows']:,}
- Training sample: {summary['training_sample_size']:,}
- Date coverage: 2009-12-01 to 2011-12-09
- Customer IDs missing from merchandise feature data: 22.6% (as observed during profiling)

Administrative stock codes such as ADJUST, ADJUST2, AMAZONFEE, BANK CHARGES and POST were kept out of the merchandise model. Operational events remain available in a separate dataset.

## 3. Methodology
### IQR baseline
The baseline flags a row if any of five transformed variables exceeds its 1.5-IQR fence: log quantity, log unit price, log line revenue, log invoice revenue, or price-to-product-median ratio. This OR rule is intentionally transparent but broad.

### Isolation Forest
- Training sample: {summary['training_sample_size']:,}
- Number of estimators: 200
- Contamination setting: 0.02
- Random state: 42
- Numeric missing values imputed with median inside the pipeline.
- Features standardized inside the pipeline.
- Model scores the full eligible merchandise population.

## 4. Results

| Method | Rows evaluated | Flagged | Flag rate |
|---|---:|---:|---:|
| IQR baseline | {int(iqr.rows_evaluated):,} | {int(iqr.anomalies_flagged):,} | {iqr.anomaly_rate_percent:.2f}% |
| Isolation Forest | {int(iso.rows_evaluated):,} | {int(iso.anomalies_flagged):,} | {iso.anomaly_rate_percent:.2f}% |
| Union of methods | {int(union.rows_evaluated):,} | {int(union.anomalies_flagged):,} | {union.anomaly_rate_percent:.2f}% |

Overlap between methods: {summary['overlap_between_methods']:,} transactions.

The Isolation Forest flag rate is close to the configured 2% contamination. It must not be interpreted as the true rate of anomalous or fraudulent transactions.

## 5. Review sample analysis
The top-5,000 Isolation Forest review sample showed:
- Matching-key duplicate-like rate: {duplicate_rate:.2f}%.
- Most represented customers in this review sample: {', '.join(f'{idx}: {int(val)} rows' for idx, val in top_customers.items())}.
- Most represented products: {', '.join(f'{idx[0]} ({int(val)} rows)' for idx, val in top_products.items())}.

Customer 18102 represented 932 of the top 5,000 review rows (18.64%). This may reflect recurring wholesale purchasing behaviour. It is not sufficient evidence of misconduct. Product 22423 appeared 500 times in the review sample; high representation can reflect product popularity and repeated unusual scores.

Matching invoice/product/quantity/price/customer keys are candidates for duplicate review, not proof of invalid records. Original records were preserved.

## 6. Model selection and interpretation
Isolation Forest is the more practical candidate for prioritizing a smaller set of transactions for human review. The IQR baseline remains useful as a transparent comparator but flags nearly one-third of the eligible population under its current OR rule. The union is not recommended as a final review queue because it inherits the broad IQR volume.

## 7. Limitations
1. No verified anomaly labels are available; supervised classification metrics cannot be computed.
2. Contamination is a configuration choice, not measured ground truth.
3. The model is trained on a reproducible sample of 200,000 rows.
4. High-volume customer and product behaviour may be legitimate.
5. Duplicate-like matching keys do not prove data duplication.
6. Results require human review and feedback before operational decisions.

## 8. Output artefacts
- `models/isolation_forest_transactions.joblib`
- `reports/metrics/anomaly_model_comparison.csv`
- `reports/metrics/anomaly_top5000_transactions.csv`
- `reports/metrics/anomaly_detection_summary.json`
- `notebooks/08_anomaly_detection.ipynb`

## Conclusion
The project demonstrates an unsupervised anomaly-detection workflow with a transparent baseline, reproducible model training, full-population scoring, and review-oriented outputs. It is a portfolio prototype, not a production fraud detection system.
"""
    report_path = DOCS_DIR / "ANOMALY_DETECTION_REPORT.md"
    report_path.write_text(report, encoding="utf-8")

    print("NOTEBOOK CREATED:", notebook_path)
    print("NOTEBOOK CELLS:", len(cells))
    print("REPORT CREATED:", report_path)
    print("REPORT SIZE:", report_path.stat().st_size, "bytes")

if __name__ == "__main__":
    main()
