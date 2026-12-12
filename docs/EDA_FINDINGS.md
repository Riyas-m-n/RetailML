# RetailML — Exploratory Data Analysis Findings

## 1. Project and Dataset

- Project: RetailML
- Dataset: UCI Online Retail II
- Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Original records: 1,067,371
- Original columns: 8
- Combined dataset columns: 10
- Date range: 1 December 2009 – 9 December 2011
- Countries: 43
- Original workbook: online_retail_II.xlsx

## 2. Data Quality Findings

| Issue | Records | Percentage / Notes |
|---|---:|---|
| Missing customer IDs | 243,007 | 22.77% |
| Missing descriptions | 4,382 | 0.41% |
| Exact duplicate rows | 12,133 | 1.14% |
| Cancellation invoice rows | 19,494 | Invoice prefix C |
| Negative quantity rows | 22,950 | Includes returns and adjustments |
| Negative price rows | 5 | Bad-debt entries |

No missing invoice dates were found.

## 3. Revenue Analysis

| Measure | Value |
|---|---:|
| Net revenue across all transaction lines | 19,287,250.57 |
| Positive line revenue | 20,972,968.14 |
| Negative line revenue | -1,685,717.57 |

Currency is not assumed because the source dataset does not establish a currency unit for these figures.

## 4. Duplicate Investigation

- Exact duplicate rows: 12,133.
- Rows involved in duplicate groups: 23,430.
- Removing exact duplicates would remove 12,133 rows.
- Revenue would decrease by 55,450.05.
- Invoice and customer counts remain unchanged in the deduplication experiment.

Decision: Preserve the original records. A deduplicated version may be evaluated separately because repeated transaction lines cannot automatically be assumed to be errors.

## 5. Returns and Extreme Transactions

- Cancellation invoice prefixes do not identify every negative-quantity transaction.
- Some negative quantities have no C prefix.
- Some cancellation-prefixed records do not have negative quantities.
- Extreme positive and negative transactions were found with matching quantities and opposite revenue values.
- Some zero-price negative transactions describe damaged, lost, discarded or corrected goods.

Decision: Preserve these transactions and classify them separately rather than deleting them using arbitrary quantity thresholds.

## 6. Accounting and Non-Merchandise Entries

Identified categories include:

- Bad-debt adjustments.
- Postage.
- Manual charges.
- Zero-value adjustments.
- Missing product descriptions.

Five negative-price entries were associated with bad-debt adjustments. Six records were classified under bad debt after inspecting stock code B, including a positive-price adjustment.

Decision: Keep accounting and non-merchandise entries in the complete dataset, but separate them from ordinary merchandise analysis.

## 7. Product Findings

Top product by revenue in the initial analysis:

- Stock code: 22423
- Product: REGENCY CAKESTAND 3 TIER
- Revenue: 344,563.25

Manual charges, postage and exceptional transactions can appear among high-revenue stock codes. These should not be interpreted as ordinary products.

An extreme PAPER CRAFT LITTLE BIRDIE transaction was later reversed by a matching negative transaction. Both records are retained.

## 8. Country Findings

- United Kingdom revenue: 17,870,977.78.
- United Kingdom is the dominant market, representing approximately 92.7% of net revenue.
- Netherlands showed comparatively high revenue relative to its order count.
- Some countries have incomplete customer identification.

Country-level customer analysis must account for missing customer IDs.

## 9. Outlier Investigation

Initial IQR-based outlier candidates:

| Column | Candidate records |
|---|---:|
| Quantity | 111,341 |
| Unit price | 81,633 |
| Line revenue | 85,726 |

Decision: Do not automatically remove statistical outliers. They may represent bulk orders, returns, accounting entries or exceptional transactions.

## 10. Transaction Classification

The reusable classification pipeline produced:

| Category | Records |
|---|---:|
| Positive merchandise transaction | 1,037,466 |
| Cancellation or return | 18,724 |
| Missing description | 4,382 |
| Postage | 3,559 |
| Manual charge | 1,426 |
| Zero-value positive adjustment | 1,040 |
| Zero-value negative adjustment | 768 |
| Bad-debt adjustment | 6 |
| Total | 1,067,371 |

Classification is rule-based and should be treated as a documented analytical approximation, not ground truth.

## 11. Data Cleaning Decisions

1. Preserve the original combined dataset.
2. Do not automatically remove exact duplicates.
3. Retain cancellation and return records.
4. Separate accounting adjustments and non-merchandise charges.
5. Preserve zero-value operational records.
6. Do not invent missing product descriptions.
7. Retain records with missing customer IDs for general sales analysis.
8. Exclude or handle missing customer IDs appropriately in customer-level modelling.
9. Investigate outliers rather than deleting them automatically.
10. Use task-specific datasets for different modelling objectives.

## 12. Known Limitations

- Customer IDs are missing for 22.77% of records.
- Exact duplicate records may affect sales and customer features.
- Transaction classification is heuristic.
- The dataset covers a historical period and should not be treated as current retail behaviour.
- Revenue currency should not be assumed.
- Customer churn must be defined using an explicit inactivity window.
- Time-series and predictive models must use chronological splits to avoid information leakage.

## 13. Generated Project Artifacts

- data/interim/online_retail_combined.parquet
- data/processed/transactions_classified.parquet
- data/processed/sales.parquet
- data/processed/returns_adjustments.parquet
- data/processed/charges.parquet
- data/processed/missing_descriptions.parquet
- reports/metrics/data_quality_summary.json
- reports/metrics/data_quality_by_column.csv
- reports/metrics/classification_summary.csv
- reports/metrics/validation_report.json

## 14. EDA Conclusion

The dataset is suitable for developing a retail analytics and machine learning portfolio prototype after task-specific preparation.

The original records remain preserved, transaction categories are documented, and the classification pipeline has passed row-count and revenue reconciliation checks.

Further validation is required before individual datasets are used for predictive modelling.
