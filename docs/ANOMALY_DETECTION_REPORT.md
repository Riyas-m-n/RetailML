# RetailML — Transaction Anomaly Detection Report

## 1. Objective
Identify unusual retail merchandise transactions for investigation using a statistical IQR baseline and Isolation Forest. An anomaly flag is not proof of fraud, error, or misconduct.

## 2. Data
- Source feature rows: 1,037,466
- Administrative-code rows excluded from the merchandise model: 78
- Eligible merchandise rows scored: 1,037,388
- Training sample: 200,000
- Date coverage: 2009-12-01 to 2011-12-09
- Customer IDs missing from merchandise feature data: 22.6% (as observed during profiling)

Administrative stock codes such as ADJUST, ADJUST2, AMAZONFEE, BANK CHARGES and POST were kept out of the merchandise model. Operational events remain available in a separate dataset.

## 3. Methodology
### IQR baseline
The baseline flags a row if any of five transformed variables exceeds its 1.5-IQR fence: log quantity, log unit price, log line revenue, log invoice revenue, or price-to-product-median ratio. This OR rule is intentionally transparent but broad.

### Isolation Forest
- Training sample: 200,000
- Number of estimators: 200
- Contamination setting: 0.02
- Random state: 42
- Numeric missing values imputed with median inside the pipeline.
- Features standardized inside the pipeline.
- Model scores the full eligible merchandise population.

## 4. Results

| Method | Rows evaluated | Flagged | Flag rate |
|---|---:|---:|---:|
| IQR baseline | 1,037,388 | 338,569 | 32.64% |
| Isolation Forest | 1,037,388 | 21,026 | 2.03% |
| Union of methods | 1,037,388 | 339,029 | 32.68% |

Overlap between methods: 20,566 transactions.

The Isolation Forest flag rate is close to the configured 2% contamination. It must not be interpreted as the true rate of anomalous or fraudulent transactions.

## 5. Review sample analysis
The top-5,000 Isolation Forest review sample showed:
- Matching-key duplicate-like rate: 5.06%.
- Most represented customers in this review sample: 18102.0: 932 rows, 14646.0: 296 rows, 17450.0: 286 rows, 13694.0: 281 rows, 15769.0: 212 rows.
- Most represented products: 22423 (500 rows), 85099B (76 rows), 21258 (68 rows), 85123A (64 rows), 37370 (46 rows).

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
