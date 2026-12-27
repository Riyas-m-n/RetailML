# RetailML — Retail Intelligence & Predictive Analytics Platform

An end-to-end data analytics and machine learning portfolio project focused on retail transactions, customer intelligence, sales forecasting, product recommendations, anomaly detection and customer review sentiment analysis.

## Project Overview

RetailML demonstrates how data analytics and machine learning can be applied to retail business problems.

The project covers:
- Data profiling and quality assessment
- Data cleaning and transaction classification
- Exploratory data analysis (EDA)
- Customer and product feature engineering
- Customer segmentation and retention prediction
- Sales forecasting and 90-day customer value prediction
- Product recommendation (TF-IDF item-based collaborative filtering)
- Anomaly detection
- Natural language processing (NLP)
- Deep learning model development and evaluation (BiLSTM)

## Project Modules

| Notebook | Module | Description |
|---|---|---|
| [01](notebooks/01_retail_eda.ipynb) | Retail EDA | Data profiling and exploratory analysis |
| [02](notebooks/02_data_cleaning.ipynb) | Data Cleaning | Transaction classification and revenue reconciliation |
| [03](notebooks/03_feature_engineering.ipynb) | Feature Engineering | Customer and product features |
| [04](notebooks/04_customer_segmentation.ipynb) | Customer Segmentation | RFM analysis and K-Means clustering |
| [05](notebooks/05_sales_forecasting.ipynb) | Sales Forecasting | Daily revenue prediction analysis (0/11 code cells executed; no saved outputs) |
| [06](notebooks/06_customer_value_prediction.ipynb) | Customer Value Prediction | 90-day future revenue estimation |
| [07](notebooks/07_product_recommendation.ipynb) | Product Recommendation | TF-IDF item-based collaborative filtering |
| [08](notebooks/08_anomaly_detection.ipynb) | Anomaly Detection | Unusual transaction pattern identification |
| [09](notebooks/09_customer_review_sentiment_analysis.ipynb) | Sentiment Analysis | Traditional machine learning for review classification |
| [10](notebooks/10_deep_learning_sentiment.ipynb) | Deep Learning NLP | BiLSTM sentiment classification results and comparison |

Customer retention (churn) prediction is implemented in `src/` and documented in [CHURN_MODEL_REPORT.md](docs/CHURN_MODEL_REPORT.md). There is no separate churn notebook.

## Selected Model Results

| Problem | Model | Evaluation |
|---|---|---:|
| Customer Segmentation | K-Means (`k=3`) | Silhouette: 0.3492 |
| Churn Prediction | Random Forest | Test F1: 0.8023 |
| Sales Forecasting | XGBoost | WAPE: 29.51% |
| Customer Value Prediction | Two-stage Random Forest + XGBoost | WAPE: 83.83% |
| Product Recommendation | TF-IDF Item-Based CF | Precision@10: 0.0553 |
| Anomaly Detection | Isolation Forest | 2.03% flagged |
| Sentiment Analysis | Linear SVM | Test F1: 0.9787 |
| Deep Learning Sentiment | BiLSTM | Test F1: 0.9705 |

**Evaluation notes:**
- Churn F1 uses a validation-selected classification threshold (`0.2915`, saved in `configs/churn_threshold.json` and `models/churn_threshold.json`).
- Forecasting uses rolling one-day-ahead evaluation on a chronological 80/20 split.
- Customer value prediction combines a Random Forest purchase classifier with an XGBoost conditional revenue regressor to estimate 90-day future revenue, not lifetime profit.
- Product recommendation uses TF-IDF weighting with cosine similarity on customer-product interactions, evaluated on a chronological holdout (`1 October 2011`).
- Anomaly detection identifies unusual patterns (`contamination=0.02`), not confirmed fraud.
- Two classical sentiment scripts exist: `src/models/train_sentiment_models.py` is an earlier **80/20** stratified split experiment (`sentiment_model_comparison.csv`, Linear SVM F1 `0.9762`, `sentiment_best_model.joblib`), while `src/models/evaluate_sentiment_models.py` is the final **70/15/15** stratified split experiment reported in this README (`sentiment_validation_comparison.csv`, Linear SVM validation F1 `0.9751`; `sentiment_final_test_metrics.csv`, test F1 `0.9787`, `sentiment_validated_best_model.joblib`).
- Linear SVM and BiLSTM sentiment models are evaluated on the same held-out test split (6,758 reviews).

Results are specific to the datasets and evaluation configurations used.

## Datasets & Local Placement

Datasets and trained model artifacts are excluded from Git (see [.gitignore](.gitignore)).

### 1. UCI Online Retail II

- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- **Expected local file:** `data/raw/online_retail_II.xlsx`
- **Combined records:** 1,067,371 across two worksheets (`Year 2009-2010`, `Year 2010-2011`)
- **Used for:** Modules 01–08 and churn prediction.

You can extract and inspect the downloaded ZIP archive using the helper script (from the repository root, after editable installation):

```bash
python scripts/inspect_dataset.py --zip-path /path/to/online+retail+ii.zip
```

Optional flag: `--output-dir` (defaults to `retailml_config.RAW_DATA_DIR`, i.e., `data/raw/`). If `data/raw/online_retail_II.xlsx` already exists, running `python scripts/inspect_dataset.py` skips extraction and inspects the worksheets.

### 2. Amazon Reviews 2023 — Electronics

- **Source:** [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- **Sample:** First 50,000 source records from the Electronics category; 45,051 deduplicated labelled reviews (neutral 3-star reviews removed; ratings 1–2 → `0`, ratings 4–5 → `1`).
- **Local files used in this repository:**
  - `data/external/amazon_electronics_reviews_50k.csv` (raw 50k sample)
  - `data/processed/amazon_electronics_sentiment_deduplicated.csv` (required input for `src/models/train_sentiment_models.py`, `src/models/evaluate_sentiment_models.py`, `src/models/analyze_sentiment_errors.py`, `src/features/prepare_sentiment_sequences.py`, and Notebook 09)
- **Important:** These datasets are separate. Amazon reviews are not linked to UCI Online Retail II transactions because their customer and product identities do not correspond.

### Generated vs. Pre-Existing Datasets

| File | Status | Produced by |
|---|---|---|
| `data/raw/online_retail_II.xlsx` | **Must exist** (manual download) | UCI source / `scripts/inspect_dataset.py` |
| `data/external/amazon_electronics_reviews_50k.csv` | **Must exist** (not generated by repo scripts) | Prepared externally from Hugging Face Electronics JSONL |
| `data/processed/amazon_electronics_sentiment.csv` | **Pre-existing / intermediate** (not generated by repo scripts) | Intermediate labelled dataset prior to deduplication; not directly read by current training scripts |
| `data/processed/amazon_electronics_sentiment_deduplicated.csv` | **Must exist** (not generated by repo scripts) | Prepared externally (deduplication & star-rating labelling) |
| `data/interim/online_retail_combined.parquet` | Generated | `src/data/prepare_data.py` |
| `data/processed/transactions_classified.parquet`, `sales.parquet`, `returns_adjustments.parquet`, `charges.parquet`, `missing_descriptions.parquet` | Generated | `src/data/clean_transactions.py` |
| `data/processed/customer_features.parquet`, `product_features.parquet`, `rfm_scaled.parquet` | Generated | `src/features/customer_features.py`, `product_features.py`, `prepare_rfm.py` |
| `data/processed/customer_segments.parquet` | Generated | `src/models/customer_segmentation.py` |
| `data/processed/churn_dataset.parquet` | Generated | `src/features/build_churn_dataset.py` |
| `data/processed/daily_sales.parquet`, `forecasting_features.parquet` | Generated | `src/features/build_sales_timeseries.py`, `build_forecasting_features.py` |
| `data/processed/clv_dataset.parquet`, `clv_train.parquet`, `clv_test.parquet` | Generated | `src/features/build_clv_dataset.py`, `scripts/split_clv_data.py` |
| `data/processed/recommendation_train.parquet`, `recommendation_test.parquet` | Generated | `scripts/build_recommendation_dataset.py` |
| `data/processed/anomaly_transaction_features.parquet`, `anomaly_customer_profiles.parquet`, `anomaly_operational_events.parquet` | Generated | `scripts/build_anomaly_dataset.py` |
| `data/processed/sentiment_sequences.npz` | Generated | `src/features/prepare_sentiment_sequences.py` |

*(Note: No script in this repository currently converts the raw Amazon Electronics JSONL file into `amazon_electronics_sentiment_deduplicated.csv`. Place that prepared file in `data/processed/` before running sentiment training, sequence preparation, or Notebook 09.)*

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python 3.10 |
| Data Analysis | Pandas, NumPy, SciPy, PyArrow, OpenPyXL |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, Joblib |
| Deep Learning | PyTorch |
| NLP | TF-IDF, Linear SVM, Logistic Regression, BiLSTM |
| Development | JupyterLab, IPython, nbformat, Git, GitHub |
| Testing | Pytest |

## Repository Structure

```text
RetailML/
├── app/                   # Planned Streamlit app (currently empty)
├── configs/               # Tracked configuration (churn_threshold.json)
├── data/
│   ├── raw/               # UCI Online Retail II workbook (gitignored)
│   ├── interim/           # Combined Parquet dataset (gitignored)
│   ├── processed/         # Feature & modelling datasets (gitignored)
│   └── external/          # Amazon reviews sample (gitignored)
├── deployment/            # Planned deployment configs (currently empty)
├── docs/                  # Technical reports for all completed modules
├── logs/                  # Local logs (gitignored, currently empty)
├── models/                # Trained model artifacts & metadata (gitignored)
├── notebooks/             # 10 analytical and results notebooks
├── reports/
│   ├── figures/           # Saved PNG visualizations
│   └── metrics/           # Saved CSV/JSON evaluation outputs
├── scripts/               # Dataset prep, validation, clustering, anomaly & generator scripts
├── src/
│   ├── api/               # Planned FastAPI service (currently empty)
│   ├── data/              # Data ingestion and transaction classification
│   ├── features/          # Feature engineering and sequence preparation
│   ├── models/            # Training, tuning, evaluation and interpretation modules
│   ├── pipelines/         # Planned orchestration pipelines (currently empty)
│   └── retailml_config/   # Centralized project path configuration
├── tests/                 # Pytest unit tests
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Project Documentation

Detailed reports are available in `docs/`.

| Report | Description |
|---|---|
| [EDA Findings](docs/EDA_FINDINGS.md) | Exploratory analysis and data quality |
| [Churn Model](docs/CHURN_MODEL_REPORT.md) | Customer retention prediction |
| [Sales Forecasting](docs/SALES_FORECASTING_REPORT.md) | Forecasting methodology and results |
| [CLV Model](docs/CLV_MODEL_REPORT.md) | 90-day customer value prediction |
| [Product Recommendation](docs/PRODUCT_RECOMMENDATION_REPORT.md) | Recommendation methodology and evaluation |
| [Anomaly Detection](docs/ANOMALY_DETECTION_REPORT.md) | Transaction anomaly analysis |
| [Sentiment Analysis](docs/SENTIMENT_ANALYSIS_REPORT.md) | Traditional NLP evaluation |
| [Deep Learning Sentiment](docs/DEEP_LEARNING_SENTIMENT_REPORT.md) | BiLSTM architecture and evaluation |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Riyas-m-n/RetailML.git
cd RetailML
```

### 2. Create and activate the Conda environment (Python 3.10)

```bash
conda create -n retailml python=3.10 -y
conda activate retailml
```

### 3. Install dependencies and editable package

```bash
pip install -r requirements.txt
pip install -e .
```

`pyproject.toml` configures `src/` as the package root so modules such as `retailml_config`, `data.clean_transactions`, `features.*`, and `models.*` are importable regardless of working directory.

### 4. Register the Jupyter kernel (optional, for named `retailml` kernel)

```bash
python -m ipykernel install --user --name retailml --display-name "Python (retailml)"
```

### 5. Verify installation

```bash
python -m pip check
python -m pytest -v
```

### PyTorch CPU / GPU Notes

- `requirements.txt` lists plain `torch` without pinning a specific compute platform. The installed build and CUDA availability depend on the PyTorch release and package source. For a specific CPU or CUDA build, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). The local environment used for this project has PyTorch `2.11.0+cu128` on an NVIDIA GeForce RTX 3050 A Laptop GPU.
- `src/models/train_bilstm_sentiment.py` and `src/models/evaluate_bilstm_sentiment.py` automatically select `cuda` when available and fall back to `cpu` otherwise (`torch.device("cuda" if torch.cuda.is_available() else "cpu")`). CPU training of 12 epochs will be noticeably slower than GPU training.
- Notebook [10_deep_learning_sentiment.ipynb](notebooks/10_deep_learning_sentiment.ipynb) only reads saved metrics, history, and predictions and **does not require PyTorch**.

## Execution Order

Run all Python commands below from the **repository root** with the `retailml` environment activated. *(Warning: these commands re-run the pipelines and overwrite existing datasets, trained models, saved metrics in `reports/metrics/`, figures in `reports/figures/`, and tracked Markdown reports in `docs/CHURN_MODEL_REPORT.md`, `docs/SALES_FORECASTING_REPORT.md`, and `docs/CLV_MODEL_REPORT.md`. Skip steps for artifacts you want to preserve.)*

### A. Data Preparation (Online Retail II)

1. `python scripts/inspect_dataset.py --zip-path /path/to/online+retail+ii.zip` — extract/inspect raw workbook into `data/raw/online_retail_II.xlsx`.
2. `python src/data/prepare_data.py` — combine both sheets into `data/interim/online_retail_combined.parquet` and save data-quality reports.
3. `python src/data/clean_transactions.py` — classify transactions and generate `sales.parquet`, `returns_adjustments.parquet`, `charges.parquet`, and `missing_descriptions.parquet`.
4. `python scripts/validate_data.py` — reconcile row counts and revenue; writes `classification_summary.csv` and `validation_report.json`.

### B. Core Features & Modules

| Module | Commands (in order) |
|---|---|
| Feature Engineering | `python src/features/customer_features.py` → `python src/features/product_features.py` → `python scripts/validate_features.py` |
| Customer Segmentation | Requires Feature Engineering (`customer_features.parquet`) → `python src/features/prepare_rfm.py` → `python scripts/evaluate_clusters.py` → `python src/models/customer_segmentation.py` |
| Churn Prediction | `python src/features/build_churn_dataset.py` → `python src/models/train_churn_models.py` → `python src/models/tune_churn_threshold.py` → `python src/models/interpret_churn_model.py` → `python scripts/create_churn_report.py` *(Note: `interpret_churn_model.py` and `create_churn_report.py` read `configs/churn_threshold.json`, not `models/churn_threshold.json`.)* |
| Sales Forecasting | `python src/features/build_sales_timeseries.py` → `python src/features/build_forecasting_features.py` → `python scripts/evaluate_forecast_baselines.py` → `python src/models/train_sales_forecasting.py` → `python src/models/analyze_sales_forecasting.py` → `python scripts/create_forecasting_report.py` |
| Customer Value (CLV) | `python src/features/build_clv_dataset.py` → `python scripts/split_clv_data.py` → `python src/models/train_clv_purchase_model.py` → `python src/models/train_clv_revenue_model.py` → `python src/models/evaluate_clv_combined.py` → `python src/models/evaluate_clv_final.py` → `python src/models/analyze_clv_final.py` → `python scripts/create_clv_report.py` |
| Product Recommendation | `python scripts/build_recommendation_dataset.py` → `python src/models/train_product_recommender.py` → `python src/models/tune_product_recommender.py` → `python src/models/build_final_recommender.py` → `python scripts/validate_recommender.py` |
| Anomaly Detection | `python scripts/build_anomaly_dataset.py` → `python scripts/train_anomaly_models.py` |
| Sentiment (Classical ML) | Requires `data/processed/amazon_electronics_sentiment_deduplicated.csv` → `python src/models/evaluate_sentiment_models.py` → `python src/models/interpret_sentiment_model.py` → `python src/models/plot_sentiment_features.py` → `python src/models/analyze_sentiment_errors.py` *(see note below on the earlier 80/20 experiment)* |
| Sentiment (BiLSTM) | Requires `data/processed/amazon_electronics_sentiment_deduplicated.csv` → `python src/features/prepare_sentiment_sequences.py` → `python src/models/train_bilstm_sentiment.py` → `python src/models/evaluate_bilstm_sentiment.py` |

Additional inspection/generator helpers exist in `scripts/` (e.g., `inspect_*.py`, `analyze_*.py`, `split_forecasting_data.py`, `validate_clv_window.py`, `create_*_notebook.py`, `generate_module10_notebook.py`). Run the `create_*_notebook.py` scripts only if you intentionally want to regenerate a notebook file.

### C. Launching JupyterLab & Notebook Order

```bash
python -m jupyterlab
```

Most notebooks are **analysis and reporting notebooks** that read saved Parquet/CSV/JSON artifacts produced by the scripts above (exception: `02_data_cleaning.ipynb` also writes classified/analytical Parquet files when executed). Recommended reading/execution order:

1. `01_retail_eda.ipynb` (after `prepare_data.py`)
2. `02_data_cleaning.ipynb` (after `prepare_data.py`; writes processed transaction Parquet files)
3. `03_feature_engineering.ipynb` (after feature engineering scripts)
4. `04_customer_segmentation.ipynb` (after segmentation scripts)
5. `05_sales_forecasting.ipynb` (after forecasting scripts; read-only analysis, no model training, 0/11 code cells executed, no saved outputs)
6. `06_customer_value_prediction.ipynb` (after CLV scripts)
7. `07_product_recommendation.ipynb` (after recommendation scripts)
8. `08_anomaly_detection.ipynb` (after anomaly scripts)
9. `09_customer_review_sentiment_analysis.ipynb` (after classical sentiment scripts)
10. `10_deep_learning_sentiment.ipynb` (after BiLSTM scripts; read-only, does not require PyTorch)

## Known Environment Restrictions & Troubleshooting

- **Windows Application Control / PyArrow DLL block:** On managed Windows machines, Application Control policies may block PyArrow's native `_fs` DLL (`ImportError: DLL load failed while importing _fs: An Application Control policy has blocked this file`), preventing `pandas.read_parquet` / `to_parquet` from running until the policy permits the DLL or you run in an unrestricted environment.
- **Notebook kernel selection:** Notebooks were saved with mixed kernel names (`retailml` and `python3`). If Jupyter prompts for a missing kernel, select your active `retailml` Python environment.
- **Working directory:** Notebooks 01–06 and 09–10 resolve `ROOT` whether started from the repository root or `notebooks/`. Notebooks 07–08 and `scripts/validate_features.py` rely on `retailml_config` from the editable install (`pip install -e .`).
- **Missing Amazon preprocessing script:** The repository does not include the script that downloaded and deduplicated `amazon_electronics_reviews_50k.csv` into `amazon_electronics_sentiment_deduplicated.csv`; the prepared CSV must already be present in `data/processed/` to re-run Modules 09 and 10.
- **Unused packages in `requirements.txt`:** `streamlit`, `fastapi`, `uvicorn`, `mlflow`, `sqlalchemy`, and `requests` are currently listed for planned future work and are not imported by existing modules.

## Limitations

- Churn represents a two-month purchase inactivity proxy, not confirmed permanent churn.
- Customer value prediction estimates 90-day future revenue, not actual lifetime profit.
- Anomaly detection identifies unusual patterns and does not establish fraud.
- Product recommendations are evaluated using a chronological holdout.
- Sentiment labels are derived from star ratings, not manually annotated.
- The Amazon Electronics sample uses the first 50,000 source records rather than a random sample of the full dataset.
- Model performance may vary on other datasets and future transactions.

## Project Status

**Implemented:**
- End-to-end data profiling, cleaning, validation, and feature engineering pipelines (`src/data/`, `src/features/`, `scripts/`).
- Model training, tuning, evaluation, and interpretation modules (`src/models/`).
- Ten analytical and results notebooks (`notebooks/` — 9 with saved outputs; `05_sales_forecasting.ipynb` has 0/11 code cells executed and no saved outputs).
- Eight technical reports (`docs/`), saved metrics and figures (`reports/`), and unit tests for transaction classification (`tests/test_data_pipeline.py`).

**Planned / Not yet implemented:**
- Interactive Streamlit dashboard (`app/` is currently empty).
- FastAPI model-serving integration (`src/api/` is currently empty).
- Orchestrated end-to-end pipelines (`src/pipelines/` is currently empty).
- Deployment and monitoring (`deployment/` is currently empty).

## Author

**Muhammed Riyas M N**

- GitHub: [Riyas-m-n](https://github.com/Riyas-m-n)
- Portfolio: [riyas-m-n.github.io](https://riyas-m-n.github.io/)

---

*RetailML is an educational and portfolio project demonstrating practical data analytics and machine learning workflows. It is not a production retail decision system.*
