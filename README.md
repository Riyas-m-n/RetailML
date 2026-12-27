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
- Sales forecasting and customer value prediction
- Product recommendation
- Anomaly detection
- Natural language processing (NLP)
- Deep learning model development and evaluation

## Project Modules

| Notebook | Module | Description |
|---|---|---|
| [01](notebooks/01_retail_eda.ipynb) | Retail EDA | Data profiling and exploratory analysis |
| [02](notebooks/02_data_cleaning.ipynb) | Data Cleaning | Transaction classification and revenue reconciliation |
| [03](notebooks/03_feature_engineering.ipynb) | Feature Engineering | Customer and product features |
| [04](notebooks/04_customer_segmentation.ipynb) | Customer Segmentation | RFM analysis and K-Means clustering |
| [05](notebooks/05_sales_forecasting.ipynb) | Sales Forecasting | Daily revenue prediction |
| [06](notebooks/06_customer_value_prediction.ipynb) | Customer Value Prediction | 90-day future revenue estimation |
| [07](notebooks/07_product_recommendation.ipynb) | Product Recommendation | TF-IDF item-based collaborative filtering |
| [08](notebooks/08_anomaly_detection.ipynb) | Anomaly Detection | Unusual transaction pattern identification |
| [09](notebooks/09_customer_review_sentiment_analysis.ipynb) | Sentiment Analysis | Traditional machine learning for review classification |
| [10](notebooks/10_deep_learning_sentiment.ipynb) | Deep Learning NLP | BiLSTM sentiment classification |

Customer retention prediction is documented separately in [CHURN_MODEL_REPORT.md](docs/CHURN_MODEL_REPORT.md).

## Selected Model Results

| Problem | Model | Evaluation |
|---|---|---:|
| Customer Segmentation | K-Means | Silhouette: 0.3492 |
| Churn Prediction | Random Forest | Test F1: 0.8023 |
| Sales Forecasting | XGBoost | WAPE: 29.51% |
| Customer Value Prediction | Two-stage Random Forest + XGBoost | WAPE: 83.83% |
| Product Recommendation | TF-IDF Item-Based CF | Precision@10: 0.0553 |
| Anomaly Detection | Isolation Forest | 2.03% flagged |
| Sentiment Analysis | Linear SVM | Test F1: 0.9787 |
| Deep Learning Sentiment | BiLSTM | Test F1: 0.9705 |

**Evaluation notes:**
- Churn F1 uses a validation-selected classification threshold.
- Forecasting uses rolling one-day-ahead evaluation.
- Customer value prediction estimates 90-day future revenue, not lifetime profit.
- Anomaly detection identifies unusual patterns, not confirmed fraud.
- Sentiment models use the same held-out test split.

Results are specific to the datasets and evaluation configurations used.

## Datasets

### 1. UCI Online Retail II

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

- Combined records: 1,067,371
- Two retail transaction periods
- Used for retail analytics, customer modelling, forecasting, recommendations and anomaly detection.

### 2. Amazon Reviews 2023 — Electronics

Source: [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)

- First 50,000 source records from the Electronics category.
- Final deduplicated labelled dataset: 45,051 reviews.
- Used for traditional ML and BiLSTM sentiment analysis.

**Important:** These datasets are separate. Amazon reviews are not linked to UCI retail transactions because their customer and product identities do not correspond.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Deep Learning | PyTorch |
| NLP | TF-IDF, Linear SVM, BiLSTM |
| Development | Jupyter Notebook, Git, GitHub |
| Testing | Pytest |

## Repository Structure

```text
RetailML/
├── app/
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── external/
├── deployment/
├── docs/
├── logs/
├── models/
├── notebooks/
├── reports/
│   ├── figures/
│   └── metrics/
├── scripts/
├── src/
│   ├── api/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── pipelines/
├── tests/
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

Clone the repository:

```bash
git clone https://github.com/Riyas-m-n/RetailML.git
cd RetailML
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

For notebook exploration:

```bash
python -m jupyterlab
```

Use Python 3.10 or a compatible environment with the project dependencies.

**Dataset setup:** Obtain the UCI Online Retail II and Amazon Reviews 2023 datasets from their respective sources. Place the required files in the expected `data/raw/` locations before running the relevant pipelines. The full Amazon Electronics source file is not required if using the prepared review sample.

## Limitations

- Churn represents a two-month purchase inactivity proxy, not confirmed permanent churn.
- Customer value prediction estimates 90-day future revenue, not actual lifetime profit.
- Anomaly detection identifies unusual patterns and does not establish fraud.
- Product recommendations are evaluated using a chronological holdout.
- Sentiment labels are derived from star ratings, not manually annotated.
- The Amazon Electronics sample uses the first 50,000 source records rather than a random sample of the full dataset.
- Model performance may vary on other datasets and future transactions.

## Project Status

**Completed:** Ten analytical and machine learning notebooks, model experiments, evaluation outputs and technical reports.

**Potential future improvements:**
- Interactive Streamlit dashboard
- FastAPI model-serving integration
- Deployment and monitoring
- Further model optimization and evaluation

## Author

**Muhammed Riyas M N**

- GitHub: [Riyas-m-n](https://github.com/Riyas-m-n)
- Portfolio: [riyas-m-n.github.io](https://riyas-m-n.github.io/)

---

*RetailML is an educational and portfolio project demonstrating practical data analytics and machine learning workflows. It is not a production retail decision system.*
