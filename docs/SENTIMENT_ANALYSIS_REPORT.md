# Module 9 — Customer Review Sentiment Analysis

## 1. Project Overview

This module develops a machine-learning model to classify customer product reviews as positive or negative using Natural Language Processing (NLP).

The project compares Logistic Regression and Linear Support Vector Machine (Linear SVM) using TF-IDF text features.

The selected model is Linear SVM.

## 2. Dataset

**Source:** Amazon Reviews 2023
**Dataset provider:** McAuley-Lab
**Category:** Electronics

The collected source file contained the first 50,000 records encountered in the Electronics JSONL file.

Important sampling limitation: this is a contiguous sample, not a random sample of the complete Electronics dataset.

The review dataset is separate from Online Retail II. The two datasets were not joined because their customer and product identifiers are incompatible.

### Final dataset

| Property | Value |
|---|---:|
| Initial collected records | 50,000 |
| Final deduplicated records | 45,051 |
| Positive reviews | 38,814 |
| Negative reviews | 6,237 |
| Total features/columns | 9 |

## 3. Data Cleaning and Sentiment Labelling

Sentiment labels were derived from star ratings:

- Ratings 1–2: Negative (0)
- Ratings 4–5: Positive (1)
- Rating 3: Neutral, excluded

Rows without usable review text were excluded.

Duplicate review text was investigated before model training. Conflicting duplicate-text groups were removed, and exact duplicate review texts were deduplicated.

Final dataset validation confirmed no missing review text or labels and no remaining duplicate review texts.

The labels are rating-derived proxies, not independent human annotations of review sentiment.

## 4. Feature Engineering

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert review text into numerical features.

Configuration:

- Maximum features: 100,000
- N-gram range: (1, 2)
- Minimum document frequency: 2
- Maximum document frequency: 0.95
- Sublinear term frequency: enabled
- Unicode accent stripping: enabled

Unigrams capture individual words, while bigrams capture two-word expressions and phrases.

## 5. Training and Evaluation Strategy

A stratified 70/15/15 split was used:

| Dataset | Records |
|---|---:|
| Training | 31,535 |
| Validation | 6,758 |
| Final test | 6,758 |
| Total | 45,051 |

Random state: 42.

Both models were trained on the training set. Model selection was based on validation F1.

The selected model was evaluated once on the untouched final test set.

### Validation comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM | 0.9571 | 0.9751 | 0.9751 | 0.9751 | 0.9804 | 0.9965 |
| Logistic Regression | 0.9439 | 0.9842 | 0.9502 | 0.9669 | 0.9789 | 0.9963 |

Linear SVM was selected because it achieved the highest validation F1.

## 6. Final Test Results

The selected Linear SVM achieved:

| Metric | Score |
|---|---:|
| Accuracy | 0.9633 |
| Precision | 0.9782 |
| Recall | 0.9792 |
| F1-score | 0.9787 |
| ROC-AUC | 0.9851 |
| PR-AUC | 0.9971 |

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 809 | 127 |
| Positive | 121 | 5,701 |

The model correctly classified 6,510 of 6,758 test reviews.

Classification report:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.87 | 0.86 | 0.87 | 936 |
| Positive | 0.98 | 0.98 | 0.98 | 5,822 |

## 7. Model Interpretation

The Linear SVM coefficients were examined to identify terms associated with positive and negative predictions.

### Strong positive features

Examples include:

- great
- love
- perfect
- good
- works
- nice
- easy
- best
- excellent
- amazing

### Strong negative features

Examples include:

- not
- useless
- two stars
- disappointed
- poor
- disappointing
- not worth
- one star
- not happy
- broken

These coefficients represent learned model associations, not causal relationships.

The feature importance visualization is saved at:

`reports/figures/sentiment_feature_importance.png`

Detailed feature lists are available in:

- `reports/metrics/sentiment_top_positive_features.csv`
- `reports/metrics/sentiment_top_negative_features.csv`

## 8. Error Analysis

The final test set contained 248 misclassified reviews.

| Error type | Count |
|---|---:|
| False positives | 127 |
| False negatives | 121 |
| Total errors | 248 |

False positives are negative-labelled reviews predicted as positive.

False negatives are positive-labelled reviews predicted as negative.

Some reviews contain mixed opinions, sarcasm, product-specific context, or wording that does not align with the star rating.

The error examples are saved in:

`reports/metrics/sentiment_misclassified_reviews.csv`

The confusion table in the notebook's error-analysis section contains only misclassified reviews. It should not be confused with the full test confusion matrix in Section 6.

## 9. Business Applications

Potential applications include:

- Summarizing positive and negative customer feedback.
- Identifying recurring dissatisfaction themes.
- Supporting product and customer-experience analysis.
- Prioritizing reviews for manual investigation.
- Monitoring customer feedback trends.

The model can support review analysis and prioritization, but should not replace human review of important customer feedback.

## 10. Limitations

1. The collected 50,000 records are the first records in the source file, not a random sample of all Electronics reviews.
2. Sentiment labels are derived from star ratings rather than human text annotations.
3. Neutral three-star reviews were excluded.
4. The dataset is imbalanced toward positive reviews.
5. Exact duplicate texts were removed, but near-duplicates may remain.
6. The final test set comes from the same collected sample.
7. Results do not establish performance on the complete Amazon Electronics dataset or other product categories.
8. Strong test performance does not eliminate the need for external validation.

## 11. Conclusion

Linear SVM was selected using validation F1 and achieved a final test F1-score of 0.9787 and accuracy of 0.9633.

The results demonstrate strong sentiment classification performance on the collected dataset.

However, rating-derived labels, sample selection, class imbalance, and ambiguous reviews must be considered before applying the model to new review populations.

This module demonstrates an end-to-end NLP workflow covering data preparation, TF-IDF feature engineering, model comparison, validation-based selection, final evaluation, model interpretation, and error analysis.