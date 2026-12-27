# Module 10: Deep Learning for Customer Review Sentiment Analysis

## 1. Overview

This module extends the RetailML sentiment analysis work by implementing a Bidirectional Long Short-Term Memory (BiLSTM) neural network.

The objective is to evaluate whether a deep learning sequence model improves upon the TF-IDF and Linear Support Vector Machine (SVM) baseline developed in Module 9.

The BiLSTM was trained and evaluated using the same dataset and train-validation-test split as the classical NLP experiment.

## 2. Dataset

- Dataset: Amazon Reviews 2023 - Electronics
- Processed reviews: 45,051
- Training samples: 31,535
- Validation samples: 6,758
- Test samples: 6,758
- Random state: 42
- Negative label: 0
- Positive label: 1

The dataset contains the first 50,000 records retrieved from the Electronics review source, not a random sample of the complete source.

Three-star neutral reviews were excluded. Ratings of 1-2 were classified as negative and ratings of 4-5 as positive.

## 3. Text Preparation

Reviews were tokenized using a lowercase alphanumeric regular expression.

Vocabulary was learned exclusively from the training split to avoid vocabulary leakage.

Configuration:

| Parameter | Value |
|---|---:|
| Maximum vocabulary size | 40,000 |
| Actual vocabulary size | 18,084 |
| Minimum word frequency | 2 |
| Maximum sequence length | 256 |
| Padding | Post-padding |
| Truncation | Post-truncation |
| Padding token ID | 0 |
| Unknown token ID | 1 |

## 4. Model Architecture

A Bidirectional LSTM was implemented using PyTorch.

Architecture:

1. Embedding layer: 128 dimensions.
2. Bidirectional LSTM: 128 hidden units per direction.
3. Dropout: 0.3.
4. Fully connected layer: 64 units with ReLU activation.
5. Output layer: one logit for binary classification.

Packed sequences were used to avoid processing padded sequence positions as meaningful text.

## 5. Training Configuration

| Parameter | Value |
|---|---:|
| Framework | PyTorch |
| Device | NVIDIA RTX 3050 Laptop GPU |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Maximum epochs | 12 |
| Actual epochs | 12 |
| Best epoch | 12 |
| Gradient clipping | 1.0 |
| Random seed | 42 |

The model used BCEWithLogitsLoss with a positive-class weight of approximately 0.1607, as configured in the training implementation.

The best checkpoint was selected using validation F1.

Best validation F1: 0.9696.

## 6. BiLSTM Test Results

The saved best checkpoint was evaluated on the untouched test split using a classification threshold of 0.5.

| Metric | Score |
|---|---:|
| Accuracy | 0.9488 |
| Precision | 0.9627 |
| Recall | 0.9785 |
| F1-score | 0.9705 |
| ROC-AUC | 0.9655 |
| PR-AUC | 0.9915 |

Test samples: 6,758.

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 715 | 221 |
| Positive | 125 | 5,697 |

The model performed particularly well on positive reviews but had comparatively weaker negative-class performance.

## 7. Comparison with Classical Machine Learning

The following results compare the final test performance of the Module 9 Linear SVM and Module 10 BiLSTM.

Both models use the same 6,758-review test split.

| Metric | Linear SVM | BiLSTM |
|---|---:|---:|
| Accuracy | 0.9633 | 0.9488 |
| Precision | 0.9782 | 0.9627 |
| Recall | 0.9792 | 0.9785 |
| F1-score | 0.9787 | 0.9705 |
| ROC-AUC | 0.9851 | 0.9655 |
| PR-AUC | 0.9971 | 0.9915 |

### Findings

The TF-IDF and Linear SVM model outperformed the BiLSTM across all six reported test metrics.

The BiLSTM achieved competitive results, but its additional architectural complexity did not translate into better predictive performance on this dataset.

This demonstrates that traditional machine learning can remain highly competitive for sentiment classification, particularly when combined with effective TF-IDF features.

The comparison uses the saved classification predictions: the SVM's standard decision rule and the BiLSTM's 0.5 probability threshold. A separately tuned BiLSTM threshold was not evaluated.

## 8. Limitations

- Sentiment labels were derived from star ratings rather than manually annotated text.
- Neutral three-star reviews were excluded.
- The source sample contains the first 50,000 records rather than a random sample of the full review dataset.
- Class distribution is imbalanced toward positive reviews.
- The BiLSTM was evaluated at a fixed threshold of 0.5.
- The class weighting configuration should be reviewed in future experiments.
- Results may not generalize to other product categories, platforms, or review distributions.
- The dataset represents a historical sample and may not reflect current customer opinions.

## 9. Conclusion

The BiLSTM experiment successfully demonstrates the application of deep learning to customer review sentiment classification.

However, the TF-IDF and Linear SVM baseline remains the stronger model based on the reported test metrics.

Both approaches are retained as separate experiments in the RetailML project.

The experiment highlights an important model-selection principle: increased model complexity does not automatically produce better predictive performance.

## 10. Artifacts

- Training script: `src/models/train_bilstm_sentiment.py`
- Evaluation script: `src/models/evaluate_bilstm_sentiment.py`
- Sequence preparation: `src/features/prepare_sentiment_sequences.py`
- Best checkpoint: `models/bilstm_sentiment/bilstm_best_model.pt`
- Vocabulary: `models/bilstm_sentiment/vocabulary.json`
- Training metadata: `models/bilstm_sentiment/training_metadata.json`
- Sequence metadata: `models/bilstm_sentiment/sequence_metadata.json`
- Training history: `reports/metrics/bilstm_training_history.csv`
- Test metrics: `reports/metrics/bilstm_test_metrics.json`
- Confusion matrix: `reports/metrics/bilstm_confusion_matrix.csv`
- Test predictions: `reports/metrics/bilstm_test_predictions.csv`
