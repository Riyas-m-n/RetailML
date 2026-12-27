import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from retailml_config import PROCESSED_DATA_DIR, MODELS_DIR, METRICS_DIR


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = MODELS_DIR / "bilstm_sentiment"

CHECKPOINT_PATH = MODEL_DIR / "bilstm_best_model.pt"
SEQUENCE_PATH = PROCESSED_DATA_DIR / "sentiment_sequences.npz"

METRICS_PATH = METRICS_DIR / "bilstm_test_metrics.json"
CONFUSION_PATH = METRICS_DIR / "bilstm_confusion_matrix.csv"
PREDICTIONS_PATH = METRICS_DIR / "bilstm_test_predictions.csv"


class BiLSTMSentiment(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, dropout):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.relu = nn.ReLU()
        self.output = nn.Linear(64, 1)

    def forward(self, x, lengths):

        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        combined = torch.cat(
            (hidden[-2], hidden[-1]),
            dim=1
        )

        x = self.dropout(combined)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)

        return self.output(x).squeeze(1)


def main():

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)

    print("\nLoading test sequences...")

    data = np.load(SEQUENCE_PATH)

    X_test = data["X_test"]
    y_test = data["y_test"]

    test_indices = data["test_indices"]

    print("Test reviews:", len(X_test))

    dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.long),
        torch.tensor(y_test, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    print("\nLoading best checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = BiLSTMSentiment(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        dropout=checkpoint["dropout"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Best training epoch:", checkpoint["best_epoch"])
    print("Best validation F1:", checkpoint["best_validation_f1"])

    actual = []
    probabilities = []

    print("\nRunning test evaluation...")

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)
            lengths = (X_batch != 0).sum(dim=1).clamp(min=1)

            logits = model(X_batch, lengths)
            probs = torch.sigmoid(logits)

            actual.extend(y_batch.numpy())
            probabilities.extend(probs.cpu().numpy())

    actual = np.asarray(actual, dtype=int)
    probabilities = np.asarray(probabilities)

    predicted = (probabilities >= 0.5).astype(int)

    metrics = {
        "model": "BiLSTM",
        "best_epoch": int(checkpoint["best_epoch"]),
        "validation_f1": float(checkpoint["best_validation_f1"]),
        "test_accuracy": float(accuracy_score(actual, predicted)),
        "test_precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "test_recall": float(
            recall_score(actual, predicted, zero_division=0)
        ),
        "test_f1": float(
            f1_score(actual, predicted, zero_division=0)
        ),
        "test_roc_auc": float(
            roc_auc_score(actual, probabilities)
        ),
        "test_pr_auc": float(
            average_precision_score(actual, probabilities)
        ),
        "threshold": 0.5,
        "test_samples": int(len(actual))
    }

    cm = confusion_matrix(actual, predicted, labels=[0, 1])

    confusion_df = pd.DataFrame(
        cm,
        index=["Actual_Negative", "Actual_Positive"],
        columns=["Predicted_Negative", "Predicted_Positive"]
    )

    confusion_df.to_csv(CONFUSION_PATH)

    predictions_df = pd.DataFrame({
        "source_row_index": test_indices,
        "actual_label": actual,
        "predicted_label": predicted,
        "positive_probability": probabilities
    })

    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nBI-LSTM TEST RESULTS")
    print("--------------------")

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\nCONFUSION MATRIX")
    print(confusion_df)

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            actual,
            predicted,
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

    print("\nSaved:")
    print(METRICS_PATH)
    print(CONFUSION_PATH)
    print(PREDICTIONS_PATH)


if __name__ == "__main__":
    main()