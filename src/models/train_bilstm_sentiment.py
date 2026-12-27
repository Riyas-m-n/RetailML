import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from retailml_config import PROCESSED_DATA_DIR, MODELS_DIR, METRICS_DIR

# ---------------- CONFIGURATION ----------------

SEED = 42
BATCH_SIZE = 16
MAX_EPOCHS = 12
PATIENCE = 3
LEARNING_RATE = 0.001

EMBEDDING_DIM = 128
HIDDEN_DIM = 128
DROPOUT = 0.3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEQUENCE_PATH = PROCESSED_DATA_DIR / "sentiment_sequences.npz"
VOCAB_PATH = MODELS_DIR / "bilstm_sentiment" / "vocabulary.json"

MODEL_DIR = MODELS_DIR / "bilstm_sentiment"
CHECKPOINT_PATH = MODEL_DIR / "bilstm_best_model.pt"
HISTORY_PATH = METRICS_DIR / "bilstm_training_history.csv"
METADATA_PATH = MODEL_DIR / "training_metadata.json"

# ---------------- REPRODUCIBILITY ----------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(2)

# ---------------- MODEL ----------------

class BiLSTMSentiment(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_DIM,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=EMBEDDING_DIM,
            hidden_size=HIDDEN_DIM,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(DROPOUT)

        self.fc1 = nn.Linear(HIDDEN_DIM * 2, 64)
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

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        x = self.dropout(combined)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)

        return self.output(x).squeeze(1)


# ---------------- DATA LOADING ----------------

def create_loader(X, y, shuffle=False):

    X_tensor = torch.tensor(X, dtype=torch.long)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    dataset = TensorDataset(X_tensor, y_tensor)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )


def get_lengths(X):
    return np.maximum((X != 0).sum(axis=1), 1)


def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    actual = []
    predictions = []

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            lengths = (X_batch != 0).sum(dim=1).clamp(min=1)

            logits = model(X_batch, lengths)

            loss = criterion(logits, y_batch)

            probabilities = torch.sigmoid(logits)
            predicted = (probabilities >= 0.5).long()

            total_loss += loss.item() * len(y_batch)

            actual.extend(y_batch.cpu().numpy())
            predictions.extend(predicted.cpu().numpy())

    actual = np.asarray(actual, dtype=int)
    predictions = np.asarray(predictions, dtype=int)

    return {
        "loss": total_loss / len(actual),
        "accuracy": accuracy_score(actual, predictions),
        "precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "f1": f1_score(
            actual, predictions, zero_division=0
        )
    }


# ---------------- TRAINING ----------------

def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3, 2
            ),
            "GB"
        )

    print("\nLoading sequences...")

    data = np.load(SEQUENCE_PATH)

    X_train = data["X_train"]
    X_valid = data["X_valid"]

    y_train = data["y_train"]
    y_valid = data["y_valid"]

    train_lengths = get_lengths(X_train)
    valid_lengths = get_lengths(X_valid)

    train_loader = create_loader(
        X_train, y_train, shuffle=True
    )

    valid_loader = create_loader(
        X_valid, y_valid, shuffle=False
    )

    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    vocab_size = len(vocabulary)

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    # Balance the majority positive class.
    pos_weight = torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32,
        device=DEVICE
    )

    print("Training reviews:", len(X_train))
    print("Validation reviews:", len(X_valid))
    print("Vocabulary size:", vocab_size)
    print("Negative reviews:", negative_count)
    print("Positive reviews:", positive_count)
    print("Positive class loss weight:", round(pos_weight.item(), 4))
    print("Batch size:", BATCH_SIZE)

    model = BiLSTMSentiment(vocab_size).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    best_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    history = []

    print("\nStarting BiLSTM training...\n")

    for epoch in range(1, MAX_EPOCHS + 1):

        start_time = time.time()

        model.train()

        total_train_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            lengths = (X_batch != 0).sum(dim=1).clamp(min=1)

            optimizer.zero_grad(set_to_none=True)

            logits = model(X_batch, lengths)

            loss = criterion(logits, y_batch)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_train_loss += loss.item() * len(y_batch)

        train_loss = total_train_loss / len(X_train)

        valid_metrics = evaluate(
            model,
            valid_loader,
            criterion
        )

        elapsed = time.time() - start_time

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": valid_metrics["loss"],
            "validation_accuracy": valid_metrics["accuracy"],
            "validation_precision": valid_metrics["precision"],
            "validation_recall": valid_metrics["recall"],
            "validation_f1": valid_metrics["f1"],
            "epoch_seconds": elapsed
        }

        history.append(row)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {valid_metrics['loss']:.4f} | "
            f"Val F1: {valid_metrics['f1']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if valid_metrics["f1"] > best_f1:

            best_f1 = valid_metrics["f1"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_size": vocab_size,
                    "embedding_dim": EMBEDDING_DIM,
                    "hidden_dim": HIDDEN_DIM,
                    "dropout": DROPOUT,
                    "best_epoch": best_epoch,
                    "best_validation_f1": best_f1,
                    "seed": SEED
                },
                CHECKPOINT_PATH
            )

            print("  Best model checkpoint saved.")

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:
                print("\nEarly stopping triggered.")
                break

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    # ---------------- SAVE RESULTS ----------------

    history_df = pd.DataFrame(history)
    history_df.to_csv(HISTORY_PATH, index=False)

    metadata = {
        "model": "Bidirectional LSTM",
        "device": str(DEVICE),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "vocabulary_size": vocab_size,
        "embedding_dimension": EMBEDDING_DIM,
        "hidden_dimension": HIDDEN_DIM,
        "dropout": DROPOUT,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "maximum_epochs": MAX_EPOCHS,
        "actual_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_f1": best_f1,
        "patience": PATIENCE,
        "seed": SEED,
        "positive_class_weight": pos_weight.item()
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nTRAINING COMPLETE")
    print("Best epoch:", best_epoch)
    print("Best validation F1:", round(best_f1, 4))
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Training history:", HISTORY_PATH)
    print("Metadata:", METADATA_PATH)

    if torch.cuda.is_available():
        print(
            "Peak allocated GPU memory:",
            round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            "GB"
        )


if __name__ == "__main__":
    main()