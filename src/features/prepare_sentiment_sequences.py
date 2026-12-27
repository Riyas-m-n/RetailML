import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from retailml_config import ROOT, PROCESSED_DATA_DIR, MODELS_DIR

# Configuration
DATA_PATH = PROCESSED_DATA_DIR / "amazon_electronics_sentiment_deduplicated.csv"
OUTPUT_PATH = PROCESSED_DATA_DIR / "sentiment_sequences.npz"
MODEL_DIR = MODELS_DIR / "bilstm_sentiment"
VOCAB_PATH = MODEL_DIR / "vocabulary.json"
METADATA_PATH = MODEL_DIR / "sequence_metadata.json"

MAX_VOCAB_SIZE = 40000
MIN_WORD_FREQUENCY = 2
MAX_SEQUENCE_LENGTH = 256
RANDOM_STATE = 42

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?")

def tokenize(text):
    return TOKEN_PATTERN.findall(str(text).lower())

def build_vocabulary(training_texts):
    counts = Counter()

    for text in training_texts:
        counts.update(tokenize(text))

    vocabulary = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1,
    }

    selected = [
        (word, count)
        for word, count in counts.most_common()
        if count >= MIN_WORD_FREQUENCY
    ][:MAX_VOCAB_SIZE - 2]

    for word, _ in selected:
        vocabulary[word] = len(vocabulary)

    return vocabulary

def encode_texts(texts, vocabulary):
    sequences = np.zeros(
        (len(texts), MAX_SEQUENCE_LENGTH),
        dtype=np.int32
    )

    for row, text in enumerate(texts):
        tokens = tokenize(text)[:MAX_SEQUENCE_LENGTH]
        ids = [vocabulary.get(token, vocabulary[UNK_TOKEN]) for token in tokens]

        if ids:
            sequences[row, :len(ids)] = ids

    return sequences

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    if df["review_text"].isna().any() or df["label"].isna().any():
        raise ValueError("Missing review text or labels detected.")

    X = df["review_text"].astype(str).to_numpy()
    y = df["label"].astype(np.int64).to_numpy()
    indices = np.arange(len(df))

    # Reproduce Module 9's exact stratified 70/15/15 split.
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    valid_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y[temp_idx]
    )

    # Learn vocabulary using training reviews only.
    vocabulary = build_vocabulary(X[train_idx])

    # Convert each split into padded integer sequences.
    X_train = encode_texts(X[train_idx], vocabulary)
    X_valid = encode_texts(X[valid_idx], vocabulary)
    X_test = encode_texts(X[test_idx], vocabulary)

    y_train = y[train_idx]
    y_valid = y[valid_idx]
    y_test = y[test_idx]

    # Save sequences and original row indices.
    np.savez_compressed(
        OUTPUT_PATH,
        X_train=X_train,
        X_valid=X_valid,
        X_test=X_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        train_indices=train_idx,
        valid_indices=valid_idx,
        test_indices=test_idx
    )

    # Save vocabulary.
    with open(VOCAB_PATH, "w", encoding="utf-8") as file:
        json.dump(vocabulary, file, ensure_ascii=False)

    metadata = {
        "dataset": str(DATA_PATH.relative_to(ROOT)),
        "total_reviews": len(df),
        "train_size": len(train_idx),
        "validation_size": len(valid_idx),
        "test_size": len(test_idx),
        "random_state": RANDOM_STATE,
        "max_vocabulary_size": MAX_VOCAB_SIZE,
        "actual_vocabulary_size": len(vocabulary),
        "minimum_word_frequency": MIN_WORD_FREQUENCY,
        "maximum_sequence_length": MAX_SEQUENCE_LENGTH,
        "padding": "post",
        "truncation": "post",
        "tokenization": "lowercase alphanumeric regex",
        "vocabulary_learned_from": "training split only",
        "padding_token_id": 0,
        "unknown_token_id": 1
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nSEQUENCE PREPARATION COMPLETE")
    print("Dataset rows:", len(df))
    print("Training:", X_train.shape, "Labels:", y_train.shape)
    print("Validation:", X_valid.shape, "Labels:", y_valid.shape)
    print("Test:", X_test.shape, "Labels:", y_test.shape)
    print("Vocabulary size:", len(vocabulary))
    print("Negative training reviews:", int((y_train == 0).sum()))
    print("Positive training reviews:", int((y_train == 1).sum()))
    print("Saved sequences:", OUTPUT_PATH)
    print("Saved vocabulary:", VOCAB_PATH)
    print("Saved metadata:", METADATA_PATH)

if __name__ == "__main__":
    main()