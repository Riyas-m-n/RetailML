import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.clean_transactions import classify_transactions


def sample_data():
    return pd.DataFrame({
        "invoice_no": [
            "10001", "10002", "10003", "10004",
            "10005", "10006", "C10007", "10008",
            "10009", "10010", "10011"
        ],
        "stock_code": [
            "A1", "B", "POST", "M", "A2",
            "A3", "A4", "A5", "A6", "A7", "A8"
        ],
        "description": [
            "Product A", "Adjust bad debt", "POSTAGE",
            "Manual", "Product B", "Product C",
            "Product D", "Product E", "Product F",
            None, "Product G"
        ],
        "quantity": [2, 1, 1, 1, -2, 3, -1, 2, 0, 5, 1],
        "unit_price": [10.0, -50.0, 5.0, 4.0, 0.0, 0.0,
                       10.0, 5.0, 5.0, 10.0, 0.0],
        "line_revenue": [20.0, -50.0, 5.0, 4.0, 0.0, 0.0,
                         -10.0, 10.0, 0.0, 50.0, 0.0],
        "customer_id": [100, None, None, 101, 102, 103,
                        104, 105, 106, None, 107],
    })


def test_classification_categories():
    result = classify_transactions(sample_data())

    expected = [
        "Positive merchandise transaction",
        "Bad debt adjustment",
        "Postage",
        "Manual charge",
        "Zero-value negative adjustment",
        "Zero-value positive adjustment",
        "Cancellation or return",
        "Positive merchandise transaction",
        "Other",
        "Missing description",
        "Zero-value positive adjustment",
    ]

    assert result["transaction_type"].tolist() == expected


def test_no_source_rows_are_removed():
    source = sample_data()
    result = classify_transactions(source)

    assert len(result) == len(source)


def test_duplicate_records_are_preserved():
    source = sample_data()
    source = pd.concat(
        [source, source.iloc[[0]]],
        ignore_index=True
    )

    result = classify_transactions(source)

    assert len(result) == len(source)
    assert result.duplicated().sum() == 1


def test_revenue_is_preserved():
    source = sample_data()
    result = classify_transactions(source)

    assert abs(
        source["line_revenue"].sum()
        - result["line_revenue"].sum()
    ) < 0.01


def test_missing_descriptions_are_identified():
    result = classify_transactions(sample_data())

    missing_count = (
        result["transaction_type"] == "Missing description"
    ).sum()

    assert missing_count == 1


def test_sales_are_separated_from_returns():
    result = classify_transactions(sample_data())

    sales = result[
        result["transaction_type"]
        == "Positive merchandise transaction"
    ]

    returns = result[
        result["transaction_type"]
        == "Cancellation or return"
    ]

    assert len(sales) == 2
    assert len(returns) == 1
