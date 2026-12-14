from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "sales.parquet"
OUTPUT = ROOT / "data" / "processed"
CUTOFF = pd.Timestamp("2011-10-01")

df = pd.read_parquet(INPUT)
df = df.dropna(subset=["customer_id", "stock_code", "invoice_date"]).copy()
df = df[df["quantity"] > 0].copy()

df["customer_id"] = df["customer_id"].astype(str)
df["stock_code"] = df["stock_code"].astype(str)
df["invoice_date"] = pd.to_datetime(df["invoice_date"]).dt.normalize()

train = df[df["invoice_date"] < CUTOFF].copy()
test = df[df["invoice_date"] >= CUTOFF].copy()

train_customers = set(train["customer_id"].unique())
test_customers = set(test["customer_id"].unique())
eligible = train_customers & test_customers

train = train[train["customer_id"].isin(eligible)].copy()
test = test[test["customer_id"].isin(eligible)].copy()

def aggregate(data):
    return (
        data.groupby(["customer_id", "stock_code"], as_index=False)
        .agg(
            total_quantity=("quantity", "sum"),
            total_revenue=("line_revenue", "sum"),
            invoice_count=("invoice_no", "nunique"),
            last_purchase=("invoice_date", "max")
        )
    )

train_interactions = aggregate(train)
test_interactions = aggregate(test)

OUTPUT.mkdir(parents=True, exist_ok=True)
train_interactions.to_parquet(OUTPUT / "recommendation_train.parquet", index=False)
test_interactions.to_parquet(OUTPUT / "recommendation_test.parquet", index=False)

print("GLOBAL TIME-BASED SPLIT")
print("Cutoff:", CUTOFF)
print("Eligible customers:", len(eligible))
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Training customer-product pairs:", len(train_interactions))
print("Testing customer-product pairs:", len(test_interactions))
print("Training products:", train_interactions["stock_code"].nunique())
print("Testing products:", test_interactions["stock_code"].nunique())
print("Training dates:", train["invoice_date"].min(), "to", train["invoice_date"].max())
print("Testing dates:", test["invoice_date"].min(), "to", test["invoice_date"].max())
print("Customer overlap:", len(set(train["customer_id"]) & set(test["customer_id"])))
print("Date leakage:", bool(train["invoice_date"].max() >= test["invoice_date"].min()))
print("Unseen test products:", len(set(test["stock_code"]) - set(train["stock_code"])))

print("\nDATASET BUILD COMPLETED")