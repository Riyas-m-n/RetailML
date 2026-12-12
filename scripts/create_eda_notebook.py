from pathlib import Path
import nbformat as nbf

root = Path.cwd()
notebook_dir = root / "notebooks"
notebook_dir.mkdir(exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# RetailML — Exploratory Data Analysis

**Project:** Retail Intelligence & Predictive Analytics Platform

**Dataset:** UCI Online Retail II  
**Records:** 1,067,371  
**Period:** December 2009 – December 2011

## Objectives
- Understand the structure and quality of the transaction data.
- Investigate missing values, duplicates, cancellations and returns.
- Explore sales, products, countries and customer behaviour.
- Identify anomalies and document evidence-based cleaning decisions.

**Important:** This notebook does not modify the original Excel or Parquet datasets.
""")

md("## 1. Imports and configuration")

code("""from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 100)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

ROOT = Path.cwd()
DATA_PATH = ROOT / "data" / "interim" / "online_retail_combined.parquet"

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

print("RetailML EDA initialized.")
print("Dataset:", DATA_PATH)
""")

md("## 2. Load dataset")

code("""df = pd.read_parquet(DATA_PATH)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")

display(df.head(20))
""")

md("## 3. Structure and data types")

code("""display(df.info())
display(df.describe(include="all").T)
display(pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "non_missing": df.notna().sum(),
    "missing": df.isna().sum(),
    "unique": df.nunique(dropna=True)
}))
""")

md("## 4. Random samples and transaction inspection")

code("""display(df.sample(min(20, len(df)), random_state=42))

print("Cancellation examples:")
display(df[df["invoice_no"].str.startswith("C", na=False)].head(15))

print("Negative quantity examples:")
display(df[df["quantity"] < 0].head(15))
""")

md("## 5. Missing-value analysis")

code("""missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percentage": (df.isna().mean() * 100).round(2)
}).sort_values("missing_percentage", ascending=False)

display(missing)

missing_nonzero = missing[missing["missing_count"] > 0]

if not missing_nonzero.empty:
    ax = missing_nonzero["missing_percentage"].sort_values().plot(
        kind="barh", figsize=(9, 4), title="Missing values by column (%)"
    )
    ax.set_xlabel("Missing percentage")
    plt.tight_layout()
    plt.show()
""")

md("## 6. Duplicate investigation")

code("""duplicate_count = int(df.duplicated().sum())
print(f"Exact duplicate rows: {duplicate_count:,}")
print(f"Duplicate percentage: {duplicate_count / len(df) * 100:.2f}%")

duplicates = df[df.duplicated(keep=False)].sort_values(
    ["invoice_no", "stock_code", "invoice_date"]
)

display(duplicates.head(30))

print("Duplicate frequency:")
display(duplicates["invoice_no"].value_counts().head(15))
""")

md("## 7. Cancellations, returns and unusual prices")

code("""is_cancelled = df["invoice_no"].str.startswith("C", na=False)
negative_quantity = df["quantity"] < 0
negative_price = df["unit_price"] < 0

print(f"Cancellation invoice rows: {is_cancelled.sum():,}")
print(f"Negative quantity rows: {negative_quantity.sum():,}")
print(f"Negative price rows: {negative_price.sum():,}")

print("\\nOverlap between cancellation invoices and negative quantities:")
print(pd.crosstab(is_cancelled, negative_quantity))

print("\\nNegative price records:")
display(df.loc[negative_price])

print("\\nCancellation samples:")
display(df.loc[is_cancelled].head(20))

print("\\nNegative quantity samples:")
display(df.loc[negative_quantity].head(20))
""")

md("## 8. Transaction and revenue overview")

code("""df["invoice_month"] = df["invoice_date"].dt.to_period("M").astype(str)
df["invoice_year"] = df["invoice_date"].dt.year
df["invoice_weekday"] = df["invoice_date"].dt.day_name()
df["invoice_hour"] = df["invoice_date"].dt.hour

print("Revenue including all transaction lines:", df["line_revenue"].sum())
print("Positive line revenue:", df.loc[df["line_revenue"] > 0, "line_revenue"].sum())
print("Negative line revenue:", df.loc[df["line_revenue"] < 0, "line_revenue"].sum())

# Analytical sales view, not a replacement for the source data.
sales = df[
    (~is_cancelled) &
    (df["quantity"] > 0) &
    (df["unit_price"] > 0)
].copy()

print(f"\\nPositive sales records: {len(sales):,}")
print(f"Positive sales revenue: {sales['line_revenue'].sum():,.2f}")
print(f"Unique sales invoices: {sales['invoice_no'].nunique():,}")
""")

md("## 9. Sales trends over time")

code("""monthly_sales = sales.groupby("invoice_month")["line_revenue"].sum()

plt.figure(figsize=(15, 5))
monthly_sales.plot(marker="o")
plt.title("Monthly Sales Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=60)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

daily_sales = sales.groupby(sales["invoice_date"].dt.date)["line_revenue"].sum()

plt.figure(figsize=(15, 5))
daily_sales.plot()
plt.title("Daily Sales Revenue")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
""")

md("## 10. Product analysis")

code("""product_sales = (
    sales.groupby("stock_code")
    .agg(
        units_sold=("quantity", "sum"),
        revenue=("line_revenue", "sum"),
        invoice_count=("invoice_no", "nunique"),
        description=("description", "first")
    )
    .sort_values("revenue", ascending=False)
)

print("Top 20 products by revenue:")
display(product_sales.head(20))

product_sales.head(15)["revenue"].sort_values().plot(
    kind="barh", figsize=(10, 6), title="Top 15 Products by Revenue"
)
plt.xlabel("Revenue")
plt.tight_layout()
plt.show()

print("Products with missing descriptions:")
display(df[df["description"].isna()][["stock_code", "invoice_no", "quantity", "unit_price"]].head(20))
""")

md("## 11. Country analysis")

code("""country_sales = (
    sales.groupby("country")
    .agg(
        revenue=("line_revenue", "sum"),
        orders=("invoice_no", "nunique"),
        customers=("customer_id", "nunique")
    )
    .sort_values("revenue", ascending=False)
)

display(country_sales.head(20))

country_sales.head(15)["revenue"].sort_values().plot(
    kind="barh", figsize=(10, 6), title="Top 15 Countries by Revenue"
)
plt.xlabel("Revenue")
plt.tight_layout()
plt.show()
""")

md("## 12. Customer purchasing behaviour")

code("""identified_sales = sales.dropna(subset=["customer_id"]).copy()

customer_metrics = (
    identified_sales.groupby("customer_id")
    .agg(
        revenue=("line_revenue", "sum"),
        orders=("invoice_no", "nunique"),
        units=("quantity", "sum"),
        first_purchase=("invoice_date", "min"),
        last_purchase=("invoice_date", "max")
    )
)

customer_metrics["average_order_value"] = (
    customer_metrics["revenue"] / customer_metrics["orders"]
)

print(f"Identified customers: {len(customer_metrics):,}")
display(customer_metrics.describe().T)

print("Top 20 customers by revenue:")
display(customer_metrics.sort_values("revenue", ascending=False).head(20))

customer_metrics["revenue"].clip(
    upper=customer_metrics["revenue"].quantile(0.99)
).hist(bins=50, figsize=(10, 5))

plt.title("Customer Revenue Distribution (99th percentile capped for display)")
plt.xlabel("Customer revenue")
plt.ylabel("Number of customers")
plt.tight_layout()
plt.show()
""")

md("## 13. Transaction distributions and outliers")

code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sales["quantity"].clip(
    upper=sales["quantity"].quantile(0.99)
).hist(bins=50, ax=axes[0])
axes[0].set_title("Quantity Distribution (99th percentile capped)")
axes[0].set_xlabel("Quantity")

sales["unit_price"].clip(
    upper=sales["unit_price"].quantile(0.99)
).hist(bins=50, ax=axes[1])
axes[1].set_title("Unit Price Distribution (99th percentile capped)")
axes[1].set_xlabel("Unit price")

plt.tight_layout()
plt.show()

for col in ["quantity", "unit_price", "line_revenue"]:
    q1 = sales[col].quantile(0.25)
    q3 = sales[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = ((sales[col] < lower) | (sales[col] > upper)).sum()

    print(f"{col}: IQR outlier candidates = {count:,}")
""")

md("## 14. Day-of-week and hour analysis")

code("""weekday_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

weekday_sales = (
    sales.groupby("invoice_weekday")["line_revenue"]
    .sum()
    .reindex(weekday_order)
)

weekday_sales.plot(
    kind="bar", figsize=(10, 5), title="Revenue by Day of Week"
)
plt.ylabel("Revenue")
plt.tight_layout()
plt.show()

hourly_sales = sales.groupby("invoice_hour")["line_revenue"].sum()

hourly_sales.plot(
    kind="bar", figsize=(10, 5), title="Revenue by Invoice Hour"
)
plt.ylabel("Revenue")
plt.tight_layout()
plt.show()
""")

md("## 15. Initial findings and cleaning decision register")

code("""findings = pd.DataFrame([
    {
        "issue": "Missing customer IDs",
        "evidence": int(df["customer_id"].isna().sum()),
        "proposed_action": "Keep for sales analysis; exclude from customer-level models"
    },
    {
        "issue": "Missing descriptions",
        "evidence": int(df["description"].isna().sum()),
        "proposed_action": "Investigate stock codes; do not invent descriptions"
    },
    {
        "issue": "Exact duplicate rows",
        "evidence": int(df.duplicated().sum()),
        "proposed_action": "Investigate before deduplication"
    },
    {
        "issue": "Cancellation invoice rows",
        "evidence": int(is_cancelled.sum()),
        "proposed_action": "Retain and separately classify"
    },
    {
        "issue": "Negative quantity rows",
        "evidence": int(negative_quantity.sum()),
        "proposed_action": "Investigate returns and adjustments"
    },
    {
        "issue": "Negative unit prices",
        "evidence": int(negative_price.sum()),
        "proposed_action": "Inspect individual records"
    }
])

display(findings)

print("EDA complete. No source records were removed or overwritten.")
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python (RetailML)",
        "language": "python",
        "name": "retailml"
    },
    "language_info": {
        "name": "python",
        "version": "3.10"
    }
}

output = notebook_dir / "01_retail_eda.ipynb"
nbf.write(nb, output)

print(f"Notebook created: {output}")
print(f"Total cells: {len(cells)}")
print("RETAILML EDA NOTEBOOK READY!")
