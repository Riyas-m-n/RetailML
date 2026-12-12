from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

sales_path = ROOT / "data" / "processed" / "sales.parquet"
sales = pd.read_parquet(sales_path)

sales["invoice_date"] = pd.to_datetime(sales["invoice_date"])

cutoff = pd.Timestamp("2011-10-01")
prediction_end = pd.Timestamp("2011-12-01")

historical = sales[sales["invoice_date"] < cutoff].copy()

future = sales[
    (sales["invoice_date"] >= cutoff) &
    (sales["invoice_date"] < prediction_end)
].copy()

historical_customers = historical["customer_id"].dropna().nunique()
future_customers = future["customer_id"].dropna().nunique()

retained_customers = historical[
    historical["customer_id"].isin(future["customer_id"].dropna().unique())
]["customer_id"].nunique()

inactive_customers = historical_customers - retained_customers

print("========== CHURN DATA INSPECTION ==========")
print("Earliest transaction:", sales["invoice_date"].min())
print("Latest transaction:", sales["invoice_date"].max())

print("\nObservation cutoff:", cutoff)
print("Prediction window:", cutoff.date(), "to", prediction_end.date())

print("\nHistorical transactions:", len(historical))
print("Prediction-window transactions:", len(future))

print("\nHistorical customers:", historical_customers)
print("Customers purchasing in prediction window:", retained_customers)
print("Customers without a future purchase:", inactive_customers)

print("\nRetention rate:",
      round(retained_customers / historical_customers * 100, 2)
      if historical_customers else 0)

print("Inactivity rate:",
      round(inactive_customers / historical_customers * 100, 2)
      if historical_customers else 0)
