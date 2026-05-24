"""
02_rfm_construction.py
-----------------------
Builds the Recency-Frequency-Monetary (RFM) feature table from
the cleaned transaction data.

Definitions
-----------
  Recency  (R): Days since the customer's most recent invoice,
                measured back from SNAPSHOT_DATE.
  Frequency(F): Number of unique invoices attributed to the customer.
  Monetary (M): Total revenue (sum of Quantity × Price) per customer.

Transformations applied
-----------------------
  - Winsorize F and M at the 99th percentile (outlier control).
  - Log-transform F and M: log(1 + x)  [reduces right skew].
  - Z-score normalize all three features for clustering input.

Outputs
-------
  outputs/rfm_raw.csv          RFM values in original scale
  outputs/rfm_normalized.csv   RFM values after log-transform + z-score

Usage
-----
    python scripts/02_rfm_construction.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

ROOT    = Path(__file__).resolve().parent.parent
IN_FILE = ROOT / "outputs" / "cleaned_transactions.csv"
OUT_DIR = ROOT / "outputs"

SNAPSHOT_DATE = pd.Timestamp("2011-12-10")   # one day after last transaction


def build_rfm(df: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Compute raw RFM features per customer."""
    rfm = (
        df.groupby("Customer_ID")
        .agg(
            Recency  =("InvoiceDate", lambda x: (snapshot - x.max()).days),
            Frequency=("Invoice",     "nunique"),
            Monetary =("Revenue",     "sum"),
        )
        .reset_index()
    )
    return rfm


def winsorize(series: pd.Series, upper_pct: float = 0.99) -> pd.Series:
    cap = series.quantile(upper_pct)
    return series.clip(upper=cap)


def describe_rfm(rfm: pd.DataFrame) -> None:
    print("\n── RFM descriptive statistics (raw) ──")
    desc = rfm[["Recency", "Frequency", "Monetary"]].describe().round(2)
    print(desc.to_string())


def normalize(rfm: pd.DataFrame) -> pd.DataFrame:
    """Log-transform then z-score normalize."""
    rfm_norm = rfm.copy()

    # Winsorize at 99th pct
    rfm_norm["Frequency"] = winsorize(rfm_norm["Frequency"])
    rfm_norm["Monetary"]  = winsorize(rfm_norm["Monetary"])

    # Log transform
    rfm_norm["Frequency_log"] = np.log1p(rfm_norm["Frequency"])
    rfm_norm["Monetary_log"]  = np.log1p(rfm_norm["Monetary"])

    # Z-score
    scaler = StandardScaler()
    features = ["Recency", "Frequency_log", "Monetary_log"]
    rfm_norm[["R_z", "F_z", "M_z"]] = scaler.fit_transform(rfm_norm[features])

    return rfm_norm


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading cleaned transactions from: {IN_FILE}")
    df = pd.read_csv(IN_FILE, parse_dates=["InvoiceDate"])
    print(f"  {len(df):,} rows | {df['Customer_ID'].nunique():,} customers")

    rfm = build_rfm(df, SNAPSHOT_DATE)
    describe_rfm(rfm)

    rfm_norm = normalize(rfm)

    rfm.to_csv(OUT_DIR / "rfm_raw.csv", index=False)
    rfm_norm.to_csv(OUT_DIR / "rfm_normalized.csv", index=False)

    print(f"\nSaved:")
    print(f"  {OUT_DIR / 'rfm_raw.csv'}")
    print(f"  {OUT_DIR / 'rfm_normalized.csv'}")
    print(f"\nCustomers in RFM table: {len(rfm):,}")


if __name__ == "__main__":
    main()
