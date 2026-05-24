"""
01_preprocessing.py
--------------------
Loads the Online Retail II dataset, applies all preprocessing steps,
and saves a cleaned transaction file.

Steps applied
-------------
1. Load both sheets (Year 2009-2010 and Year 2010-2011) and concatenate.
2. Drop rows with missing Customer ID (unattributable transactions).
3. Remove cancellation invoices (negative Quantity or Invoice starting with 'C').
4. Remove records with unit Price <= 0 (free items / data errors).
5. Remove duplicate Invoice-StockCode rows.
6. Parse InvoiceDate to datetime.
7. Compute Revenue = Quantity × Price per line item.

Output
------
outputs/cleaned_transactions.csv

Usage
-----
    python scripts/01_preprocessing.py
"""

import pandas as pd
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent
RAW     = ROOT / "data" / "online_retail_II.xlsx"
OUT_DIR = ROOT / "outputs"
OUT     = OUT_DIR / "cleaned_transactions.csv"


def load_raw(path: Path) -> pd.DataFrame:
    print("Loading raw data (this may take 30–60 s for the full dataset)...")
    sheets = []
    for sheet in ["Year 2009-2010", "Year 2010-2011"]:
        try:
            df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
            print(f"  Sheet '{sheet}': {len(df):,} rows")
            sheets.append(df)
        except Exception as e:
            print(f"  Warning: could not read sheet '{sheet}': {e}")
    if not sheets:
        raise FileNotFoundError(
            f"Could not read any sheets from {path}.\n"
            "Run scripts/00_download_data.py first."
        )
    return pd.concat(sheets, ignore_index=True)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    raw_n = len(df)
    print(f"\nRaw rows: {raw_n:,}")

    # Standardise column names (differ slightly between sheets / versions)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    # Rename common variants
    rename = {
        "CustomerID": "Customer_ID",
        "Customer_ID": "Customer_ID",
        "customer_id": "Customer_ID",
        "InvoiceNo": "Invoice",
        "invoice": "Invoice",
        "UnitPrice": "Price",
        "unit_price": "Price",
    }
    df.rename(columns={k: v for k, v in rename.items() if k in df.columns}, inplace=True)

    # ── 1. Drop missing Customer ID ───────────────────────────────────
    before = len(df)
    df = df.dropna(subset=["Customer_ID"])
    print(f"After dropping missing Customer_ID : {len(df):,}  (removed {before - len(df):,})")

    # ── 2. Remove cancellations (negative qty or Invoice starts with C) ──
    before = len(df)
    df = df[df["Quantity"] > 0]
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    print(f"After removing cancellations       : {len(df):,}  (removed {before - len(df):,})")

    # ── 3. Remove zero / negative prices ─────────────────────────────
    before = len(df)
    df = df[df["Price"] > 0]
    print(f"After removing zero prices         : {len(df):,}  (removed {before - len(df):,})")

    # ── 4. Remove duplicate Invoice-StockCode rows ────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["Invoice", "StockCode"])
    print(f"After removing duplicates          : {len(df):,}  (removed {before - len(df):,})")

    # ── 5. Parse dates ────────────────────────────────────────────────
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])

    # ── 6. Compute Revenue ────────────────────────────────────────────
    df["Revenue"] = df["Quantity"] * df["Price"]

    # ── 7. Cast Customer ID to int ────────────────────────────────────
    df["Customer_ID"] = df["Customer_ID"].astype(int)

    print(f"\nFinal cleaned rows : {len(df):,}")
    print(f"Unique customers   : {df['Customer_ID'].nunique():,}")
    print(f"Date range         : {df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}")
    print(f"Countries          : {df['Country'].nunique()}")
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_raw   = load_raw(RAW)
    df_clean = preprocess(df_raw)

    df_clean.to_csv(OUT, index=False)
    print(f"\nSaved cleaned data to: {OUT}")


if __name__ == "__main__":
    main()
