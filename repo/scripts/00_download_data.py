"""
00_download_data.py
-------------------
Downloads the Online Retail II dataset from the UCI Machine Learning Repository.

Usage:
    python scripts/00_download_data.py

Output:
    data/online_retail_II.xlsx
"""

import os
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UCI_URL  = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ZIP_PATH = DATA_DIR / "online_retail_ii.zip"
XLS_NAME = "online_retail_II.xlsx"
XLS_PATH = DATA_DIR / XLS_NAME


def download():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if XLS_PATH.exists():
        print(f"Dataset already present at {XLS_PATH}")
        return

    print(f"Downloading from UCI repository ...")
    print(f"  URL : {UCI_URL}")
    print(f"  Dest: {ZIP_PATH}")

    def reporthook(count, block_size, total_size):
        if total_size > 0:
            pct = min(count * block_size * 100 / total_size, 100)
            sys.stdout.write(f"\r  Progress: {pct:.1f}%")
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(UCI_URL, ZIP_PATH, reporthook)
        print()
    except Exception as e:
        print(f"\nDownload failed: {e}")
        print(
            "\nPlease download manually from:\n"
            "  https://archive.ics.uci.edu/dataset/502/online+retail+ii\n"
            f"and save the .xlsx file to: {XLS_PATH}"
        )
        sys.exit(1)

    print(f"Extracting ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        names = z.namelist()
        print(f"  Archive contents: {names}")
        xlsx_files = [n for n in names if n.endswith(".xlsx")]
        if not xlsx_files:
            print("No .xlsx found in archive. Check archive contents above.")
            sys.exit(1)
        z.extract(xlsx_files[0], DATA_DIR)
        extracted = DATA_DIR / xlsx_files[0]
        if extracted != XLS_PATH:
            extracted.rename(XLS_PATH)

    ZIP_PATH.unlink(missing_ok=True)
    print(f"Dataset saved to: {XLS_PATH}")


if __name__ == "__main__":
    download()
