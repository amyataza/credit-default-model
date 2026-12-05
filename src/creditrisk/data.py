"""Download, verify and load the UCI "Default of Credit Card Clients" data (Yeh and Lien, 2009; CC BY 4.0).

Source: https://archive.ics.uci.edu/dataset/350  DOI 10.24432/C55S3H. Raw data is never committed.
"""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ZIP = RAW / "uci350.zip"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
TARGET = "default"

PAY = [f"PAY_{i}" for i in range(1, 7)]  # PAY_1 is September 2005 (the source calls it PAY_0), PAY_6 is April
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch() -> Path:
    """Download the zip if missing and refuse it if the hash differs from the one recorded here."""
    RAW.mkdir(parents=True, exist_ok=True)
    if not ZIP.exists():
        urllib.request.urlretrieve(URL, ZIP)
    got = sha256(ZIP)
    if got != SHA256:
        raise RuntimeError(f"unexpected download: sha256 {got} != {SHA256}. Do not use it; check the source.")
    return ZIP


def load_raw() -> pd.DataFrame:
    """The dataset as published, with only the columns renamed to a consistent scheme. No cleaning here."""
    fetch()
    with zipfile.ZipFile(ZIP) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            df = pd.read_excel(f, header=1, engine="xlrd")
    df = df.rename(columns={"default payment next month": TARGET, "PAY_0": "PAY_1"})
    df.columns = [c.strip() for c in df.columns]
    return df.drop(columns=["ID"]).reset_index(drop=True)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Cleaning rules, each decided from reports/data_audit.md and reported with its row count.

    - Exact duplicate rows are dropped (35 in the raw file): identical rows landing on both sides of a split would
      leak labels.
    - EDUCATION codes 0, 5 and 6 are not defined by the source; they are merged into 4 ("others").
    - MARRIAGE code 0 is not defined; it is merged into 3 ("others").
    - PAY codes 0 and -2 are undefined in the source. They are NOT recoded: they stay as their own values.
    - Nothing else is changed: no outlier clipping here, no imputation (there are no missing values).
    """
    log = {"rows_in": len(df)}
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplicates_dropped"] = log["rows_in"] - len(df)
    log["education_merged"] = int(df["EDUCATION"].isin([0, 5, 6]).sum())
    log["marriage_merged"] = int((df["MARRIAGE"] == 0).sum())
    df = df.assign(EDUCATION=df["EDUCATION"].replace({0: 4, 5: 4, 6: 4}), MARRIAGE=df["MARRIAGE"].replace({0: 3}))
    log["rows_out"] = len(df)
    return df, log
