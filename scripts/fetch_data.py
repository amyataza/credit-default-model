"""Download the UCI data and verify its checksum.   python scripts/fetch_data.py"""
from creditrisk.data import SHA256, fetch, load_raw

path = fetch()
df = load_raw()
print(f"ok: {path.name} sha256 {SHA256[:12]}…  {df.shape[0]} rows x {df.shape[1]} columns")
