"""Download and clean the real Kaggle dataset.

Source: "Housing Prices in Metropolitan Areas of India" (ruchi798) —
~33k scraped listings across 6 cities with price, area, bedrooms,
location and 35 binary amenity flags. Public dataset, downloaded
anonymously via kagglehub (no API token needed).

Cleaning applied:
  * amenity columns use 9 as a "no information" sentinel -> NaN
  * exact duplicate listings dropped (scrape artifacts)
  * implausible rows removed (tiny areas, price-per-sqft tails)
"""
import glob
import re
from pathlib import Path

import kagglehub
import pandas as pd

from src import config

KAGGLE_DATASET = "ruchi798/housing-prices-in-metropolitan-areas-of-india"

RENAME = {
    "Price": config.TARGET,
    "Area": "area_sqft",
    "Location": "locality",
    "No. of Bedrooms": "bedrooms",
}


def _snake(name: str) -> str:
    name = name.replace("'", "").replace("24X7", "24x7_")
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def main() -> None:
    path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    frames = []
    for csv in sorted(glob.glob(str(path / "*.csv"))):
        df = pd.read_csv(csv)
        df["city"] = Path(csv).stem
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    df = df.rename(columns=RENAME)
    df.columns = [_snake(c) if c not in df.columns[:0] else c for c in df.columns]
    df = df.rename(columns={c: _snake(c) for c in df.columns})

    amenity_cols = [
        c for c in df.columns
        if c not in {config.TARGET, "area_sqft", "locality", "bedrooms", "city", "resale"}
    ]
    df[amenity_cols] = df[amenity_cols].replace(9, pd.NA).astype("Float64")

    before = len(df)
    df = df.drop_duplicates()
    df = df[(df["area_sqft"] >= 150) & (df["area_sqft"] <= 12_000)]
    # Trim price-per-sqft tails *within each city* — a global cut would
    # only clip Mumbai's top end and Kolkata's bottom end.
    ppsf = df[config.TARGET] / df["area_sqft"]
    keep = pd.Series(False, index=df.index)
    for _, sub in df.groupby("city"):
        lo, hi = ppsf[sub.index].quantile([0.01, 0.99])
        keep[sub.index] = ppsf[sub.index].between(lo, hi)
    df = df[keep]
    df["locality"] = df["locality"].str.strip()

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RAW_DATA, index=False)
    print(f"Kaggle: {KAGGLE_DATASET}")
    print(f"Cleaned {before:,} -> {len(df):,} listings "
          f"({df['city'].nunique()} cities, {df['locality'].nunique():,} localities)")
    print(f"Wrote -> {config.RAW_DATA}")


if __name__ == "__main__":
    main()
