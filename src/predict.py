"""Value a single property from the command line, with a SHAP breakdown.

Usage:
    python -m src.predict                          # demo property
    python -m src.predict --json property.json     # your own listing
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src import config

DEMO_PROPERTY = {
    "city": "Bangalore",
    "locality": "Whitefield",
    "area_sqft": 1450,
    "bedrooms": 3,
    "resale": 0,
    "gymnasium": 1,
    "swimming_pool": 1,
    "club_house": 1,
    "lift_available": 1,
    "24x7_security": 1,
    "power_backup": 1,
    "car_parking": 1,
    "intercom": 1,
    "landscaped_gardens": 1,
    "childrensplayarea": 1,
    "school": 1,
    "hospital": 0,
    "ac": 0,
    "wifi": 0,
    "bed": 0,
    "sofa": 0,
    "wardrobe": 1,
    "vaastu_compliant": 1,
}


def fmt_inr(v: float) -> str:
    if v >= 1e7:
        return f"₹{v / 1e7:.2f} Cr"
    return f"₹{v / 1e5:.1f} Lakh"


def predict(listing: dict) -> None:
    model = joblib.load(config.MODEL_FILE)
    pipeline = joblib.load(config.PIPELINE_FILE)

    row = pd.DataFrame([listing])
    X = pipeline.transform(row)
    log_pred = float(model.predict(X)[0])
    price = float(np.expm1(log_pred))

    print("\nProperty")
    print("-" * 46)
    for k, v in listing.items():
        print(f"  {k:<18} {v}")

    print("\nValuation")
    print("-" * 46)
    print(f"  Estimated value    {fmt_inr(price)}")
    print(f"  Price per sqft     ₹{price / listing['area_sqft']:,.0f}")
    # ± test-set median absolute percentage error (~26% on this dataset)
    print(f"  Likely range       {fmt_inr(price * 0.74)} – {fmt_inr(price * 1.26)}")

    sv = shap.TreeExplainer(model)(X)
    contrib = pd.Series(sv.values[0], index=X.columns)
    top = contrib.reindex(contrib.abs().nlargest(6).index)

    print("\nTop value drivers (SHAP, effect on price)")
    print("-" * 46)
    base = float(np.expm1(sv.base_values[0]))
    for feat, val in top.items():
        pct = (np.exp(val) - 1) * 100
        sign = "+" if pct >= 0 else ""
        print(f"  {feat:<22} {sign}{pct:6.1f}%   (value: {X[feat].iloc[0]:.2f})")
    print(f"\n  Market baseline: {fmt_inr(base)} -> adjusted to {fmt_inr(price)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real estate valuation")
    parser.add_argument("--json", type=Path, help="Path to a listing JSON file")
    args = parser.parse_args()

    listing = DEMO_PROPERTY if args.json is None else json.loads(args.json.read_text())
    predict(listing)


if __name__ == "__main__":
    main()
