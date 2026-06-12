"""End-to-end demonstration: data -> EDA -> training -> SHAP -> prediction.

Run:  python demo.py
"""
import time

from src import download_data, eda, explain, train
from src.predict import DEMO_PROPERTY, predict

STAGES = [
    ("Downloading Kaggle dataset (~33k listings, 6 metros)", download_data.main),
    ("Exploratory analysis", eda.main),
    ("Training & comparing models (Ridge / RF / XGBoost)", train.main),
    ("SHAP explainability", explain.main),
]


def banner(text: str) -> None:
    print(f"\n{'=' * 60}\n  {text}\n{'=' * 60}")


def main() -> None:
    t0 = time.time()
    for title, fn in STAGES:
        banner(title)
        fn()

    banner("Live valuation demo")
    predict(DEMO_PROPERTY)

    print(f"\nDone in {time.time() - t0:.0f}s. Figures in reports/figures/, "
          f"metrics in reports/metrics.json")


if __name__ == "__main__":
    main()
