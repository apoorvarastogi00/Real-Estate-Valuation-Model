"""Exploratory plots saved to reports/figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.features import load_dataset

sns.set_theme(style="whitegrid", palette="deep")


def main() -> None:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    df["price_lakh"] = df[config.TARGET] / 1e5
    df["ppsf"] = df[config.TARGET] / df["area_sqft"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    order = df.groupby("city")["ppsf"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="city", y="ppsf", order=order, ax=axes[0, 0],
                showfliers=False)
    axes[0, 0].set_title("Price per sqft by city")
    axes[0, 0].set_ylabel("INR / sqft")
    axes[0, 0].tick_params(axis="x", rotation=30)

    sns.histplot(np.log10(df[config.TARGET]), bins=60, ax=axes[0, 1], kde=True)
    axes[0, 1].set_title("Price distribution (log10 INR)")
    axes[0, 1].set_xlabel("log10(price)")

    sample = df.sample(5000, random_state=config.RANDOM_STATE)
    sns.scatterplot(data=sample, x="area_sqft", y="price_lakh", hue="bedrooms",
                    alpha=0.4, s=15, ax=axes[1, 0], palette="viridis")
    axes[1, 0].set_xlim(0, 4000)
    axes[1, 0].set_ylim(0, 600)
    axes[1, 0].set_title("Area vs price, colored by bedrooms")
    axes[1, 0].set_ylabel("Price (lakh INR)")

    premiums = {}
    for amenity in ["swimming_pool", "gymnasium", "club_house", "lift_available",
                    "24x7_security", "ac"]:
        sub = df.dropna(subset=[amenity])
        with_a = sub.loc[sub[amenity] == 1, "ppsf"].median()
        without = sub.loc[sub[amenity] == 0, "ppsf"].median()
        premiums[amenity] = (with_a / without - 1) * 100
    pd.Series(premiums).sort_values().plot.barh(
        ax=axes[1, 1], color=sns.color_palette("deep")[2]
    )
    axes[1, 1].axvline(0, color="grey", lw=0.8)
    axes[1, 1].set_title("Median price-per-sqft premium by amenity")
    axes[1, 1].set_xlabel("Premium (%)")

    fig.suptitle("India Housing (Kaggle, 6 metros) — Exploratory Overview",
                 fontsize=15, y=1.0)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "eda_overview.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {config.FIGURE_DIR / 'eda_overview.png'}")


if __name__ == "__main__":
    main()
