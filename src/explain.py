"""SHAP explainability: global summary + dependence plots."""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.model_selection import train_test_split

from src import config
from src.features import load_dataset


def main() -> None:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(config.MODEL_FILE)
    pipeline = joblib.load(config.PIPELINE_FILE)

    df = load_dataset()
    _, test_df = train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    X_test = pipeline.transform(test_df)
    sample = X_test.sample(2500, random_state=config.RANDOM_STATE)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(sample)

    plt.figure()
    shap.summary_plot(shap_values, sample, max_display=15, show=False)
    plt.title("SHAP summary — impact on log(price)", fontsize=13)
    plt.tight_layout()
    plt.savefig(config.FIGURE_DIR / "shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, feat in zip(axes, ["area_sqft", "locality_avg_ppsf", "furnishing_score"]):
        idx = sample.columns.get_loc(feat)
        ax.scatter(sample[feat], shap_values.values[:, idx], s=8, alpha=0.35)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel(feat)
        ax.set_ylabel("SHAP value")
        if feat in ("area_sqft", "locality_avg_ppsf"):
            ax.set_xlim(0, np.nanpercentile(sample[feat].dropna(), 99))
    fig.suptitle("SHAP dependence — non-linear pricing effects the model learned")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "shap_dependence.png", dpi=130,
                bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {config.FIGURE_DIR / 'shap_summary.png'}")
    print(f"Saved {config.FIGURE_DIR / 'shap_dependence.png'}")


if __name__ == "__main__":
    main()
