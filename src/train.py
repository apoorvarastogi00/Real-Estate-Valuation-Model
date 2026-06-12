"""Train and compare valuation models, persist the best one.

Models are fit on log(price) — relative errors matter in real estate
(being 10 lakh off on a 40-lakh flat is bad; on a 4-crore flat it's
noise) — and all metrics are reported back on the rupee scale.
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src import config
from src.features import FeaturePipeline, load_dataset

sns.set_theme(style="whitegrid")


def build_models() -> dict:
    return {
        "Ridge (linear baseline)": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=3, n_jobs=-1,
                random_state=config.RANDOM_STATE,
            ),
        ),
        "XGBoost": XGBRegressor(
            n_estimators=800,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
    }


def evaluate(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    y_true, y_pred = np.expm1(y_true_log), np.expm1(y_pred_log)
    ape = np.abs(y_true - y_pred) / y_true
    return {
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        "median_ape_pct": float(np.median(ape) * 100),
        "mape_pct": float(ape.mean() * 100),
        "mae_inr": float(mean_absolute_error(y_true, y_pred)),
        "rmse_inr": float(root_mean_squared_error(y_true, y_pred)),
        "r2_inr": float(r2_score(y_true, y_pred)),
    }


def plot_diagnostics(y_test_log, y_pred_log, model: XGBRegressor,
                     feature_names: list[str]) -> None:
    y_true, y_pred = np.expm1(y_test_log) / 1e5, np.expm1(y_pred_log) / 1e5

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

    axes[0].scatter(y_true, y_pred, s=8, alpha=0.3)
    lim = [0, np.percentile(y_true, 99.5)]
    axes[0].plot(lim, lim, "r--", lw=1.5)
    axes[0].set_xlim(lim), axes[0].set_ylim(lim)
    axes[0].set_xlabel("Actual price (lakh INR)")
    axes[0].set_ylabel("Predicted price (lakh INR)")
    axes[0].set_title("Predicted vs actual (test set)")

    pct_err = (y_pred - y_true) / y_true * 100
    sns.histplot(pct_err, bins=60, ax=axes[1], kde=True)
    axes[1].axvline(0, color="r", ls="--", lw=1.5)
    axes[1].set_xlim(-60, 60)
    axes[1].set_xlabel("Prediction error (%)")
    axes[1].set_title(
        f"Error distribution — median |err| {np.median(np.abs(pct_err)):.1f}%"
    )

    imp = (
        pd.Series(model.feature_importances_, index=feature_names)
        .nlargest(15)
        .sort_values()
    )
    imp.plot.barh(ax=axes[2], color=sns.color_palette("deep")[0])
    axes[2].set_title("XGBoost feature importance (gain, top 15)")

    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "model_diagnostics.png", dpi=130,
                bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {config.FIGURE_DIR / 'model_diagnostics.png'}")


def main() -> None:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    train_df, test_df = train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    pipeline = FeaturePipeline()
    X_train = pipeline.fit_transform(train_df)
    X_test = pipeline.transform(test_df)
    y_train = np.log1p(train_df[config.TARGET].to_numpy())
    y_test = np.log1p(test_df[config.TARGET].to_numpy())
    print(f"{X_train.shape[1]} features, {len(X_train):,} train / {len(X_test):,} test rows")

    results = {}
    kf = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    X_train_dense = X_train.fillna(X_train.median())  # for the sklearn pipelines' CV

    for name, model in build_models().items():
        is_xgb = isinstance(model, XGBRegressor)
        cv_X = X_train if is_xgb else X_train_dense  # XGB handles NaN natively
        cv_r2 = cross_val_score(model, cv_X, y_train, cv=kf, scoring="r2")
        model.fit(cv_X, y_train)
        test_metrics = evaluate(y_test, model.predict(X_test if is_xgb else X_test.fillna(X_train.median())))
        results[name] = {
            "cv_r2_mean": float(cv_r2.mean()),
            "cv_r2_std": float(cv_r2.std()),
            **test_metrics,
        }
        print(
            f"{name:<24} CV R2 {cv_r2.mean():.4f}±{cv_r2.std():.4f} | "
            f"test R2(log) {test_metrics['r2_log']:.4f} | "
            f"median APE {test_metrics['median_ape_pct']:.2f}% | "
            f"MAE ₹{test_metrics['mae_inr'] / 1e5:.2f}L"
        )
        if is_xgb:
            xgb_model = model

    plot_diagnostics(y_test, xgb_model.predict(X_test), xgb_model,
                     pipeline.feature_names_)

    joblib.dump(xgb_model, config.MODEL_FILE)
    joblib.dump(pipeline, config.PIPELINE_FILE)
    config.METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.METRICS_FILE.write_text(json.dumps(results, indent=2))
    print(f"Saved model -> {config.MODEL_FILE}")
    print(f"Saved metrics -> {config.METRICS_FILE}")


if __name__ == "__main__":
    main()
