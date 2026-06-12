# 🏠 Real Estate Valuation Model

An end-to-end machine learning system that estimates Indian residential property prices from **real scraped listings** — built with **XGBoost**, a **55-feature engineering pipeline**, and **SHAP explainability** so every valuation comes with a human-readable breakdown of *why*.

**Data:** [Housing Prices in Metropolitan Areas of India](https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india) (Kaggle) — ~33,000 listings scraped from property portals across Mumbai, Delhi, Bangalore, Chennai, Hyderabad and Kolkata, with price, area, bedrooms, locality and 35 amenity flags. Downloaded automatically (no Kaggle account needed).

```
Estimated value    ₹52.6 Lakh        (3BHK, 1450 sqft, Whitefield, Bangalore)
Price per sqft     ₹3,626
Likely range       ₹38.9 L – ₹66.2 L

Top value drivers (SHAP, effect on price)
  locality_avg_ppsf      -12.0%   Whitefield prices below Bangalore median
  area_per_bedroom        -3.4%   compact 3BHK layout
  amenity_total           +2.5%   13 amenities reported
```

## Results

Evaluated on a 5,710-listing held-out test set (20% split), 5-fold cross-validated on the rest. Models are trained on `log(price)` so errors are relative — the right loss geometry for real estate — and metrics are reported back in rupees.

| Model | CV R² (log) | Test R² (log) | Median APE | MAE |
|---|---|---|---|---|
| Ridge (linear baseline) | 0.394 ± 0.018 | 0.394 | 32.4% | ₹50.0 L |
| Random Forest | 0.428 ± 0.012 | 0.429 | 26.9% | ₹46.2 L |
| **XGBoost** | 0.415 ± 0.011 | **0.424** | **26.6%** | **₹46.1 L** |

**Why these numbers, honestly.** Scraped portal data carries a hard noise ceiling: within the *same locality*, price-per-sqft varies by ±74% on average (mixing premium towers, old stock and independent houses), and the listings have no floor number, building age, condition or exact address — the features that would explain that spread. A typical listing is still priced within ~27% of its true value, the model beats the linear baseline by ~6 points of median APE, and — more importantly for a valuation tool — the SHAP decomposition shows it learned real market structure rather than noise. The pipeline was first validated on synthetic data with known ground truth, where it recovers R² ≈ 0.97.

![Model diagnostics](reports/figures/model_diagnostics.png)

## Quick start

```bash
pip install -r requirements.txt
python demo.py     # download → clean → EDA → train 3 models → SHAP → live valuation (~25s)
```

Then value your own property:

```bash
python -m src.predict                        # built-in demo listing
python -m src.predict --json my_flat.json    # your own listing
```

## How it works

```
Kaggle download ──► feature pipeline ──► model comparison ──► SHAP ──► CLI valuation
download_data.py     features.py          train.py            explain.py   predict.py
```

### 1. Data — 33k real listings, 6 metros

`src/download_data.py` pulls the dataset anonymously via `kagglehub` and cleans the scrape artifacts:

- amenity columns use `9` as a "no information" sentinel → converted to `NaN` (XGBoost handles missingness natively; the sklearn baselines get median imputation)
- exact duplicate listings dropped
- price-per-sqft tails trimmed at 1%/99% **within each city** — a global cut would only clip Mumbai's top end and Kolkata's bottom end

Result: 28,547 listings across 1,741 real localities.

![EDA overview](reports/figures/eda_overview.png)

### 2. Feature engineering — 55 features, leakage-safe

`src/features.py` is a stateful fit/transform pipeline:

- **Structural**: area, log-area, bedrooms, `area_per_bedroom`, compactness and large-config flags, resale status
- **Amenities**: all 35 raw flags, plus composite scores — `lifestyle_score` (gym, pool, clubhouse…), `convenience_score` (school, hospital, mall…), `building_score` (lift, security, power backup…), `furnishing_score` (AC, bed, fridge…), total amenity count, and how many fields the listing actually reported
- **Location price levels**: city median ₹/sqft, **out-of-fold smoothed-median locality ₹/sqft**, locality price dispersion, `locality_premium` (locality vs city), `expected_price` (locality ₹/sqft × area)

The locality encoding is the centerpiece. 1,741 locality names one-hot encoded would fragment tree splits; instead each locality gets the **median** price-per-sqft of *other* listings there (medians resist listing-price outliers), **shrunk toward the city median** when a locality has few listings (`k=10` smoothing, so a 3-listing locality can't memorize noise), computed **out-of-fold** on the training set so no row's own price ever leaks into its features.

### 3. Explainability — SHAP

Every prediction decomposes into per-feature contributions. The global summary shows what actually drives Indian metro prices in this data — location price level dominates, then size, then furnishing:

![SHAP summary](reports/figures/shap_summary.png)

![SHAP dependence](reports/figures/shap_dependence.png)

## Project structure

```
├── demo.py                  # one-command end-to-end demonstration
├── src/
│   ├── config.py            # paths and constants
│   ├── download_data.py     # Kaggle download + cleaning (kagglehub, no account)
│   ├── features.py          # 55-feature pipeline w/ smoothed OOF target encoding
│   ├── eda.py               # exploratory plots
│   ├── train.py             # Ridge vs RF vs XGBoost, CV, diagnostics
│   ├── explain.py           # SHAP summary + dependence plots
│   └── predict.py           # CLI valuation with SHAP value drivers
├── data/                    # downloaded dataset (gitignored)
├── models/                  # persisted model + feature pipeline
└── reports/
    ├── metrics.json         # full results
    └── figures/             # all plots
```

## Design decisions

- **Log-price target** — a ₹10 L error on a ₹40 L flat is a disaster; on a ₹4 Cr flat it's noise. Training on `log(price)` optimizes relative error; median APE is the headline metric because scraped data's extreme outliers make mean-based metrics misleading.
- **Smoothed median target encoding over one-hot** — robust to outliers, immune to small-sample memorization, leakage-safe via out-of-fold computation.
- **Three-model comparison** — the linear baseline isn't decoration; it quantifies what the non-linear model adds (~6 points of median APE).
- **R² reported in log space** — raw-rupee R² is dominated by a handful of ₹10 Cr+ listings and tells you almost nothing about typical-home accuracy.
- **Per-city outlier trimming** — price distributions differ by an order of magnitude between metros; cleaning thresholds must be local.

## Stack

`pandas` · `numpy` · `scikit-learn` · `xgboost` · `shap` · `kagglehub` · `matplotlib` · `seaborn`
