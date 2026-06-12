"""Feature engineering: raw Kaggle listing -> 50+ model-ready features.

The locality signal (~1,700 real localities) is captured with out-of-fold
*smoothed median* target encoding: the median price-per-sqft of *other*
listings in the same locality, shrunk toward the city median when the
locality has few listings (k=10). Medians resist the heavy listing-price
outliers in scraped data; shrinkage stops tiny localities from memorizing
noise; out-of-fold computation keeps each row's own price out of its
features.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src import config

BASE_COLS = {"city", "locality", "area_sqft", "bedrooms", "resale", config.TARGET}

# Amenity groupings -> composite scores
LIFESTYLE = ["gymnasium", "swimming_pool", "club_house", "sports_facility",
             "jogging_track", "indoor_games", "golf_course", "landscaped_gardens",
             "childrensplayarea", "multipurpose_room"]
CONVENIENCE = ["school", "hospital", "shopping_mall", "atm", "cafeteria"]
BUILDING = ["lift_available", "power_backup", "24x7_security", "intercom",
            "maintenance_staff", "car_parking", "rain_water_harvesting",
            "staff_quarter", "gasconnection"]
FURNISHING = ["bed", "sofa", "wardrobe", "ac", "tv", "refrigerator",
              "washing_machine", "microwave", "dining_table", "wifi"]


class FeaturePipeline:
    """Stateful transformer: fit on train (learns encodings), transform anywhere."""

    SMOOTHING_K = 10  # pseudo-listings of city-median prior per locality

    def __init__(self, n_folds: int = config.CV_FOLDS, seed: int = config.RANDOM_STATE):
        self.n_folds = n_folds
        self.seed = seed
        self.city_ppsf_: dict[str, float] = {}
        self.locality_med_: dict[str, float] = {}
        self.locality_std_: dict[str, float] = {}
        self.locality_count_: dict[str, int] = {}
        self.global_ppsf_: float = 0.0
        self.city_codes_: dict[str, int] = {}
        self.amenity_cols_: list[str] = []
        self.feature_names_: list[str] = []

    @staticmethod
    def _locality_stats(ppsf: pd.Series, locality: pd.Series):
        g = ppsf.groupby(locality)
        return g.median(), g.size(), g.std()

    def _smooth(self, loc_med, loc_n, city_med):
        """Shrink locality median toward city median by listing count."""
        return (loc_n * loc_med.fillna(city_med) + self.SMOOTHING_K * city_med) / (
            loc_n + self.SMOOTHING_K
        )

    # ---------------------------------------------------------------- fit
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().reset_index(drop=True)
        self.amenity_cols_ = [c for c in df.columns if c not in BASE_COLS]
        ppsf = df[config.TARGET] / df["area_sqft"]
        self.global_ppsf_ = float(ppsf.median())
        self.city_ppsf_ = ppsf.groupby(df["city"]).median().to_dict()
        med, n, std = self._locality_stats(ppsf, df["locality"])
        self.locality_med_ = med.to_dict()
        self.locality_std_ = std.to_dict()
        self.locality_count_ = n.to_dict()
        self.city_codes_ = {c: i for i, c in enumerate(sorted(df["city"].unique()))}

        # Out-of-fold encoding for the training matrix itself: each row's
        # locality stats are computed from the other folds only.
        oof_enc = np.full(len(df), np.nan)
        oof_std = np.full(len(df), np.nan)
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        for tr_idx, val_idx in kf.split(df):
            fold_med, fold_n, fold_std = self._locality_stats(
                ppsf.iloc[tr_idx], df["locality"].iloc[tr_idx]
            )
            val_loc = df["locality"].iloc[val_idx]
            city_med = df["city"].iloc[val_idx].map(self.city_ppsf_)
            oof_enc[val_idx] = self._smooth(
                val_loc.map(fold_med), val_loc.map(fold_n).fillna(0), city_med
            )
            oof_std[val_idx] = val_loc.map(fold_std)

        out = self._build(df, locality_ppsf=pd.Series(oof_enc, index=df.index),
                          locality_std=pd.Series(oof_std, index=df.index))
        self.feature_names_ = list(out.columns)
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        city_med = df["city"].map(self.city_ppsf_).fillna(self.global_ppsf_)
        loc_n = df["locality"].map(self.locality_count_).fillna(0)
        enc = self._smooth(df["locality"].map(self.locality_med_), loc_n, city_med)
        std = df["locality"].map(self.locality_std_)
        out = self._build(df, locality_ppsf=enc, locality_std=std)
        return out.reindex(columns=self.feature_names_)

    # -------------------------------------------------------------- build
    def _build(self, df: pd.DataFrame, locality_ppsf: pd.Series,
               locality_std: pd.Series) -> pd.DataFrame:
        f = pd.DataFrame(index=df.index)

        # Structural
        f["area_sqft"] = df["area_sqft"]
        f["log_area"] = np.log1p(df["area_sqft"])
        f["bedrooms"] = df["bedrooms"]
        f["area_per_bedroom"] = df["area_sqft"] / df["bedrooms"].clip(lower=1)
        f["is_compact"] = (f["area_per_bedroom"] < 350).astype(int)
        f["is_large_config"] = (df["bedrooms"] >= 4).astype(int)
        f["resale"] = df["resale"]

        # Individual amenity flags (NaN = listing didn't report it)
        for col in self.amenity_cols_:
            f[col] = df[col].astype(float) if col in df else np.nan

        # Composite scores: mean of reported flags within each group
        def score(cols: list[str]) -> pd.Series:
            present = [c for c in cols if c in df]
            return df[present].astype(float).mean(axis=1)

        f["lifestyle_score"] = score(LIFESTYLE)
        f["convenience_score"] = score(CONVENIENCE)
        f["building_score"] = score(BUILDING)
        f["furnishing_score"] = score(FURNISHING)
        f["amenity_total"] = df[
            [c for c in self.amenity_cols_ if c in df]
        ].astype(float).sum(axis=1, min_count=1)
        f["amenity_reported"] = df[
            [c for c in self.amenity_cols_ if c in df]
        ].notna().sum(axis=1)

        # Location: learned price levels
        f["city_code"] = df["city"].map(self.city_codes_)
        f["city_avg_ppsf"] = df["city"].map(self.city_ppsf_).fillna(self.global_ppsf_)
        f["locality_avg_ppsf"] = locality_ppsf.to_numpy()
        f["locality_ppsf_std"] = locality_std.to_numpy()
        f["locality_premium"] = f["locality_avg_ppsf"] / f["city_avg_ppsf"]
        f["locality_listing_count"] = (
            df["locality"].map(self.locality_count_).fillna(0)
        )
        f["expected_price"] = f["locality_avg_ppsf"] * df["area_sqft"]

        return f


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(config.RAW_DATA)
