"""Central configuration: paths, constants and market priors."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RAW_DATA = DATA_DIR / "india_housing.csv"
MODEL_FILE = MODEL_DIR / "xgb_valuation.joblib"
PIPELINE_FILE = MODEL_DIR / "feature_pipeline.joblib"
METRICS_FILE = REPORT_DIR / "metrics.json"

RANDOM_STATE = 42
N_SAMPLES = 20_000
TEST_SIZE = 0.2
CV_FOLDS = 5

# Approximate base price per sqft (INR) by city — calibrated to 2024-25
# MagicBricks / 99acres listing medians.
CITY_BASE_PPSF = {
    "Mumbai": 18_500,
    "Delhi": 11_500,
    "Gurgaon": 10_800,
    "Bangalore": 8_900,
    "Pune": 7_800,
    "Chennai": 7_200,
    "Hyderabad": 6_900,
    "Kolkata": 5_600,
    "Ahmedabad": 4_900,
}

LOCALITIES_PER_CITY = 25
FURNISHING_LEVELS = ["Unfurnished", "Semi-Furnished", "Furnished"]
FACING_OPTIONS = ["East", "West", "North", "South", "North-East", "South-West"]

TARGET = "price_inr"
