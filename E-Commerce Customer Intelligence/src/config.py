"""Project-wide configuration: paths, column names and the data-cleaning decisions.

Everything that is shared between the notebooks, `src/data.py`, `src/preprocessing.py`
and (later) the dashboard and the API lives here, so a decision is written in one place only.

Modeling constants (scoring metric, test size, cross-validation folds, model parameters, ...)
are NOT defined here yet: they belong to the modeling stage and are added by its owner.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the repository root, whatever the working directory is)
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "csv"                       # the 9 original Olist files (folder name is lowercase "csv" in the repo)
UNPROCESSED_PATH = DATA_DIR / "unprocessed" / "customer_value_regression_dataset.csv"   # SQL output
PROCESSED_PATH = DATA_DIR / "processed" / "customer_value_processed.csv"                # EDA output

ARTIFACTS_DIR = ROOT_DIR / "artifacts"                   # decision tables, encoders, labels
REPORTS_DIR = ROOT_DIR / "reports"                       # HTML profiling reports
ENCODERS_PATH = ARTIFACTS_DIR / "categorical_encoders.joblib"

# --------------------------------------------------------------------------
# General
# --------------------------------------------------------------------------
RANDOM_STATE = 42

TARGET = "future_merchandise_value_6m"   # spend (item prices, freight excluded) in the 6 months after 2018-03-01
ID_COL = "customer_unique_id"            # identifier, never a feature

# --------------------------------------------------------------------------
# Cleaning decisions (see notebooks/eda & preprocessing/03_eda_preprocessing.ipynb)
# --------------------------------------------------------------------------
# Cleaning action 1: 97% missing by construction (a gap between orders needs 2+ orders)
STRUCTURAL_MISSING_COLS = ["avg_days_between_orders"]

# Cleaning action 2: customers whose average delivery time is implausible (more than 6 months)
EXTREME_DELIVERY_COL = "historical_avg_delivery_days"
EXTREME_DELIVERY_DAYS = 190

# Cleaning action 3: a coarser copy of the state (each state belongs to one region)
REGION_COL = "historical_customer_region"

# Feature engineering: "no review before the cutoff" is information
REVIEW_COUNT_COL = "historical_review_count"
HAS_REVIEW_COL = "has_review"

# Cleaning action 5: redundant copies of another feature (checked by cross-validation, no loss of accuracy)
REDUNDANT_COLS = [
    "historical_avg_payment_per_order",
    "historical_max_order_value",
    "historical_min_order_value",
    "historical_total_payment_value",
    "historical_avg_freight",
    "historical_min_review_score",
    "days_since_first_order",
    "historical_max_installments",
]

# --------------------------------------------------------------------------
# Categorical encoding (part 11 of the EDA notebook)
# --------------------------------------------------------------------------
BINARY_ENCODING_COLS = ["historical_customer_state", "historical_main_product_category"]   # many levels
ONEHOT_COLS = ["historical_main_payment_type"]                                              # 4 levels
PAYMENT_COL = "historical_main_payment_type"

# --------------------------------------------------------------------------
# Preprocessing pipeline column groups (see src/preprocessing.py)
# --------------------------------------------------------------------------
LOG_COLS = [
    "historical_order_count",
    "historical_total_items",
    "historical_avg_items_per_order",
    "historical_total_merchandise_value",
    "historical_avg_order_value",
    "historical_max_order_value",
    "historical_min_order_value",
    "historical_total_freight",
    "historical_avg_freight",
    "historical_total_payment_value",
    "historical_avg_payment_per_order",
    "historical_avg_item_price",
    "historical_avg_product_weight_g",
    "historical_avg_seller_distance_km",
]

ZERO_COLS = [
    "historical_low_review_share",
    "historical_review_comment_share",
]

BINARY_COLS = [HAS_REVIEW_COL]

# --------------------------------------------------------------------------
# RFM segmentation (historical analytics, independent of the ML prediction cutoff)
# --------------------------------------------------------------------------
RFM_REFERENCE_DATE = "2018-09-01"          # recency is measured up to this date
RFM_OUTPUT_PATH = ARTIFACTS_DIR / "rfm_customers.csv"
RFM_SEGMENT_SUMMARY_PATH = ARTIFACTS_DIR / "rfm_segment_summary.csv"
RFM_THRESHOLDS_PATH = ARTIFACTS_DIR / "rfm_score_thresholds.csv"

# --------------------------------------------------------------------------
# Trained model (produced by notebooks/modeling/05_modeling.ipynb; do NOT retrain)
# --------------------------------------------------------------------------
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "final_model_random_forest.joblib"
MODEL_INFO_PATH = ARTIFACTS_DIR / "models.json"
MODEL_COMPARISON_PATH = ARTIFACTS_DIR / "model_comparison.csv"

