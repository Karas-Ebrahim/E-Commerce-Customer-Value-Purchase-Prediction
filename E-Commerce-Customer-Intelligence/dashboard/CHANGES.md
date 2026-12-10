# Changes to existing project files

Only **two existing files** are modified. Everything else in the package is new.

## 1. `src/config.py`
* **Fix (requested):** `RAW_DIR` pointed to `data/raw/CSVs`; the folder in the repository is `data/raw/csv`. This
  fails on case-sensitive systems (Linux, default macOS volumes, servers).
* **Additive:** constants for the RFM outputs and the model files. Nothing existing was removed or renamed.

```diff
--- a/src/config.py
+++ b/src/config.py
@@ -15,7 +15,7 @@
 ROOT_DIR = Path(__file__).resolve().parents[1]
 
 DATA_DIR = ROOT_DIR / "data"
-RAW_DIR = DATA_DIR / "raw" / "CSVs"                      # the 9 original Olist files
+RAW_DIR = DATA_DIR / "raw" / "csv"                       # the 9 original Olist files (folder name is lowercase "csv" in the repo)
 UNPROCESSED_PATH = DATA_DIR / "unprocessed" / "customer_value_regression_dataset.csv"   # SQL output
 PROCESSED_PATH = DATA_DIR / "processed" / "customer_value_processed.csv"                # EDA output
 
@@ -93,3 +93,20 @@
 ]
 
 BINARY_COLS = [HAS_REVIEW_COL]
+
+# --------------------------------------------------------------------------
+# RFM segmentation (historical analytics, independent of the ML prediction cutoff)
+# --------------------------------------------------------------------------
+RFM_REFERENCE_DATE = "2018-09-01"          # recency is measured up to this date
+RFM_OUTPUT_PATH = ARTIFACTS_DIR / "rfm_customers.csv"
+RFM_SEGMENT_SUMMARY_PATH = ARTIFACTS_DIR / "rfm_segment_summary.csv"
+RFM_THRESHOLDS_PATH = ARTIFACTS_DIR / "rfm_score_thresholds.csv"
+
+# --------------------------------------------------------------------------
+# Trained model (produced by notebooks/modeling/05_modeling.ipynb; do NOT retrain)
+# --------------------------------------------------------------------------
+MODELS_DIR = ROOT_DIR / "models"
+MODEL_PATH = MODELS_DIR / "final_model_random_forest.joblib"
+MODEL_INFO_PATH = ARTIFACTS_DIR / "models.json"
+MODEL_COMPARISON_PATH = ARTIFACTS_DIR / "model_comparison.csv"
+
```

## 2. `requirements.txt`
Replaced by a **pinned, verified** file (streamlit, plotly, pandas, numpy, scipy, scikit-learn 1.9.1, joblib,
category_encoders, pytest). The original notebook/PostgreSQL lines are preserved unchanged in
`requirements-notebooks.txt` because they were not verified together with the new pins.

## Not changed
* The SQL Business Questions notebook and every SQL definition (reused verbatim in `src/sql_views.py`).
* The raw, unprocessed and processed datasets, all other notebooks, `src/data.py`, `src/preprocessing.py`, and the empty
  placeholders `src/models.py`, `src/predict.py`, `src/train.py`.
* The model: it is loaded read-only; nothing is retrained or replaced.

## Notes on definitions (nothing was altered, but two differences are intentional)
* RFM monetary uses item `price` (as approved), whereas the SQL notebook's revenue is `payment_value`. Charts say which one they show.
* RFM covers 93,358 customers vs 93,357 in the SQL base, because the one delivered order without a payment record has items.
