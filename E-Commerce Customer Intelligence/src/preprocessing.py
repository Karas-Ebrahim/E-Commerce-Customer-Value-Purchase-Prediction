"""The (unfitted) preprocessing pipeline: imputation and scaling.

Same logic as part 10.3 / part 12 of `notebooks/eda & preprocessing/03_eda_preprocessing.ipynb`.

Rules for the modeling stage
- Split the data first, then fit the pipeline on the training part only.
- Put it inside the model `Pipeline`, so cross-validation refits it on every fold.
- The three text columns are already encoded by `src/data.py`. Their 0/1 columns pass through untouched.
  The encoder branches below only act if a raw text column is still present in X.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler
import category_encoders as ce

from src import config


def build_preprocessing_pipeline(X):
    """Build the (unfitted) preprocessing pipeline for the columns present in X.

    Returns the pipeline and a dictionary with the column groups.
    """
    binary_encoding_cols = [c for c in config.BINARY_ENCODING_COLS if c in X.columns]
    onehot_cols = [c for c in config.ONEHOT_COLS if c in X.columns]
    zero_cols = [c for c in config.ZERO_COLS if c in X.columns]
    log_cols = [c for c in config.LOG_COLS if c in X.columns]

    # 0/1 columns passed through untouched: has_review and the encoded columns of src/data.py
    encoded_prefixes = tuple(p + "_" for p in config.BINARY_ENCODING_COLS + config.ONEHOT_COLS)
    binary_cols = [
        c for c in X.columns
        if c in config.BINARY_COLS or c.startswith(encoded_prefixes)
    ]

    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    other_numeric_cols = [
        c for c in numeric_cols
        if c not in (log_cols + zero_cols + binary_cols)
    ]

    log_numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", RobustScaler()),
    ])

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])

    zero_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("scaler", RobustScaler()),
    ])

    binary_encoder_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", ce.BinaryEncoder(handle_unknown="value", handle_missing="value")),
    ])

    onehot_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("log_numeric", log_numeric_pipeline, log_cols),
            ("numeric", numeric_pipeline, other_numeric_cols),
            ("zero", zero_pipeline, zero_cols),
            ("binary_encoding", binary_encoder_pipeline, binary_encoding_cols),
            ("onehot", onehot_pipeline, onehot_cols),
            ("binary", "passthrough", binary_cols),
        ],
        remainder="drop",
    )

    preprocessing_pipeline = Pipeline(steps=[("preprocessor", preprocessor)])

    column_groups = {
        "log_cols": log_cols,
        "other_numeric_cols": other_numeric_cols,
        "zero_cols": zero_cols,
        "binary_encoding_cols": binary_encoding_cols,
        "onehot_cols": onehot_cols,
        "binary_cols": binary_cols,
    }

    return preprocessing_pipeline, column_groups
