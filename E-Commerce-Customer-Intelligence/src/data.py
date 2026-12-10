"""Data layer: load -> clean -> encode -> save.

Rebuilds `data/processed/customer_value_processed.csv` from the SQL output
`data/unprocessed/customer_value_regression_dataset.csv`, applying exactly the decisions made in
`notebooks/eda & preprocessing/03_eda_preprocessing.ipynb`.

Run from the repository root:

    python -m src.data

What this module does NOT do: it does not split the data and it does not impute or scale.
Splitting belongs to the modeling stage, and imputation and scaling are learned from data, so they
are done by the pipeline in `src/preprocessing.py`, fitted on the training part only.
"""

import joblib
import pandas as pd
import category_encoders as ce

from src import config


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_unprocessed(path=config.UNPROCESSED_PATH) -> pd.DataFrame:
    """Load the customer-level CSV produced by the SQL layer (one row per customer)."""
    df = pd.read_csv(path)
    print(f"Unprocessed data loaded: {df.shape}")
    return df


def load_processed(path=config.PROCESSED_PATH) -> pd.DataFrame:
    """Load the processed dataset (identifier first, target last, all other columns numeric)."""
    df = pd.read_csv(path)
    print(f"Processed data loaded: {df.shape}")
    return df


def get_X_y(df: pd.DataFrame):
    """Separate features and target. The identifier is removed from X (it is not a feature).

    This is only a column split, not a train/test split.
    """
    X = df.drop(columns=[config.ID_COL, config.TARGET], errors="ignore")
    y = df[config.TARGET]
    return X, y


# --------------------------------------------------------------------------
# Cleaning (cleaning actions 1, 2, 3 and 5 and the has_review feature)
# --------------------------------------------------------------------------
def clean_data(df: pd.DataFrame):
    """Apply the cleaning decisions of the EDA notebook.

    Returns the cleaned DataFrame (still with the three text columns) and the customer ids,
    kept aside and aligned with the cleaned rows.
    """
    df = df.copy()

    # Action 1: drop the structurally missing column and move the identifier aside
    customer_ids = df[config.ID_COL].copy()
    df = df.drop(columns=config.STRUCTURAL_MISSING_COLS + [config.ID_COL])

    # Action 2: drop customers with an implausible average delivery time
    extreme_rows = df.index[df[config.EXTREME_DELIVERY_COL] > config.EXTREME_DELIVERY_DAYS]
    print(f"Rows removed for implausible delivery time: {len(extreme_rows)}")
    df = df.drop(index=extreme_rows).reset_index(drop=True)
    customer_ids = customer_ids.drop(index=extreme_rows).reset_index(drop=True)

    # Action 3: the region repeats the state
    df = df.drop(columns=[config.REGION_COL])

    # Feature engineering: customers with no review before the cutoff
    df[config.HAS_REVIEW_COL] = (df[config.REVIEW_COUNT_COL] > 0).astype(int)

    # Action 5: redundant copies of another feature
    df = df.drop(columns=config.REDUNDANT_COLS)

    print(f"Cleaned data: {df.shape}")
    return df, customer_ids


# --------------------------------------------------------------------------
# Categorical encoding (part 11 of the EDA notebook)
# --------------------------------------------------------------------------
def encode_categoricals(df: pd.DataFrame, encoders: dict | None = None):
    """Encode the three text columns.

    - payment type: one-hot (4 columns)
    - state and product category: binary encoding (5 and 7 columns)

    With `encoders=None` the encoders are fitted on `df` (training of the data layer).
    With the dictionary returned earlier (or loaded from `config.ENCODERS_PATH`) the same encoding
    is applied to new data, for example one customer received by the API.

    Returns the encoded DataFrame and the encoders dictionary.
    """
    df = df.copy()
    text_cols = config.BINARY_ENCODING_COLS + config.ONEHOT_COLS
    prefix = config.PAYMENT_COL + "_"

    fitting = encoders is None

    if fitting:
        payment_mode = df[config.PAYMENT_COL].mode()[0]
        payment_columns = [prefix + category for category in sorted(df[config.PAYMENT_COL].dropna().unique())]
        binary_encoder = ce.BinaryEncoder(
            cols=config.BINARY_ENCODING_COLS,
            handle_unknown="value",
            handle_missing="value",
        )
        encoders = {
            "binary_encoder": binary_encoder,
            "binary_encoding_features": config.BINARY_ENCODING_COLS,
            "payment_columns": payment_columns,
            "payment_mode": payment_mode,
        }
    else:
        binary_encoder = encoders["binary_encoder"]
        payment_columns = encoders["payment_columns"]
        payment_mode = encoders["payment_mode"]

    # The customer without a payment record gets the most frequent payment type
    df[config.PAYMENT_COL] = df[config.PAYMENT_COL].fillna(payment_mode)

    payment_dummies = pd.DataFrame(
        {col: (df[config.PAYMENT_COL] == col[len(prefix):]).astype(int) for col in payment_columns},
        index=df.index,
    )

    binary_input = df[encoders["binary_encoding_features"]]
    binary_encoded = binary_encoder.fit_transform(binary_input) if fitting else binary_encoder.transform(binary_input)

    encoded = pd.concat([df.drop(columns=text_cols), binary_encoded, payment_dummies], axis=1)
    return encoded, encoders


# --------------------------------------------------------------------------
# Full build and save
# --------------------------------------------------------------------------
def build_processed_dataset(df_unprocessed: pd.DataFrame):
    """Unprocessed SQL output -> processed dataset (identifier first, target last)."""
    df, customer_ids = clean_data(df_unprocessed)
    df, encoders = encode_categoricals(df)

    processed = pd.concat([customer_ids.rename(config.ID_COL), df], axis=1)
    processed = processed[[c for c in processed.columns if c != config.TARGET] + [config.TARGET]]

    assert processed[config.ID_COL].is_unique
    assert processed[config.TARGET].notna().all() and (processed[config.TARGET] >= 0).all()
    return processed, encoders


def save_processed(processed: pd.DataFrame, encoders: dict) -> None:
    """Write the processed CSV and the fitted encoders (needed by the API for new customers)."""
    config.PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    processed.to_csv(config.PROCESSED_PATH, index=False, encoding="utf-8")
    joblib.dump(encoders, config.ENCODERS_PATH)

    print(f"Processed data saved: {config.PROCESSED_PATH.relative_to(config.ROOT_DIR)} {processed.shape}")
    print(f"Encoders saved: {config.ENCODERS_PATH.relative_to(config.ROOT_DIR)}")


def main() -> None:
    df_unprocessed = load_unprocessed()
    processed, encoders = build_processed_dataset(df_unprocessed)
    save_processed(processed, encoders)


if __name__ == "__main__":
    main()
