"""Model integration: loads the EXISTING validated Random Forest pipeline and scores the modeling dataset.

Nothing here trains, tunes or replaces a model. The pipeline (imputers + scalers + RandomForestRegressor)
was fitted in `notebooks/modeling/05_modeling.ipynb` and saved with joblib; this module only

* loads it and checks it against `artifacts/models.json` (library version, feature names and order),
* rebuilds the notebook's stratified 80/20 split (same seed) to label every customer as training or test,
* scores the 52,008 customers of the processed modeling dataset (cutoff 2018-03-01),
* recomputes the evaluation metrics so they can be compared with the recorded ones.

The model is defined ONLY for the customers of the modeling dataset (delivered orders before
2018-03-01). It does not cover the other customers of the RFM / SQL analytics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (average_precision_score, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from src import config

TEST_SIZE = 0.2          # as in the modeling notebook (stratified on whether the customer buys)
RANDOM_STATE = 42

BINARY_CODE_PREFIXES = ("historical_customer_state_", "historical_main_product_category_")


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact is missing or incompatible; the message is shown in the dashboard."""


@dataclass
class ModelBundle:
    pipeline: object
    info: dict
    comparison: pd.DataFrame

    @property
    def features(self) -> list[str]:
        return list(self.info["features"])


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------


def version_status(info: dict) -> str:
    """'ok' (same version), 'patch' (same major.minor) or 'mismatch' (the pickle may not load)."""
    saved, current = info["scikit_learn_version"], sklearn.__version__
    if saved == current:
        return "ok"
    return "patch" if saved.split(".")[:2] == current.split(".")[:2] else "mismatch"


def _shown(path) -> str:
    """Path relative to the project when possible (never raises)."""
    try:
        return str(path.relative_to(config.ROOT_DIR))
    except ValueError:
        return str(path)


def load_bundle() -> ModelBundle:
    for path in (config.MODEL_PATH, config.MODEL_INFO_PATH, config.MODEL_COMPARISON_PATH):
        if not path.exists():
            raise ModelArtifactError(
                f"Missing model file: {_shown(path)}. Copy the files of "
                "Modeling_Package.zip into the project (models/ and artifacts/).")
    info = json.loads(config.MODEL_INFO_PATH.read_text(encoding="utf-8"))
    if version_status(info) == "mismatch":
        raise ModelArtifactError(
            f"The model was saved with scikit-learn {info['scikit_learn_version']} but this environment has "
            f"{sklearn.__version__}. Install the pinned version: pip install -r requirements.txt")
    pipeline = joblib.load(config.MODEL_PATH)
    comparison = pd.read_csv(config.MODEL_COMPARISON_PATH)
    if list(pipeline.feature_names_in_) != info["features"]:
        raise ModelArtifactError("Feature names/order of the model do not match artifacts/models.json.")
    return ModelBundle(pipeline, info, comparison)


def load_modeling_data() -> pd.DataFrame:
    if not config.PROCESSED_PATH.exists():
        raise ModelArtifactError(f"Missing processed dataset: {_shown(config.PROCESSED_PATH)}")
    return pd.read_csv(config.PROCESSED_PATH)


# ----------------------------------------------------------------------------------------------
# Split and scoring
# ----------------------------------------------------------------------------------------------


def split_labels(df: pd.DataFrame, features: list[str]) -> pd.Series:
    """'training' / 'test' for every customer: the notebook's stratified 80/20 split (seed 42)."""
    y = df[config.TARGET]
    _, X_test, _, _ = train_test_split(df[features], y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                                       stratify=(y > 0))
    labels = pd.Series("training", index=df.index, name="split")
    labels.loc[X_test.index] = "test"
    return labels


def score_customers(bundle: ModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    """One row per modeling customer: split, predicted spend (6 months) and the observed future spend."""
    pred = bundle.pipeline.predict(df[bundle.features])
    return pd.DataFrame({
        config.ID_COL: df[config.ID_COL].to_numpy(),
        "split": split_labels(df, bundle.features).to_numpy(),
        "predicted_spend": pred,
        "actual_future_spend": df[config.TARGET].to_numpy(),
    })


# ----------------------------------------------------------------------------------------------
# Metrics (same definitions as the modeling notebook)
# ----------------------------------------------------------------------------------------------


def top_decile_capture(y_true, pred, fraction: float = 0.10) -> tuple[float, float]:
    """Share (%) of the total real spend and of all buyers found in the top 10% of customers by prediction.
    Ties are broken with a seeded random draw, exactly as in the notebook."""
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    rng = np.random.default_rng(RANDOM_STATE)
    order = np.lexsort((rng.random(len(pred)), -pred))
    top = order[: int(len(pred) * fraction)]
    return float(y_true[top].sum() / y_true.sum() * 100), float((y_true[top] > 0).sum() / (y_true > 0).sum() * 100)


def compute_metrics(y_true, pred) -> dict:
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    flag = y_true > 0
    spend, buyers = top_decile_capture(y_true, pred)
    mse = mean_squared_error(y_true, pred)
    return {
        "MAE": float(mean_absolute_error(y_true, pred)), "MSE": float(mse), "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, pred)), "ROC-AUC": float(roc_auc_score(flag, pred)),
        "PR-AUC": float(average_precision_score(flag, pred)),
        "Top 10% spend": spend, "Top 10% buyers": buyers,
    }


def recorded_metrics(bundle: ModelBundle, name: str = "Random Forest") -> dict:
    """The metrics saved by the notebook in models.json (test set and train set)."""
    m = bundle.info["test_metrics"][name]
    return {
        "test": {"MAE": m["Test MAE"], "MSE": m["Test MSE"], "RMSE": m["Test RMSE"], "R2": m["Test R2"],
                 "ROC-AUC": m["Test ROC-AUC"], "PR-AUC": m["Test PR-AUC"],
                 "Top 10% spend": m["Top 10% spend"], "Top 10% buyers": m["Top 10% buyers"]},
        "train": {"MAE": m["Train MAE"], "RMSE": m["Train RMSE"], "R2": m["Train R2"]},
    }


def baseline_metrics(bundle: ModelBundle) -> dict:
    return {k: bundle.info["test_metrics"][k] for k in ("Always zero", "Always mean")}


# ----------------------------------------------------------------------------------------------
# Diagnostics for the dashboard
# ----------------------------------------------------------------------------------------------


def gains_curve(y_true, pred, points: int = 200) -> pd.DataFrame:
    """Cumulative share of the real spend found when customers are ranked by predicted spend."""
    y_true, pred = np.asarray(y_true, dtype=float), np.asarray(pred, dtype=float)
    n, total = len(y_true), y_true.sum()
    idx = np.unique(np.linspace(1, n, points).astype(int))
    model = np.cumsum(y_true[np.argsort(-pred, kind="stable")]) / total
    perfect = np.cumsum(np.sort(y_true)[::-1]) / total
    return pd.DataFrame({"pct_customers": idx / n * 100, "Model (Random Forest)": model[idx - 1] * 100,
                         "Perfect ranking": perfect[idx - 1] * 100, "Random ranking": idx / n * 100})


def decile_table(y_true, pred) -> pd.DataFrame:
    """Customers split in 10 equal groups by predicted spend (decile 1 = highest predictions)."""
    d = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "p": np.asarray(pred, dtype=float)})
    d["decile"] = pd.qcut(d["p"].rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)
    g = d.groupby("decile").agg(customers=("y", "size"), buyers=("y", lambda s: int((s > 0).sum())),
                                avg_predicted_spend=("p", "mean"), avg_actual_spend=("y", "mean"),
                                actual_spend=("y", "sum")).reset_index()
    g["buyer_rate_pct"] = 100.0 * g["buyers"] / g["customers"]
    g["share_of_actual_spend_pct"] = 100.0 * g["actual_spend"] / g["actual_spend"].sum()
    return g


def feature_importances(bundle: ModelBundle) -> pd.DataFrame:
    prep = bundle.pipeline.named_steps["prep"]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    imp = bundle.pipeline.named_steps["model"].feature_importances_
    out = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)
    out["is_binary_code_bit"] = out["feature"].str.startswith(BINARY_CODE_PREFIXES)
    return out.reset_index(drop=True)


def integrity_checks(bundle: ModelBundle, df: pd.DataFrame, scored: pd.DataFrame) -> list[dict]:
    """Checks shown on the Model page: the artifact is compatible with the data and reproduces its metrics."""
    info, feats = bundle.info, bundle.features
    test = scored[scored["split"] == "test"]
    recomputed = compute_metrics(test["actual_future_spend"], test["predicted_spend"])
    rec = recorded_metrics(bundle)["test"]
    worst = max(abs(recomputed[k] - rec[k]) for k in rec)
    checks = [
        ("scikit-learn version matches the one that saved the model", version_status(info) == "ok",
         f"saved {info['scikit_learn_version']} / running {sklearn.__version__}"),
        ("45 features expected by the pipeline", len(feats) == 45 == bundle.pipeline.n_features_in_,
         f"{len(feats)} in models.json, {bundle.pipeline.n_features_in_} in the pipeline"),
        ("feature names and order = processed dataset columns",
         feats == [c for c in df.columns if c not in (config.ID_COL, config.TARGET)], "identical order"),
        ("train / test sizes = models.json",
         (int((scored['split'] == 'training').sum()), len(test)) == (info["train_rows"], info["test_rows"]),
         f"{(scored['split'] == 'training').sum():,} / {len(test):,}"),
        ("no missing or negative predictions",
         bool(scored["predicted_spend"].notna().all() and (scored["predicted_spend"] >= 0).all()),
         f"min {scored['predicted_spend'].min():.3f}, max {scored['predicted_spend'].max():.3f}"),
        ("test metrics recomputed here = metrics recorded in models.json", worst < 1e-6,
         f"largest difference {worst:.2e}"),
    ]
    return [{"check": c, "passed": bool(ok), "detail": d} for c, ok, d in checks]
