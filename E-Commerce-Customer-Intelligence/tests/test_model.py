import numpy as np
import pandas as pd
import pytest

from src import config, model_service as M


@pytest.fixture(scope="module")
def ctx():
    bundle, df = M.load_bundle(), M.load_modeling_data()
    return bundle, df, M.score_customers(bundle, df)


def test_pipeline_is_the_validated_random_forest(ctx):
    bundle, df, _ = ctx
    assert list(bundle.pipeline.named_steps) == ["prep", "model"]
    assert type(bundle.pipeline.named_steps["model"]).__name__ == "RandomForestRegressor"
    assert bundle.pipeline.n_features_in_ == 45 and bundle.features == list(bundle.pipeline.feature_names_in_)
    assert bundle.features == [c for c in df.columns if c not in (config.ID_COL, config.TARGET)]
    assert M.version_status(bundle.info) == "ok"


def test_split_matches_the_notebook(ctx):
    _, _, scored = ctx
    assert scored["split"].value_counts().to_dict() == {"training": 41_606, "test": 10_402}
    buyers = scored.assign(b=scored["actual_future_spend"] > 0).groupby("split")["b"].sum()
    assert (buyers["training"], buyers["test"]) == (475, 119)
    assert len(scored) == 52_008 and scored[config.ID_COL].is_unique


def test_recomputed_metrics_equal_recorded_metrics(ctx):
    bundle, _, scored = ctx
    test = scored[scored["split"] == "test"]
    got, want = M.compute_metrics(test["actual_future_spend"], test["predicted_spend"]), M.recorded_metrics(bundle)["test"]
    for k, v in want.items():
        assert got[k] == pytest.approx(v, abs=1e-9), k
    train = scored[scored["split"] == "training"]
    assert np.sqrt(((train["actual_future_spend"] - train["predicted_spend"]) ** 2).mean()) == pytest.approx(
        M.recorded_metrics(bundle)["train"]["RMSE"], abs=1e-9)


def test_predictions_are_valid_and_order_independent(ctx):
    bundle, df, scored = ctx
    assert scored["predicted_spend"].notna().all() and (scored["predicted_spend"] >= 0).all()
    shuffled = bundle.pipeline.predict(df[bundle.features[::-1]].head(500))
    assert np.allclose(shuffled, scored["predicted_spend"].head(500))
    nan_rows = pd.DataFrame(np.nan, index=range(3), columns=bundle.features)
    assert np.isfinite(bundle.pipeline.predict(nan_rows)).all()


def test_integrity_checks_all_pass(ctx):
    bundle, df, scored = ctx
    assert all(c["passed"] for c in M.integrity_checks(bundle, df, scored))


def test_gains_and_deciles_are_consistent(ctx):
    _, _, scored = ctx
    t = scored[scored["split"] == "test"]
    g = M.gains_curve(t["actual_future_spend"], t["predicted_spend"])
    assert g["Model (Random Forest)"].iloc[-1] == pytest.approx(100) and g["Perfect ranking"].iloc[-1] == pytest.approx(100)
    d = M.decile_table(t["actual_future_spend"], t["predicted_spend"])
    assert d["customers"].sum() == len(t) and d["share_of_actual_spend_pct"].sum() == pytest.approx(100)
    assert d.loc[0, "share_of_actual_spend_pct"] == pytest.approx(M.compute_metrics(t["actual_future_spend"], t["predicted_spend"])["Top 10% spend"], abs=0.01)


def test_missing_model_file_gives_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.joblib")
    with pytest.raises(M.ModelArtifactError, match="Missing model file"):
        M.load_bundle()


def test_encoders_reproduce_processed_columns():
    """categorical_encoders.joblib (repo artifact) reproduces the binary-coded state/category columns."""
    import joblib
    enc = joblib.load(config.ENCODERS_PATH)
    labels = pd.read_csv(config.ARTIFACTS_DIR / "customer_labels.csv")
    proc = pd.read_csv(config.PROCESSED_PATH)
    coded = enc["binary_encoder"].transform(labels[enc["binary_encoding_features"]])
    cols = [c for c in proc.columns if c.startswith(("historical_customer_state_", "historical_main_product_category_"))]
    assert (coded[cols].to_numpy() == proc[cols].to_numpy()).all()
