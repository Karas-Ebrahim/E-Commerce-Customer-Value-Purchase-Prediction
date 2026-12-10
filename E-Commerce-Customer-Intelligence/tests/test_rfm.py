import itertools

import numpy as np
import pandas as pd
import pytest

from src import config, rfm


@pytest.fixture(scope="module")
def built():
    return rfm.build_rfm()


def test_population_and_totals(built):
    df, _, summary = built
    assert len(df) == 93_358 and df["customer_unique_id"].is_unique
    assert int(summary["customers"].sum()) == len(df)
    raw = pd.read_csv(config.RAW_DIR / "olist_order_items_dataset.csv", usecols=["order_id", "price"])
    orders = pd.read_csv(config.RAW_DIR / "olist_orders_dataset.csv", usecols=["order_id", "order_status"])
    delivered = orders.loc[orders["order_status"] == "delivered", "order_id"]
    assert abs(df["monetary"].sum() - raw[raw["order_id"].isin(delivered)]["price"].sum()) < 0.01
    assert df["frequency"].sum() == len(delivered)            # every delivered order has items
    assert (df["recency_days"] >= 0).all() and df["last_order_date"].max() < pd.Timestamp(config.RFM_REFERENCE_DATE)


def test_recency_definition(built):
    df, _, _ = built
    ref = pd.Timestamp("2018-09-01")
    assert ((ref - df["last_order_date"]).dt.days == df["recency_days"]).all()


def test_scores_follow_the_documented_rules(built):
    df, thr, _ = built
    r_edges = [df["recency_days"].quantile(q) for q in (0.2, 0.4, 0.6, 0.8)]
    m_edges = [df["monetary"].quantile(q) for q in (0.2, 0.4, 0.6, 0.8)]
    exp_r = 5 - sum((df["recency_days"] > e).astype(int) for e in r_edges)      # independent re-derivation
    exp_m = 1 + sum((df["monetary"] > e).astype(int) for e in m_edges)
    assert (df["R_score"] == exp_r).all() and (df["M_score"] == exp_m).all()
    assert (df["F_score"] == np.minimum(df["frequency"], 3)).all()
    assert df["R_score"].value_counts(normalize=True).between(0.18, 0.22).all()        # about equal quintiles
    assert len(thr) == 13


def test_every_score_combination_gets_exactly_one_segment():
    combos = pd.DataFrame(list(itertools.product(range(1, 6), range(1, 4), range(1, 6))), columns=["R_score", "F_score", "M_score"])
    seg = rfm.assign_segment(combos)
    assert (seg != "UNASSIGNED").all() and set(seg) == set(rfm.SEGMENT_ORDER)


@pytest.mark.parametrize("r,f,m,expected", [
    (5, 3, 5, "Champions"), (4, 2, 4, "Champions"), (4, 2, 3, "Loyal Customers"), (3, 3, 5, "Loyal Customers"),
    (2, 2, 5, "At-Risk Repeat"), (1, 3, 1, "At-Risk Repeat"), (5, 1, 5, "New Customers"), (4, 1, 1, "Promising"),
    (3, 1, 3, "Need Attention"), (2, 1, 4, "High-Value Lapsed"), (1, 1, 5, "High-Value Lapsed"),
    (2, 1, 3, "Lapsed"), (1, 1, 1, "Lapsed")])
def test_segment_rules(r, f, m, expected):
    assert rfm.assign_segment(pd.DataFrame({"R_score": [r], "F_score": [f], "M_score": [m]})).iloc[0] == expected


def test_engine_reproduces_the_ml_features_at_the_ml_cutoff():
    """With the ML cutoff and the ML leakage rule (purchased AND delivered before the cutoff), the RFM engine must give the
    same frequency, merchandise value and recency as the processed modeling dataset, for all 52,008 customers."""
    engine = rfm.compute_rfm(reference_date="2018-03-01", require_delivered_by_reference=True)
    proc = pd.read_csv(config.PROCESSED_PATH, usecols=["customer_unique_id", "historical_order_count",
                                                       "historical_total_merchandise_value", "recency_days"])
    m = proc.merge(engine, on="customer_unique_id", how="left", suffixes=("_ml", "_rfm"))
    assert len(proc) == 52_008 and m["frequency"].notna().all()
    assert (m["historical_order_count"] == m["frequency"]).all()
    assert (m["historical_total_merchandise_value"] - m["monetary"]).abs().max() < 0.01
    assert (m["recency_days_ml"] == m["recency_days_rfm"]).all()
    assert len(engine) - len(proc) == 5                       # the 5 customers removed by the repo's cleaning step


def test_rfm_is_independent_of_the_modeling_population(built):
    df, _, _ = built
    assert len(df) > 52_008           # RFM covers all eligible customers, not only the modeling dataset
