"""RFM segmentation built from the raw Olist files.

This is HISTORICAL ANALYTICS. It uses the whole data period and a reference date of
2018-09-01. It is independent of the machine-learning cutoff (2018-03-01) used by the
modeling dataset, so the two must never be mixed in one chart without a label.

Definitions (approved)
----------------------
Eligible customer : a `customer_unique_id` with at least one DELIVERED order that has
                    at least one row in `olist_order_items_dataset`, purchased before
                    the reference date.
Recency   (days)  : reference date minus the date of the customer's last delivered order.
                    The order date is `order_purchase_timestamp` (same convention as the
                    SQL business questions notebook).
Frequency         : number of delivered orders.
Monetary          : sum of `order_items.price` over delivered orders (freight excluded).

Scoring (transparent, fixed rules; thresholds are exported to a CSV)
--------------------------------------------------------------------
R score 1-5 : quintiles of recency (5 = most recent). Cut-offs are quantiles of the data.
F score 1-3 : 1 order -> 1, 2 orders -> 2, 3+ orders -> 3. Fixed tiers, because about 97%
              of customers have exactly one order and quintiles would be meaningless.
M score 1-5 : quintiles of monetary value (5 = highest). Cut-offs are quantiles of the data.

Segments (mutually exclusive, applied in this order, first match wins)
----------------------------------------------------------------------
Champions            F>=2 and R>=4 and M>=4
Loyal Customers      F>=2 and R>=3
At-Risk Repeat       F>=2 and R<=2
New Customers        F=1  and R=5
Promising            F=1  and R=4
Need Attention       F=1  and R=3
High-Value Lapsed    F=1  and R<=2 and M>=4
Lapsed               F=1  and R<=2 and M<=3
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

SEGMENT_ORDER = ["Champions", "Loyal Customers", "At-Risk Repeat", "New Customers",
                 "Promising", "Need Attention", "High-Value Lapsed", "Lapsed"]

SEGMENT_RULES = {
    "Champions": "F>=2 and R>=4 and M>=4",
    "Loyal Customers": "F>=2 and R>=3 (not Champions)",
    "At-Risk Repeat": "F>=2 and R<=2",
    "New Customers": "F=1 and R=5",
    "Promising": "F=1 and R=4",
    "Need Attention": "F=1 and R=3",
    "High-Value Lapsed": "F=1 and R<=2 and M>=4",
    "Lapsed": "F=1 and R<=2 and M<=3",
}


def compute_rfm(raw_dir=None, reference_date: str | None = None,
                require_delivered_by_reference: bool = False) -> pd.DataFrame:
    """Return one row per eligible customer with recency, frequency and monetary values.

    `require_delivered_by_reference` is False for the approved dashboard RFM (all delivered orders
    purchased before the reference date). Set it to True to also require that the order was
    DELIVERED before the reference date: this is the leakage-safe rule of the ML feature build and is
    only used by the test that cross-checks this engine against the processed modeling dataset."""
    raw_dir = raw_dir or config.RAW_DIR
    ref = pd.Timestamp(reference_date or config.RFM_REFERENCE_DATE)

    orders = pd.read_csv(raw_dir / "olist_orders_dataset.csv",
                         usecols=["order_id", "customer_id", "order_status", "order_purchase_timestamp",
                                  "order_delivered_customer_date"],
                         parse_dates=["order_purchase_timestamp", "order_delivered_customer_date"])
    customers = pd.read_csv(raw_dir / "olist_customers_dataset.csv",
                            usecols=["customer_id", "customer_unique_id"])
    items = pd.read_csv(raw_dir / "olist_order_items_dataset.csv", usecols=["order_id", "price"])

    delivered = orders[(orders["order_status"] == "delivered")
                       & (orders["order_purchase_timestamp"] < ref)]
    if require_delivered_by_reference:
        delivered = delivered[delivered["order_delivered_customer_date"] < ref]
    order_value = items.groupby("order_id", as_index=False)["price"].sum().rename(columns={"price": "order_value"})
    delivered = delivered.merge(order_value, on="order_id", how="inner")          # keeps orders with items
    delivered = delivered.merge(customers, on="customer_id", how="inner")

    delivered["order_date"] = delivered["order_purchase_timestamp"].dt.normalize()
    rfm = delivered.groupby("customer_unique_id").agg(
        last_order_date=("order_date", "max"),
        first_order_date=("order_date", "min"),
        frequency=("order_id", "nunique"),
        monetary=("order_value", "sum"),
    ).reset_index()
    rfm["recency_days"] = (ref - rfm["last_order_date"]).dt.days
    rfm["monetary"] = rfm["monetary"].round(2)
    return rfm


def _quintile_edges(series: pd.Series) -> list[float]:
    """Upper cut-offs of quintiles 1-4 (the 20/40/60/80th percentiles)."""
    return [float(series.quantile(q)) for q in (0.2, 0.4, 0.6, 0.8)]


def _score_by_edges(values: pd.Series, edges: list[float]) -> pd.Series:
    """Score 1..5: value <= edge[0] -> 1, <= edge[1] -> 2, ..., above edge[3] -> 5."""
    return (np.searchsorted(np.array(edges), values.to_numpy(), side="left") + 1).astype(int)


def score_rfm(rfm: pd.DataFrame):
    """Add R, F, M scores. Returns (scored dataframe, thresholds dataframe)."""
    out = rfm.copy()
    r_edges = _quintile_edges(out["recency_days"])      # small recency = recent = good
    m_edges = _quintile_edges(out["monetary"])
    # recency: LOWER is better, so the score is reversed (5 = most recent)
    out["R_score"] = 6 - _score_by_edges(out["recency_days"], r_edges)
    out["F_score"] = np.select([out["frequency"] >= 3, out["frequency"] == 2], [3, 2], default=1)
    out["M_score"] = _score_by_edges(out["monetary"], m_edges)
    out["RFM_score"] = out["R_score"].astype(str) + out["F_score"].astype(str) + out["M_score"].astype(str)

    rows = []
    for k in range(5):
        lo_r = "-inf" if k == 0 else r_edges[k - 1]
        hi_r = r_edges[k] if k < 4 else "inf"
        rows.append({"dimension": "Recency (days)", "score": 5 - k, "rule": f"{lo_r} < value <= {hi_r}" if k else f"value <= {hi_r}"})
    for k in range(5):
        lo_m = m_edges[k - 1] if k else None
        hi_m = m_edges[k] if k < 4 else None
        rule = (f"value <= {hi_m:.2f}" if k == 0 else
                f"value > {lo_m:.2f}" if k == 4 else f"{lo_m:.2f} < value <= {hi_m:.2f}")
        rows.append({"dimension": "Monetary (price sum)", "score": k + 1, "rule": rule})
    rows += [{"dimension": "Frequency (orders)", "score": 1, "rule": "1 order"},
             {"dimension": "Frequency (orders)", "score": 2, "rule": "2 orders"},
             {"dimension": "Frequency (orders)", "score": 3, "rule": "3 or more orders"}]
    return out, pd.DataFrame(rows)


def assign_segment(df: pd.DataFrame) -> pd.Series:
    r, f, m = df["R_score"], df["F_score"], df["M_score"]
    conds = [
        (f >= 2) & (r >= 4) & (m >= 4),
        (f >= 2) & (r >= 3),
        (f >= 2) & (r <= 2),
        (f == 1) & (r == 5),
        (f == 1) & (r == 4),
        (f == 1) & (r == 3),
        (f == 1) & (r <= 2) & (m >= 4),
        (f == 1) & (r <= 2) & (m <= 3),
    ]
    return pd.Series(np.select(conds, SEGMENT_ORDER, default="UNASSIGNED"), index=df.index)


def segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("segment")
    s = g.agg(customers=("customer_unique_id", "count"),
              avg_recency_days=("recency_days", "mean"),
              avg_frequency=("frequency", "mean"),
              avg_monetary=("monetary", "mean"),
              total_monetary=("monetary", "sum")).reset_index()
    s["customer_share_pct"] = s["customers"] / s["customers"].sum() * 100
    s["revenue_share_pct"] = s["total_monetary"] / s["total_monetary"].sum() * 100
    s["rule"] = s["segment"].map(SEGMENT_RULES)
    s["segment"] = pd.Categorical(s["segment"], SEGMENT_ORDER, ordered=True)
    return s.sort_values("segment").round(2).reset_index(drop=True)


def build_rfm(raw_dir=None, reference_date: str | None = None):
    rfm, thresholds = score_rfm(compute_rfm(raw_dir, reference_date))
    rfm["segment"] = assign_segment(rfm)
    assert (rfm["segment"] != "UNASSIGNED").all(), "every customer must receive a segment"
    return rfm, thresholds, segment_summary(rfm)


if __name__ == "__main__":
    rfm, thr, summ = build_rfm()
    config.ARTIFACTS_DIR.mkdir(exist_ok=True)
    rfm.to_csv(config.RFM_OUTPUT_PATH, index=False)
    thr.to_csv(config.RFM_THRESHOLDS_PATH, index=False)
    summ.to_csv(config.RFM_SEGMENT_SUMMARY_PATH, index=False)
    print(f"{len(rfm):,} customers -> {config.RFM_OUTPUT_PATH}")
    print(summ.to_string(index=False))
