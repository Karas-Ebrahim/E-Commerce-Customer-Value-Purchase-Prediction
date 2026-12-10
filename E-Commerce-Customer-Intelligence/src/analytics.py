"""Business metrics of the dashboard, written in pandas so that the dashboard filters can be applied.

Every function mirrors one question of the SQL Business Questions notebook
(`notebooks/sql/business questions/02_Business_Questions_Olist_SQL.ipynb`) and works on the
three analysis views loaded by `src.sql_views.load_tables`:

    orders   : one row per delivered order (revenue = order payment value, freight included)
    items    : one row per item of a delivered order (product revenue = price, freight excluded)
    customers: one row per customer_unique_id (first / second order, 90-day repeat flags)

Numbers are NOT rounded here (the UI rounds when it displays). With no filter applied, every function
returns the same values as the notebook's SQL; `tests/test_analytics_vs_sql.py` proves it by running the
notebook's own queries and comparing the results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# Filters
# ----------------------------------------------------------------------------------------------


def filter_orders(orders: pd.DataFrame, ym_from: str | None = None, ym_to: str | None = None,
                  states: list[str] | None = None) -> pd.DataFrame:
    """Keep orders whose purchase month is within [ym_from, ym_to] ('YYYY-MM') and, optionally,
    whose customer state is in `states`. An empty / None `states` means all states."""
    out = orders
    if ym_from:
        out = out[out["purchase_ym"] >= ym_from]
    if ym_to:
        out = out[out["purchase_ym"] <= ym_to]
    if states:
        out = out[out["customer_state"].isin(states)]
    return out


def filter_items(items: pd.DataFrame, ym_from: str | None = None, ym_to: str | None = None,
                 categories: list[str] | None = None) -> pd.DataFrame:
    out = items
    if ym_from:
        out = out[out["purchase_ym"] >= ym_from]
    if ym_to:
        out = out[out["purchase_ym"] <= ym_to]
    if categories:
        out = out[out["category"].isin(categories)]
    return out


# ----------------------------------------------------------------------------------------------
# Headline KPIs
# ----------------------------------------------------------------------------------------------


def headline_kpis(orders: pd.DataFrame) -> dict:
    n_orders = len(orders)
    revenue = float(orders["order_payment_value"].sum())
    return {
        "orders": n_orders,
        "customers": int(orders["customer_unique_id"].nunique()),
        "revenue": revenue,
        "aov": revenue / n_orders if n_orders else float("nan"),
        "first_order": orders["purchase_ts"].min(),
        "last_order": orders["purchase_ts"].max(),
    }


def repeat_kpis(customers: pd.DataFrame) -> dict:
    """Share of customers with 2+ delivered orders and the 90-day repeat rate (notebook Q1 / Q10)."""
    n = len(customers)
    repeaters = int((customers["total_orders"] >= 2).sum())
    eligible = int(customers["has_90d_window"].sum())
    rep90 = int(customers["repeat_within_90d"].sum())
    return {
        "customers": n,
        "repeat_customers": repeaters,
        "repeat_customer_pct": 100.0 * repeaters / n if n else float("nan"),
        "eligible_90d": eligible,
        "repeat_90d": rep90,
        "repeat_rate_90d_pct": 100.0 * rep90 / eligible if eligible else float("nan"),
    }


# ----------------------------------------------------------------------------------------------
# Objective 1: purchase frequency (Q1, Q2)
# ----------------------------------------------------------------------------------------------


def frequency_distribution(orders: pd.DataFrame) -> pd.DataFrame:
    """Q1: customers by number of delivered orders (1, 2, 3, 4, 5+), plus the '2+' and 'All' rows."""
    per_customer = orders.groupby("customer_unique_id").size()
    bucket = per_customer.clip(upper=5)
    g = pd.DataFrame({"n": per_customer, "bucket": bucket}).groupby("bucket").agg(
        customers=("n", "size"), orders=("n", "sum"))
    total_c, total_o = g["customers"].sum(), g["orders"].sum()
    rows = [{"orders_per_customer": "5+" if b == 5 else str(b), "customers": r.customers, "orders": r.orders}
            for b, r in g.iterrows()]
    multi = g[g.index >= 2]
    rows.append({"orders_per_customer": "More than one order (2+)",
                 "customers": multi["customers"].sum(), "orders": multi["orders"].sum()})
    rows.append({"orders_per_customer": "All customers", "customers": total_c, "orders": total_o})
    df = pd.DataFrame(rows)
    df["pct_of_customers"] = 100.0 * df["customers"] / total_c
    df["pct_of_orders"] = 100.0 * df["orders"] / total_o
    df["avg_orders_per_customer"] = df["orders"] / df["customers"]
    return df[["orders_per_customer", "customers", "pct_of_customers", "orders", "pct_of_orders",
               "avg_orders_per_customer"]]


def monthly_active_customers(orders: pd.DataFrame) -> pd.DataFrame:
    """Q2: per month, active customers, delivered orders and orders per active customer."""
    cm = orders.groupby(["purchase_ym", "customer_unique_id"]).size().rename("orders_in_month").reset_index()
    out = cm.groupby("purchase_ym").agg(
        active_customers=("customer_unique_id", "size"),
        delivered_orders=("orders_in_month", "sum"),
        customers_with_2plus_orders=("orders_in_month", lambda s: int((s > 1).sum())),
    ).reset_index().rename(columns={"purchase_ym": "year_month"})
    out["avg_orders_per_active_customer"] = out["delivered_orders"] / out["active_customers"]
    out["pct_customers_with_2plus_orders"] = 100.0 * out["customers_with_2plus_orders"] / out["active_customers"]
    return out.sort_values("year_month").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Objective 2: revenue (Q3, Q4, Q5)
# ----------------------------------------------------------------------------------------------

_MOM_RANGE = ("2017-02", "2018-08")     # same range as the notebook: earlier months have too few orders
_YOY_RANGE = ("2018-01", "2018-08")


def _shift_month(ym: str, months: int) -> str:
    return str((pd.Period(ym, freq="M") + months))


def monthly_revenue(orders: pd.DataFrame) -> pd.DataFrame:
    """Q3: orders and order payment value by month, with month-over-month growth (Feb-2017..Aug-2018),
    year-over-year growth (Jan-2018..Aug-2018, vs the same month of 2017) and cumulative revenue."""
    m = orders.groupby("purchase_ym").agg(orders=("order_id", "size"),
                                          order_payment_value=("order_payment_value", "sum")).reset_index()
    m = m.rename(columns={"purchase_ym": "year_month"}).sort_values("year_month").reset_index(drop=True)
    rev = m.set_index("year_month")["order_payment_value"]
    prev = m["year_month"].map(lambda ym: rev.get(_shift_month(ym, -1))).astype(float)
    prev_year = m["year_month"].map(lambda ym: rev.get(_shift_month(ym, -12))).astype(float)
    in_mom = m["year_month"].between(*_MOM_RANGE)
    in_yoy = m["year_month"].between(*_YOY_RANGE)
    m["mom_growth_pct"] = np.where(in_mom, 100.0 * (m["order_payment_value"] - prev) / prev, np.nan)
    m["yoy_growth_pct"] = np.where(in_yoy, 100.0 * (m["order_payment_value"] - prev_year) / prev_year, np.nan)
    m["cumulative_order_payment_value"] = m["order_payment_value"].cumsum()
    return m


def like_for_like(orders: pd.DataFrame) -> dict:
    """Jan-Aug 2017 vs Jan-Aug 2018 (equal periods), as in notebook Q3 / Q5."""
    def part(year):
        sel = orders[(orders["purchase_year"] == year) & (orders["purchase_month"] <= "08")]
        return float(sel["order_payment_value"].sum()), len(sel)

    r17, o17 = part("2017")
    r18, o18 = part("2018")
    return {
        "revenue_2017": r17, "revenue_2018": r18, "orders_2017": o17, "orders_2018": o18,
        "revenue_growth_pct": 100.0 * (r18 / r17 - 1) if r17 else float("nan"),
        "orders_growth_pct": 100.0 * (o18 / o17 - 1) if o17 else float("nan"),
    }


def revenue_by_city(orders: pd.DataFrame) -> pd.DataFrame:
    """Q4: customer cities ranked by order payment value (share = of the orders passed in)."""
    g = orders.groupby(["customer_city", "customer_state"]).agg(
        orders=("order_id", "size"), order_payment_value=("order_payment_value", "sum")).reset_index()
    total = g["order_payment_value"].sum()
    g["pct_of_total"] = 100.0 * g["order_payment_value"] / total if total else np.nan
    return g.sort_values("order_payment_value", ascending=False).reset_index(drop=True)


def revenue_by_state(orders: pd.DataFrame) -> pd.DataFrame:
    """Q5: customer states ranked by order payment value, with the Jan-Aug 2017 vs 2018 comparison."""
    o = orders.assign(
        j17=np.where((orders["purchase_year"] == "2017") & (orders["purchase_month"] <= "08"),
                     orders["order_payment_value"], 0.0),
        j18=np.where((orders["purchase_year"] == "2018") & (orders["purchase_month"] <= "08"),
                     orders["order_payment_value"], 0.0))
    g = o.groupby("customer_state").agg(
        orders=("order_id", "size"), total_order_payment_value=("order_payment_value", "sum"),
        jan_aug_2017=("j17", "sum"), jan_aug_2018=("j18", "sum")).reset_index()
    total = g["total_order_payment_value"].sum()
    g["pct_of_total"] = 100.0 * g["total_order_payment_value"] / total if total else np.nan
    g["yoy_growth_pct"] = np.where(g["jan_aug_2017"] > 0, 100.0 * (g["jan_aug_2018"] / g["jan_aug_2017"] - 1), np.nan)
    return g.sort_values("total_order_payment_value", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Objective 3: average order value (Q6, Q7)
# ----------------------------------------------------------------------------------------------


def aov_by_quarter(orders: pd.DataFrame) -> pd.DataFrame:
    """Q6: order-level AOV by purchase quarter (flags quarters with orders in fewer than 3 months)."""
    g = orders.groupby("purchase_quarter").agg(
        months_with_orders=("purchase_month", "nunique"), orders=("order_id", "size"),
        order_payment_value=("order_payment_value", "sum"), avg_order_value=("order_payment_value", "mean")
    ).reset_index().rename(columns={"purchase_quarter": "period"})
    g["quarter_status"] = np.where(g["months_with_orders"] == 3, "complete", "INCOMPLETE")
    total = pd.DataFrame([{
        "period": "All periods", "months_with_orders": orders["purchase_ym"].nunique(), "orders": len(orders),
        "order_payment_value": orders["order_payment_value"].sum(),
        "avg_order_value": orders["order_payment_value"].mean(), "quarter_status": "all data"}])
    return pd.concat([g.sort_values("period"), total], ignore_index=True)[
        ["period", "months_with_orders", "quarter_status", "orders", "order_payment_value", "avg_order_value"]]


AOV_SEGMENTS = ["1) under 50", "2) 50 - 99.99", "3) 100 - 199.99", "4) 200 - 499.99", "5) 500 and above"]


def customer_aov_segments(orders: pd.DataFrame) -> pd.DataFrame:
    """Q7: customers grouped by their own AOV (total paid / number of delivered orders)."""
    c = orders.groupby("customer_unique_id").agg(total_paid=("order_payment_value", "sum"),
                                                 aov=("order_payment_value", "mean")).reset_index()
    seg = pd.cut(c["aov"], bins=[-np.inf, 50, 100, 200, 500, np.inf], labels=AOV_SEGMENTS, right=False)
    g = c.assign(customer_aov_segment=seg).groupby("customer_aov_segment", observed=False).agg(
        customers=("aov", "size"), total_paid=("total_paid", "sum"), avg_customer_aov=("aov", "mean")).reset_index()
    g["customer_aov_segment"] = g["customer_aov_segment"].astype(str)
    allrow = pd.DataFrame([{"customer_aov_segment": "All customers", "customers": len(c),
                            "total_paid": c["total_paid"].sum(), "avg_customer_aov": c["aov"].mean()}])
    out = pd.concat([g, allrow], ignore_index=True)
    out["pct_of_customers"] = 100.0 * out["customers"] / len(c) if len(c) else np.nan
    out["pct_of_revenue"] = 100.0 * out["total_paid"] / c["total_paid"].sum() if len(c) else np.nan
    return out.rename(columns={"total_paid": "order_payment_value"})[
        ["customer_aov_segment", "customers", "pct_of_customers", "order_payment_value", "pct_of_revenue",
         "avg_customer_aov"]]


# ----------------------------------------------------------------------------------------------
# Objective 4: product performance (Q8, Q9, supporting question)
# ----------------------------------------------------------------------------------------------


def category_sales(items: pd.DataFrame) -> pd.DataFrame:
    """Q8: categories by product revenue (item price, freight excluded) and units sold."""
    g = items.groupby("category").agg(orders=("order_id", "nunique"), units_sold=("order_id", "size"),
                                      product_revenue=("price", "sum")).reset_index()
    g["revenue_rank"] = g["product_revenue"].rank(method="min", ascending=False).astype(int)
    g["units_rank"] = g["units_sold"].rank(method="min", ascending=False).astype(int)
    g["avg_unit_price"] = g["product_revenue"] / g["units_sold"]
    g = g.sort_values("product_revenue", ascending=False).reset_index(drop=True)
    total = g["product_revenue"].sum()
    g["pct_of_product_revenue"] = 100.0 * g["product_revenue"] / total if total else np.nan
    g["cumulative_pct"] = g["pct_of_product_revenue"].cumsum()
    return g


def product_sales(items: pd.DataFrame) -> pd.DataFrame:
    """Q9: individual products (product_id) by product revenue and units sold."""
    g = items.groupby(["product_id", "category"]).agg(orders=("order_id", "nunique"), units_sold=("order_id", "size"),
                                                      product_revenue=("price", "sum")).reset_index()
    g["revenue_rank"] = g["product_revenue"].rank(method="min", ascending=False).astype(int)
    g["units_rank"] = g["units_sold"].rank(method="min", ascending=False).astype(int)
    g["avg_unit_price"] = g["product_revenue"] / g["units_sold"]
    g["pct_of_product_revenue"] = 100.0 * g["product_revenue"] / g["product_revenue"].sum()
    return g.sort_values("product_revenue", ascending=False).reset_index(drop=True)


def review_scores_by_category(items: pd.DataFrame, orders: pd.DataFrame, order_scores: pd.DataFrame,
                              min_orders: int = 1000, min_reviewed: int = 1000) -> pd.DataFrame:
    """Supporting question: average review score of high-volume categories vs all delivered orders.
    A review belongs to an ORDER: an order with items of several categories counts for each of them."""
    score = order_scores.set_index("order_id")["review_score"]
    co = items[["order_id", "category"]].drop_duplicates()
    co = co.assign(score=co["order_id"].map(score))
    g = co.groupby("category").agg(orders=("order_id", "size"), reviewed_orders=("score", "count"),
                                   score_sum=("score", "sum"),
                                   low_review_orders=("score", lambda s: int((s <= 2).sum()))).reset_index()
    g = g[(g["orders"] >= min_orders) & (g["reviewed_orders"] >= min_reviewed)]
    s_all = orders["order_id"].map(score)
    bench = {"category": "All delivered orders (benchmark)", "orders": len(orders),
             "reviewed_orders": int(s_all.notna().sum()), "score_sum": float(s_all.sum()),
             "low_review_orders": int((s_all <= 2).sum())}
    g = pd.concat([g, pd.DataFrame([bench])], ignore_index=True)
    g["review_coverage_pct"] = 100.0 * g["reviewed_orders"] / g["orders"]
    g["avg_review_score"] = g["score_sum"] / g["reviewed_orders"]
    g["diff_vs_benchmark"] = g["avg_review_score"] - bench["score_sum"] / bench["reviewed_orders"]
    g["pct_low_reviews"] = 100.0 * g["low_review_orders"] / g["reviewed_orders"]
    g["is_benchmark"] = g["category"].str.contains("benchmark")
    return g.sort_values(["is_benchmark", "avg_review_score", "category"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Objective 5: repeat purchase (Q10, Q11, Q12)
# ----------------------------------------------------------------------------------------------


def repeat_by_first_quarter(customers: pd.DataFrame) -> pd.DataFrame:
    """Q10: 90-day repeat rate by first-purchase quarter (0-90 days and strict 1-90 days)."""
    def agg(df):
        return pd.Series({
            "customers": len(df), "eligible_customers": int(df["has_90d_window"].sum()),
            "repeat_within_90d": int(df["repeat_within_90d"].sum()),
            "strict_repeat_within_90d": int(df["repeat_within_90d_strict"].sum()),
            "repeat_any_time": int(df["second_ts"].notna().sum())})

    g = customers.groupby("first_purchase_quarter").apply(agg, include_groups=False).reset_index()
    total = agg(customers)
    g = pd.concat([g, pd.DataFrame([{"first_purchase_quarter": "All customers", **total.to_dict()}])],
                  ignore_index=True)
    elig = g["eligible_customers"].replace(0, np.nan)
    g["repeat_rate_90d_pct"] = 100.0 * g["repeat_within_90d"] / elig
    g["strict_repeat_rate_90d_pct"] = 100.0 * g["strict_repeat_within_90d"] / elig
    g["repeat_rate_any_time_pct"] = 100.0 * g["repeat_any_time"] / g["customers"]
    return g


GAP_BUCKETS = ["Same calendar day (0 days)", "1 - 7 days", "8 - 30 days", "31 - 90 days", "91 - 180 days",
               "181 - 365 days", "Over 365 days"]


def _gap_bucket(days: pd.Series) -> pd.Series:
    return pd.cut(days, bins=[-np.inf, 0, 7, 30, 90, 180, 365, np.inf], labels=GAP_BUCKETS, right=True)


def repeat_gap_distribution(customers: pd.DataFrame) -> pd.DataFrame:
    """Q11: calendar days between the first and the second delivered order (exact median)."""
    rep = customers[customers["second_ts"].notna()]
    pops = {"All repeat customers": rep,
            "Repeat customers with 365+ days of follow-up": rep[rep["has_365d_window"] == 1]}
    rows = []
    for name, df in pops.items():
        d = df["days_to_second_order"]
        b = _gap_bucket(d)
        for label in GAP_BUCKETS:
            sel = d[b == label]
            rows.append({"population": name, "time_between_first_and_second_order": label,
                         "repeat_customers": len(sel), "pct_of_population": 100.0 * len(sel) / len(d) if len(d) else np.nan,
                         "avg_days": sel.mean() if len(sel) else np.nan, "median_days": sel.median() if len(sel) else np.nan})
        rows.append({"population": name, "time_between_first_and_second_order": "All repeat customers",
                     "repeat_customers": len(d), "pct_of_population": 100.0,
                     "avg_days": d.mean(), "median_days": d.median()})
    return pd.DataFrame(rows)


def repeat_by_first_order_category(customers: pd.DataFrame, items: pd.DataFrame,
                                   min_eligible: int = 1000) -> pd.DataFrame:
    """Q12: 90-day repeat rate by the category of the customer's first order (association, not causation).
    A customer is counted in every category present in the first order."""
    elig = customers[customers["has_90d_window"] == 1][
        ["customer_unique_id", "first_order_id", "repeat_within_90d", "repeat_within_90d_strict"]]
    cats = items[["order_id", "category"]].drop_duplicates()
    foc = elig.merge(cats, left_on="first_order_id", right_on="order_id", how="inner")
    g = foc.groupby("category").agg(eligible_customers=("customer_unique_id", "size"),
                                    repeat_within_90d=("repeat_within_90d", "sum"),
                                    strict_repeat_within_90d=("repeat_within_90d_strict", "sum")).reset_index()
    g = g[g["eligible_customers"] >= min_eligible].rename(columns={"category": "first_order_category"})
    bench = {"first_order_category": "All eligible customers (benchmark)", "eligible_customers": len(elig),
             "repeat_within_90d": elig["repeat_within_90d"].sum(),
             "strict_repeat_within_90d": elig["repeat_within_90d_strict"].sum()}
    g = pd.concat([g, pd.DataFrame([bench])], ignore_index=True)
    g["repeat_rate_90d_pct"] = 100.0 * g["repeat_within_90d"] / g["eligible_customers"]
    g["strict_repeat_rate_90d_pct"] = 100.0 * g["strict_repeat_within_90d"] / g["eligible_customers"]
    bench_rate = 100.0 * bench["repeat_within_90d"] / bench["eligible_customers"]
    g["diff_vs_benchmark_pp"] = g["repeat_rate_90d_pct"] - bench_rate
    g["is_benchmark"] = g["first_order_category"].str.contains("benchmark")
    return g.sort_values(["is_benchmark", "repeat_rate_90d_pct"], ascending=[True, False]).reset_index(drop=True)
