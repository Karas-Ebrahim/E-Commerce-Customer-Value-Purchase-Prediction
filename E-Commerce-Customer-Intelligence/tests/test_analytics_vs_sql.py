"""Every dashboard metric must equal the result of the notebook's own SQL (no filters applied)."""

import pandas as pd

from src import analytics as A
from tests.conftest import assert_matches_sql


def test_analysis_base_matches_notebook(tables):
    o = tables["orders"]
    assert len(o) == 96_477 and o["customer_unique_id"].nunique() == 93_357
    assert round(o["order_payment_value"].sum(), 2) == 15_422_461.77


def test_q1_frequency(run_sql, tables):
    assert assert_matches_sql(run_sql("Q1"), A.frequency_distribution(tables["orders"]), "orders_per_customer") == 7


def test_q2_monthly_active(run_sql, tables):
    assert assert_matches_sql(run_sql("Q2"), A.monthly_active_customers(tables["orders"]), "year_month") == 22


def test_q3_monthly_revenue_and_growth(run_sql, tables):
    sql = run_sql("Q3")
    months = sql[sql["period"].str.match(r"^\d{4}-\d{2}$")].rename(columns={"period": "year_month"})
    assert assert_matches_sql(months, A.monthly_revenue(tables["orders"]), "year_month") == 22
    lfl = A.like_for_like(tables["orders"])
    row = sql.set_index("period")
    assert abs(row.loc["Jan-Aug 2017", "order_payment_value"] - lfl["revenue_2017"]) < 0.01
    assert abs(row.loc["Jan-Aug 2018", "order_payment_value"] - lfl["revenue_2018"]) < 0.01
    assert row.loc["Jan-Aug 2017", "orders"] == lfl["orders_2017"] and row.loc["Jan-Aug 2018", "orders"] == lfl["orders_2018"]
    assert abs(row.loc["Jan-Aug 2018", "yoy_growth_pct"] - lfl["revenue_growth_pct"]) < 0.051
    assert abs(row.loc["All months", "order_payment_value"] - tables["orders"]["order_payment_value"].sum()) < 0.01


def test_q4_cities(run_sql, tables):
    mine = A.revenue_by_city(tables["orders"])
    assert assert_matches_sql(run_sql("Q4"), mine, ["customer_city", "customer_state"]) == 5


def test_q5_states(run_sql, tables):
    assert assert_matches_sql(run_sql("Q5"), A.revenue_by_state(tables["orders"]), "customer_state") == 10


def test_q6_aov_by_quarter(run_sql, tables):
    assert assert_matches_sql(run_sql("Q6"), A.aov_by_quarter(tables["orders"]), "period",
                              ["months_with_orders", "quarter_status", "orders", "order_payment_value", "avg_order_value"]) == 9


def test_q7_customer_aov(run_sql, tables):
    assert assert_matches_sql(run_sql("Q7"), A.customer_aov_segments(tables["orders"]), "customer_aov_segment") == 6


def test_q8_categories(run_sql, tables):
    assert assert_matches_sql(run_sql("Q8"), A.category_sales(tables["items"]), "category") == 10


def test_q9_products(run_sql, tables):
    ps = A.product_sales(tables["items"])
    assert assert_matches_sql(run_sql("Q9"), ps, "product_id") == 15
    assert len(ps[(ps["revenue_rank"] <= 10) | (ps["units_rank"] <= 10)]) == 15


def test_supporting_review_scores(run_sql, tables):
    mine = A.review_scores_by_category(tables["items"], tables["orders"], tables["order_scores"])
    assert assert_matches_sql(run_sql("SUP"), mine, "category") == 23


def test_q10_repeat_by_quarter(run_sql, tables):
    assert assert_matches_sql(run_sql("Q10"), A.repeat_by_first_quarter(tables["customers"]), "first_purchase_quarter") == 9


def test_q11_gap_distribution(run_sql, tables):
    assert assert_matches_sql(run_sql("Q11"), A.repeat_gap_distribution(tables["customers"]),
                              ["population", "time_between_first_and_second_order"]) == 16


def test_q12_first_category_repeat(run_sql, tables):
    mine = A.repeat_by_first_order_category(tables["customers"], tables["items"])
    assert assert_matches_sql(run_sql("Q12"), mine, "first_order_category") == 21


def test_notebook_headline_numbers(tables):
    """Spot checks against the figures written in the notebook's answers."""
    r = A.repeat_kpis(tables["customers"])
    assert (r["eligible_90d"], r["repeat_90d"]) == (75_386, 1_716)
    assert round(r["repeat_rate_90d_pct"], 2) == 2.28 and round(r["repeat_customer_pct"], 2) == 3.00
    assert round(A.like_for_like(tables["orders"])["revenue_growth_pct"], 1) == 143.3


# ---------------------------------------------------------------- filters are checked against SQL with a WHERE clause

def test_state_and_month_filter_totals(conn, tables):
    f = A.filter_orders(tables["orders"], "2017-03", "2017-11", ["SP", "RJ"])
    sql = pd.read_sql_query("""SELECT COUNT(*) n, SUM(order_payment_value) v, COUNT(DISTINCT customer_unique_id) c
        FROM vw_delivered_orders WHERE customer_state IN ('SP','RJ') AND purchase_ym BETWEEN '2017-03' AND '2017-11'""", conn).iloc[0]
    k = A.headline_kpis(f)
    assert (k["orders"], k["customers"]) == (sql["n"], sql["c"]) and abs(k["revenue"] - sql["v"]) < 0.01


def test_growth_under_a_state_filter(conn, tables):
    mine = A.monthly_revenue(A.filter_orders(tables["orders"], states=["SP"]))
    sql = pd.read_sql_query("""
        WITH m AS (SELECT purchase_ym ym, SUM(order_payment_value) v FROM vw_delivered_orders
                   WHERE customer_state = 'SP' GROUP BY 1)
        SELECT ym AS year_month, v,
               100.0 * (v - LAG(v) OVER (ORDER BY ym)) / LAG(v) OVER (ORDER BY ym) AS mom_growth_pct
        FROM m WHERE ym BETWEEN '2016-10' AND '2018-08'""", conn)
    sql = sql[sql["year_month"].between("2017-02", "2018-08")]
    j = sql.merge(mine, on="year_month")
    assert len(j) == 19 and (abs(j["mom_growth_pct_x"] - j["mom_growth_pct_y"]) < 1e-6).all()


def test_item_filters(conn, tables):
    f = A.filter_items(tables["items"], "2017-06", "2018-02", ["health_beauty", "toys"])
    sql = pd.read_sql_query("""
        SELECT i.category, COUNT(*) units, SUM(i.price) rev FROM vw_delivered_items i
        JOIN vw_delivered_orders o ON o.order_id = i.order_id
        WHERE i.category IN ('health_beauty','toys') AND o.purchase_ym BETWEEN '2017-06' AND '2018-02' GROUP BY 1""", conn)
    mine = A.category_sales(f)
    assert assert_matches_sql(sql.rename(columns={"units": "units_sold", "rev": "product_revenue"}), mine, "category") == 2


def test_filters_never_change_unfiltered_results(tables):
    o = tables["orders"]
    assert len(A.filter_orders(o)) == len(o) == len(A.filter_orders(o, None, None, []))
