"""SQL layer of the dashboard: the analysis base used by the SQL Business Questions notebook.

The three views below are copied VERBATIM from
`notebooks/sql/business questions/02_Business_Questions_Olist_SQL.ipynb` (section 0, cell 4),
so every dashboard metric starts from exactly the same definitions:

* `vw_delivered_orders` : delivered orders that have a payment record (one row per order,
                          payments summed per order BEFORE joining; revenue = payment_value)
* `vw_delivered_items`  : items of those orders (product revenue = price, freight excluded)
* `vw_customers`        : one row per `customer_unique_id`: first / second delivered order,
                          calendar days between them and the 90-day / 365-day follow-up flags

The data is loaded from the raw Olist CSVs into an in-memory SQLite database (nothing is
written to disk and no data file is duplicated). Do not edit the SQL below without updating the
notebook, because tests/ compare the dashboard against the notebook's own queries.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src import config

TABLE_FILES = {
    "olist_customers":                   "olist_customers_dataset.csv",
    "olist_orders":                      "olist_orders_dataset.csv",
    "olist_order_items":                 "olist_order_items_dataset.csv",
    "olist_order_payments":              "olist_order_payments_dataset.csv",
    "olist_order_reviews":               "olist_order_reviews_dataset.csv",
    "olist_products_dataset":            "olist_products_dataset.csv",
    "product_category_name_translation": "product_category_name_translation.csv",
}

INDEX_DDL = [
    "CREATE INDEX ix_orders_order  ON olist_orders(order_id)",
    "CREATE INDEX ix_orders_cust   ON olist_orders(customer_id)",
    "CREATE INDEX ix_cust_cust     ON olist_customers(customer_id)",
    "CREATE INDEX ix_items_order   ON olist_order_items(order_id)",
    "CREATE INDEX ix_items_product ON olist_order_items(product_id)",
    "CREATE INDEX ix_pay_order     ON olist_order_payments(order_id)",
    "CREATE INDEX ix_rev_order     ON olist_order_reviews(order_id)",
    "CREATE INDEX ix_prod_product  ON olist_products_dataset(product_id)",
    "CREATE INDEX ix_trans_cat     ON product_category_name_translation(product_category_name)",
]

VW_DELIVERED_ORDERS_SQL = """
CREATE VIEW vw_delivered_orders AS
SELECT
    o.order_id,
    c.customer_unique_id,
    c.customer_city,
    c.customer_state,
    o.order_purchase_timestamp                                      AS purchase_ts,
    strftime('%Y',    o.order_purchase_timestamp)                   AS purchase_year,
    strftime('%m',    o.order_purchase_timestamp)                   AS purchase_month,
    strftime('%Y-%m', o.order_purchase_timestamp)                   AS purchase_ym,
    strftime('%Y', o.order_purchase_timestamp) || '-Q'
        || ((CAST(strftime('%m', o.order_purchase_timestamp) AS INTEGER) + 2) / 3) AS purchase_quarter,
    pay.order_payment_value
FROM olist_orders o
JOIN olist_customers c ON c.customer_id = o.customer_id
JOIN (SELECT order_id, SUM(payment_value) AS order_payment_value   -- payments aggregated to ONE row per order
      FROM olist_order_payments
      GROUP BY order_id) pay ON pay.order_id = o.order_id
WHERE o.order_status = 'delivered'
"""

VW_DELIVERED_ITEMS_SQL = """
CREATE VIEW vw_delivered_items AS
SELECT i.order_id,
       i.order_item_id,
       i.product_id,
       COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category,
       i.price,                                  -- product revenue (freight excluded)
       i.freight_value
FROM olist_order_items i
JOIN vw_delivered_orders d                    ON d.order_id = i.order_id
LEFT JOIN olist_products_dataset p            ON p.product_id = i.product_id
LEFT JOIN product_category_name_translation t ON t.product_category_name = p.product_category_name
"""

VW_CUSTOMERS_SQL = """
CREATE VIEW vw_customers AS
WITH ranked AS (
    SELECT customer_unique_id, order_id, purchase_ts,
           ROW_NUMBER() OVER (PARTITION BY customer_unique_id
                              ORDER BY purchase_ts, order_id) AS order_rank      -- order_id = deterministic tie-breaker
    FROM vw_delivered_orders
),
per_customer AS (
    SELECT customer_unique_id,
           COUNT(*)                                            AS total_orders,
           MAX(CASE WHEN order_rank = 1 THEN order_id   END)   AS first_order_id,
           MAX(CASE WHEN order_rank = 1 THEN purchase_ts END)  AS first_ts,
           MAX(CASE WHEN order_rank = 2 THEN order_id   END)   AS second_order_id,   -- the ACTUAL second delivered order
           MAX(CASE WHEN order_rank = 2 THEN purchase_ts END)  AS second_ts
    FROM ranked
    GROUP BY customer_unique_id
),
calendar AS (
    SELECT *,
           -- calendar days between the first and the second order
           CAST(julianday(date(second_ts)) - julianday(date(first_ts)) AS INTEGER) AS days_to_second_order,
           -- calendar days between the first order and the last day of the data
           CAST(julianday((SELECT date(MAX(purchase_ts)) FROM vw_delivered_orders))
                - julianday(date(first_ts)) AS INTEGER)                              AS followup_days
    FROM per_customer
)
SELECT customer_unique_id, total_orders,
       first_order_id, first_ts, second_order_id, second_ts,
       strftime('%Y', first_ts) || '-Q' || ((CAST(strftime('%m', first_ts) AS INTEGER) + 2) / 3) AS first_purchase_quarter,
       days_to_second_order,
       followup_days,
       CASE WHEN followup_days >= 90  THEN 1 ELSE 0 END AS has_90d_window,
       CASE WHEN followup_days >= 365 THEN 1 ELSE 0 END AS has_365d_window,
       -- 90-day repeat flags (NULL = the customer cannot be observed for 90 days, so it is not in the denominator)
       CASE WHEN followup_days >= 90
            THEN CASE WHEN days_to_second_order BETWEEN 0 AND 90 THEN 1 ELSE 0 END END AS repeat_within_90d,
       CASE WHEN followup_days >= 90
            THEN CASE WHEN days_to_second_order BETWEEN 1 AND 90 THEN 1 ELSE 0 END END AS repeat_within_90d_strict
FROM calendar
"""

# One average review score per order (an order can have several reviews). Same logic as the
# supporting question of the notebook (cell 37).
ORDER_SCORE_SQL = """
SELECT order_id, AVG(review_score) AS review_score
FROM olist_order_reviews
GROUP BY order_id
"""


def build_connection(raw_dir: Path | None = None) -> sqlite3.Connection:
    """Load the 7 raw tables used by the business questions into an in-memory SQLite database
    and create the three analysis views (identical to notebook section 0)."""
    raw_dir = Path(raw_dir or config.RAW_DIR)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    for table, file in TABLE_FILES.items():
        pd.read_csv(raw_dir / file).to_sql(table, conn, index=False)
    for ddl in INDEX_DDL:
        conn.execute(ddl)
    for view_sql in (VW_DELIVERED_ORDERS_SQL, VW_DELIVERED_ITEMS_SQL, VW_CUSTOMERS_SQL):
        conn.execute(view_sql)
    conn.commit()
    return conn


def load_tables(raw_dir: Path | None = None, conn: sqlite3.Connection | None = None) -> dict[str, pd.DataFrame]:
    """Return the analysis base as DataFrames: orders, items, customers, order_scores."""
    own = conn is None
    conn = conn or build_connection(raw_dir)
    try:
        orders = pd.read_sql_query("SELECT * FROM vw_delivered_orders", conn, parse_dates=["purchase_ts"])
        items = pd.read_sql_query("SELECT * FROM vw_delivered_items", conn)
        customers = pd.read_sql_query("SELECT * FROM vw_customers", conn, parse_dates=["first_ts", "second_ts"])
        scores = pd.read_sql_query(ORDER_SCORE_SQL, conn)
    finally:
        if own:
            conn.close()
    # month / quarter helpers for the items table (the view has no date; join them from orders)
    items = items.merge(orders[["order_id", "purchase_ym", "purchase_year"]], on="order_id", how="left")
    return {"orders": orders, "items": items, "customers": customers, "order_scores": scores}
