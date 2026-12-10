"""Cached data access for the dashboard. Heavy objects are built once per server process.

All functions are argument-free on purpose: Streamlit then never has to hash large DataFrames.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import analytics, model_service, rfm, sql_views


@st.cache_data(show_spinner="Building the SQL analysis base from the raw CSVs (first load only)...")
def tables() -> dict[str, pd.DataFrame]:
    return sql_views.load_tables()


@st.cache_data(show_spinner="Computing RFM segments from the raw Olist files...")
def rfm_tables():
    return rfm.build_rfm()


@st.cache_resource(show_spinner="Loading the trained model...")
def model_bundle() -> model_service.ModelBundle:
    return model_service.load_bundle()


@st.cache_data(show_spinner="Scoring the modeling customers...")
def modeling_scored() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = model_service.load_modeling_data()
    return df, model_service.score_customers(model_bundle(), df)


@st.cache_data
def months() -> list[str]:
    return sorted(tables()["orders"]["purchase_ym"].unique().tolist())


# Fixed-definition analyses (no dashboard filter applies), cached so that widget changes stay fast.
@st.cache_data
def review_scores() -> pd.DataFrame:
    t = tables()
    return analytics.review_scores_by_category(t["items"], t["orders"], t["order_scores"])


@st.cache_data
def first_category_repeat() -> pd.DataFrame:
    t = tables()
    return analytics.repeat_by_first_order_category(t["customers"], t["items"])


@st.cache_data
def repeat_quarters() -> pd.DataFrame:
    return analytics.repeat_by_first_quarter(tables()["customers"])


@st.cache_data
def repeat_gaps() -> pd.DataFrame:
    return analytics.repeat_gap_distribution(tables()["customers"])


@st.cache_data
def base_counts() -> pd.DataFrame:
    """The three data bases of the platform, side by side (used on the Overview)."""
    t = tables()
    rfm_df, _, _ = rfm_tables()
    modeling = model_service.load_modeling_data()
    return pd.DataFrame([
        {"Analysis": "Revenue, Customer and Product analytics (SQL notebook)",
         "Customers": t["customers"]["customer_unique_id"].nunique(), "Orders": len(t["orders"]),
         "Population rule": "Delivered orders with a payment record, Oct 2016 - Aug 2018",
         "Money measure": "Order payment value (price + freight); product revenue = item price"},
        {"Analysis": "Customer segmentation (RFM)", "Customers": len(rfm_df), "Orders": int(rfm_df["frequency"].sum()),
         "Population rule": "Delivered orders with items, purchased before 2018-09-01",
         "Money measure": "Merchandise value = sum of item price (freight excluded)"},
        {"Analysis": "Model predictions (experimental)", "Customers": len(modeling), "Orders": None,
         "Population rule": "Customers with a delivered order before 2018-03-01 (ML cutoff)",
         "Money measure": "Merchandise spend in the next 6 months (item price)"},
    ])
