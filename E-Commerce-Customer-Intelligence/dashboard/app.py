"""E-Commerce Customer Intelligence Platform: Streamlit entry point.

Run from the project folder:   streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # lets `from src import ...` work from any working directory
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="E-Commerce Customer Intelligence", page_icon="🛒", layout="wide")

from dashboard.views import customers, overview, predictions, products, revenue, segmentation  # noqa: E402

pages = [
    st.Page(overview.render, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(revenue.render, title="Revenue Analytics", icon=":material/payments:", url_path="revenue"),
    st.Page(customers.render, title="Customer Analytics", icon=":material/groups:", url_path="customers"),
    st.Page(products.render, title="Product Analytics", icon=":material/inventory_2:", url_path="products"),
    st.Page(segmentation.render, title="Customer Segmentation", icon=":material/category:", url_path="segmentation"),
    st.Page(predictions.render, title="Model Predictions", icon=":material/model_training:", url_path="predictions"),
]
st.navigation(pages).run()
