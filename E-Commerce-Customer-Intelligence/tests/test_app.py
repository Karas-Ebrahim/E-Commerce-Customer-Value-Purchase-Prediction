"""Run the real Streamlit pages headlessly (streamlit.testing) and check what the user would see."""

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import analytics as A
from src import config

PAGES = ["overview", "revenue", "customers", "products", "segmentation", "predictions"]


def run_page(name: str) -> AppTest:
    at = AppTest.from_string(f"from dashboard.views import {name}\n{name}.render()", default_timeout=240)
    return at.run()


def metrics(at: AppTest) -> dict:
    return {m.label: m.value for m in at.metric}


def page_text(at: AppTest) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


@pytest.mark.parametrize("name", PAGES)
def test_page_renders_without_error(name):
    at = run_page(name)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert len(at.metric) >= 3


def test_overview_numbers_match_the_notebook():
    m = metrics(run_page("overview"))
    assert m["Delivered orders"] == "96,477" and m["Customers"] == "93,357"
    assert m["Average order value"] == "BRL 159.86" and m["Order payment value"] == "BRL 15.42M"
    assert m["Customers with 2+ orders"] == "3.00%" and m["90-day repeat rate"] == "2.28%"
    assert m["Jan-Aug revenue growth"] == "+143.3%"


def test_revenue_state_filter_matches_sql_q5():
    at = run_page("revenue")
    assert metrics(at)["Order payment value"] == "BRL 15,422,461.77"          # no filter = notebook total
    at.multiselect(key="rev_states").select("SP").run()
    assert not at.exception
    assert metrics(at)["Order payment value"] == "BRL 5,770,266.19"           # Q5: SP total
    assert "Filters are active" in page_text(at)


def test_revenue_month_filter_matches_pandas_and_handles_empty_selection(tables):
    at = run_page("revenue")
    at.select_slider(key="rev_months").set_value(("2017-03", "2017-11")).run()
    k = A.headline_kpis(A.filter_orders(tables["orders"], "2017-03", "2017-11"))
    assert metrics(at)["Delivered orders"] == f"{k['orders']:,}"
    # a combination with no orders: December 2016 has one order, pick a state that is not its state
    o = tables["orders"]
    only = o[o["purchase_ym"] == "2016-12"]["customer_state"].iloc[0]
    other = next(s for s in sorted(o["customer_state"].unique()) if s != only)
    at = run_page("revenue")
    at.select_slider(key="rev_months").set_value(("2016-12", "2016-12"))
    at.multiselect(key="rev_states").select(other).run()
    assert not at.exception and any("No delivered orders" in w.value for w in at.warning)


def test_customers_repeat_variants_match_sql(run_sql):
    q10 = run_sql("Q10").set_index("first_purchase_quarter").loc["All customers"]
    at = run_page("customers")
    assert metrics(at)["90-day repeat rate"] == f"{q10['repeat_rate_90d_pct']:.2f}%"
    at.radio(key="cust_variant").set_value("Strict: 1-90 days").run()
    assert metrics(at)["90-day repeat rate"] == f"{q10['strict_repeat_rate_90d_pct']:.2f}%"
    at.radio(key="cust_pop").set_value("Repeat customers with 365+ days of follow-up").run()
    assert not at.exception and "1,051" in metrics(at)["Repeat customers"]
    at.toggle(key="cust_log").set_value(False).run()
    assert not at.exception


def test_products_category_filter_matches_sql_q8():
    at = run_page("products")
    at.multiselect(key="prod_cats").select("health_beauty").run()
    m = metrics(at)
    assert m["Units sold"] == "9,462" and m["Categories"] == "1"               # Q8: health_beauty units
    assert m["Product revenue"] == "BRL 1.23M"                                 # Q8: 1,232,996.75
    at.radio(key="prod_rank").set_value("Units sold").run()
    assert not at.exception


def test_segmentation_explorer_filters():
    at = run_page("segmentation")
    assert metrics(at)["Eligible customers"] == "93,358"
    at.multiselect(key="seg_pick").set_value(["Champions"]).run()
    assert not at.exception and metrics(at)["Customers in selection"] == "941"
    at.radio(key="seg_tier").set_value("3+ orders").run()
    assert not at.exception
    at.multiselect(key="seg_pick").set_value([]).run()                         # nothing selected must not crash
    assert not at.exception and metrics(at)["Customers in selection"] == "0"


def test_predictions_page_is_honest_about_scope_and_performance():
    at = run_page("predictions")
    assert not at.exception
    warn = " ".join(w.value for w in at.warning)
    assert "Predictive performance is weak" in warn and "R² = 0.0006" in warn
    info = " ".join(i.value for i in at.info)
    assert "52,008 customers" in info and "not a probability" in info
    text = page_text(at)
    assert "EXPERIMENTAL" in text
    m = metrics(at)
    assert m["Modeling customers"] == "52,008" and m["Training customers"] == "41,606" and m["Test customers"] == "10,402"
    assert m["RMSE"] == "19.7159" and m["ROC-AUC"] == "0.5367" and m["Top 10% capture"].startswith("23.5%")


def test_predictions_lookup_and_split_controls(tables):
    at = run_page("predictions")
    at.text_input(key="mdl_typed").set_value("not-a-real-customer").run()
    assert not at.exception and any("not in the modeling dataset" in w.value for w in at.warning)
    at = run_page("predictions")
    cid = at.selectbox(key="mdl_quick").value
    at.text_input(key="mdl_typed").set_value(cid).run()
    labels = metrics(at)
    assert labels["Group"] in ("Training (in-sample)", "Test (out-of-sample)")
    at.radio(key="mdl_split").set_value("Test customers (out-of-sample)").run()
    assert not at.exception


def test_predictions_page_explains_missing_model_files(monkeypatch, tmp_path):
    st.cache_resource.clear()
    st.cache_data.clear()
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "gone.joblib")
    at = run_page("predictions")
    assert not at.exception and any("Missing model file" in e.value for e in at.error)
    st.cache_resource.clear()
    st.cache_data.clear()
