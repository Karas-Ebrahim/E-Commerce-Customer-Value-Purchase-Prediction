"""Overview: headline KPIs of the SQL analysis base, the monthly revenue trend and a guide to the platform."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import data, ui
from src import analytics


def render() -> None:
    ui.page_header("E-Commerce Customer Intelligence Platform",
                   "Olist Brazilian e-commerce: revenue, customers, products, RFM segments and an experimental "
                   "spend model, built on the project's SQL definitions.")
    t = data.tables()
    orders, customers = t["orders"], t["customers"]
    k, r = analytics.headline_kpis(orders), analytics.repeat_kpis(customers)
    lfl = analytics.like_for_like(orders)
    states = analytics.revenue_by_state(orders)

    st.caption(f"Data period: delivered orders from {k['first_order']:%d %b %Y} to {k['last_order']:%d %b %Y}. "
               "2016 and 2018 are partial years, so growth is always compared like-for-like (Jan-Aug vs Jan-Aug).")

    ui.kpi_row([
        {"label": "Order payment value", "value": ui.brl_short(k["revenue"]),
         "help": f"Exact: {ui.brl(k['revenue'])}. Sum of payment_value of delivered orders (price + freight)."},
        {"label": "Delivered orders", "value": ui.integer(k["orders"])},
        {"label": "Customers", "value": ui.integer(k["customers"]), "help": "Distinct customer_unique_id."},
        {"label": "Average order value", "value": ui.brl(k["aov"]), "help": "Order payment value / delivered orders."},
    ])
    ui.kpi_row([
        {"label": "Customers with 2+ orders", "value": ui.pct(r["repeat_customer_pct"]),
         "help": f"{ui.integer(r['repeat_customers'])} of {ui.integer(r['customers'])} customers."},
        {"label": "90-day repeat rate", "value": ui.pct(r["repeat_rate_90d_pct"]),
         "help": f"{ui.integer(r['repeat_90d'])} of {ui.integer(r['eligible_90d'])} customers with 90+ days of follow-up "
                 "placed a second order within 0-90 days."},
        {"label": "Jan-Aug revenue growth", "value": ui.signed_pct(lfl["revenue_growth_pct"]),
         "help": f"Jan-Aug 2018 vs Jan-Aug 2017: {ui.brl(lfl['revenue_2018'], 0)} vs {ui.brl(lfl['revenue_2017'], 0)}."},
        {"label": "Top state share (" + states.iloc[0]["customer_state"] + ")", "value": ui.pct(states.iloc[0]["pct_of_total"]),
         "help": "Share of total order payment value by customer state."},
    ])

    monthly = analytics.monthly_revenue(orders)
    left, right = st.columns([3, 2])
    with left:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=monthly["year_month"], y=monthly["order_payment_value"], name="Order payment value (BRL)",
                    marker_color=ui.PALETTE["primary"], secondary_y=False)
        fig.add_scatter(x=monthly["year_month"], y=monthly["orders"], name="Delivered orders", mode="lines+markers",
                        line=dict(color=ui.PALETTE["accent"], width=2.5), secondary_y=True)
        fig.update_layout(title="Monthly order payment value and delivered orders")
        fig.update_xaxes(type="category", tickangle=-45)
        fig.update_yaxes(title_text="BRL", secondary_y=False, tickformat=",.0f", rangemode="tozero")
        fig.update_yaxes(title_text="Orders", secondary_y=True, showgrid=False, rangemode="tozero")
        ui.show(ui.style_fig(fig, 400), key="ov_monthly")
    with right:
        top = states.head(10).iloc[::-1]
        fig = go.Figure(go.Bar(x=top["pct_of_total"], y=top["customer_state"], orientation="h",
                               marker_color=ui.PALETTE["primary"], text=top["pct_of_total"].map(lambda v: f"{v:.1f}%"),
                               textposition="outside", hovertemplate="%{y}: %{x:.2f}% of revenue<extra></extra>"))
        fig.update_layout(title="Top 10 customer states, share of revenue")
        fig.update_xaxes(range=[0, top["pct_of_total"].max() * 1.18], ticksuffix="%")
        ui.show(ui.style_fig(fig, 400, legend=False), key="ov_states")

    st.subheader("Explore the platform")
    guide = [
        ("Revenue Analytics", "Monthly trend, growth, geography and average order value (Q3-Q6)."),
        ("Customer Analytics", "Purchase frequency, customer AOV and repeat-purchase behaviour (Q1, Q2, Q7, Q10, Q11)."),
        ("Product Analytics", "Category and product performance, review scores and first-order categories (Q8, Q9, Q12)."),
        ("Customer Segmentation", "Eight RFM segments for all 93k+ customers, with an exportable explorer."),
        ("Model Predictions", "Experimental 6-month spend model: metrics, limits and customer scores."),
    ]
    cols = st.columns(len(guide))
    for col, (title, text) in zip(cols, guide):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)

    with st.expander("Which population and money measure does each section use?", expanded=False):
        bases = data.base_counts()
        st.dataframe(bases, hide_index=True, column_config={
            "Customers": st.column_config.NumberColumn(format="%d"), "Orders": st.column_config.NumberColumn(format="%d")})
        st.markdown(
            "- **Revenue** = order payment value (`payment_value`, price + freight). **Product revenue** = item `price`, "
            "freight excluded. Both come from the SQL notebook and are never mixed in one chart.\n"
            "- The RFM base has one customer more than the SQL base because its monetary value uses item price, so the one "
            "delivered order without a payment record is still counted.\n"
            "- The prediction model has its own cutoff (2018-03-01) and covers only the customers shown in its row. "
            "It is not applied to the other sections.")
