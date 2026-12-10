"""Customer Analytics: purchase frequency (Q1, Q2), customer-level AOV (Q7) and repeat purchase (Q10, Q11)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import data, ui
from src import analytics


def render() -> None:
    ui.page_header("Customer Analytics",
                   "How often customers buy, how much they spend per order and how many come back. "
                   "Customers are identified by customer_unique_id.")
    t = data.tables()
    orders = t["orders"]
    tab_freq, tab_aov, tab_rep = st.tabs(["Purchase frequency", "Customer AOV", "Repeat purchase"])

    # ------------------------------------------------------------------ Q1 + Q2
    with tab_freq:
        freq = analytics.frequency_distribution(orders)
        one = freq[freq["orders_per_customer"] == "1"].iloc[0]
        multi = freq[freq["orders_per_customer"].str.startswith("More")].iloc[0]
        allr = freq[freq["orders_per_customer"] == "All customers"].iloc[0]
        ui.kpi_row([
            {"label": "Customers", "value": ui.integer(allr["customers"])},
            {"label": "Placed a single order", "value": ui.pct(one["pct_of_customers"]),
             "help": f"{ui.integer(one['customers'])} customers."},
            {"label": "Placed more than one order", "value": ui.pct(multi["pct_of_customers"]),
             "help": f"{ui.integer(multi['customers'])} customers, {ui.pct(multi['pct_of_orders'])} of all orders."},
            {"label": "Orders per customer", "value": f"{allr['avg_orders_per_customer']:.3f}"},
        ])
        buckets = freq[~freq["orders_per_customer"].isin(["More than one order (2+)", "All customers"])]
        log = st.toggle("Logarithmic scale (makes the small groups visible)", value=True, key="cust_log")
        fig = go.Figure(go.Bar(x=buckets["orders_per_customer"], y=buckets["customers"], marker_color=ui.PALETTE["primary"],
                               text=buckets["pct_of_customers"].map(lambda v: f"{v:.2f}%"), textposition="outside",
                               hovertemplate="%{x} order(s): %{y:,} customers<extra></extra>"))
        fig.update_layout(title="Customers by number of delivered orders")
        fig.update_xaxes(title_text="Delivered orders per customer")
        fig.update_yaxes(title_text="Customers", type="log" if log else "linear")
        ui.show(ui.style_fig(fig, 360, legend=False), key="cust_freq")

        months = data.months()
        lo, hi = ui.month_range_filter(months, "cust_months", "Months shown", default_from="2017-01")
        mac = analytics.monthly_active_customers(orders)
        mac = mac[mac["year_month"].between(lo, hi)]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=mac["year_month"], y=mac["active_customers"], name="Active customers",
                    marker_color=ui.PALETTE["light"], secondary_y=False)
        fig.add_scatter(x=mac["year_month"], y=mac["avg_orders_per_active_customer"], mode="lines+markers",
                        name="Orders per active customer", line=dict(color=ui.PALETTE["primary"], width=2.5), secondary_y=True)
        fig.update_layout(title="Active customers and orders per active customer, by month")
        fig.update_xaxes(type="category", tickangle=-45)
        fig.update_yaxes(title_text="Active customers", secondary_y=False, tickformat=",")
        fig.update_yaxes(title_text="Orders / customer", secondary_y=True, showgrid=False,
                         range=[1, max(1.06, float(mac["avg_orders_per_active_customer"].max()) + 0.01)])
        ui.show(ui.style_fig(fig, 380), key="cust_active")
        ui.note("An active customer has at least one delivered order in the month. Order growth came from more active "
                "customers, not from more orders per customer.")
        with st.expander("Frequency and monthly tables"):
            st.dataframe(freq, hide_index=True)
            st.dataframe(mac, hide_index=True)

    # ------------------------------------------------------------------ Q7
    with tab_aov:
        seg = analytics.customer_aov_segments(orders)
        allc = seg[seg["customer_aov_segment"] == "All customers"].iloc[0]
        body = seg[seg["customer_aov_segment"] != "All customers"]
        high = body[body["customer_aov_segment"].str.startswith(("4)", "5)"))]
        ui.kpi_row([
            {"label": "Customer-level AOV (mean)", "value": ui.brl(allc["avg_customer_aov"]),
             "help": "Each customer counts once: the average of every customer's own AOV."},
            {"label": "Customers with AOV of 200+", "value": ui.pct(high["pct_of_customers"].sum()),
             "help": "Segments 4) and 5)."},
            {"label": "Their share of revenue", "value": ui.pct(high["pct_of_revenue"].sum())},
        ])
        fig = go.Figure()
        fig.add_bar(x=body["customer_aov_segment"], y=body["pct_of_customers"], name="% of customers",
                    marker_color=ui.PALETTE["primary"])
        fig.add_bar(x=body["customer_aov_segment"], y=body["pct_of_revenue"], name="% of revenue",
                    marker_color=ui.PALETTE["accent"])
        fig.update_layout(title="Customers vs revenue by customer AOV band", barmode="group")
        fig.update_yaxes(ticksuffix="%")
        ui.show(ui.style_fig(fig, 380), key="cust_aov")
        st.dataframe(seg, hide_index=True, column_config={
            "customers": st.column_config.NumberColumn("Customers", format="%d"),
            "pct_of_customers": st.column_config.NumberColumn("% customers", format="%.2f"),
            "order_payment_value": st.column_config.NumberColumn("Order payment value", format="%.2f"),
            "pct_of_revenue": st.column_config.NumberColumn("% revenue", format="%.2f"),
            "avg_customer_aov": st.column_config.NumberColumn("Avg customer AOV", format="%.2f")})
        ui.note("Customer AOV = a customer's total order payment value / their number of delivered orders (bands in BRL).")

    # ------------------------------------------------------------------ Q10 + Q11
    with tab_rep:
        variant = st.radio("Repeat definition", ["0-90 days (same day counts)", "Strict: 1-90 days"], horizontal=True,
                           key="cust_variant")
        strict = variant.startswith("Strict")
        rq = data.repeat_quarters()
        col = "strict_repeat_rate_90d_pct" if strict else "repeat_rate_90d_pct"
        cnt = "strict_repeat_within_90d" if strict else "repeat_within_90d"
        overall = rq[rq["first_purchase_quarter"] == "All customers"].iloc[0]
        ui.kpi_row([
            {"label": "90-day repeat rate", "value": ui.pct(overall[col]),
             "help": f"{ui.integer(overall[cnt])} of {ui.integer(overall['eligible_customers'])} eligible customers."},
            {"label": "Eligible customers", "value": ui.integer(overall["eligible_customers"]),
             "help": "Customers whose first order is at least 90 calendar days before the end of the data."},
            {"label": "Repeat at any time", "value": ui.pct(overall["repeat_rate_any_time_pct"]),
             "help": "Extra information only: older customers had more time to return."},
        ])
        q = rq[rq["first_purchase_quarter"] != "All customers"]
        fig = go.Figure(go.Bar(
            x=q["first_purchase_quarter"], y=q[col], marker_color=ui.PALETTE["primary"],
            text=q[col].map(lambda v: "n/a" if np.isnan(v) else f"{v:.2f}%"), textposition="outside",
            customdata=q[["eligible_customers", cnt]],
            hovertemplate="%{x}<br>%{y:.2f}%<br>%{customdata[1]:,} of %{customdata[0]:,} eligible<extra></extra>"))
        fig.update_layout(title="Share of customers placing a second order within 90 days, by first-purchase quarter")
        fig.update_yaxes(ticksuffix="%", range=[0, float(np.nanmax(q[col])) * 1.25])
        ui.show(ui.style_fig(fig, 360, legend=False), key="cust_rep")
        ui.note("2018-Q3 customers cannot be observed for 90 days yet, so they have no rate (n/a). A customer without a "
                "second order is never counted as a repeat customer.")

        st.markdown("**Time between the first and the second order**")
        gaps = data.repeat_gaps()
        pop = st.radio("Repeat customers", list(gaps["population"].unique()), horizontal=True, key="cust_pop")
        g = gaps[gaps["population"] == pop]
        total = g[g["time_between_first_and_second_order"] == "All repeat customers"].iloc[0]
        body = g[g["time_between_first_and_second_order"] != "All repeat customers"]
        ui.kpi_row([
            {"label": "Repeat customers", "value": ui.integer(total["repeat_customers"])},
            {"label": "Median days to second order", "value": f"{total['median_days']:.1f}"},
            {"label": "Average days", "value": f"{total['avg_days']:.1f}"},
        ])
        fig = go.Figure(go.Bar(x=body["time_between_first_and_second_order"], y=body["pct_of_population"],
                               marker_color=ui.PALETTE["accent"], text=body["pct_of_population"].map(lambda v: f"{v:.1f}%"),
                               textposition="outside"))
        fig.update_layout(title="Distribution of days between first and second delivered order")
        fig.update_yaxes(ticksuffix="%", range=[0, float(body["pct_of_population"].max()) * 1.2])
        ui.show(ui.style_fig(fig, 340, legend=False), key="cust_gap")
        with st.expander("Repeat tables"):
            st.dataframe(rq, hide_index=True)
            st.dataframe(gaps, hide_index=True)
