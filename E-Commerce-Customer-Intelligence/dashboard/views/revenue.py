"""Revenue Analytics: notebook Q3 (monthly revenue and growth), Q4 (cities), Q5 (states) and Q6 (AOV by quarter)."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import data, ui
from src import analytics


def render() -> None:
    ui.page_header("Revenue Analytics",
                   "Order payment value (price + freight) of delivered orders. Definitions follow SQL notebook questions Q3-Q6.")
    orders = data.tables()["orders"]
    months = data.months()

    with st.container(border=True):
        c1, c2 = st.columns([2, 3])
        with c1:
            lo, hi = ui.month_range_filter(months, "rev_months")
        with c2:
            states = st.multiselect("Customer states", sorted(orders["customer_state"].unique()), key="rev_states",
                                    placeholder="All states")
    f = analytics.filter_orders(orders, lo, hi, states)
    if f.empty:
        st.warning("No delivered orders match these filters.")
        return
    if (lo, hi) != (months[0], months[-1]) or states:
        st.caption("Filters are active: totals describe the selection and differ from the notebook's full-period totals.")

    k = analytics.headline_kpis(f)
    lfl = analytics.like_for_like(analytics.filter_orders(orders, states=states))   # equal periods: months filter ignored
    ui.kpi_row([
        {"label": "Order payment value", "value": ui.brl(k["revenue"], 2)},
        {"label": "Delivered orders", "value": ui.integer(k["orders"])},
        {"label": "Average order value", "value": ui.brl(k["aov"])},
        {"label": "Jan-Aug revenue growth", "value": ui.signed_pct(lfl["revenue_growth_pct"]),
         "help": f"Jan-Aug 2018 vs Jan-Aug 2017: {ui.brl(lfl['revenue_2018'], 0)} vs {ui.brl(lfl['revenue_2017'], 0)}. Equal periods; "
                 "uses the selected states but ignores the month filter."},
    ])

    tab_trend, tab_geo, tab_aov = st.tabs(["Monthly trend", "Geography", "Average order value"])

    with tab_trend:
        full = analytics.monthly_revenue(analytics.filter_orders(orders, states=states))   # growth needs the earlier months
        m = full[full["year_month"].between(lo, hi)].copy()
        m["cumulative_order_payment_value"] = m["order_payment_value"].cumsum()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=m["year_month"], y=m["order_payment_value"], name="Order payment value (BRL)",
                    marker_color=ui.PALETTE["primary"], secondary_y=False)
        fig.add_scatter(x=m["year_month"], y=m["orders"], name="Delivered orders", mode="lines+markers",
                        line=dict(color=ui.PALETTE["accent"], width=2.5), secondary_y=True)
        fig.update_layout(title="Monthly order payment value and delivered orders")
        fig.update_xaxes(type="category", tickangle=-45)
        fig.update_yaxes(title_text="BRL", tickformat=",.0f", secondary_y=False, rangemode="tozero")
        fig.update_yaxes(title_text="Orders", showgrid=False, secondary_y=True, rangemode="tozero")
        ui.show(ui.style_fig(fig, 400), key="rev_monthly")

        a, b = st.columns(2)
        g = m.dropna(subset=["mom_growth_pct"])
        fig = go.Figure(go.Bar(x=g["year_month"], y=g["mom_growth_pct"], name="Month-over-month",
                               marker_color=[ui.PALETTE["good"] if v >= 0 else ui.PALETTE["alert"] for v in g["mom_growth_pct"]]))
        fig.update_layout(title="Month-over-month growth (Feb 2017 - Aug 2018)")
        fig.update_xaxes(type="category", tickangle=-45)
        fig.update_yaxes(ticksuffix="%")
        a.plotly_chart(ui.style_fig(fig, 330, legend=False), width="stretch", key="rev_mom")
        y = m.dropna(subset=["yoy_growth_pct"])
        fig = go.Figure(go.Bar(x=y["year_month"], y=y["yoy_growth_pct"], marker_color=ui.PALETTE["primary_dark"],
                               text=y["yoy_growth_pct"].map(lambda v: f"{v:+.0f}%"), textposition="outside"))
        fig.update_layout(title="Year-over-year growth, 2018 months vs same month of 2017")
        fig.update_yaxes(ticksuffix="%")
        b.plotly_chart(ui.style_fig(fig, 330, legend=False), width="stretch", key="rev_yoy")
        ui.note("Growth rates follow the notebook: month-over-month from Feb 2017 (earlier months have too few orders), "
                "year-over-year for Jan-Aug 2018. Cumulative revenue starts at the first selected month.")
        with st.expander("Monthly table"):
            st.dataframe(m, hide_index=True, column_config={
                "order_payment_value": st.column_config.NumberColumn("Order payment value", format="%.2f"),
                "mom_growth_pct": st.column_config.NumberColumn("MoM %", format="%.1f"),
                "yoy_growth_pct": st.column_config.NumberColumn("YoY %", format="%.1f"),
                "cumulative_order_payment_value": st.column_config.NumberColumn("Cumulative", format="%.2f")})

    with tab_geo:
        n_city = st.slider("Cities to show", 5, 25, 10, key="rev_ncity")
        cities = analytics.revenue_by_city(f).head(n_city)
        lab = cities["customer_city"].str.title() + " (" + cities["customer_state"] + ")"
        fig = go.Figure(go.Bar(x=cities["order_payment_value"].iloc[::-1], y=lab.iloc[::-1], orientation="h",
                               marker_color=ui.PALETTE["primary"],
                               text=cities["pct_of_total"].iloc[::-1].map(lambda v: f"{v:.1f}%"), textposition="outside"))
        fig.update_layout(title=f"Top {n_city} customer cities by order payment value (label = share of selection)")
        fig.update_xaxes(tickformat=",.0f", range=[0, cities["order_payment_value"].max() * 1.15])
        ui.show(ui.style_fig(fig, 60 + 30 * n_city, legend=False), key="rev_cities")

        st_tbl = analytics.revenue_by_state(f)
        st.markdown("**Customer states**")
        st.dataframe(st_tbl, hide_index=True, column_config={
            "customer_state": "State", "orders": st.column_config.NumberColumn("Orders", format="%d"),
            "total_order_payment_value": st.column_config.NumberColumn("Order payment value", format="%.2f"),
            "pct_of_total": st.column_config.ProgressColumn("% of selection", format="%.2f%%", min_value=0, max_value=100),
            "jan_aug_2017": st.column_config.NumberColumn("Jan-Aug 2017", format="%.2f"),
            "jan_aug_2018": st.column_config.NumberColumn("Jan-Aug 2018", format="%.2f"),
            "yoy_growth_pct": st.column_config.NumberColumn("YoY % (Jan-Aug)", format="%.1f")})
        ui.note("Cities and states are the customers' locations, not the sellers'. The Jan-Aug columns are only filled when "
                "the selected months include Jan-Aug of 2017 and 2018.")

    with tab_aov:
        q = analytics.aov_by_quarter(f)
        qq = q[q["period"] != "All periods"]
        colors = [ui.PALETTE["primary"] if s == "complete" else ui.PALETTE["grey"] for s in qq["quarter_status"]]
        fig = go.Figure(go.Bar(x=qq["period"], y=qq["avg_order_value"], marker_color=colors,
                               text=qq["avg_order_value"].map(lambda v: f"{v:.2f}"), textposition="outside",
                               customdata=qq[["orders", "quarter_status"]],
                               hovertemplate="%{x}<br>AOV %{y:.2f} BRL<br>%{customdata[0]:,} orders (%{customdata[1]})<extra></extra>"))
        fig.update_layout(title="Order-level average order value by quarter (grey = incomplete quarter)")
        fig.update_yaxes(range=[0, qq["avg_order_value"].max() * 1.2], title_text="BRL")
        ui.show(ui.style_fig(fig, 380, legend=False), key="rev_aov")
        st.dataframe(q, hide_index=True, column_config={
            "order_payment_value": st.column_config.NumberColumn("Order payment value", format="%.2f"),
            "avg_order_value": st.column_config.NumberColumn("AOV", format="%.2f"),
            "orders": st.column_config.NumberColumn("Orders", format="%d")})
        ui.note("Order-level AOV = order payment value / delivered orders. Customer-level AOV is on the Customer Analytics page.")
