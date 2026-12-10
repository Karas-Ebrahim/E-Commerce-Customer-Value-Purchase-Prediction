"""Product Analytics: notebook Q8 (categories), Q9 (products), supporting review analysis and Q12."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard import data, ui
from src import analytics


def render() -> None:
    ui.page_header("Product Analytics",
                   "Product revenue is the item price of delivered orders (freight excluded). Products are identified by "
                   "product_id because the dataset has no product names.")
    items = data.tables()["items"]
    months = data.months()

    with st.container(border=True):
        c1, c2 = st.columns([2, 3])
        with c1:
            lo, hi = ui.month_range_filter(months, "prod_months")
        with c2:
            cats = st.multiselect("Categories", sorted(items["category"].unique()), key="prod_cats",
                                  placeholder="All categories")
    f = analytics.filter_items(items, lo, hi, cats)
    if f.empty:
        st.warning("No items match these filters.")
        return
    filtered = (lo, hi) != (months[0], months[-1]) or bool(cats)
    if filtered:
        st.caption("Filters apply to the Categories and Products tabs. Satisfaction and first-order repeat analyses use the "
                   "full period because their definitions need complete order histories.")

    cs = analytics.category_sales(f)
    ui.kpi_row([
        {"label": "Product revenue", "value": ui.brl_short(f["price"].sum()), "help": ui.brl(f["price"].sum())},
        {"label": "Units sold", "value": ui.integer(len(f))},
        {"label": "Categories", "value": ui.integer(len(cs))},
        {"label": "Top 10 categories' share", "value": ui.pct(cs.head(10)["pct_of_product_revenue"].sum()),
         "help": "Share of the selected product revenue."},
    ])

    tab_cat, tab_prod, tab_rev, tab_rep = st.tabs(
        ["Categories", "Products", "Customer satisfaction", "Repeat by first category"])

    with tab_cat:
        c1, c2 = st.columns([1, 1])
        metric = c1.radio("Rank by", ["Product revenue", "Units sold"], horizontal=True, key="prod_rank")
        n = c2.slider("Categories to show", 5, 30, 10, key="prod_n")
        col = "product_revenue" if metric == "Product revenue" else "units_sold"
        top = cs.sort_values(col, ascending=False).head(n)
        fig = go.Figure(go.Bar(x=top[col].iloc[::-1], y=top["category"].iloc[::-1], orientation="h",
                               marker_color=ui.PALETTE["primary"],
                               text=top[col].iloc[::-1].map(lambda v: f"{v:,.0f}"), textposition="outside"))
        fig.update_layout(title=f"Top {len(top)} categories by {metric.lower()}")
        fig.update_xaxes(tickformat=",.0f", range=[0, float(top[col].max()) * 1.15])
        ui.show(ui.style_fig(fig, 80 + 28 * len(top), legend=False), key="prod_cat_bar")

        pareto = cs.head(20)
        fig = go.Figure()
        fig.add_bar(x=pareto["category"], y=pareto["pct_of_product_revenue"], name="% of product revenue",
                    marker_color=ui.PALETTE["primary"])
        fig.add_scatter(x=pareto["category"], y=pareto["cumulative_pct"], name="Cumulative %", mode="lines+markers",
                        line=dict(color=ui.PALETTE["accent"], width=2.5))
        fig.update_layout(title="Revenue concentration: top 20 categories (share and cumulative share)")
        fig.update_xaxes(tickangle=-45)
        fig.update_yaxes(ticksuffix="%")
        ui.show(ui.style_fig(fig, 400), key="prod_pareto")
        st.dataframe(cs, hide_index=True, column_config={
            "category": "Category", "orders": st.column_config.NumberColumn("Orders", format="%d"),
            "units_sold": st.column_config.NumberColumn("Units", format="%d"),
            "product_revenue": st.column_config.NumberColumn("Product revenue", format="%.2f"),
            "avg_unit_price": st.column_config.NumberColumn("Avg unit price", format="%.2f"),
            "pct_of_product_revenue": st.column_config.NumberColumn("% revenue", format="%.2f"),
            "cumulative_pct": st.column_config.NumberColumn("Cumulative %", format="%.2f")})

    with tab_prod:
        ps = analytics.product_sales(f)
        sel = ps[(ps["revenue_rank"] <= 10) | (ps["units_rank"] <= 10)].sort_values("revenue_rank")
        top_rev = ps.head(10)
        fig = go.Figure(go.Bar(x=top_rev["product_revenue"].iloc[::-1],
                               y=(top_rev["product_id"].str[:8] + "... (" + top_rev["category"] + ")").iloc[::-1],
                               orientation="h", marker_color=ui.PALETTE["primary_dark"],
                               text=top_rev["units_sold"].iloc[::-1].map(lambda v: f"{v:,} units"), textposition="outside"))
        fig.update_layout(title="Top 10 products by product revenue (label = units sold)")
        fig.update_xaxes(tickformat=",.0f", range=[0, float(top_rev["product_revenue"].max()) * 1.2])
        ui.show(ui.style_fig(fig, 420, legend=False), key="prod_top")
        st.markdown("**Top 10 by revenue and top 10 by units sold, with both ranks**")
        st.dataframe(sel, hide_index=True, column_config={
            "product_revenue": st.column_config.NumberColumn("Product revenue", format="%.2f"),
            "avg_unit_price": st.column_config.NumberColumn("Avg unit price", format="%.2f"),
            "pct_of_product_revenue": st.column_config.NumberColumn("% revenue", format="%.2f")})
        ui.note("Ranks are computed inside the selected filters. The best sellers by units are not always the top earners.")

    with tab_rev:
        rv = data.review_scores()
        bench = rv[rv["is_benchmark"]].iloc[0]
        body = rv[~rv["is_benchmark"]]
        ui.kpi_row([
            {"label": "Benchmark review score", "value": f"{bench['avg_review_score']:.2f}",
             "help": "All delivered orders; an order with several reviews is averaged."},
            {"label": "Lowest category", "value": f"{body.iloc[0]['avg_review_score']:.2f}",
             "help": body.iloc[0]["category"]},
            {"label": "Benchmark low reviews (<= 2)", "value": ui.pct(bench["pct_low_reviews"], 1)},
        ])
        colors = [ui.PALETTE["alert"] if v < 0 else ui.PALETTE["good"] for v in body["diff_vs_benchmark"]]
        fig = go.Figure(go.Bar(x=body["diff_vs_benchmark"], y=body["category"], orientation="h", marker_color=colors,
                               text=body["avg_review_score"].map(lambda v: f"{v:.2f}"), textposition="outside"))
        fig.update_layout(title="Average review score vs benchmark (high-volume categories, label = score)")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title_text="Difference vs benchmark (score points)")
        ui.show(ui.style_fig(fig, 80 + 26 * len(body), legend=False), key="prod_reviews")
        st.dataframe(rv.drop(columns=["score_sum", "low_review_orders", "is_benchmark"]), hide_index=True, column_config={
            "avg_review_score": st.column_config.NumberColumn("Avg score", format="%.2f"),
            "diff_vs_benchmark": st.column_config.NumberColumn("vs benchmark", format="%.2f"),
            "review_coverage_pct": st.column_config.NumberColumn("Coverage %", format="%.1f"),
            "pct_low_reviews": st.column_config.NumberColumn("Low reviews %", format="%.1f")})
        ui.note("A review belongs to an order, so an order with items of several categories counts for each category. "
                "Only categories with 1,000+ orders and 1,000+ reviewed orders are compared. Scores cannot be attributed "
                "to a single product.")

    with tab_rep:
        fr = data.first_category_repeat()
        bench = fr[fr["is_benchmark"]].iloc[0]
        body = fr[~fr["is_benchmark"]]
        ui.kpi_row([
            {"label": "Benchmark 90-day repeat rate", "value": ui.pct(bench["repeat_rate_90d_pct"]),
             "help": f"{ui.integer(bench['eligible_customers'])} eligible customers. Same definition as Customer Analytics."},
            {"label": "Highest category", "value": ui.pct(body.iloc[0]["repeat_rate_90d_pct"]),
             "help": body.iloc[0]["first_order_category"]},
        ])
        fig = go.Figure(go.Bar(x=body["repeat_rate_90d_pct"], y=body["first_order_category"], orientation="h",
                               marker_color=ui.PALETTE["primary"],
                               text=body["repeat_rate_90d_pct"].map(lambda v: f"{v:.2f}%"), textposition="outside"))
        fig.add_vline(x=bench["repeat_rate_90d_pct"], line_dash="dash", line_color=ui.PALETTE["alert"],
                      annotation_text="Benchmark", annotation_position="top")
        fig.update_layout(title="90-day repeat rate by category of the first order")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(ticksuffix="%", range=[0, float(body["repeat_rate_90d_pct"].max()) * 1.2])
        ui.show(ui.style_fig(fig, 80 + 26 * len(body), legend=False), key="prod_first_cat")
        st.dataframe(fr.drop(columns=["is_benchmark"]), hide_index=True)
        ui.note("This is an association, not a cause: buying a category first does not make a customer return. A customer "
                "appears in every category of their first order. Categories need 1,000+ eligible customers.")
