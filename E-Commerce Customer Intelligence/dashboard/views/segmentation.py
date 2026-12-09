"""Customer Segmentation: RFM computed from the raw Olist files (approved definitions, reference date 2018-09-01).

This page is independent of the machine-learning population and cutoff.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data, ui
from src import config
from src.rfm import SEGMENT_ORDER, SEGMENT_RULES


def render() -> None:
    ui.page_header("Customer Segmentation (RFM)",
                   f"Recency, Frequency and Monetary value of every customer with a delivered order, measured at "
                   f"{config.RFM_REFERENCE_DATE}. Eight transparent, rule-based segments.")
    rfm, thresholds, summary = data.rfm_tables()
    total_value = float(rfm["monetary"].sum())

    ui.kpi_row([
        {"label": "Eligible customers", "value": ui.integer(len(rfm)),
         "help": "Customers with at least one delivered order (with items) purchased before the reference date."},
        {"label": "Merchandise value", "value": ui.brl_short(total_value),
         "help": f"{ui.brl(total_value)}: sum of item price (freight excluded)."},
        {"label": "Repeat customers (2+ orders)", "value": ui.pct(100 * (rfm["frequency"] >= 2).mean()),
         "help": "Frequency counts delivered orders."},
        {"label": "Median recency", "value": f"{rfm['recency_days'].median():.0f} days",
         "help": "Days from the last delivered order to the reference date."},
    ])
    ui.note("Recency = days since the last delivered order (purchase date). Frequency = delivered orders. Monetary = sum of "
            "order item price. This segmentation covers all eligible customers and is separate from the prediction model's population.")

    # ---------------------------------------------------------------- segment overview
    s = summary.set_index("segment").reindex(SEGMENT_ORDER).reset_index()
    colors = [ui.SEGMENT_COLORS[x] for x in s["segment"]]
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Bar(x=s["customers"], y=s["segment"], orientation="h", marker_color=colors,
                           text=s.apply(lambda r: f"{r['customers']:,.0f} ({r['customer_share_pct']:.1f}%)", axis=1),
                           textposition="outside"))
    fig.update_layout(title="Customers per segment")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, float(s["customers"].max()) * 1.6], tickformat=",")
    c1.plotly_chart(ui.style_fig(fig, 380, legend=False), width="stretch", key="seg_cust")
    fig = go.Figure(go.Bar(x=s["revenue_share_pct"], y=s["segment"], orientation="h", marker_color=colors,
                           text=s["revenue_share_pct"].map(lambda v: f"{v:.1f}%"), textposition="outside"))
    fig.update_layout(title="Share of merchandise value per segment")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, float(s["revenue_share_pct"].max()) * 1.25], ticksuffix="%")
    c2.plotly_chart(ui.style_fig(fig, 380, legend=False), width="stretch", key="seg_rev")

    top_lapsed = s.set_index("segment").loc["High-Value Lapsed"]
    st.info(f"**High-Value Lapsed** customers are {top_lapsed['customer_share_pct']:.1f}% of customers but "
            f"{top_lapsed['revenue_share_pct']:.1f}% of merchandise value: a single higher-value order (top 40% by value) and nothing since "
            f"(average recency {top_lapsed['avg_recency_days']:.0f} days). Repeat segments are small because only "
            f"{100 * (rfm['frequency'] >= 2).mean():.1f}% of customers ever bought twice.")

    st.dataframe(summary.assign(segment=summary["segment"].astype(str)), hide_index=True, column_config={
        "segment": "Segment", "customers": st.column_config.NumberColumn("Customers", format="%d"),
        "avg_recency_days": st.column_config.NumberColumn("Avg recency (days)", format="%.1f"),
        "avg_frequency": st.column_config.NumberColumn("Avg orders", format="%.2f"),
        "avg_monetary": st.column_config.NumberColumn("Avg value (BRL)", format="%.2f"),
        "total_monetary": st.column_config.NumberColumn("Total value (BRL)", format="%.2f"),
        "customer_share_pct": st.column_config.NumberColumn("% customers", format="%.2f"),
        "revenue_share_pct": st.column_config.NumberColumn("% value", format="%.2f"), "rule": "Rule"})

    # ---------------------------------------------------------------- heatmap
    st.subheader("Recency x Monetary scores")
    tier = st.radio("Frequency tier", ["All", "1 order", "2 orders", "3+ orders"], horizontal=True, key="seg_tier")
    sub = rfm if tier == "All" else rfm[rfm["F_score"] == {"1 order": 1, "2 orders": 2, "3+ orders": 3}[tier]]
    grid = pd.crosstab(sub["R_score"], sub["M_score"]).reindex(index=[5, 4, 3, 2, 1], columns=[1, 2, 3, 4, 5], fill_value=0)
    fig = go.Figure(go.Heatmap(z=grid.values, x=[f"M{c}" for c in grid.columns], y=[f"R{r}" for r in grid.index],
                               text=grid.values, texttemplate="%{text:,}", colorscale=[[0, "#F2F5F8"], [1, ui.PALETTE["primary_dark"]]],
                               hovertemplate="%{y}, %{x}: %{z:,} customers<extra></extra>", showscale=False))
    fig.update_layout(title=f"Customers by R and M score ({tier.lower()}); R5 = most recent, M5 = highest value")
    ui.show(ui.style_fig(fig, 340, legend=False), key="seg_heat")

    # ---------------------------------------------------------------- explorer
    st.subheader("Customer explorer")
    with st.container(border=True):
        a, b, c = st.columns([3, 2, 2])
        segs = a.multiselect("Segments", SEGMENT_ORDER, default=SEGMENT_ORDER, key="seg_pick")
        rec_lo, rec_hi = b.slider("Recency (days)", int(rfm["recency_days"].min()), int(rfm["recency_days"].max()),
                                  (int(rfm["recency_days"].min()), int(rfm["recency_days"].max())), key="seg_rec")
        max_m = int(rfm["monetary"].max()) + 1
        mon_lo, mon_hi = c.slider("Monetary value (BRL)", 0, max_m, (0, max_m), key="seg_mon")
    sel = rfm[rfm["segment"].isin(segs) & rfm["recency_days"].between(rec_lo, rec_hi) & rfm["monetary"].between(mon_lo, mon_hi)]
    ui.kpi_row([
        {"label": "Customers in selection", "value": ui.integer(len(sel)), "help": f"{100 * len(sel) / len(rfm):.1f}% of all eligible customers"},
        {"label": "Merchandise value", "value": ui.brl_short(float(sel["monetary"].sum()))},
        {"label": "Average value per customer", "value": ui.brl(float(sel["monetary"].mean())) if len(sel) else "n/a"},
    ])
    cols = ["customer_unique_id", "segment", "recency_days", "frequency", "monetary", "last_order_date",
            "R_score", "F_score", "M_score", "RFM_score"]
    table = sel.sort_values("monetary", ascending=False)[cols]
    st.dataframe(table.head(500), hide_index=True, column_config={
        "monetary": st.column_config.NumberColumn("Monetary (BRL)", format="%.2f"),
        "last_order_date": st.column_config.DateColumn("Last order", format="YYYY-MM-DD")})
    st.caption("Showing the 500 highest-value customers of the selection. The download contains the full selection.")
    st.download_button("Download selection as CSV", table.to_csv(index=False).encode("utf-8"),
                       file_name="rfm_selection.csv", mime="text/csv", key="seg_dl")

    with st.expander("How the segments are defined"):
        st.markdown(
            "**Scores.** Recency and Monetary are scored 1-5 by quintile (5 = most recent / highest value). Frequency is scored "
            "1-3 with fixed tiers (1 order, 2 orders, 3+ orders) because about 97% of customers ordered once. "
            "Segments are mutually exclusive and applied in the order below (first match wins).")
        st.dataframe(pd.DataFrame({"Segment": list(SEGMENT_RULES), "Rule": list(SEGMENT_RULES.values())}), hide_index=True)
        st.markdown("**Score cut-offs computed from the data**")
        st.dataframe(thresholds, hide_index=True)
