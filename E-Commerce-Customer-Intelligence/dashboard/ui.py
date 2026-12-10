"""Shared look and feel: colours, number formats, page header, KPI cards and Plotly styling."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "primary": "#1F6F8B", "primary_dark": "#17475B", "accent": "#F2A541", "alert": "#C8553D",
    "good": "#4C9F70", "grey": "#9AA5B1", "light": "#DCE4EA",
}
COLORWAY = ["#1F6F8B", "#F2A541", "#4C9F70", "#C8553D", "#7B6FAE", "#6FB7C9", "#9AA5B1"]

SEGMENT_COLORS = {
    "Champions": "#17475B", "Loyal Customers": "#1F6F8B", "At-Risk Repeat": "#C8553D",
    "New Customers": "#4C9F70", "Promising": "#8FC9A3", "Need Attention": "#F2A541",
    "High-Value Lapsed": "#7B6FAE", "Lapsed": "#9AA5B1",
}

CSS = """
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px;}
  h1 {font-weight: 700; letter-spacing: -0.5px; margin-bottom: 0.1rem;}
  .page-sub {color: #5B6B7A; font-size: 1.02rem; margin: 0 0 1.1rem 0;}
  [data-testid="stMetric"] {background: #F8FAFC;}
  [data-testid="stMetricLabel"] p {font-size: 0.82rem; color: #5B6B7A;}
  [data-testid="stMetricValue"] {font-size: 1.55rem;}
  .tag {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.74rem;
        font-weight: 600; background: #F2A54133; color: #8A5A0B; margin-left: 8px; vertical-align: middle;}
  .small-note {color: #6B7A89; font-size: 0.84rem;}
</style>
"""


# ---------------------------------------------------------------------------------------------
# Number formats
# ---------------------------------------------------------------------------------------------

def brl(x: float, decimals: int = 2) -> str:
    return f"BRL {x:,.{decimals}f}"


def brl_short(x: float) -> str:
    if abs(x) >= 1e6:
        return f"BRL {x / 1e6:,.2f}M"
    if abs(x) >= 1e3:
        return f"BRL {x / 1e3:,.1f}K"
    return f"BRL {x:,.0f}"


def integer(x: float) -> str:
    return f"{int(round(x)):,}"


def pct(x: float, decimals: int = 2) -> str:
    return "n/a" if pd.isna(x) else f"{x:,.{decimals}f}%"


def signed_pct(x: float, decimals: int = 1) -> str:
    return "n/a" if pd.isna(x) else f"{x:+,.{decimals}f}%"


# ---------------------------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------------------------

def page_header(title: str, subtitle: str, tag: str | None = None) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    badge = f'<span class="tag">{tag}</span>' if tag else ""
    st.markdown(f"# {title}{badge}", unsafe_allow_html=True)
    st.markdown(f'<p class="page-sub">{subtitle}</p>', unsafe_allow_html=True)


def kpi_row(items: list[dict]) -> None:
    """items: [{label, value, help?, delta?}] shown as bordered metric cards in one row."""
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.metric(it["label"], it["value"], delta=it.get("delta"), help=it.get("help"), border=True,
                   delta_color=it.get("delta_color", "normal"))


def note(text: str) -> None:
    st.markdown(f'<p class="small-note">{text}</p>', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=84 if legend else 50, b=10), colorway=COLORWAY, template="plotly_white",
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1B2733"),
        title=dict(font=dict(size=15), x=0.0, xanchor="left", y=0.97, yanchor="top"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0) if legend else None,
        showlegend=legend, hoverlabel=dict(font_size=12), plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["light"])
    fig.update_yaxes(gridcolor="#EDF1F5", zeroline=False)
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", key=key)


def month_range_filter(months: list[str], key: str, label: str = "Purchase months",
                       default_from: str | None = None) -> tuple[str, str]:
    """A from-to month slider over the months that exist in the data."""
    start = default_from if default_from in months else months[0]
    lo, hi = st.select_slider(label, options=months, value=(start, months[-1]), key=key)
    return lo, hi
