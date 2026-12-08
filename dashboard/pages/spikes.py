"""View 1: Attention Spikes Leaderboard & Weight Sensitivity."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.data import load_processed_artifact
from features.attention_score import sensitivity_check

st.title("1. Attention Spikes Leaderboard")
st.caption("Ticker-normalized daily attention scores: A(t) = 0.4·z(mentions) + 0.4·z(authors) + 0.2·z(engagement)")

panel = st.session_state.get("filtered_panel")
if panel is None or panel.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

threshold = st.slider("Spike Threshold A(t) >", min_value=1.0, max_value=6.0, value=3.0, step=0.25)

spikes = panel[panel["attention_score"] > threshold].sort_values(
    "attention_score", ascending=False
)

c1, c2, c3 = st.columns(3)
c1.metric("Flagged Spike Ticker-Days", len(spikes))
c2.metric("Unique Tickers Spiking", int(spikes["ticker"].nunique()) if not spikes.empty else 0)
c3.metric(
    "Peak Attention Score",
    f"{spikes['attention_score'].max():.2f}" if not spikes.empty else "—",
)

if spikes.empty:
    st.info(f"No observations exceed A(t) > {threshold:.2f}.")
else:
    by_ticker = (
        spikes.groupby("ticker")
        .agg(
            spike_days=("attention_score", "count"),
            peak_attention=("attention_score", "max"),
            mean_abnormal_vol=("abnormal_volume", "mean"),
            mean_parkinson_vol=("parkinson_vol", "mean"),
        )
        .reset_index()
        .sort_values("peak_attention", ascending=False)
    )

    col_a, col_b = st.columns(2)
    with col_a:
        fig_peak = px.bar(
            by_ticker,
            x="ticker",
            y="peak_attention",
            color="spike_days",
            title="Peak Attention Score & Spike Days per Ticker",
            labels={"peak_attention": "Peak A(t)", "spike_days": "Spike Days"},
        )
        st.plotly_chart(fig_peak, width="stretch")

    with col_b:
        top_events = spikes.head(20).copy()
        top_events["label"] = top_events["ticker"] + " (" + top_events["trade_date"].dt.strftime("%Y-%m-%d") + ")"
        fig_top = px.bar(
            top_events.iloc[::-1],
            x="attention_score",
            y="label",
            orientation="h",
            color="avg_sentiment",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0.0,
            title="Top 20 Attention Spike Days",
            labels={"attention_score": "Attention Score A(t)", "label": "Ticker (Date)", "avg_sentiment": "Sentiment"},
        )
        st.plotly_chart(fig_top, width="stretch")

    st.subheader("Spike Leaderboard Table")
    display_cols = [
        "trade_date",
        "ticker",
        "attention_score",
        "mentions",
        "unique_authors",
        "engagement",
        "avg_sentiment",
        "parkinson_vol",
        "idio_vol",
        "abnormal_volume",
    ]
    available = [c for c in display_cols if c in spikes.columns]
    tbl = spikes[available].copy()
    tbl["trade_date"] = tbl["trade_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(tbl, width="stretch", hide_index=True)

st.subheader("Attention Weight Sensitivity Check")
sens_df = load_processed_artifact("attention_sensitivity.csv")
if sens_df.empty and {"mentions", "unique_authors", "engagement"}.issubset(panel.columns):
    sens_df = sensitivity_check(panel)
if not sens_df.empty:
    st.dataframe(sens_df, width="stretch", hide_index=True)
