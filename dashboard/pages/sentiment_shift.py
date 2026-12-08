"""View 2: Sentiment Shift Detection."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.data import compute_sentiment_shifts

st.title("2. Sentiment Shift Detection")
st.caption("Tracks daily WSB-VADER compound sentiment against its causal rolling baseline to spot mood reversals.")

panel = st.session_state.get("filtered_panel")
if panel is None or panel.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

col_ctrl1, col_ctrl2 = st.columns([2, 1])
with col_ctrl1:
    tickers = sorted(panel["ticker"].unique().tolist())
    default_idx = tickers.index("GME") if "GME" in tickers else 0
    selected_ticker = st.selectbox("Select Ticker", options=tickers, index=default_idx)
with col_ctrl2:
    roll_win = st.slider("Baseline Window (Days)", min_value=3, max_value=14, value=5)

shifted = compute_sentiment_shifts(panel, window=roll_win, min_periods=3)
t_df = shifted[shifted["ticker"] == selected_ticker].sort_values("trade_date")

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.65, 0.35],
    subplot_titles=(
        f"{selected_ticker}: Daily Sentiment vs. {roll_win}-Day Baseline",
        "Sentiment Dispersion & Mention Volume",
    ),
)

fig.add_trace(
    go.Scatter(
        x=t_df["trade_date"],
        y=t_df["avg_sentiment"],
        name="Daily Avg Sentiment",
        mode="lines+markers",
        line=dict(color="#1f77b4", width=2),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=t_df["trade_date"],
        y=t_df["sentiment_baseline"],
        name=f"{roll_win}d Rolling Baseline",
        mode="lines",
        line=dict(color="#ff7f0e", dash="dash"),
    ),
    row=1,
    col=1,
)

big_shifts = t_df[t_df["sentiment_z"].abs() >= 1.5]
if not big_shifts.empty:
    fig.add_trace(
        go.Scatter(
            x=big_shifts["trade_date"],
            y=big_shifts["avg_sentiment"],
            name="Large Shift (|z| ≥ 1.5)",
            mode="markers",
            marker=dict(color="#d62728", size=10, symbol="diamond"),
        ),
        row=1,
        col=1,
    )

fig.add_hline(y=0.0, line_dash="dot", line_color="gray", row=1, col=1)

fig.add_trace(
    go.Bar(
        x=t_df["trade_date"],
        y=t_df["mentions"],
        name="Mentions",
        marker_color="rgba(99, 110, 250, 0.45)",
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=t_df["trade_date"],
        y=t_df["sentiment_disp"],
        name="Sentiment Dispersion (Std)",
        yaxis="y3",
        line=dict(color="#2ca02c", width=2),
    ),
    row=2,
    col=1,
)

fig.update_layout(height=540, legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch")

st.subheader("Largest Sentiment Shifts Across Selected Equities")
largest = (
    shifted.dropna(subset=["sentiment_shift"])
    .assign(abs_shift=lambda d: d["sentiment_shift"].abs())
    .sort_values("abs_shift", ascending=False)
    .head(20)
)
if not largest.empty:
    out_tbl = largest[
        ["trade_date", "ticker", "avg_sentiment", "sentiment_baseline", "sentiment_shift", "sentiment_z", "mentions", "attention_score"]
    ].copy()
    out_tbl["trade_date"] = out_tbl["trade_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(out_tbl, width="stretch", hide_index=True)
