"""View 3: Attention vs. Volatility Overlay, Lead-Lag Cross-Correlation & Granger Tests."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from analysis.correlations import compute_ticker_correlations
from analysis.lead_lag import (
    compute_lagged_cross_correlation,
    run_bidirectional_granger,
)

st.title("3. Attention vs. Volatility & Lead-Lag Analysis")
st.caption("Tests whether attention precedes volatility (negative lags) or reacts to price moves (positive lags).")

panel = st.session_state.get("filtered_panel")
if panel is None or panel.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    tickers = sorted(panel["ticker"].unique().tolist())
    default_idx = tickers.index("GME") if "GME" in tickers else 0
    selected_ticker = st.selectbox("Ticker Overlay", options=tickers, index=default_idx)
with col2:
    vol_choices = [c for c in ("parkinson_vol", "realized_vol", "idio_vol", "abnormal_volume") if c in panel.columns]
    vol_metric = st.selectbox("Market Volatility / Volume Metric", options=vol_choices, index=0)

t_df = panel[panel["ticker"] == selected_ticker].sort_values("trade_date")

fig_overlay = make_subplots(specs=[[{"secondary_y": True}]])
fig_overlay.add_trace(
    go.Bar(
        x=t_df["trade_date"],
        y=t_df["attention_score"],
        name="Attention Score A(t)",
        marker_color="rgba(255, 127, 14, 0.55)",
    ),
    secondary_y=False,
)
fig_overlay.add_trace(
    go.Scatter(
        x=t_df["trade_date"],
        y=t_df[vol_metric],
        name=vol_metric,
        mode="lines+markers",
        line=dict(color="#1f77b4", width=2.5),
    ),
    secondary_y=True,
)
spikes = t_df[t_df["is_spike"]]
if not spikes.empty:
    fig_overlay.add_trace(
        go.Scatter(
            x=spikes["trade_date"],
            y=spikes["attention_score"],
            name="Spike (A > 3)",
            mode="markers",
            marker=dict(color="#d62728", size=10, symbol="star"),
        ),
        secondary_y=False,
    )

fig_overlay.update_layout(
    title=f"{selected_ticker}: Daily Attention A(t) vs. {vol_metric}",
    height=420,
    legend=dict(orientation="h", y=1.12),
)
fig_overlay.update_yaxes(title_text="Attention Score A(t)", secondary_y=False)
fig_overlay.update_yaxes(title_text=vol_metric, secondary_y=True)
st.plotly_chart(fig_overlay, width="stretch")

# Lead-Lag Cross-Correlation (-5 to +5 days)
xcorr = compute_lagged_cross_correlation(panel, vol_col=vol_metric, max_lag=5)
t_xcorr = compute_lagged_cross_correlation(t_df, vol_col=vol_metric, max_lag=5)

col_l, col_r = st.columns(2)
with col_l:
    fig_xcorr = px.bar(
        xcorr,
        x="lag_days",
        y="correlation",
        color="direction",
        title=f"Pooled Cross-Correlation: corr(A_{{t+k}}, {vol_metric}_t)",
        labels={"lag_days": "Lag k (days; k < 0 means Attention precedes Vol)", "correlation": "Pearson r"},
    )
    fig_xcorr.add_vline(x=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig_xcorr, width="stretch")

with col_r:
    fig_tx = px.bar(
        t_xcorr,
        x="lag_days",
        y="correlation",
        color="direction",
        title=f"{selected_ticker} Cross-Correlation: corr(A_{{t+k}}, {vol_metric}_t)",
        labels={"lag_days": "Lag k (days)", "correlation": "Pearson r"},
    )
    fig_tx.add_vline(x=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig_tx, width="stretch")

col_g, col_tc = st.columns([3, 2])
with col_g:
    st.subheader("Bidirectional Granger Predictive Precedence (α = 0.05)")
    granger_df = run_bidirectional_granger(panel, vol_col=vol_metric, max_lag=3)
    if granger_df.empty:
        st.info("Need at least 12 trading days per ticker for Granger tests.")
    else:
        st.dataframe(granger_df, width="stretch", hide_index=True)

with col_tc:
    st.subheader(f"Per-Ticker Correlations ({vol_metric})")
    tc_df = compute_ticker_correlations(panel, vol_col=vol_metric)
    if not tc_df.empty:
        st.dataframe(tc_df, width="stretch", hide_index=True)
