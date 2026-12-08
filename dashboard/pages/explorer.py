"""Views 4 & 5: Spike Event Study, Sentiment Around Large Price Moves, High-Buzz/Low-Vol & Explorer."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import streamlit as st

from analysis.event_study import run_event_study
from analysis.low_volume_high_buzz import find_high_buzz_low_volume
from dashboard.data import compute_large_price_move_profile

st.title("4. Event Study, High-Buzz / Low-Volume & Explorer")

panel = st.session_state.get("filtered_panel")
if panel is None or panel.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

tab_ev, tab_moves, tab_hblv, tab_raw = st.tabs(
    [
        "Attention Spike Event Study",
        "Sentiment Around Large Price Moves",
        "High-Buzz / Low-Volume Scatter",
        "Panel Data Explorer",
    ]
)

with tab_ev:
    st.subheader("Volatility & Volume Around Attention Spike Onsets ([-5, +5] Days)")
    ev = run_event_study(panel, window=5, spike_threshold=3.0)
    if ev["n_events"] == 0 or ev["event_profile"].empty:
        st.info("No spike events (A(t) > 3.0) detected in the current filter window.")
    else:
        st.caption(f"Detected **{ev['n_events']}** distinct spike onset events (3-day cooldown deduplication).")
        prof = ev["event_profile"]
        metric_choice = st.selectbox(
            "Event-Window Metric",
            options=[
                m
                for m in ("parkinson_vol_mean", "idio_vol_mean", "abnormal_volume_mean", "avg_sentiment_mean", "attention_score_mean")
                if m in prof.columns
            ],
        )
        fig_ev = px.line(
            prof,
            x="rel_day",
            y=metric_choice,
            markers=True,
            title=f"Mean {metric_choice.replace('_mean', '')} Across Event Window (t = 0 is Spike Onset)",
            labels={"rel_day": "Trading Days Relative to Spike (t)", metric_choice: metric_choice},
        )
        fig_ev.add_vline(x=0, line_dash="dash", line_color="red")
        st.plotly_chart(fig_ev, width="stretch")

        if not ev["spike_vs_control"].empty:
            st.subheader("Spike [0, +1] vs. Same-Ticker Non-Spike Controls")
            st.dataframe(ev["spike_vs_control"], width="stretch", hide_index=True)

with tab_moves:
    st.subheader("Sentiment Before, During, and After Top-Decile Price Moves")
    q = st.slider("Absolute Return Quantile Cutoff", min_value=0.80, max_value=0.95, value=0.90, step=0.05)
    moves, move_prof = compute_large_price_move_profile(panel, return_quantile=q, window=5)
    if move_prof.empty:
        st.info("Not enough daily return observations to build move event windows.")
    else:
        st.caption(f"Analyzed **{len(moves)}** large daily price move events (|return| ≥ {q:.0%} quantile).")
        c_m1, c_m2 = st.columns(2)
        with c_m1:
            fig_ms = px.line(
                move_prof,
                x="rel_day",
                y="avg_sentiment",
                color="move_direction",
                markers=True,
                title="Average Sentiment Around Large Price Moves",
                labels={"rel_day": "Days Relative to Move (t = 0)", "avg_sentiment": "Avg Sentiment"},
            )
            fig_ms.add_vline(x=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_ms, width="stretch")
        with c_m2:
            fig_ma = px.line(
                move_prof,
                x="rel_day",
                y="attention_score",
                color="move_direction",
                markers=True,
                title="Average Attention A(t) Around Large Price Moves",
                labels={"rel_day": "Days Relative to Move (t = 0)", "attention_score": "Attention A(t)"},
            )
            fig_ma.add_vline(x=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_ma, width="stretch")

with tab_hblv:
    st.subheader("Social-Heavy, Low-Volume Regimes (Top Attention Decile & Abnormal Vol < 1.0)")
    sub = panel.dropna(subset=["attention_score", "abnormal_volume"]).copy()
    if sub.empty:
        st.info("No observations with valid abnormal volume yet.")
    else:
        q_att = float(sub["attention_score"].quantile(0.90))
        sub["regime"] = np.where(
            (sub["attention_score"] >= q_att) & (sub["abnormal_volume"] < 1.0),
            "High-Buzz / Low-Volume",
            np.where(sub["attention_score"] >= q_att, "High-Buzz / High-Volume", "Baseline"),
        )
        sub["trade_date_str"] = sub["trade_date"].dt.strftime("%Y-%m-%d")
        fig_sc = px.scatter(
            sub,
            x="attention_score",
            y="abnormal_volume",
            color="regime",
            size="mentions",
            hover_data=["ticker", "trade_date_str", "avg_sentiment", "parkinson_vol"],
            title="Attention Score vs. Abnormal Volume",
            labels={"attention_score": "Attention Score A(t)", "abnormal_volume": "Abnormal Volume (Vol / 20d Avg)"},
        )
        fig_sc.add_vline(x=q_att, line_dash="dash", line_color="orange")
        fig_sc.add_hline(y=1.0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_sc, width="stretch")

        hblv = find_high_buzz_low_volume(panel)
        if not hblv.empty:
            tbl = hblv[
                ["trade_date", "ticker", "attention_score", "abnormal_volume", "mentions", "avg_sentiment", "parkinson_vol"]
            ].copy()
            tbl["trade_date"] = tbl["trade_date"].dt.strftime("%Y-%m-%d")
            st.dataframe(tbl, width="stretch", hide_index=True)

with tab_raw:
    st.subheader("Joined Daily Panel Data")
    display = panel.copy()
    display["trade_date"] = display["trade_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display, width="stretch", hide_index=True)
    st.download_button(
        "Download Filtered Panel CSV",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="retail_attention_panel.csv",
        mime="text/csv",
    )
