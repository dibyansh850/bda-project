"""Main Streamlit entrypoint and Overview page for Retail Attention & Volatility."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.data import (
    compute_dynamic_analytics,
    filter_panel,
    get_service_links,
    load_analysis_summary,
    load_panel_with_fallback,
    load_processed_artifact,
)

st.set_page_config(
    page_title="Retail Attention & Volatility",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=60)
def _cached_panel():
    return load_panel_with_fallback()


def render_overview() -> None:
    st.title("Retail Attention & Volatility — Executive Overview")
    st.caption(
        "Kappa streaming & daily econometric monitor. Findings reflect statistical "
        "associations and predictive precedence only, never causal claims."
    )

    panel: object = st.session_state["filtered_panel"]
    if panel.empty:
        st.warning("No observations match the current sidebar filters.")
        return

    summary = load_analysis_summary()
    analytics = compute_dynamic_analytics(panel)
    corr_df = analytics.get("correlations", load_processed_artifact("correlations.csv"))
    ols = analytics.get("panel_ols", summary.get("panel_fe_ols_parkinson", {}))
    ev = analytics.get("event_study", {})
    hblv = analytics.get("high_buzz_low_vol")

    # Top KPI strip
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Panel Obs (Ticker-Days)", f"{len(panel):,}")
    c2.metric("Equities Tracked", f"{panel['ticker'].nunique()}")
    c3.metric("Attention Spikes (A > 3)", f"{int(panel['is_spike'].sum())}")
    c4.metric("Distinct Spike Events", f"{ev.get('n_events', 0)}")
    c5.metric(
        "High-Buzz / Low-Vol Days",
        f"{len(hblv) if hblv is not None else 0}",
    )

    # Attention heatmap across tickers and dates
    st.subheader("Daily Attention Z-Score Heatmap Across Equities")
    pivot = (
        panel.pivot(index="ticker", columns="trade_date", values="attention_score")
        .sort_index()
    )
    pivot.columns = [c.strftime("%Y-%m-%d") for c in pivot.columns]
    fig_heat = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="RdYlBu_r",
        zmin=-1.5,
        zmax=6.0,
        labels={"x": "Trade Date", "y": "Ticker", "color": "Attention A(t)"},
    )
    fig_heat.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_heat, width="stretch")

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("Pooled Correlations (Attention & Sentiment vs. Market Risk)")
        if not corr_df.empty:
            st.dataframe(
                corr_df.style.format(
                    {
                        "pearson_r": "{:.3f}",
                        "pearson_p": "{:.2e}",
                        "spearman_rho": "{:.3f}",
                        "spearman_p": "{:.2e}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
    with col_right:
        st.subheader("Panel Fixed-Effects OLS (Parkinson Vol)")
        if "error" in ols or not ols:
            st.info(ols.get("error", "Insufficient observations for OLS."))
        else:
            st.markdown(
                f"""
                Model: `parkinson_vol_t ~ A_{{t-1}} + avg_sentiment_t + log_dollar_vol_t + Ticker FE`
                - **Observations:** `{ols['n_obs']}` | **R²:** `{ols['r_squared']:.3f}` (Adj. `{ols['adj_r_squared']:.3f}`)
                - **Coef `A_{{t-1}}`:** `{ols['coef_attention_lag1']:.5f}` (`p = {ols['pval_attention_lag1']:.4f}`)
                - **Coef `avg_sentiment`:** `{ols['coef_avg_sentiment']:.5f}` (`p = {ols['pval_avg_sentiment']:.4f}`)
                - **Coef `log_dollar_vol`:** `{ols['coef_log_dollar_vol']:.5f}` (`p = {ols['pval_log_dollar_vol']:.2e}`)
                """
            )


def main() -> None:
    full_panel, source_label = _cached_panel()

    with st.sidebar:
        st.header("Filters & Pipeline Status")
        st.success(f"Source: {source_label}")

        if full_panel.empty:
            st.error("No Gold data available. Run `gold_features.py` or `analysis.run_all`.")
            st.session_state["full_panel"] = full_panel
            st.session_state["filtered_panel"] = full_panel
        else:
            all_tickers = sorted(full_panel["ticker"].unique().tolist())
            selected_tickers = st.multiselect(
                "Tickers",
                options=all_tickers,
                default=all_tickers,
            )
            min_dt = full_panel["trade_date"].min().date()
            max_dt = full_panel["trade_date"].max().date()
            date_range = st.date_input(
                "Date Range",
                value=(min_dt, max_dt),
                min_value=min_dt,
                max_value=max_dt,
            )
            filtered = filter_panel(
                full_panel,
                tickers=selected_tickers or all_tickers,
                date_range=date_range if len(date_range) == 2 else None,
            )
            st.session_state["full_panel"] = full_panel
            st.session_state["filtered_panel"] = filtered

        st.divider()
        st.caption("Cluster Monitoring UIs")
        for name, url in get_service_links().items():
            st.markdown(f"- [{name}]({url})")

    nav = st.navigation(
        [
            st.Page(render_overview, title="Overview & Findings", icon="📊", default=True),
            st.Page("pages/spikes.py", title="1. Attention Spikes", icon="🔥"),
            st.Page("pages/sentiment_shift.py", title="2. Sentiment Shifts", icon="💬"),
            st.Page("pages/attention_vs_vol.py", title="3. Attention vs. Volatility", icon="📈"),
            st.Page("pages/explorer.py", title="4. Event Study & Explorer", icon="🔬"),
        ]
    )
    nav.run()


if __name__ == "__main__":
    main()
