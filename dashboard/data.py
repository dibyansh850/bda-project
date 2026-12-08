"""Shared data loading and transformation helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.correlations import (
    compute_correlation_table,
    compute_ticker_correlations,
    run_panel_fe_regression,
)
from analysis.data_loader import build_daily_panel, load_gold_from_postgres
from analysis.event_study import run_event_study
from analysis.lead_lag import (
    compute_lagged_cross_correlation,
    run_bidirectional_granger,
)
from analysis.low_volume_high_buzz import find_high_buzz_low_volume

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def load_panel_with_fallback() -> tuple[pd.DataFrame, str]:
    """Load joined daily panel from PostgreSQL, falling back to data/processed/daily_panel.csv."""
    try:
        att_df, mkt_df = load_gold_from_postgres()
        if not att_df.empty and not mkt_df.empty:
            panel = build_daily_panel(att_df, mkt_df)
            if not panel.empty:
                panel["trade_date"] = pd.to_datetime(panel["trade_date"])
                return panel, "PostgreSQL (gold_attention_features + gold_market_features)"
    except Exception:
        pass

    csv_path = PROCESSED_DIR / "daily_panel.csv"
    if csv_path.exists():
        panel = pd.read_csv(csv_path)
        panel["trade_date"] = pd.to_datetime(panel["trade_date"])
        return panel, f"CSV fallback ({csv_path.name})"

    return pd.DataFrame(), "No data found"


def load_benchmark_series() -> pd.DataFrame:
    """Load SPY/QQQ daily returns from PostgreSQL if available."""
    try:
        _, mkt_df = load_gold_from_postgres()
        bench = mkt_df[mkt_df["ticker"].isin(["SPY", "QQQ"])].copy()
        bench["trade_date"] = pd.to_datetime(bench["trade_date"])
        return bench.sort_values(["ticker", "trade_date"])
    except Exception:
        return pd.DataFrame()


def load_processed_artifact(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / name
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def load_analysis_summary() -> dict[str, Any]:
    path = PROCESSED_DIR / "analysis_summary.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def filter_panel(
    panel: pd.DataFrame,
    tickers: list[str] | None = None,
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Filter panel DataFrame by selected tickers and inclusive date range."""
    if panel.empty:
        return panel.copy()
    out = panel.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    if tickers:
        out = out[out["ticker"].isin(tickers)]
    if date_range and len(date_range) == 2:
        start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        out = out[(out["trade_date"] >= start_dt) & (out["trade_date"] <= end_dt)]
    return out.sort_values(["ticker", "trade_date"]).reset_index(drop=True)


def compute_sentiment_shifts(
    panel: pd.DataFrame,
    window: int = 5,
    min_periods: int = 3,
) -> pd.DataFrame:
    """Compute causal rolling sentiment baseline, shift delta, and sentiment z-score."""
    if panel.empty:
        return panel.copy()
    out = panel.sort_values(["ticker", "trade_date"]).copy()

    base_mean = out.groupby("ticker")["avg_sentiment"].transform(
        lambda s: s.astype(float).shift(1).rolling(window=window, min_periods=min_periods).mean()
    )
    base_std = out.groupby("ticker")["avg_sentiment"].transform(
        lambda s: s.astype(float).shift(1).rolling(window=window, min_periods=min_periods).std(ddof=0)
    )
    out["sentiment_baseline"] = base_mean
    out["sentiment_shift"] = out["avg_sentiment"].astype(float) - base_mean
    out["sentiment_z"] = out["sentiment_shift"] / base_std.replace(0.0, np.nan)
    return out.reset_index(drop=True)


def compute_large_price_move_profile(
    panel: pd.DataFrame,
    return_quantile: float = 0.90,
    window: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute [-window, +window] daily sentiment & attention around large price moves."""
    sub = panel.dropna(subset=["daily_return"]).copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    sub["abs_return"] = sub["daily_return"].abs()
    cutoff = float(sub["abs_return"].quantile(return_quantile))
    moves = sub[sub["abs_return"] >= cutoff].sort_values(["ticker", "trade_date"])

    ordered = panel.sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    windows: list[pd.DataFrame] = []
    for ticker, t_moves in moves.groupby("ticker"):
        t_df = ordered[ordered["ticker"] == ticker].reset_index(drop=True)
        date_to_pos = {d: i for i, d in enumerate(t_df["trade_date"])}
        for move_dt in t_moves["trade_date"]:
            pos = date_to_pos.get(move_dt)
            if pos is None:
                continue
            lo = max(0, pos - window)
            hi = min(len(t_df) - 1, pos + window)
            sl = t_df.iloc[lo : hi + 1].copy()
            sl["rel_day"] = np.arange(lo - pos, hi - pos + 1)
            sl["move_direction"] = (
                "Up Move" if float(t_df.loc[pos, "daily_return"]) >= 0 else "Down Move"
            )
            windows.append(sl)

    if not windows:
        return moves, pd.DataFrame()

    all_win = pd.concat(windows, ignore_index=True)
    profile = (
        all_win.groupby(["rel_day", "move_direction"])[
            ["avg_sentiment", "attention_score", "parkinson_vol", "abnormal_volume"]
        ]
        .mean()
        .reset_index()
    )
    return moves, profile


def compute_dynamic_analytics(panel: pd.DataFrame) -> dict[str, Any]:
    """Recompute correlations, panel OLS, cross-corr, Granger, event study, and high-buzz/low-vol."""
    if panel.empty:
        return {}
    return {
        "correlations": compute_correlation_table(panel),
        "ticker_correlations": compute_ticker_correlations(panel),
        "panel_ols": run_panel_fe_regression(panel),
        "cross_corr": compute_lagged_cross_correlation(panel, max_lag=5),
        "granger": run_bidirectional_granger(panel, max_lag=3),
        "event_study": run_event_study(panel, window=5, spike_threshold=3.0),
        "high_buzz_low_vol": find_high_buzz_low_volume(panel),
    }


def get_service_links() -> dict[str, str]:
    """Return monitoring UI URLs for quick reference in the sidebar."""
    return {
        "Kafka UI": os.getenv("KAFKA_UI_URL", "http://localhost:8080"),
        "Spark Master": os.getenv("SPARK_UI_URL", "http://localhost:8081"),
        "MinIO Console": os.getenv("MINIO_CONSOLE_URL", "http://localhost:9001"),
    }
