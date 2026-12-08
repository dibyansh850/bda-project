"""Shared panel data loader joining Gold daily attention and market features."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


def load_gold_from_postgres() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load daily Gold attention and market tables from PostgreSQL."""
    import psycopg

    conn_str = (
        f"host={os.getenv('POSTGRES_HOST', 'postgres')} "
        f"port={os.getenv('POSTGRES_PORT', '5432')} "
        f"dbname={os.getenv('POSTGRES_DB', 'retail_attention')} "
        f"user={os.getenv('POSTGRES_USER', 'attention')} "
        f"password={os.getenv('POSTGRES_PASSWORD', 'attention_dev')}"
    )
    with psycopg.connect(conn_str) as conn:
        att_df = pd.read_sql(
            """
            SELECT
                (window_start AT TIME ZONE 'UTC')::date AS trade_date,
                ticker,
                mentions,
                unique_authors,
                engagement,
                avg_sentiment,
                sentiment_disp,
                attention_score,
                is_spike
            FROM gold_attention_features
            ORDER BY ticker, trade_date
            """,
            conn,
        )
        mkt_df = pd.read_sql(
            """
            SELECT
                ts_date AS trade_date,
                ticker,
                open_price AS open,
                high_price AS high,
                low_price AS low,
                close_price AS close,
                volume,
                daily_return,
                realized_vol,
                parkinson_vol,
                garman_klass_vol,
                idio_vol,
                abs_idio_return,
                abnormal_volume
            FROM gold_market_features
            ORDER BY ticker, trade_date
            """,
            conn,
        )
    return att_df, mkt_df


def build_daily_panel(
    att_df: pd.DataFrame,
    mkt_df: pd.DataFrame,
    exclude_benchmarks: tuple[str, ...] = ("SPY", "QQQ"),
) -> pd.DataFrame:
    """Join daily attention and market tables on (ticker, trade_date) with lagged predictors."""
    att = att_df.copy()
    mkt = mkt_df.copy()
    if "ts_date" in mkt.columns and "trade_date" not in mkt.columns:
        mkt = mkt.rename(columns={"ts_date": "trade_date"})
    att["trade_date"] = pd.to_datetime(att["trade_date"]).dt.date
    mkt["trade_date"] = pd.to_datetime(mkt["trade_date"]).dt.date

    panel = mkt.merge(att, on=["ticker", "trade_date"], how="inner")
    if exclude_benchmarks:
        panel = panel[~panel["ticker"].isin(exclude_benchmarks)]

    panel = panel.sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    panel["attention_lag1"] = panel.groupby("ticker")["attention_score"].shift(1)
    panel["sentiment_lag1"] = panel.groupby("ticker")["avg_sentiment"].shift(1)
    dollar_vol = (panel["close"].fillna(0.0) * panel["volume"].fillna(0.0)).clip(lower=1.0)
    panel["log_dollar_vol"] = np.log(dollar_vol)
    return panel
