"""Unit tests for dashboard data transforms and helper functions."""

from __future__ import annotations

import datetime as dt
import unittest

import numpy as np
import pandas as pd

from dashboard.data import (
    compute_dynamic_analytics,
    compute_large_price_move_profile,
    compute_sentiment_shifts,
    filter_panel,
)


def _sample_panel() -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=25, freq="D")
    rng = np.random.default_rng(123)
    rows = []
    for ticker in ("GME", "AMC"):
        for i, d in enumerate(dates):
            big_move = (ticker == "GME" and i == 15) or (ticker == "AMC" and i == 12)
            rows.append(
                {
                    "trade_date": d,
                    "ticker": ticker,
                    "open": 20.0,
                    "high": 25.0 if big_move else 21.0,
                    "low": 18.0 if big_move else 19.5,
                    "close": 24.0 if big_move else 20.2,
                    "volume": 50_000_000 if big_move else 10_000_000,
                    "daily_return": 0.20 if big_move else float(rng.normal(0.0, 0.01)),
                    "realized_vol": 0.06 if big_move else 0.015,
                    "parkinson_vol": 0.19 if big_move else 0.03,
                    "idio_vol": 0.05 if big_move else 0.012,
                    "abnormal_volume": 0.8 if (ticker == "AMC" and i == 12) else (4.0 if big_move else 1.0),
                    "mentions": 120 if big_move else int(8 + rng.integers(0, 4)),
                    "unique_authors": 75 if big_move else int(5 + rng.integers(0, 3)),
                    "engagement": 500.0 if big_move else 30.0,
                    "avg_sentiment": 0.6 if big_move else float(rng.normal(0.05, 0.1)),
                    "sentiment_disp": 0.25,
                    "attention_score": 4.5 if big_move else float(rng.normal(0.0, 0.5)),
                    "is_spike": bool(big_move),
                    "attention_lag1": 0.2,
                    "log_dollar_vol": 19.0,
                }
            )
    return pd.DataFrame(rows)


class TestDashboardHelpers(unittest.TestCase):
    def test_filter_panel(self) -> None:
        df = _sample_panel()
        filtered = filter_panel(
            df,
            tickers=["GME"],
            date_range=(pd.Timestamp("2021-01-05"), pd.Timestamp("2021-01-15")),
        )
        self.assertEqual(set(filtered["ticker"].unique()), {"GME"})
        self.assertEqual(len(filtered), 11)

    def test_compute_sentiment_shifts(self) -> None:
        df = _sample_panel()
        shifted = compute_sentiment_shifts(df, window=5, min_periods=3)
        self.assertIn("sentiment_shift", shifted.columns)
        self.assertIn("sentiment_z", shifted.columns)
        gme_spike = shifted[(shifted["ticker"] == "GME") & (shifted["is_spike"])].iloc[0]
        self.assertGreater(gme_spike["sentiment_shift"], 0.2)

    def test_compute_large_price_move_profile(self) -> None:
        df = _sample_panel()
        moves, profile = compute_large_price_move_profile(df, return_quantile=0.90, window=5)
        self.assertGreaterEqual(len(moves), 2)
        self.assertFalse(profile.empty)
        self.assertIn("rel_day", profile.columns)
        self.assertIn("avg_sentiment", profile.columns)

    def test_compute_dynamic_analytics(self) -> None:
        df = _sample_panel()
        res = compute_dynamic_analytics(df)
        self.assertIn("correlations", res)
        self.assertIn("cross_corr", res)
        self.assertIn("granger", res)
        self.assertIn("event_study", res)
        self.assertIn("high_buzz_low_vol", res)
        self.assertGreaterEqual(res["event_study"]["n_events"], 2)


if __name__ == "__main__":
    unittest.main()
