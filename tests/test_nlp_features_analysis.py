"""Unit tests for NLP ticker extraction, WSB sentiment, daily features, and analysis."""

from __future__ import annotations

import datetime as dt
import unittest

import numpy as np
import pandas as pd

from analysis.correlations import (
    compute_correlation_table,
    run_panel_fe_regression,
)
from analysis.data_loader import build_daily_panel
from analysis.event_study import run_event_study
from analysis.lead_lag import (
    compute_lagged_cross_correlation,
    run_bidirectional_granger,
)
from analysis.low_volume_high_buzz import find_high_buzz_low_volume
from features.attention_score import compute_daily_attention_scores, sensitivity_check
from features.volatility import compute_market_features, compute_parkinson_vol
from nlp.finbert_batch import compute_agreement
from nlp.sentiment import score_sentiment, sentiment_label
from nlp.ticker_extractor import extract_tickers, load_blocklist, load_ticker_universe


class TestTickerExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.universe = load_ticker_universe()
        cls.blocklist = load_blocklist()

    def test_cashtags_and_blocklist_disambiguation(self) -> None:
        res = extract_tickers(
            "Just bought $GME calls and shares. IT is ON now, ALL aboard!",
            self.universe,
            self.blocklist,
        )
        self.assertEqual(res.tickers, ["GME"])
        self.assertEqual(res.cashtags, ["GME"])
        self.assertTrue(res.has_finance_context)

    def test_bare_ticker_requires_context_or_thread_cashtag(self) -> None:
        no_ctx = extract_tickers("I met GME friend at the park", self.universe, self.blocklist)
        self.assertEqual(no_ctx.tickers, [])

        with_ctx = extract_tickers("Buying GME shares and TSLA calls", self.universe, self.blocklist)
        self.assertEqual(with_ctx.tickers, ["GME", "TSLA"])

        with_thread = extract_tickers(
            "I met GME friend",
            self.universe,
            self.blocklist,
            thread_cashtags={"GME"},
        )
        self.assertEqual(with_thread.tickers, ["GME"])


class TestSentiment(unittest.TestCase):
    def test_wsb_slang_and_emojis(self) -> None:
        bull = score_sentiment("Holding $GME calls with diamond hands to the moon 🚀")
        bear = score_sentiment("Bought $GME puts, total bagholder getting rekt 🐻")
        self.assertGreater(bull, 0.4)
        self.assertLess(bear, -0.4)
        self.assertEqual(sentiment_label(bull), "bullish")
        self.assertEqual(sentiment_label(bear), "bearish")
        self.assertEqual(sentiment_label(score_sentiment("")), "neutral")

    def test_cohen_kappa_agreement(self) -> None:
        metrics = compute_agreement(
            ["bullish", "bearish", "neutral", "bullish"],
            ["bullish", "bearish", "neutral", "bullish"],
        )
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["cohens_kappa"], 1.0)


class TestAttentionAndVolatility(unittest.TestCase):
    def test_attention_spike_detection_and_sensitivity(self) -> None:
        dates = [dt.date(2021, 1, 1) + dt.timedelta(days=i) for i in range(20)]
        rows = []
        for i, d in enumerate(dates):
            mult = 12 if i == 18 else 1
            rows.append(
                {
                    "trade_date": d,
                    "ticker": "GME",
                    "mentions": 10 * mult + (i % 3),
                    "unique_authors": 8 * mult + (i % 2),
                    "engagement": 50.0 * mult,
                    "avg_sentiment": 0.4 if i == 18 else 0.1,
                    "sentiment_disp": 0.2,
                }
            )
        scored = compute_daily_attention_scores(pd.DataFrame(rows))
        self.assertTrue(bool(scored.iloc[18]["is_spike"]))
        self.assertGreater(scored.iloc[18]["attention_score"], 3.0)
        sens = sensitivity_check(pd.DataFrame(rows))
        self.assertEqual(len(sens), 4)
        self.assertGreaterEqual(sens["spike_jaccard_vs_base"].min(), 0.99)

    def test_volatility_and_idiosyncratic_vs_spy(self) -> None:
        dates = [dt.date(2021, 1, 1) + dt.timedelta(days=i) for i in range(25)]
        rng = np.random.default_rng(42)
        spy_close = 370.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.008, size=len(dates)))
        gme_shocks = rng.normal(0.0, 0.01, size=len(dates))
        gme_shocks[20] = 0.25  # big idiosyncratic jump
        gme_close = 20.0 * np.cumprod(1.0 + 1.0 * np.diff(spy_close, prepend=spy_close[0]) / spy_close + gme_shocks)

        rows = []
        for d, s_c, g_c in zip(dates, spy_close, gme_close):
            rows.append({"ts_date": d, "ticker": "SPY", "open": s_c * 0.995, "high": s_c * 1.01, "low": s_c * 0.99, "close": s_c, "volume": 80_000_000})
            rows.append({"ts_date": d, "ticker": "GME", "open": g_c * 0.98, "high": g_c * 1.04, "low": g_c * 0.96, "close": g_c, "volume": 10_000_000})

        mkt = compute_market_features(pd.DataFrame(rows))
        spy_rows = mkt[mkt["ticker"] == "SPY"]
        gme_rows = mkt[mkt["ticker"] == "GME"]
        self.assertTrue((spy_rows["idio_vol"] == 0.0).all())
        self.assertGreater(gme_rows.iloc[20]["abs_idio_return"], 0.15)
        self.assertGreater(float(compute_parkinson_vol(pd.Series([110.0]), pd.Series([100.0])).iloc[0]), 0.0)


class TestStatisticalAnalysis(unittest.TestCase):
    def test_analysis_suite_runs_cleanly(self) -> None:
        dates = [dt.date(2021, 1, 1) + dt.timedelta(days=i) for i in range(40)]
        rng = np.random.default_rng(7)
        att_rows = []
        mkt_rows = []
        for ticker in ("GME", "AMC", "SPY"):
            price = 20.0 if ticker != "SPY" else 370.0
            for i, d in enumerate(dates):
                spike = (ticker == "GME" and i == 30) or (ticker == "AMC" and i == 25)
                if ticker != "SPY":
                    att_rows.append(
                        {
                            "trade_date": d,
                            "ticker": ticker,
                            "mentions": 150 if spike else int(8 + rng.integers(0, 4)),
                            "unique_authors": 90 if spike else int(6 + rng.integers(0, 3)),
                            "engagement": 600.0 if spike else float(25 + rng.integers(0, 10)),
                            "avg_sentiment": 0.55 if spike else float(rng.normal(0.05, 0.15)),
                            "sentiment_disp": 0.25,
                        }
                    )
                ret = float(rng.normal(0.0, 0.015)) + (0.12 if spike else 0.0)
                open_p = price
                close_p = price * (1.0 + ret)
                price = close_p
                mkt_rows.append(
                    {
                        "ts_date": d,
                        "ticker": ticker,
                        "open": open_p,
                        "high": max(open_p, close_p) * (1.08 if spike else 1.015),
                        "low": min(open_p, close_p) * (0.92 if spike else 0.985),
                        "close": close_p,
                        "volume": 5_000_000 if (ticker == "AMC" and i == 25) else (60_000_000 if spike else 12_000_000),
                    }
                )

        att_scored = compute_daily_attention_scores(pd.DataFrame(att_rows))
        mkt_feat = compute_market_features(pd.DataFrame(mkt_rows))
        panel = build_daily_panel(att_scored, mkt_feat)

        corr = compute_correlation_table(panel)
        ols = run_panel_fe_regression(panel)
        xcorr = compute_lagged_cross_correlation(panel, max_lag=5)
        granger = run_bidirectional_granger(panel, max_lag=2)
        ev = run_event_study(panel, window=5, spike_threshold=3.0)
        hblv = find_high_buzz_low_volume(panel)

        self.assertFalse(corr.empty)
        self.assertIn("coef_attention_lag1", ols)
        self.assertEqual(len(xcorr), 11)
        self.assertFalse(granger.empty)
        self.assertGreaterEqual(ev["n_events"], 1)
        self.assertGreaterEqual(len(hblv), 1)


if __name__ == "__main__":
    unittest.main()
