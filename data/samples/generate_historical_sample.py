"""Generate a deterministic 65-day historical demo dataset (Reddit + daily OHLCV bars).

Produces:
  - data/samples/wsb_historical_60d.jsonl.gz  (~2,100 posts/comments + 2 DLQ records)
  - data/samples/market_daily_60d.jsonl       (45 trading days x 10 tickers)
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import math
import random
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

TICKERS = {
    "GME": {"base_price": 18.0, "base_vol": 9_500_000, "base_mentions": 4, "spike_days": (28, 35), "spike_mult": 12.0},
    "AMC": {"base_price": 2.4, "base_vol": 28_000_000, "base_mentions": 3, "spike_days": (29, 34), "spike_mult": 10.0},
    "BB": {"base_price": 7.2, "base_vol": 14_000_000, "base_mentions": 3, "spike_days": (29, 33), "spike_mult": 8.0},
    "NOK": {"base_price": 4.0, "base_vol": 32_000_000, "base_mentions": 2, "spike_days": (30, 32), "spike_mult": 7.0},
    "PLTR": {"base_price": 26.0, "base_vol": 38_000_000, "base_mentions": 5, "spike_days": (18, 21), "spike_mult": 4.0},
    "TSLA": {"base_price": 690.0, "base_vol": 31_000_000, "base_mentions": 6, "spike_days": (15, 17), "spike_mult": 3.5},
    "AAPL": {"base_price": 128.0, "base_vol": 88_000_000, "base_mentions": 5, "spike_days": (40, 41), "spike_mult": 2.8},
    "NVDA": {"base_price": 132.0, "base_vol": 26_000_000, "base_mentions": 4, "spike_days": (37, 38), "spike_mult": 3.2},
    "SOFI": {"base_price": 16.5, "base_vol": 11_000_000, "base_mentions": 2, "spike_days": (22, 23), "spike_mult": 5.0},
}
BENCHMARKS = {"SPY": 370.0, "QQQ": 310.0}
SUBREDDITS = ["wallstreetbets", "stocks", "investing", "StockMarket", "options"]

BULL_TEMPLATES = [
    "${t} calls looking unstoppable with volume surging, diamond hands to the moon 🚀",
    "Loaded more ${t} shares today. Short squeeze momentum looks bullish 📈",
    "Anyone else holding ${t} calls? Gamma setup is printing tendies 💎 🙌",
    "Strong breakout on ${t} stock, holding long and buying the dip.",
]
BEAR_TEMPLATES = [
    "Careful chasing ${t} here, feels overvalued and ripe for a pullback 🐻",
    "Took ${t} puts after the halt, don't want to end up a bagholder 📉",
    "Volatility on ${t} is wild; bearish risk if volume dries up tomorrow.",
]
NEUTRAL_TEMPLATES = [
    "Watching ${t} price action and implied volatility around earnings this week.",
    "Comparing ${t} options volume against $SPY market baseline today.",
    "Updated my DD on ${t} shares; monitoring support levels and daily volume.",
]


def generate() -> tuple[int, int]:
    rng = random.Random(20210128)
    start_date = dt.date(2020, 12, 14)
    n_days = 65

    reddit_rows: list[dict[str, object]] = []
    market_rows: list[dict[str, object]] = []

    prices: dict[str, float] = {t: cfg["base_price"] for t, cfg in TICKERS.items()}
    prices.update(BENCHMARKS)

    post_seq = 0
    for day_idx in range(n_days):
        cur_date = start_date + dt.timedelta(days=day_idx)
        base_dt = dt.datetime(cur_date.year, cur_date.month, cur_date.day, 14, 30, tzinfo=dt.timezone.utc)
        is_weekday = cur_date.weekday() < 5

        # Market factor for SPY/QQQ on weekdays
        spy_ret = rng.gauss(0.0008, 0.008) if is_weekday else 0.0
        if is_weekday:
            for bench in ("SPY", "QQQ"):
                b_ret = spy_ret + (0.0 if bench == "SPY" else rng.gauss(0.0002, 0.004))
                open_p = prices[bench]
                close_p = max(1.0, open_p * (1.0 + b_ret))
                spread = abs(b_ret) + rng.uniform(0.004, 0.011)
                high_p = max(open_p, close_p) * (1.0 + spread * 0.5)
                low_p = min(open_p, close_p) * (1.0 - spread * 0.5)
                prices[bench] = close_p
                market_rows.append(
                    {
                        "ticker": bench,
                        "timestamp_utc": base_dt.timestamp(),
                        "price": round(close_p, 2),
                        "open": round(open_p, 2),
                        "high": round(high_p, 2),
                        "low": round(low_p, 2),
                        "close": round(close_p, 2),
                        "volume": int(85_000_000 * rng.uniform(0.8, 1.3)),
                        "interval": "1d",
                        "source": "historical_sample",
                    }
                )

        # Generate daily Reddit buzz + synchronized market reaction
        for ticker, cfg in TICKERS.items():
            s_lo, s_hi = cfg["spike_days"]
            in_spike = s_lo <= day_idx <= s_hi
            pre_spike = (day_idx == s_lo - 1)
            intensity = cfg["spike_mult"] if in_spike else (2.4 if pre_spike else 1.0)

            n_mentions = max(1, int(rng.gauss(cfg["base_mentions"] * intensity, max(1.0, intensity * 0.6))))
            for m_idx in range(n_mentions):
                post_seq += 1
                offset_sec = rng.randint(0, 28_800)
                ts = base_dt.timestamp() + offset_sec
                sub = "wallstreetbets" if (in_spike or rng.random() < 0.55) else rng.choice(SUBREDDITS)
                author = f"user_{rng.randint(1, 25 if in_spike else 12)}_{ticker.lower()}"
                # Skew bullish during ramp, mixed/bearish after peak
                roll = rng.random()
                if in_spike and day_idx < s_hi:
                    tmpl = rng.choice(BULL_TEMPLATES if roll < 0.72 else (NEUTRAL_TEMPLATES if roll < 0.88 else BEAR_TEMPLATES))
                elif in_spike and day_idx >= s_hi:
                    tmpl = rng.choice(BEAR_TEMPLATES if roll < 0.55 else NEUTRAL_TEMPLATES)
                else:
                    tmpl = rng.choice(BULL_TEMPLATES if roll < 0.4 else (NEUTRAL_TEMPLATES if roll < 0.75 else BEAR_TEMPLATES))

                text = tmpl.replace("${t}", f"${ticker}")
                is_post = (m_idx % 3 == 0)
                reddit_rows.append(
                    {
                        "id": f"t{'3' if is_post else '1'}_h{post_seq:05d}",
                        "subreddit": sub,
                        "author": author,
                        "created_utc": ts,
                        "title": f"${ticker} daily thread & flow check" if is_post else "",
                        "body": text,
                        "score": int(rng.randint(25, 2500) * (3.0 if in_spike else 1.0)),
                        "num_comments": int(rng.randint(5, 350) * (2.5 if in_spike else 1.0)) if is_post else 0,
                        "type": "post" if is_post else "comment",
                        "source": "historical_sample",
                    }
                )

            if is_weekday:
                # Higher attention precedes/coincides with wider intraday range & volume
                vol_boost = 1.0 + (0.12 * intensity if in_spike else 0.0)
                # Leave SOFI spike with deliberately lower volume to create a high-buzz/low-volume case
                if ticker == "SOFI" and in_spike:
                    vol_mult = rng.uniform(0.55, 0.85)
                elif in_spike:
                    vol_mult = rng.uniform(2.5, 6.5)
                else:
                    vol_mult = rng.uniform(0.75, 1.3)

                idio = rng.gauss(0.015 if in_spike else 0.0, 0.014 * vol_boost)
                ret = 1.1 * spy_ret + idio
                open_p = prices[ticker]
                close_p = max(0.5, open_p * (1.0 + ret))
                range_pct = abs(ret) + rng.uniform(0.012, 0.03) * vol_boost
                high_p = max(open_p, close_p) * (1.0 + range_pct * 0.55)
                low_p = max(0.2, min(open_p, close_p) * (1.0 - range_pct * 0.45))
                prices[ticker] = close_p

                market_rows.append(
                    {
                        "ticker": ticker,
                        "timestamp_utc": base_dt.timestamp(),
                        "price": round(close_p, 2),
                        "open": round(open_p, 2),
                        "high": round(high_p, 2),
                        "low": round(low_p, 2),
                        "close": round(close_p, 2),
                        "volume": int(cfg["base_vol"] * vol_mult),
                        "interval": "1d",
                        "source": "historical_sample",
                    }
                )

    # Add 2 intentionally malformed records for DLQ testing
    reddit_rows.append(
        {
            "id": "t1_dlq_hist_1",
            "subreddit": "wallstreetbets",
            "author": "bad_rec",
            "created_utc": "bad-ts",
            "title": "",
            "body": "Corrupt timestamp test",
            "score": 1,
            "num_comments": 0,
            "type": "comment",
        }
    )
    reddit_rows.append(
        {
            "id": "t3_dlq_hist_2",
            "subreddit": "stocks",
            "author": "bad_rec_2",
            "created_utc": 1611756000,
            "title": "",
            "body": "Missing post title test",
            "score": 1,
            "num_comments": 0,
            "type": "post",
        }
    )

    reddit_out = OUT_DIR / "wsb_historical_60d.jsonl.gz"
    with gzip.open(reddit_out, "wt", encoding="utf-8") as fh:
        for row in reddit_rows:
            fh.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")

    market_out = OUT_DIR / "market_daily_60d.jsonl"
    with market_out.open("w", encoding="utf-8") as fh:
        for row in market_rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    return len(reddit_rows), len(market_rows)


if __name__ == "__main__":
    r_cnt, m_cnt = generate()
    print(f"Generated {r_cnt} Reddit records and {m_cnt} daily market bars.")
