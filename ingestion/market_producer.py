"""Market data Kafka producer supporting Finnhub WebSocket, yfinance, and sample replay."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import time
from pathlib import Path
from typing import Any

import websocket
import yfinance as yf

from ingestion.kafka_utils import (
    KafkaPublisher,
    REPO_ROOT,
    load_settings,
    load_watched_tickers,
)
from ingestion.schemas import ValidationError, validate_market_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("market_producer")

DEFAULT_MARKET_SAMPLE = REPO_ROOT / "data" / "samples" / "market_daily_60d.jsonl"


def _publish_market_dict(
    publisher: KafkaPublisher,
    topic: str,
    raw: dict[str, Any],
    default_source: str,
) -> bool:
    try:
        event = validate_market_record(raw, default_source=default_source)
    except ValidationError as exc:
        publisher.publish_dlq(topic, str(exc), json.dumps(raw), key=raw.get("ticker"))
        return False
    publisher.publish_json(topic, key=event.ticker, payload=event.to_dict())
    return True


def run_finnhub_stream(
    api_key: str,
    tickers: list[str],
    publisher: KafkaPublisher,
    topic: str,
) -> None:
    """Connect to Finnhub WebSocket trade stream and publish to Kafka."""
    url = f"wss://ws.finnhub.io?token={api_key}"
    stop = {"flag": False}

    def _stop(_sig: int, _frame: Any) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    def on_open(ws: websocket.WebSocketApp) -> None:
        logger.info("Connected to Finnhub WebSocket; subscribing to %d tickers", len(tickers))
        for symbol in tickers:
            ws.send(json.dumps({"type": "subscribe", "symbol": symbol}))

    def on_message(ws: websocket.WebSocketApp, message: str) -> None:
        if stop["flag"]:
            ws.close()
            return
        try:
            payload = json.loads(message)
        except json.JSONDecodeError:
            publisher.publish_dlq(topic, "Invalid JSON from Finnhub", message)
            return

        if payload.get("type") != "trade":
            return
        for trade in payload.get("data", []):
            raw = {
                "ticker": trade.get("s"),
                "timestamp_utc": float(trade.get("t", 0)) / 1000.0,
                "price": trade.get("p"),
                "volume": int(trade.get("v", 0)),
                "interval": "trade",
                "source": "finnhub",
            }
            _publish_market_dict(publisher, topic, raw, default_source="finnhub")

    def on_error(_ws: websocket.WebSocketApp, err: Any) -> None:
        logger.warning("Finnhub WebSocket error: %s", err)

    while not stop["flag"]:
        ws = websocket.WebSocketApp(url, on_open=on_open, on_message=on_message, on_error=on_error)
        ws.run_forever(ping_interval=30, ping_timeout=10)
        if not stop["flag"]:
            time.sleep(5)

    publisher.flush()


def run_yfinance_poll(
    tickers: list[str],
    publisher: KafkaPublisher,
    topic: str,
    period: str = "5d",
    interval: str = "15m",
    poll_seconds: int = 0,
) -> int:
    """Fetch OHLCV bars via yfinance and publish to Kafka.

    When poll_seconds <= 0, executes a single backfill pass and exits.
    """
    total_sent = 0
    while True:
        for symbol in tickers:
            df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
            if df.empty:
                logger.warning("No yfinance data returned for %s", symbol)
                continue
            for ts, row in df.iterrows():
                raw = {
                    "ticker": symbol,
                    "timestamp_utc": float(ts.timestamp()),
                    "price": float(row["Close"]),
                    "open": float(row["Open"]),
                    "high": float(row["High"]),
                    "low": float(row["Low"]),
                    "close": float(row["Close"]),
                    "volume": int(row["Volume"]),
                    "interval": interval,
                    "source": "yfinance",
                }
                if _publish_market_dict(publisher, topic, raw, default_source="yfinance"):
                    total_sent += 1
        publisher.flush()
        logger.info("yfinance pass complete; total_sent=%d", total_sent)
        if poll_seconds <= 0:
            break
        time.sleep(poll_seconds)
    return total_sent


def run_market_sample(
    sample_path: Path,
    publisher: KafkaPublisher,
    topic: str,
) -> dict[str, int]:
    """Publish bundled historical market sample bars into Kafka `raw.market`."""
    stats = {"valid": 0, "dlq": 0}
    with sample_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError:
                stats["dlq"] += 1
                publisher.publish_dlq(topic, "Invalid JSON in market sample", stripped)
                continue
            if _publish_market_dict(publisher, topic, raw, default_source="sample"):
                stats["valid"] += 1
            else:
                stats["dlq"] += 1
    publisher.flush()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish market prices/volume to Kafka")
    parser.add_argument(
        "--mode",
        choices=["auto", "finnhub", "yfinance", "sample"],
        default="auto",
        help="Ingestion source mode",
    )
    parser.add_argument("--period", default="5d", help="yfinance history period (e.g. 5d, 1mo)")
    parser.add_argument("--interval", default="15m", help="yfinance bar interval (e.g. 1m, 15m, 1d)")
    parser.add_argument("--poll-seconds", type=int, default=0, help="yfinance poll interval (0 = single pass)")
    parser.add_argument("--sample-path", type=Path, default=DEFAULT_MARKET_SAMPLE)
    args = parser.parse_args()

    settings = load_settings()
    tickers = load_watched_tickers()
    publisher = KafkaPublisher(
        bootstrap_servers=settings["bootstrap_servers"],
        dlq_topic=settings["topic_dlq"],
    )

    api_key = os.getenv("FINNHUB_API_KEY", "").strip()
    mode = args.mode
    if mode == "auto":
        mode = "finnhub" if api_key else "yfinance"

    if mode == "finnhub":
        if not api_key:
            raise RuntimeError("FINNHUB_API_KEY must be set for --mode finnhub")
        run_finnhub_stream(api_key, tickers, publisher, settings["topic_market"])
    elif mode == "yfinance":
        run_yfinance_poll(
            tickers,
            publisher,
            settings["topic_market"],
            period=args.period,
            interval=args.interval,
            poll_seconds=args.poll_seconds,
        )
    else:
        stats = run_market_sample(args.sample_path, publisher, settings["topic_market"])
        logger.info("Market sample replay finished: %s", stats)


if __name__ == "__main__":
    main()
