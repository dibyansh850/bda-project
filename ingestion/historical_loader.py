"""Historical dataset utilities: fetch daily OHLCV via yfinance and normalize Kaggle/HF Reddit dumps."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
from pathlib import Path
from typing import Any

import yfinance as yf

from ingestion.kafka_utils import KafkaPublisher, REPO_ROOT, load_settings, load_watched_tickers
from ingestion.schemas import ValidationError, hash_author, validate_market_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("historical_loader")


def fetch_daily_prices(
    tickers: list[str],
    start: str,
    end: str,
    output_path: Path | None = None,
    publish_kafka: bool = False,
) -> int:
    """Download daily OHLCV bars from yfinance into JSONL and/or Kafka `raw.market`."""
    settings = load_settings()
    publisher = (
        KafkaPublisher(settings["bootstrap_servers"], dlq_topic=settings["topic_dlq"])
        if publish_kafka
        else None
    )

    records: list[dict[str, Any]] = []
    for symbol in tickers:
        df = yf.Ticker(symbol).history(start=start, end=end, interval="1d", auto_adjust=False)
        if df.empty:
            logger.warning("No daily data returned for %s (%s..%s)", symbol, start, end)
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
                "interval": "1d",
                "source": "yfinance_daily",
            }
            try:
                ev = validate_market_record(raw, default_source="yfinance_daily")
            except ValidationError as exc:
                if publisher:
                    publisher.publish_dlq(settings["topic_market"], str(exc), json.dumps(raw), key=symbol)
                continue
            item = ev.to_dict()
            records.append(item)
            if publisher:
                publisher.publish_json(settings["topic_market"], key=ev.ticker, payload=item)

    if publisher:
        publisher.flush()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        logger.info("Saved %d daily market bars to %s", len(records), output_path)

    return len(records)


def normalize_reddit_dump(
    input_path: Path,
    output_path: Path,
    default_subreddit: str = "wallstreetbets",
    salt: str = "",
    dedupe_ids: bool = True,
    min_ts: float | None = None,
    max_ts: float | None = None,
    max_rows: int | None = None,
) -> int:
    """Normalize a Kaggle/Hugging Face Reddit CSV, JSONL, or Parquet dump for replay_producer.py."""
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _convert(raw: dict[str, Any], idx: int) -> dict[str, Any] | None:
        created = raw.get("created_utc") or raw.get("timestamp") or raw.get("created")
        if created is None:
            return None
        try:
            ts = float(created)
        except (TypeError, ValueError):
            return None
        if min_ts is not None and ts < min_ts:
            return None
        if max_ts is not None and ts > max_ts:
            return None

        rec_id = str(raw.get("id") or f"hist_{idx}").strip()
        if dedupe_ids:
            if rec_id in seen_ids:
                return None
            seen_ids.add(rec_id)

        title = str(raw.get("title") or "")
        body = str(raw.get("body") or raw.get("selftext") or raw.get("text") or "")
        rec_type = raw.get("type") or ("post" if title.strip() else "comment")
        author_hash = raw.get("author_hash") or hash_author(raw.get("author"), salt=salt)
        if rec_type == "post" and not title.strip():
            return None
        return {
            "id": rec_id,
            "subreddit": str(raw.get("subreddit") or default_subreddit),
            "author_hash": author_hash,
            "created_utc": ts,
            "title": title,
            "body": body,
            "score": int(float(raw.get("score") or 0)),
            "num_comments": int(float(raw.get("num_comments") or raw.get("comms_num") or 0)),
            "type": rec_type if rec_type in ("post", "comment") else "post",
            "source": "historical_dump",
        }

    parquet_files: list[Path] = []
    if input_path.is_dir():
        parquet_files = sorted(input_path.glob("*.parquet"))
    elif input_path.suffix.lower() == ".parquet":
        parquet_files = [input_path]

    if parquet_files:
        import pyarrow.parquet as pq

        idx = 0
        for pq_path in parquet_files:
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=25_000):
                for raw in batch.to_pylist():
                    idx += 1
                    converted = _convert(raw, idx)
                    if converted:
                        rows.append(converted)
                        if max_rows is not None and len(rows) >= max_rows:
                            break
                if max_rows is not None and len(rows) >= max_rows:
                    break
            if max_rows is not None and len(rows) >= max_rows:
                break
    elif input_path.suffix.lower() == ".csv":
        with input_path.open("r", encoding="utf-8", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh), start=1):
                converted = _convert(row, idx)
                if converted:
                    rows.append(converted)
                    if max_rows is not None and len(rows) >= max_rows:
                        break
    else:
        opener = gzip.open if input_path.name.endswith(".gz") else open
        with opener(input_path, "rt", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                converted = _convert(json.loads(line), idx)
                if converted:
                    rows.append(converted)
                    if max_rows is not None and len(rows) >= max_rows:
                        break

    rows.sort(key=lambda r: r["created_utc"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    opener_out = gzip.open if output_path.name.endswith(".gz") else open
    with opener_out(output_path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n")
    logger.info("Normalized %d historical Reddit rows -> %s", len(rows), output_path)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch daily historical prices or normalize Reddit dumps")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mkt = sub.add_parser("prices", help="Fetch daily OHLCV bars from yfinance")
    p_mkt.add_argument("--start", default="2020-12-01")
    p_mkt.add_argument("--end", default="2021-02-28")
    p_mkt.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "samples" / "market_daily_yfinance.jsonl",
    )
    p_mkt.add_argument("--publish-kafka", action="store_true")

    p_red = sub.add_parser("reddit", help="Normalize external Kaggle/HF Reddit CSV/JSONL/Parquet dump")
    p_red.add_argument("--input", type=Path, required=True)
    p_red.add_argument("--output", type=Path, required=True)
    p_red.add_argument("--default-subreddit", default="wallstreetbets")
    p_red.add_argument("--start-date", default=None, help="Optional inclusive YYYY-MM-DD UTC filter")
    p_red.add_argument("--end-date", default=None, help="Optional inclusive YYYY-MM-DD UTC filter")
    p_red.add_argument("--max-rows", type=int, default=None, help="Optional cap on normalized rows")
    p_red.add_argument("--no-dedupe", action="store_true", help="Do not deduplicate records by id")

    args = parser.parse_args()
    if args.cmd == "prices":
        tickers = load_watched_tickers()
        fetch_daily_prices(
            tickers=tickers,
            start=args.start,
            end=args.end,
            output_path=args.output,
            publish_kafka=args.publish_kafka,
        )
    else:
        import datetime as dt

        settings = load_settings()
        min_ts = (
            dt.datetime.fromisoformat(args.start_date).replace(tzinfo=dt.timezone.utc).timestamp()
            if args.start_date
            else None
        )
        max_ts = (
            (
                dt.datetime.fromisoformat(args.end_date).replace(tzinfo=dt.timezone.utc)
                + dt.timedelta(days=1)
                - dt.timedelta(seconds=1)
            ).timestamp()
            if args.end_date
            else None
        )
        normalize_reddit_dump(
            input_path=args.input,
            output_path=args.output,
            default_subreddit=args.default_subreddit,
            salt=settings["author_hash_salt"],
            dedupe_ids=not args.no_dedupe,
            min_ts=min_ts,
            max_ts=max_ts,
            max_rows=args.max_rows,
        )


if __name__ == "__main__":
    main()
