"""Historical Reddit dump replay producer with configurable speed factor.

Replays .jsonl, .jsonl.gz, or .csv Reddit dumps into Kafka `raw.reddit`
(partitioned by subreddit) while routing malformed records to `dlq`.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from ingestion.kafka_utils import KafkaPublisher, REPO_ROOT, load_settings
from ingestion.schemas import ValidationError, validate_reddit_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("replay_producer")

DEFAULT_SAMPLE = REPO_ROOT / "data" / "samples" / "wsb_historical_60d.jsonl.gz"


def _iter_raw_lines(path: Path) -> Iterator[tuple[int, str, dict[str, Any] | None]]:
    """Yield (line_no, raw_text, parsed_dict_or_none) from JSONL, JSONL.GZ, or CSV."""
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".csv"):
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=2):
                yield idx, json.dumps(row), dict(row)
        return

    opener = gzip.open if suffixes.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                yield idx, stripped, None
            else:
                yield idx, stripped, parsed if isinstance(parsed, dict) else None


def compute_replay_delay(
    prev_ts: float | None,
    curr_ts: float,
    speed: float,
    max_delay: float,
) -> float:
    """Calculate wall-clock sleep duration between two historical events."""
    if prev_ts is None or speed <= 0:
        return 0.0
    delta = curr_ts - prev_ts
    if delta <= 0:
        return 0.0
    return min(delta / speed, max_delay)


def replay_file(
    input_path: Path,
    publisher: KafkaPublisher | None,
    topic: str,
    salt: str,
    speed: float = 500.0,
    max_delay: float = 2.0,
    limit: int | None = None,
    sort_by_time: bool = True,
    log_every: int = 5000,
) -> dict[str, int]:
    """Replay historical Reddit records into Kafka (or dry-run if publisher is None)."""
    if sort_by_time:
        def _sort_key(entry: tuple[int, str, dict[str, Any] | None]) -> float:
            payload = entry[2]
            if not payload:
                return float("inf")
            try:
                return float(payload.get("created_utc", float("inf")))
            except (TypeError, ValueError):
                return float("inf")

        items: Iterable[tuple[int, str, dict[str, Any] | None]] = sorted(
            _iter_raw_lines(input_path), key=_sort_key
        )
    else:
        # Stream line-by-line in O(1) memory when input is already sorted or order is preserved.
        items = _iter_raw_lines(input_path)

    stats = {"valid": 0, "dlq": 0}
    prev_ts: float | None = None

    for line_no, raw_text, parsed in items:
        if limit is not None and (stats["valid"] + stats["dlq"]) >= limit:
            break

        if parsed is None:
            stats["dlq"] += 1
            if publisher:
                publisher.publish_dlq(topic, f"Invalid JSON object at line {line_no}", raw_text)
            continue

        try:
            event = validate_reddit_record(parsed, salt=salt, default_source="replay")
        except ValidationError as exc:
            stats["dlq"] += 1
            if publisher:
                key = str(parsed.get("subreddit")) if parsed.get("subreddit") else None
                publisher.publish_dlq(topic, f"Line {line_no}: {exc}", raw_text, key=key)
            continue

        delay = compute_replay_delay(prev_ts, event.created_utc, speed=speed, max_delay=max_delay)
        if delay > 0 and publisher is not None:
            time.sleep(delay)
        prev_ts = event.created_utc

        stats["valid"] += 1
        if publisher:
            publisher.publish_json(topic, key=event.subreddit, payload=event.to_dict())
            if log_every > 0 and stats["valid"] % log_every == 0:
                logger.info("Replayed %d valid records (%d DLQ)...", stats["valid"], stats["dlq"])

    if publisher:
        publisher.flush()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay historical Reddit dumps into Kafka")
    parser.add_argument("--input", type=Path, default=DEFAULT_SAMPLE, help="Input .jsonl/.jsonl.gz/.csv path")
    parser.add_argument("--speed", type=float, default=500.0, help="Replay speed multiplier (0 = max burst)")
    parser.add_argument("--max-delay", type=float, default=2.0, help="Max wall-clock sleep seconds between events")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum records to process")
    parser.add_argument("--no-sort", action="store_true", help="Stream file order without sorting by created_utc")
    parser.add_argument("--log-every", type=int, default=5000, help="Log progress every N valid records")
    parser.add_argument("--dry-run", action="store_true", help="Validate records without connecting to Kafka")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    settings = load_settings()
    publisher = None if args.dry_run else KafkaPublisher(
        bootstrap_servers=settings["bootstrap_servers"],
        dlq_topic=settings["topic_dlq"],
    )

    t0 = time.monotonic()
    stats = replay_file(
        input_path=args.input,
        publisher=publisher,
        topic=settings["topic_reddit"],
        salt=settings["author_hash_salt"],
        speed=args.speed,
        max_delay=args.max_delay,
        limit=args.limit,
        sort_by_time=not args.no_sort,
        log_every=args.log_every,
    )
    elapsed = time.monotonic() - t0
    rate = (stats["valid"] + stats["dlq"]) / max(elapsed, 1e-6)
    logger.info(
        "Replay finished in %.2fs (%.1f rec/s) | valid=%d | dlq=%d | dry_run=%s",
        elapsed,
        rate,
        stats["valid"],
        stats["dlq"],
        args.dry_run,
    )


if __name__ == "__main__":
    main()
