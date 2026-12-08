"""Unit tests for Phase 1 ingestion schemas, hashing, replay logic, and configs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ingestion.replay_producer import compute_replay_delay, replay_file
from ingestion.schemas import (
    ValidationError,
    hash_author,
    validate_market_record,
    validate_reddit_record,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakePublisher:
    """In-memory publisher capturing normal and DLQ messages."""

    def __init__(self) -> None:
        self.messages: list[tuple[str, str | None, dict]] = []
        self.dlq: list[tuple[str, str, str, str | None]] = []
        self.flushed = False

    def publish_json(self, topic: str, key: str | None, payload: dict) -> None:
        self.messages.append((topic, key, payload))

    def publish_dlq(
        self,
        source_topic: str,
        error_reason: str,
        raw_payload: str,
        key: str | None = None,
    ) -> None:
        self.dlq.append((source_topic, error_reason, raw_payload, key))

    def flush(self, timeout: float = 10.0) -> int:
        self.flushed = True
        return 0


class TestSchemasAndHashing(unittest.TestCase):
    def test_hash_author_deterministic_and_deleted(self) -> None:
        h1 = hash_author("alice", salt="s1")
        h2 = hash_author("alice", salt="s1")
        h3 = hash_author("alice", salt="s2")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertEqual(len(h1), 24)
        self.assertEqual(hash_author(None, salt="s1"), "deleted")
        self.assertEqual(hash_author("[deleted]", salt="s1"), "deleted")
        self.assertEqual(hash_author("[removed]", salt="s1"), "deleted")

    def test_validate_reddit_post_and_comment(self) -> None:
        post = validate_reddit_record(
            {
                "id": "t3_abc",
                "subreddit": "wallstreetbets",
                "author": "trader1",
                "created_utc": 1611756000,
                "title": "$GME DD",
                "body": "Calls on GME",
                "score": 100,
                "num_comments": 25,
                "type": "post",
            },
            salt="unit-test",
        )
        self.assertEqual(post.subreddit, "wallstreetbets")
        self.assertEqual(post.type, "post")
        self.assertNotEqual(post.author_hash, "trader1")

        comment = validate_reddit_record(
            {
                "id": "t1_xyz",
                "subreddit": "stocks",
                "author": None,
                "created_utc": "1611756100",
                "body": "Watching $SPY",
                "score": 5,
                "type": "comment",
            },
            salt="unit-test",
        )
        self.assertEqual(comment.author_hash, "deleted")
        self.assertEqual(comment.num_comments, 0)

    def test_validate_reddit_rejects_invalid_records(self) -> None:
        with self.assertRaises(ValidationError):
            validate_reddit_record(
                {"id": "1", "subreddit": "stocks", "created_utc": 100, "type": "unknown"}
            )
        with self.assertRaises(ValidationError):
            validate_reddit_record(
                {"id": "1", "subreddit": "stocks", "created_utc": 100, "title": "", "type": "post"}
            )
        with self.assertRaises(ValidationError):
            validate_reddit_record(
                {"id": "1", "subreddit": "stocks", "created_utc": -5, "type": "comment"}
            )

    def test_validate_market_record(self) -> None:
        ev = validate_market_record(
            {
                "ticker": " gme ",
                "timestamp_utc": 1611756000,
                "price": 347.51,
                "volume": 1000,
            }
        )
        self.assertEqual(ev.ticker, "GME")
        self.assertEqual(ev.interval, "trade")

        with self.assertRaises(ValidationError):
            validate_market_record({"ticker": "GME", "timestamp_utc": 100, "price": -1})


class TestReplayProducer(unittest.TestCase):
    def test_compute_replay_delay(self) -> None:
        self.assertEqual(compute_replay_delay(None, 100.0, speed=500.0, max_delay=2.0), 0.0)
        self.assertEqual(compute_replay_delay(100.0, 200.0, speed=0.0, max_delay=2.0), 0.0)
        self.assertAlmostEqual(
            compute_replay_delay(100.0, 600.0, speed=500.0, max_delay=2.0), 1.0
        )
        self.assertEqual(compute_replay_delay(100.0, 50000.0, speed=500.0, max_delay=2.0), 2.0)

    def test_replay_sample_routes_valid_and_dlq(self) -> None:
        sample = REPO_ROOT / "data" / "samples" / "wsb_jan2021_sample.jsonl"
        pub = FakePublisher()
        stats = replay_file(
            input_path=sample,
            publisher=pub,
            topic="raw.reddit",
            salt="test-salt",
            speed=0.0,
        )
        self.assertEqual(stats["valid"], 14)
        self.assertEqual(stats["dlq"], 1)
        self.assertTrue(pub.flushed)
        self.assertEqual(len(pub.messages), 14)
        self.assertEqual(len(pub.dlq), 1)
        # Partition key must equal subreddit
        for topic, key, payload in pub.messages:
            self.assertEqual(topic, "raw.reddit")
            self.assertEqual(key, payload["subreddit"])

    def test_replay_handles_corrupt_json_line(self) -> None:
        pub = FakePublisher()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.jsonl"
            path.write_text("{not valid json\n", encoding="utf-8")
            stats = replay_file(path, pub, "raw.reddit", "salt", speed=0.0)
        self.assertEqual(stats, {"valid": 0, "dlq": 1})
        self.assertEqual(len(pub.dlq), 1)


class TestReferenceFiles(unittest.TestCase):
    def test_company_tickers_json_valid(self) -> None:
        path = REPO_ROOT / "data" / "reference" / "company_tickers.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        tickers = {entry["ticker"] for entry in data.values()}
        for required in ("GME", "AMC", "AAPL", "TSLA", "SPY", "QQQ"):
            self.assertIn(required, tickers)


if __name__ == "__main__":
    unittest.main()
