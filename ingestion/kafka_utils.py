"""Shared Kafka producer and YAML configuration helpers for ingestion."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from ingestion.schemas import DlqEvent

REPO_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)


def load_settings() -> dict[str, str]:
    """Load .env if present and return ingestion environment settings."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None

    if load_dotenv is not None:
        load_dotenv(REPO_ROOT / ".env", override=False)

    return {
        "bootstrap_servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092"),
        "topic_reddit": os.getenv("KAFKA_TOPIC_REDDIT", "raw.reddit"),
        "topic_market": os.getenv("KAFKA_TOPIC_MARKET", "raw.market"),
        "topic_dlq": os.getenv("KAFKA_TOPIC_DLQ", "dlq"),
        "author_hash_salt": os.getenv("AUTHOR_HASH_SALT", "change-me-coursework-salt"),
    }


def load_subreddits_config(path: Path | None = None) -> dict[str, Any]:
    import yaml

    cfg_path = path or (REPO_ROOT / "configs" / "subreddits.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_watched_tickers(path: Path | None = None) -> list[str]:
    import yaml

    cfg_path = path or (REPO_ROOT / "configs" / "tickers_watch.yaml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    tickers = list(cfg.get("benchmarks", [])) + list(cfg.get("equities", []))
    return list(dict.fromkeys(t.upper().strip() for t in tickers if t))


class KafkaPublisher:
    """Thin wrapper around confluent_kafka.Producer with JSON & DLQ support."""

    def __init__(self, bootstrap_servers: str, dlq_topic: str = "dlq") -> None:
        from confluent_kafka import Producer

        self.dlq_topic = dlq_topic
        self.delivery_errors = 0
        self._producer = Producer(
            {
                "bootstrap.servers": bootstrap_servers,
                "acks": "all",
                "retries": 5,
                "linger.ms": 20,
                "batch.size": 65536,
                "queue.buffering.max.messages": 200000,
                "compression.type": "snappy",
            }
        )

    def _on_delivery(self, err: Any, msg: Any) -> None:
        if err is not None:
            self.delivery_errors += 1
            logger.error("Kafka delivery failed for topic=%s: %s", msg.topic(), err)

    def publish_json(self, topic: str, key: str | None, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        key_bytes = key.encode("utf-8") if key else None
        while True:
            try:
                self._producer.produce(
                    topic=topic,
                    key=key_bytes,
                    value=encoded,
                    on_delivery=self._on_delivery,
                )
                break
            except BufferError:
                self._producer.poll(0.1)
        self._producer.poll(0)

    def publish_dlq(
        self,
        source_topic: str,
        error_reason: str,
        raw_payload: str,
        key: str | None = None,
    ) -> None:
        dlq_event = DlqEvent.create(
            source_topic=source_topic,
            error_reason=error_reason,
            raw_payload=raw_payload,
        )
        self.publish_json(self.dlq_topic, key=key, payload=dlq_event.to_dict())

    def flush(self, timeout: float = 10.0) -> int:
        return self._producer.flush(timeout)
