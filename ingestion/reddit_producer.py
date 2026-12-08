"""Live Reddit stream producer using PRAW -> Kafka (`raw.reddit` + `dlq`)."""

from __future__ import annotations

import json
import logging
import os
import signal
import sys
import threading
import time
from typing import Any

import praw

from ingestion.kafka_utils import KafkaPublisher, load_settings, load_subreddits_config
from ingestion.schemas import ValidationError, validate_reddit_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("reddit_producer")


def _submission_to_raw(submission: Any) -> dict[str, Any]:
    return {
        "id": f"t3_{submission.id}",
        "subreddit": str(submission.subreddit.display_name),
        "author": str(submission.author) if submission.author else None,
        "created_utc": float(submission.created_utc),
        "title": submission.title or "",
        "body": submission.selftext or "",
        "score": int(submission.score or 0),
        "num_comments": int(submission.num_comments or 0),
        "type": "post",
        "source": "praw",
    }


def _comment_to_raw(comment: Any) -> dict[str, Any]:
    return {
        "id": f"t1_{comment.id}",
        "subreddit": str(comment.subreddit.display_name),
        "author": str(comment.author) if comment.author else None,
        "created_utc": float(comment.created_utc),
        "title": "",
        "body": comment.body or "",
        "score": int(comment.score or 0),
        "num_comments": 0,
        "type": "comment",
        "source": "praw",
    }


def _build_reddit_client() -> praw.Reddit:
    client_id = os.getenv("REDDIT_CLIENT_ID", "").strip()
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
    user_agent = os.getenv(
        "REDDIT_USER_AGENT",
        "retail-attention-volatility/0.1 (non-commercial academic coursework)",
    ).strip()

    if not client_id or not client_secret:
        raise RuntimeError(
            "REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET must be set in .env. "
            "Use ingestion.replay_producer for offline/demo data while waiting for API approval."
        )

    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def _stream_worker(
    kind: str,
    subreddit_expr: str,
    publisher: KafkaPublisher,
    topic: str,
    salt: str,
    skip_existing: bool,
    backoff_initial: int,
    backoff_max: int,
    stop_event: threading.Event,
) -> None:
    backoff = backoff_initial
    reddit = _build_reddit_client()
    sub = reddit.subreddit(subreddit_expr)

    while not stop_event.is_set():
        try:
            stream_iter = (
                sub.stream.submissions(skip_existing=skip_existing, pause_after=2)
                if kind == "post"
                else sub.stream.comments(skip_existing=skip_existing, pause_after=2)
            )
            backoff = backoff_initial
            for item in stream_iter:
                if stop_event.is_set():
                    break
                if item is None:
                    continue
                raw = _submission_to_raw(item) if kind == "post" else _comment_to_raw(item)
                try:
                    event = validate_reddit_record(raw, salt=salt, default_source="praw")
                except ValidationError as exc:
                    publisher.publish_dlq(topic, str(exc), json.dumps(raw), key=raw.get("subreddit"))
                    continue
                publisher.publish_json(topic, key=event.subreddit, payload=event.to_dict())
        except Exception as exc:
            logger.warning("Reddit %s stream error (%s); backing off %ds", kind, exc, backoff)
            stop_event.wait(backoff)
            backoff = min(backoff * 2, backoff_max)


def main() -> None:
    settings = load_settings()
    cfg = load_subreddits_config()
    subreddits = cfg.get("subreddits", [])
    if not subreddits:
        raise ValueError("configs/subreddits.yaml defines no subreddits")
    subreddit_expr = "+".join(subreddits)

    stream_cfg = cfg.get("stream", {})
    skip_existing = bool(stream_cfg.get("skip_existing", True))
    backoff_initial = int(stream_cfg.get("backoff_initial_seconds", 5))
    backoff_max = int(stream_cfg.get("backoff_max_seconds", 120))

    # Validate credentials early before spawning threads
    _build_reddit_client()

    publisher = KafkaPublisher(
        bootstrap_servers=settings["bootstrap_servers"],
        dlq_topic=settings["topic_dlq"],
    )
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; shutting down Reddit streams...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    threads: list[threading.Thread] = []
    if stream_cfg.get("include_submissions", True):
        threads.append(
            threading.Thread(
                target=_stream_worker,
                args=(
                    "post",
                    subreddit_expr,
                    publisher,
                    settings["topic_reddit"],
                    settings["author_hash_salt"],
                    skip_existing,
                    backoff_initial,
                    backoff_max,
                    stop_event,
                ),
                daemon=True,
                name="praw-submissions",
            )
        )
    if stream_cfg.get("include_comments", True):
        threads.append(
            threading.Thread(
                target=_stream_worker,
                args=(
                    "comment",
                    subreddit_expr,
                    publisher,
                    settings["topic_reddit"],
                    settings["author_hash_salt"],
                    skip_existing,
                    backoff_initial,
                    backoff_max,
                    stop_event,
                ),
                daemon=True,
                name="praw-comments",
            )
        )

    logger.info("Starting PRAW stream for r/%s", subreddit_expr)
    for thread in threads:
        thread.start()

    while not stop_event.is_set():
        stop_event.wait(1.0)

    for thread in threads:
        thread.join(timeout=5.0)
    publisher.flush()
    logger.info("Reddit producer stopped cleanly.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)
