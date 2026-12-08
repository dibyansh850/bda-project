"""Event schemas, validation, and privacy-preserving author hashing."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

DELETED_AUTHORS = {"", "[deleted]", "[removed]", "none", "null"}


class ValidationError(ValueError):
    """Raised when an incoming raw event fails schema validation."""


def hash_author(author: str | None, salt: str = "") -> str:
    """Return a deterministic salted SHA-256 prefix for an author ID.

    Deleted or missing authors collapse to a single non-PII sentinel so
    downstream unique-author counts are not distorted.
    """
    if author is None:
        return "deleted"
    cleaned = str(author).strip()
    if cleaned.lower() in DELETED_AUTHORS:
        return "deleted"
    digest = hashlib.sha256(f"{salt}:{cleaned}".encode("utf-8")).hexdigest()
    return digest[:24]


def _require_non_empty_str(raw: dict[str, Any], field: str) -> str:
    val = raw.get(field)
    if not isinstance(val, str) or not val.strip():
        raise ValidationError(f"Missing or empty string field '{field}'")
    return val.strip()


def _coerce_finite_float(val: Any, field: str, positive: bool = False) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Field '{field}' must be numeric, got {val!r}") from exc
    if not math.isfinite(num):
        raise ValidationError(f"Field '{field}' must be finite, got {val!r}")
    if positive and num <= 0:
        raise ValidationError(f"Field '{field}' must be > 0, got {num}")
    return num


def _coerce_int(val: Any, field: str, default: int | None = None) -> int:
    if val is None and default is not None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Field '{field}' must be an integer, got {val!r}") from exc


@dataclass(frozen=True)
class RedditEvent:
    id: str
    subreddit: str
    author_hash: str
    created_utc: float
    title: str
    body: str
    score: int
    num_comments: int
    type: Literal["post", "comment"]
    source: str = "reddit"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MarketEvent:
    ticker: str
    timestamp_utc: float
    price: float
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: int = 0
    interval: str = "trade"
    source: str = "finnhub"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DlqEvent:
    source_topic: str
    error_reason: str
    raw_payload: str
    failed_at_utc: float

    @classmethod
    def create(cls, source_topic: str, error_reason: str, raw_payload: str) -> "DlqEvent":
        return cls(
            source_topic=source_topic,
            error_reason=error_reason,
            raw_payload=raw_payload,
            failed_at_utc=time.time(),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_reddit_record(
    raw: dict[str, Any],
    salt: str = "",
    default_source: str = "reddit",
) -> RedditEvent:
    """Validate and normalize a raw Reddit submission or comment payload."""
    if not isinstance(raw, dict):
        raise ValidationError("Payload must be a JSON object")

    event_id = _require_non_empty_str(raw, "id")
    subreddit = _require_non_empty_str(raw, "subreddit")

    event_type = raw.get("type")
    if event_type not in ("post", "comment"):
        raise ValidationError(f"Invalid 'type': {event_type!r}; expected 'post' or 'comment'")

    created_utc = _coerce_finite_float(raw.get("created_utc"), "created_utc", positive=True)

    raw_author_hash = raw.get("author_hash")
    if isinstance(raw_author_hash, str) and raw_author_hash.strip():
        author_hash = raw_author_hash.strip()
    else:
        author_hash = hash_author(raw.get("author"), salt=salt)

    title_val = raw.get("title")
    title = "" if title_val is None else str(title_val)
    if event_type == "post" and not title.strip():
        raise ValidationError("Post event requires a non-empty 'title'")

    body_val = raw.get("body")
    if body_val is None:
        body_val = raw.get("selftext", "")
    body = "" if body_val is None else str(body_val)

    score = _coerce_int(raw.get("score"), "score", default=0)
    num_comments = _coerce_int(raw.get("num_comments"), "num_comments", default=0)
    if num_comments < 0:
        raise ValidationError(f"Field 'num_comments' cannot be negative: {num_comments}")

    source = str(raw.get("source") or default_source).strip() or default_source

    return RedditEvent(
        id=event_id,
        subreddit=subreddit,
        author_hash=author_hash,
        created_utc=created_utc,
        title=title,
        body=body,
        score=score,
        num_comments=num_comments,
        type=event_type,
        source=source,
    )


def validate_market_record(raw: dict[str, Any], default_source: str = "finnhub") -> MarketEvent:
    """Validate and normalize a raw market trade or OHLCV bar payload."""
    if not isinstance(raw, dict):
        raise ValidationError("Payload must be a JSON object")

    ticker = _require_non_empty_str(raw, "ticker").upper()
    timestamp_utc = _coerce_finite_float(raw.get("timestamp_utc"), "timestamp_utc", positive=True)
    price = _coerce_finite_float(raw.get("price"), "price", positive=True)

    def _opt_float(name: str) -> float | None:
        val = raw.get(name)
        return None if val is None else _coerce_finite_float(val, name, positive=True)

    volume = _coerce_int(raw.get("volume"), "volume", default=0)
    if volume < 0:
        raise ValidationError(f"Field 'volume' cannot be negative: {volume}")

    interval = str(raw.get("interval") or "trade").strip() or "trade"
    source = str(raw.get("source") or default_source).strip() or default_source

    return MarketEvent(
        ticker=ticker,
        timestamp_utc=timestamp_utc,
        price=price,
        open=_opt_float("open"),
        high=_opt_float("high"),
        low=_opt_float("low"),
        close=_opt_float("close"),
        volume=volume,
        interval=interval,
        source=source,
    )
