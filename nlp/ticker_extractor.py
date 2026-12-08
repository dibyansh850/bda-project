"""Ticker extraction with cashtag + finance-context disambiguation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UNIVERSE_PATH = REPO_ROOT / "data" / "reference" / "company_tickers.json"
DEFAULT_BLOCKLIST_PATH = REPO_ROOT / "configs" / "tickers_blocklist.txt"

CASHTAG_RE = re.compile(r"\$([A-Z]{1,5})\b")
BARE_RE = re.compile(r"\b([A-Z]{2,5})\b")

FINANCE_CONTEXT_WORDS = frozenset(
    {
        "stock",
        "stocks",
        "share",
        "shares",
        "call",
        "calls",
        "put",
        "puts",
        "option",
        "options",
        "strike",
        "expiry",
        "expiration",
        "earnings",
        "revenue",
        "eps",
        "guidance",
        "short",
        "shorts",
        "squeeze",
        "gamma",
        "float",
        "si",
        "iv",
        "volume",
        "volatility",
        "bull",
        "bullish",
        "bear",
        "bearish",
        "long",
        "buy",
        "bought",
        "sell",
        "sold",
        "hold",
        "holding",
        "dd",
        "etf",
        "market",
        "price",
        "target",
        "pt",
        "ticker",
        "premarket",
        "afterhours",
        "halt",
        "halted",
        "yolo",
        "tendies",
        "bagholder",
        "diamond",
        "hedge",
        "broker",
    }
)

_WORD_RE = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class ExtractionResult:
    tickers: list[str]
    cashtags: list[str]
    bare_tickers: list[str]
    has_finance_context: bool


def load_ticker_universe(path: Path | None = None) -> frozenset[str]:
    """Load valid ticker symbols from SEC-format company_tickers.json."""
    target = path or DEFAULT_UNIVERSE_PATH
    with target.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return frozenset(
        str(entry["ticker"]).upper().strip()
        for entry in payload.values()
        if isinstance(entry, dict) and entry.get("ticker")
    )


def load_blocklist(path: Path | None = None) -> frozenset[str]:
    """Load ambiguous uppercase words excluded from bare-token matching."""
    target = path or DEFAULT_BLOCKLIST_PATH
    words: set[str] = set()
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            cleaned = line.split("#", 1)[0].strip().upper()
            if cleaned:
                words.add(cleaned)
    return frozenset(words)


def has_finance_context(text: str) -> bool:
    """Return True if text contains finance/trading context keywords."""
    if not text:
        return False
    tokens = set(_WORD_RE.findall(text.lower()))
    return bool(tokens & FINANCE_CONTEXT_WORDS)


def extract(
    text: str,
    universe: frozenset[str] | set[str],
    blocklist: frozenset[str] | set[str],
    thread_cashtags: frozenset[str] | set[str] | None = None,
) -> tuple[set[str], set[str]]:
    """Extract high-confidence cashtags and disambiguated bare tickers."""
    if not text:
        return set(), set()

    tags = set(CASHTAG_RE.findall(text)) & universe
    raw_bare = {
        tok
        for tok in BARE_RE.findall(text)
        if tok in universe and tok not in blocklist
    }

    if not raw_bare:
        return tags, set()

    context_ok = has_finance_context(text)
    known_tags = tags | (set(thread_cashtags) if thread_cashtags else set())
    if context_ok:
        bare = raw_bare
    else:
        bare = raw_bare & known_tags
    return tags, bare


def extract_tickers(
    text: str,
    universe: frozenset[str] | set[str],
    blocklist: frozenset[str] | set[str],
    thread_cashtags: frozenset[str] | set[str] | None = None,
) -> ExtractionResult:
    """Return sorted unique extracted tickers along with confidence breakdown."""
    tags, bare = extract(text, universe, blocklist, thread_cashtags=thread_cashtags)
    combined = sorted(tags | bare)
    return ExtractionResult(
        tickers=combined,
        cashtags=sorted(tags),
        bare_tickers=sorted(bare),
        has_finance_context=has_finance_context(text),
    )
