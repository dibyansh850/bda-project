"""VADER sentiment analyzer augmented with custom WSB/finance slang lexicon."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEXICON_PATH = REPO_ROOT / "nlp" / "lexicon_wsb.json"

# Multi-word retail finance phrases normalized to single tokens before VADER scoring
_PHRASE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bdiamond\s+hands\b", re.IGNORECASE), "diamond_hands"),
    (re.compile(r"\bpaper\s+hands\b", re.IGNORECASE), "paper_hands"),
    (re.compile(r"\bshort\s+squeeze\b", re.IGNORECASE), "short_squeeze"),
    (re.compile(r"\bgamma\s+squeeze\b", re.IGNORECASE), "gamma_squeeze"),
    (re.compile(r"\brug\s+pull\b", re.IGNORECASE), "rug_pull"),
    (re.compile(r"\bto\s+the\s+moon\b", re.IGNORECASE), "moon"),
]


@lru_cache(maxsize=4)
def get_analyzer(lexicon_path: str | None = None) -> SentimentIntensityAnalyzer:
    """Build and cache a VADER analyzer updated with custom finance slang."""
    path = Path(lexicon_path) if lexicon_path else DEFAULT_LEXICON_PATH
    with path.open("r", encoding="utf-8") as fh:
        custom_lexicon: dict[str, float] = json.load(fh)

    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(custom_lexicon)
    return analyzer


def normalize_finance_text(text: str) -> str:
    """Normalize multi-word retail slang phrases and space-separate emojis."""
    if not text:
        return ""
    out = text
    for pattern, replacement in _PHRASE_PATTERNS:
        out = pattern.sub(replacement, out)
    # Pad key finance emojis so VADER tokenizes them cleanly even next to text/punctuation
    for emoji in ("🚀", "💎", "🙌", "📈", "📉", "🐂", "🐻"):
        if emoji in out:
            out = out.replace(emoji, f" {emoji} ")
    return out


def score_sentiment(text: str, lexicon_path: str | None = None, max_chars: int = 1500) -> float:
    """Return VADER+WSB compound sentiment score in [-1.0, 1.0]."""
    if not text or not text.strip():
        return 0.0
    snippet = text[: max_chars * 2] if max_chars > 0 else text
    normalized = normalize_finance_text(snippet)
    if max_chars > 0:
        normalized = normalized[:max_chars]
    scores = get_analyzer(lexicon_path).polarity_scores(normalized)
    return float(scores["compound"])


def sentiment_label(compound: float) -> str:
    """Map compound score to discrete bullish/bearish/neutral label."""
    if compound >= 0.05:
        return "bullish"
    if compound <= -0.05:
        return "bearish"
    return "neutral"
