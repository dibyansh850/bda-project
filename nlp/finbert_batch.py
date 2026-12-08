"""Batch FinBERT validation against VADER+WSB sentiment (Cohen's kappa)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from sklearn.metrics import cohen_kappa_score

from nlp.sentiment import score_sentiment, sentiment_label


def predict_finbert_labels(
    texts: Sequence[str],
    model_name: str = "ProsusAI/finbert",
    batch_size: int = 16,
) -> list[str]:
    """Run ProsusAI/finbert sequence classification and map labels to bullish/bearish/neutral."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "transformers and torch are required for FinBERT validation. "
            "Install with: pip install transformers torch"
        ) from exc

    clf = pipeline("sentiment-analysis", model=model_name, truncation=True, max_length=256)
    label_map = {
        "positive": "bullish",
        "negative": "bearish",
        "neutral": "neutral",
    }
    preds: list[str] = []
    for i in range(0, len(texts), batch_size):
        batch = [t[:1000] if t else "" for t in texts[i : i + batch_size]]
        outputs = clf(batch)
        for out in outputs:
            raw_lbl = str(out["label"]).lower()
            preds.append(label_map.get(raw_lbl, "neutral"))
    return preds


def compute_agreement(vader_labels: Sequence[str], finbert_labels: Sequence[str]) -> dict[str, float]:
    """Compute exact agreement rate and Cohen's kappa between two label sequences."""
    if len(vader_labels) != len(finbert_labels):
        raise ValueError("Label sequences must have identical lengths")
    if not vader_labels:
        return {"n": 0, "accuracy": 0.0, "cohens_kappa": 0.0}

    matches = sum(1 for a, b in zip(vader_labels, finbert_labels) if a == b)
    kappa = float(cohen_kappa_score(vader_labels, finbert_labels))
    return {
        "n": len(vader_labels),
        "accuracy": matches / len(vader_labels),
        "cohens_kappa": kappa,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate VADER+WSB sentiment against FinBERT")
    parser.add_argument("--input", type=Path, required=True, help="JSONL file with title/body fields")
    parser.add_argument("--limit", type=int, default=200, help="Max posts to score")
    args = parser.parse_args()

    texts: list[str] = []
    with args.input.open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(texts) >= args.limit:
                break
            row = json.loads(line)
            combined = f"{row.get('title', '')} {row.get('body', '')}".strip()
            if combined:
                texts.append(combined)

    vader_labels = [sentiment_label(score_sentiment(t)) for t in texts]
    finbert_labels = predict_finbert_labels(texts)
    metrics = compute_agreement(vader_labels, finbert_labels)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
