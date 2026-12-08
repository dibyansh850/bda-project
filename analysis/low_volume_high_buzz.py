"""Detection of social-heavy, low-volume regimes (top attention decile with abnormal volume < 1)."""

from __future__ import annotations

import pandas as pd


def find_high_buzz_low_volume(
    panel: pd.DataFrame,
    attention_quantile: float = 0.90,
    max_abnormal_volume: float = 1.0,
) -> pd.DataFrame:
    """Return observations in top attention quantile with below-average trading volume."""
    sub = panel.dropna(subset=["attention_score", "abnormal_volume"]).copy()
    if sub.empty:
        return sub

    cutoff = float(sub["attention_score"].quantile(attention_quantile))
    flagged = sub[
        (sub["attention_score"] >= cutoff)
        & (sub["abnormal_volume"] < max_abnormal_volume)
    ].copy()
    flagged["attention_cutoff"] = cutoff
    return flagged.sort_values("attention_score", ascending=False).reset_index(drop=True)
