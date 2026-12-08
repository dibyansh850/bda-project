"""Daily retail attention z-score computation and weight sensitivity analysis."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEFAULT_WEIGHTS: tuple[float, float, float] = (0.4, 0.4, 0.2)


def compute_rolling_zscore(
    series: pd.Series,
    window: int = 30,
    min_periods: int = 5,
    causal: bool = True,
) -> pd.Series:
    """Compute rolling z-score (x - mean) / std with safe zero-std handling."""
    baseline = series.shift(1) if causal else series
    roll_mean = baseline.rolling(window=window, min_periods=min_periods).mean()
    roll_std = baseline.rolling(window=window, min_periods=min_periods).std(ddof=0)

    z = (series - roll_mean) / roll_std.replace(0.0, np.nan)
    return z.fillna(0.0)


def compute_daily_attention_scores(
    df: pd.DataFrame,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
    window: int = 30,
    min_periods: int = 5,
    spike_threshold: float = 3.0,
    causal: bool = True,
) -> pd.DataFrame:
    """Compute ticker-normalized daily attention scores A(t) and spike flags.

    A(t) = w1 * z(mentions) + w2 * z(unique_authors) + w3 * z(engagement)
    """
    if df.empty:
        out = df.copy()
        for col in ("z_mentions", "z_unique_authors", "z_engagement", "attention_score"):
            out[col] = pd.Series(dtype="float64")
        out["is_spike"] = pd.Series(dtype="bool")
        return out

    w1, w2, w3 = weights
    if not np.isclose(w1 + w2 + w3, 1.0, atol=1e-6):
        raise ValueError(f"Attention weights must sum to 1.0, got {weights}")

    date_col = "trade_date" if "trade_date" in df.columns else "window_start"
    out = df.sort_values(["ticker", date_col]).copy()

    for metric in ("mentions", "unique_authors", "engagement"):
        out[f"z_{metric}"] = out.groupby("ticker", group_keys=False)[metric].apply(
            lambda s: compute_rolling_zscore(
                s.astype(float),
                window=window,
                min_periods=min_periods,
                causal=causal,
            )
        )

    out["attention_score"] = (
        w1 * out["z_mentions"]
        + w2 * out["z_unique_authors"]
        + w3 * out["z_engagement"]
    )
    out["is_spike"] = out["attention_score"] > spike_threshold
    return out


def sensitivity_check(
    df: pd.DataFrame,
    weight_grid: Iterable[tuple[float, float, float]] | None = None,
    spike_threshold: float = 3.0,
    **kwargs: int | bool,
) -> pd.DataFrame:
    """Compare attention score rankings and spike sets across alternative weight vectors."""
    grid = list(
        weight_grid
        or [
            (0.4, 0.4, 0.2),
            (0.5, 0.3, 0.2),
            (0.3, 0.5, 0.2),
            (0.34, 0.33, 0.33),
        ]
    )
    base_df = compute_daily_attention_scores(
        df, weights=grid[0], spike_threshold=spike_threshold, **kwargs
    )
    base_scores = base_df["attention_score"].to_numpy()
    base_spikes = set(base_df.index[base_df["is_spike"]])

    rows: list[dict[str, object]] = []
    for weights in grid:
        cand = compute_daily_attention_scores(
            df, weights=weights, spike_threshold=spike_threshold, **kwargs
        )
        cand_spikes = set(cand.index[cand["is_spike"]])
        union = base_spikes | cand_spikes
        jaccard = len(base_spikes & cand_spikes) / len(union) if union else 1.0
        rho, _ = spearmanr(base_scores, cand["attention_score"].to_numpy())
        rows.append(
            {
                "weights": str(weights),
                "n_spikes": len(cand_spikes),
                "spearman_vs_base": float(0.0 if np.isnan(rho) else rho),
                "spike_jaccard_vs_base": float(jaccard),
            }
        )
    return pd.DataFrame(rows)
