"""Lagged cross-correlation (-5..+5 days) and bidirectional Granger predictive tests."""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests


def compute_lagged_cross_correlation(
    panel: pd.DataFrame,
    att_col: str = "attention_score",
    vol_col: str = "parkinson_vol",
    max_lag: int = 5,
) -> pd.DataFrame:
    """Compute pooled cross-correlation corr(A_{t+k}, vol_t) for k in [-max_lag, +max_lag].

    Negative k (e.g. k = -1) tests whether yesterday's attention is associated with today's vol.
    Positive k (e.g. k = +1) tests whether today's vol is associated with tomorrow's attention.
    """
    rows: list[dict[str, object]] = []
    ordered = panel.sort_values(["ticker", "trade_date"]).copy()

    for lag in range(-max_lag, max_lag + 1):
        # shift(-lag): if lag = -1, shift(+1) aligns A_{t-1} with vol_t
        shifted = ordered.groupby("ticker")[att_col].shift(-lag)
        pair = pd.DataFrame({"att": shifted, "vol": ordered[vol_col]}).dropna()
        if len(pair) < 8 or pair["att"].nunique() < 2 or pair["vol"].nunique() < 2:
            corr = np.nan
        else:
            corr = float(pair["att"].corr(pair["vol"]))

        direction = (
            "attention_precedes_vol"
            if lag < 0
            else ("contemporaneous" if lag == 0 else "vol_precedes_attention")
        )
        rows.append(
            {
                "lag_days": lag,
                "direction": direction,
                "n_obs": len(pair),
                "correlation": corr,
            }
        )
    return pd.DataFrame(rows)


def _single_granger_min_p(
    df_two_cols: pd.DataFrame,
    max_lag: int,
) -> tuple[int | None, float | None]:
    """Run Granger test on [target, predictor] and return (best_lag, min_p_value)."""
    if len(df_two_cols) <= max_lag * 3 + 2:
        return None, None
    if df_two_cols.iloc[:, 0].nunique() < 2 or df_two_cols.iloc[:, 1].nunique() < 2:
        return None, None
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        res = grangercausalitytests(df_two_cols, maxlag=max_lag)

    best_lag: int | None = None
    best_p: float | None = None
    for lag, out in res.items():
        p_val = float(out[0]["ssr_ftest"][1])
        if best_p is None or p_val < best_p:
            best_p = p_val
            best_lag = int(lag)
    return best_lag, best_p


def run_bidirectional_granger(
    panel: pd.DataFrame,
    att_col: str = "attention_score",
    vol_col: str = "parkinson_vol",
    max_lag: int = 3,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Test predictive precedence in both directions (A -> vol and vol -> A) per ticker."""
    rows: list[dict[str, object]] = []
    for ticker, grp in panel.sort_values("trade_date").groupby("ticker"):
        sub = grp[[vol_col, att_col]].dropna()
        effective_lag = min(max_lag, max(1, (len(sub) - 5) // 4))
        if len(sub) < 12:
            continue

        lag_a2v, p_a2v = _single_granger_min_p(sub[[vol_col, att_col]], effective_lag)
        lag_v2a, p_v2a = _single_granger_min_p(sub[[att_col, vol_col]], effective_lag)
        rows.append(
            {
                "ticker": ticker,
                "n_obs": len(sub),
                "max_lag_tested": effective_lag,
                "att_precedes_vol_best_lag": lag_a2v,
                "att_precedes_vol_min_p": p_a2v,
                "att_precedes_vol_sig": bool(p_a2v is not None and p_a2v < alpha),
                "vol_precedes_att_best_lag": lag_v2a,
                "vol_precedes_att_min_p": p_v2a,
                "vol_precedes_att_sig": bool(p_v2a is not None and p_v2a < alpha),
            }
        )
    return pd.DataFrame(rows)
