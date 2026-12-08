"""Correlation analysis and fixed-effects panel OLS regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr

DEFAULT_VOL_COLS = ("parkinson_vol", "realized_vol", "idio_vol", "abnormal_volume")
DEFAULT_ATT_COLS = ("attention_score", "avg_sentiment", "sentiment_disp")


def compute_correlation_table(
    panel: pd.DataFrame,
    att_cols: tuple[str, ...] = DEFAULT_ATT_COLS,
    vol_cols: tuple[str, ...] = DEFAULT_VOL_COLS,
) -> pd.DataFrame:
    """Compute Pearson and Spearman correlations across attention and market metrics."""
    rows: list[dict[str, object]] = []
    for a_col in att_cols:
        for v_col in vol_cols:
            if a_col not in panel.columns or v_col not in panel.columns:
                continue
            sub = panel[[a_col, v_col]].dropna()
            if len(sub) < 5 or sub[a_col].nunique() < 2 or sub[v_col].nunique() < 2:
                continue
            p_r, p_p = pearsonr(sub[a_col], sub[v_col])
            s_r, s_p = spearmanr(sub[a_col], sub[v_col])
            rows.append(
                {
                    "attention_metric": a_col,
                    "market_metric": v_col,
                    "n": len(sub),
                    "pearson_r": float(p_r),
                    "pearson_p": float(p_p),
                    "spearman_rho": float(s_r),
                    "spearman_p": float(s_p),
                }
            )
    return pd.DataFrame(rows)


def compute_ticker_correlations(
    panel: pd.DataFrame,
    att_col: str = "attention_score",
    vol_col: str = "parkinson_vol",
) -> pd.DataFrame:
    """Compute per-ticker Spearman & Pearson association between attention and volatility."""
    rows: list[dict[str, object]] = []
    for ticker, grp in panel.groupby("ticker"):
        sub = grp[[att_col, vol_col]].dropna()
        if len(sub) < 8 or sub[att_col].nunique() < 2 or sub[vol_col].nunique() < 2:
            continue
        p_r, p_p = pearsonr(sub[att_col], sub[vol_col])
        s_r, s_p = spearmanr(sub[att_col], sub[vol_col])
        rows.append(
            {
                "ticker": ticker,
                "n": len(sub),
                "pearson_r": float(p_r),
                "pearson_p": float(p_p),
                "spearman_rho": float(s_r),
                "spearman_p": float(s_p),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("spearman_rho", ascending=False).reset_index(drop=True)
    return out


def run_panel_fe_regression(
    panel: pd.DataFrame,
    target_col: str = "parkinson_vol",
) -> dict[str, object]:
    """Fit pooled OLS with ticker fixed effects: vol_t ~ A_{t-1} + sentiment_t + log_dollar_vol_t + FE."""
    req = [target_col, "attention_lag1", "avg_sentiment", "log_dollar_vol", "ticker"]
    sub = panel[req].dropna().copy()
    if len(sub) < 15:
        return {"n_obs": len(sub), "error": "Insufficient observations for panel regression"}

    dummies = pd.get_dummies(sub["ticker"], prefix="fe", drop_first=True, dtype=float)
    X = pd.concat(
        [
            sub[["attention_lag1", "avg_sentiment", "log_dollar_vol"]].astype(float),
            dummies,
        ],
        axis=1,
    )
    X = sm.add_constant(X, has_constant="add")
    y = sub[target_col].astype(float)

    model = sm.OLS(y, X).fit(cov_type="HC1")
    return {
        "target": target_col,
        "n_obs": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "coef_attention_lag1": float(model.params.get("attention_lag1", np.nan)),
        "pval_attention_lag1": float(model.pvalues.get("attention_lag1", np.nan)),
        "coef_avg_sentiment": float(model.params.get("avg_sentiment", np.nan)),
        "pval_avg_sentiment": float(model.pvalues.get("avg_sentiment", np.nan)),
        "coef_log_dollar_vol": float(model.params.get("log_dollar_vol", np.nan)),
        "pval_log_dollar_vol": float(model.pvalues.get("log_dollar_vol", np.nan)),
    }
