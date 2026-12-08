"""Daily equity volatility, abnormal volume, and idiosyncratic volatility features."""

from __future__ import annotations

import numpy as np
import pandas as pd

_PARKINSON_DENOM = 4.0 * np.log(2.0)
_GK_COEFF = 2.0 * np.log(2.0) - 1.0


def compute_parkinson_vol(high: pd.Series, low: pd.Series) -> pd.Series:
    """Daily Parkinson range-based volatility estimator from High/Low prices."""
    valid = (high > 0) & (low > 0) & (high >= low)
    log_hl = np.where(valid, np.log(high / low), np.nan)
    return pd.Series(np.sqrt((log_hl ** 2) / _PARKINSON_DENOM), index=high.index)


def compute_garman_klass_vol(
    open_p: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """Daily Garman-Klass OHLC volatility estimator."""
    valid = (open_p > 0) & (high > 0) & (low > 0) & (close > 0) & (high >= low)
    log_hl = np.where(valid, np.log(high / low), np.nan)
    log_co = np.where(valid, np.log(close / open_p), np.nan)
    var = np.maximum(0.0, 0.5 * (log_hl ** 2) - _GK_COEFF * (log_co ** 2))
    return pd.Series(np.sqrt(var), index=close.index)


def _compute_rolling_idio_residuals(
    stock_ret: pd.Series,
    bench_ret: pd.Series,
    window: int = 20,
    min_periods: int = 5,
) -> pd.Series:
    """Compute causal market-model residuals (r_i,t - alpha_t - beta_t * r_m,t)."""
    residuals = np.full(len(stock_ret), np.nan, dtype="float64")
    r_i = stock_ret.to_numpy(dtype="float64")
    r_m = bench_ret.to_numpy(dtype="float64")

    for idx in range(len(r_i)):
        if np.isnan(r_i[idx]) or np.isnan(r_m[idx]):
            continue
        start = max(0, idx - window)
        hist_i = r_i[start:idx]
        hist_m = r_m[start:idx]
        mask = (~np.isnan(hist_i)) & (~np.isnan(hist_m))
        if mask.sum() < min_periods:
            # Before enough history accumulates, use simple market-adjusted return
            residuals[idx] = r_i[idx] - r_m[idx]
            continue
        x = hist_m[mask]
        y = hist_i[mask]
        var_x = np.var(x)
        beta = float(np.cov(x, y, ddof=0)[0, 1] / var_x) if var_x > 1e-12 else 0.0
        alpha = float(np.mean(y) - beta * np.mean(x))
        residuals[idx] = r_i[idx] - (alpha + beta * r_m[idx])

    return pd.Series(residuals, index=stock_ret.index)


def compute_market_features(
    df: pd.DataFrame,
    benchmark_ticker: str = "SPY",
    vol_window: int = 5,
    abn_vol_window: int = 20,
    mkt_model_window: int = 20,
    min_periods: int = 5,
) -> pd.DataFrame:
    """Compute daily returns, realized/Parkinson/Garman-Klass/idiosyncratic vol, and abnormal volume."""
    if df.empty:
        return df.copy()

    date_col = "ts_date" if "ts_date" in df.columns else "trade_date"
    out = df.sort_values(["ticker", date_col]).copy()

    # Standardize OHLC column names if prefixed with _price or bare
    open_col = "open_price" if "open_price" in out.columns else "open"
    high_col = "high_price" if "high_price" in out.columns else "high"
    low_col = "low_price" if "low_price" in out.columns else "low"
    close_col = "close_price" if "close_price" in out.columns else "close"

    out["daily_return"] = out.groupby("ticker")[close_col].pct_change()
    out["log_return"] = out.groupby("ticker")[close_col].transform(
        lambda s: np.log(s / s.shift(1))
    )
    out["realized_vol"] = out.groupby("ticker")["daily_return"].transform(
        lambda s: s.rolling(window=vol_window, min_periods=min(3, vol_window)).std()
    )
    out["parkinson_vol"] = compute_parkinson_vol(out[high_col], out[low_col])
    out["garman_klass_vol"] = compute_garman_klass_vol(
        out[open_col], out[high_col], out[low_col], out[close_col]
    )

    def _abn_vol(vol: pd.Series) -> pd.Series:
        avg_vol = vol.shift(1).rolling(window=abn_vol_window, min_periods=min_periods).mean()
        return vol / avg_vol.replace(0.0, np.nan)

    out["abnormal_volume"] = out.groupby("ticker")["volume"].transform(_abn_vol)

    # Merge benchmark daily returns for idiosyncratic volatility
    bench = (
        out.loc[out["ticker"] == benchmark_ticker, [date_col, "daily_return"]]
        .drop_duplicates(subset=[date_col])
        .rename(columns={"daily_return": "_bench_return"})
    )
    out = out.merge(bench, on=date_col, how="left")

    idio_returns = pd.Series(np.nan, index=out.index, dtype="float64")
    for ticker, grp in out.groupby("ticker"):
        if ticker == benchmark_ticker:
            idio_returns.loc[grp.index] = 0.0
        else:
            idio_returns.loc[grp.index] = _compute_rolling_idio_residuals(
                grp["daily_return"],
                grp["_bench_return"],
                window=mkt_model_window,
                min_periods=min_periods,
            )

    out["idio_return"] = idio_returns
    out["abs_idio_return"] = out["idio_return"].abs()
    out["idio_vol"] = out.groupby("ticker")["idio_return"].transform(
        lambda s: s.rolling(window=vol_window, min_periods=min(3, vol_window)).std()
    )
    out.loc[out["ticker"] == benchmark_ticker, "idio_vol"] = 0.0

    return out.drop(columns=["_bench_return"])
