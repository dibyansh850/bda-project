"""Event study comparing volatility and sentiment around attention spikes vs matched controls."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind


def select_spike_events(
    panel: pd.DataFrame,
    threshold: float = 3.0,
    cooldown_days: int = 3,
) -> pd.DataFrame:
    """Identify distinct attention spike onset dates per ticker with cooldown deduplication."""
    ordered = panel.sort_values(["ticker", "trade_date"]).copy()
    ordered["trade_date_dt"] = pd.to_datetime(ordered["trade_date"])

    events: list[dict[str, object]] = []
    for ticker, grp in ordered.groupby("ticker"):
        last_event_dt: pd.Timestamp | None = None
        for row in grp.itertuples(index=False):
            if float(row.attention_score) <= threshold:
                continue
            if last_event_dt is not None and (row.trade_date_dt - last_event_dt).days <= cooldown_days:
                continue
            last_event_dt = row.trade_date_dt
            events.append(
                {
                    "ticker": ticker,
                    "event_date": row.trade_date,
                    "event_attention": float(row.attention_score),
                }
            )
    return pd.DataFrame(events)


def run_event_study(
    panel: pd.DataFrame,
    window: int = 5,
    spike_threshold: float = 3.0,
    cooldown_days: int = 3,
) -> dict[str, object]:
    """Compute average metrics in [-window, +window] around spikes vs non-spike control days."""
    events = select_spike_events(
        panel, threshold=spike_threshold, cooldown_days=cooldown_days
    )
    if events.empty:
        return {
            "n_events": 0,
            "events": events,
            "event_profile": pd.DataFrame(),
            "spike_vs_control": pd.DataFrame(),
        }

    ordered = panel.sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    event_windows: list[pd.DataFrame] = []
    in_window_mask = np.zeros(len(ordered), dtype=bool)

    for ticker, t_events in events.groupby("ticker"):
        t_df = ordered[ordered["ticker"] == ticker].reset_index()
        date_to_pos = {d: i for i, d in enumerate(t_df["trade_date"])}
        for ev_date in t_events["event_date"]:
            pos = date_to_pos.get(ev_date)
            if pos is None:
                continue
            lo = max(0, pos - window)
            hi = min(len(t_df) - 1, pos + window)
            slice_df = t_df.iloc[lo : hi + 1].copy()
            slice_df["rel_day"] = np.arange(lo - pos, hi - pos + 1)
            in_window_mask[slice_df["index"].to_numpy()] = True
            event_windows.append(slice_df)

    if not event_windows:
        return {
            "n_events": 0,
            "events": events,
            "event_profile": pd.DataFrame(),
            "spike_vs_control": pd.DataFrame(),
        }

    all_win = pd.concat(event_windows, ignore_index=True)
    metrics = ["attention_score", "avg_sentiment", "parkinson_vol", "idio_vol", "abnormal_volume"]
    available_metrics = [m for m in metrics if m in all_win.columns]

    profile = (
        all_win.groupby("rel_day")[available_metrics]
        .agg(["count", "mean", "median"])
        .reset_index()
    )
    profile.columns = [
        "_".join(col).strip("_") for col in profile.columns.to_flat_index()
    ]

    # Compare event-day & post-spike [0, +1] against same-ticker non-window control days
    spike_tickers = set(events["ticker"])
    control_df = ordered[
        (~in_window_mask) & (ordered["ticker"].isin(spike_tickers))
    ]
    event_peak_df = all_win[all_win["rel_day"].isin([0, 1])]

    comp_rows: list[dict[str, object]] = []
    for metric in available_metrics:
        s_vals = event_peak_df[metric].dropna()
        c_vals = control_df[metric].dropna()
        if len(s_vals) < 2 or len(c_vals) < 2:
            continue
        t_stat, t_p = ttest_ind(s_vals, c_vals, equal_var=False)
        u_stat, u_p = mannwhitneyu(s_vals, c_vals, alternative="two-sided")
        comp_rows.append(
            {
                "metric": metric,
                "event_0_1_mean": float(s_vals.mean()),
                "control_mean": float(c_vals.mean()),
                "diff_mean": float(s_vals.mean() - c_vals.mean()),
                "welch_t_p": float(t_p),
                "mannwhitney_p": float(u_p),
                "n_event_days": len(s_vals),
                "n_control_days": len(c_vals),
            }
        )

    return {
        "n_events": len(events),
        "events": events,
        "event_profile": profile,
        "spike_vs_control": pd.DataFrame(comp_rows),
    }
