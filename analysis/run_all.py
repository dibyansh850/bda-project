"""End-to-end statistical analysis runner over Gold daily attention & market features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.correlations import (
    compute_correlation_table,
    compute_ticker_correlations,
    run_panel_fe_regression,
)
from analysis.data_loader import build_daily_panel, load_gold_from_postgres
from analysis.event_study import run_event_study
from analysis.low_volume_high_buzz import find_high_buzz_low_volume
from analysis.lead_lag import compute_lagged_cross_correlation, run_bidirectional_granger
from features.attention_score import sensitivity_check

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "processed"


def run_analysis_suite(output_dir: Path = DEFAULT_OUT_DIR) -> dict[str, object]:
    """Load Gold tables from Postgres, execute all statistical tests, and save artifacts."""
    att_df, mkt_df = load_gold_from_postgres()
    panel = build_daily_panel(att_df, mkt_df)

    corr_table = compute_correlation_table(panel)
    ticker_corrs = compute_ticker_correlations(panel)
    panel_ols = run_panel_fe_regression(panel, target_col="parkinson_vol")
    cross_corr = compute_lagged_cross_correlation(panel, max_lag=5)
    granger = run_bidirectional_granger(panel, max_lag=3)
    event_res = run_event_study(panel, window=5, spike_threshold=3.0)
    high_buzz_low_vol = find_high_buzz_low_volume(panel)
    weight_sens = sensitivity_check(att_df)

    output_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output_dir / "daily_panel.csv", index=False)
    corr_table.to_csv(output_dir / "correlations.csv", index=False)
    ticker_corrs.to_csv(output_dir / "ticker_correlations.csv", index=False)
    cross_corr.to_csv(output_dir / "lead_lag_cross_corr.csv", index=False)
    granger.to_csv(output_dir / "granger_causality.csv", index=False)
    weight_sens.to_csv(output_dir / "attention_sensitivity.csv", index=False)
    high_buzz_low_vol.to_csv(output_dir / "high_buzz_low_volume.csv", index=False)

    if not event_res["event_profile"].empty:
        event_res["event_profile"].to_csv(output_dir / "event_study_profile.csv", index=False)
    if not event_res["spike_vs_control"].empty:
        event_res["spike_vs_control"].to_csv(output_dir / "event_study_comparison.csv", index=False)

    summary = {
        "panel_rows": len(panel),
        "tickers": sorted(panel["ticker"].unique().tolist()) if not panel.empty else [],
        "n_spike_events": event_res["n_events"],
        "n_high_buzz_low_volume": len(high_buzz_low_vol),
        "panel_fe_ols_parkinson": panel_ols,
    }
    with (output_dir / "analysis_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print("=== RETAIL ATTENTION & VOLATILITY — CORE FINDINGS ===")
    print(f"Panel rows: {summary['panel_rows']} | Tickers: {', '.join(summary['tickers'])}")
    print(f"Attention spike events (A > 3.0): {summary['n_spike_events']}")
    print(f"High-buzz / low-volume days: {summary['n_high_buzz_low_volume']}")
    print("\n--- Pooled Correlations ---")
    print(corr_table.to_string(index=False))
    print("\n--- Panel FE Regression (parkinson_vol ~ A_{t-1} + sentiment + log_dollar_vol + FE) ---")
    print(json.dumps(panel_ols, indent=2))
    print("\n--- Lagged Cross-Correlation (-5 to +5 days) ---")
    print(cross_corr.to_string(index=False))
    print("\n--- Bidirectional Granger Predictive Precedence ---")
    print(granger.to_string(index=False))
    if not event_res["spike_vs_control"].empty:
        print("\n--- Event Study: Spike [0,+1] vs Non-Spike Controls ---")
        print(event_res["spike_vs_control"].to_string(index=False))
    print("\n--- Attention Weight Sensitivity ---")
    print(weight_sens.to_string(index=False))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily statistical analysis suite")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    run_analysis_suite(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
