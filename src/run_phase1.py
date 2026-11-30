"""End-to-end runner and historical query CLI for MHD-TR Phase 1 (Data & Holding Reconstruction)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from collectors.nokia_collector import collect_phase1_raw_data
from holdings.baseline import BaselineHoldingEngine, HoldingSnapshot, run_sensitivity_ensemble
from preprocessing.cleaner import run_phase1_preprocessing
from visualization.phase1_plots import generate_plotly_dashboard_html, generate_static_output1_figures


def format_snapshot_report(snap: HoldingSnapshot) -> str:
    """Format a human-readable structured report for a single historical date query."""
    age_lines = "\n".join(
        f"    - {b['label']:<16}: {b['known_weight']*100:6.2f}% of known ({b['shares']/1e6:8.2f}M shares)"
        for b in snap.age_bucket_summary
    )
    return (
        f"========================================================================\n"
        f" MHD-TR Phase 1 — Output 1: Market Holding State ({snap.trade_date})\n"
        f"========================================================================\n"
        f"  Venue / Currency    : {snap.venue} / {snap.currency} (Close UTC: {snap.close_time_utc})\n"
        f"  Market Coverage     : {snap.coverage_mode}\n"
        f"  Model Assumptions   : alpha={snap.alpha:.2f}, D_t={snap.price_distribution}, share_policy={snap.share_change_policy}\n"
        f"  Data Reliability    : reliable={snap.is_reliable}, warmup_complete={snap.warmup_complete}\n"
        f"------------------------------------------------------------------------\n"
        f"  [OBSERVED MARKET DATA]\n"
        f"    Close Price       : €{snap.close_price_eur:.4f}\n"
        f"    Daily Volume      : {snap.daily_volume_shares:,.0f} shares (tau={snap.observed_turnover_tau*100:.3f}%)\n"
        f"    Effective Float   : {snap.effective_float_shares:,.0f} shares\n"
        f"    Float Market Cap  : €{snap.market_cap_eur/1e9:.3f}B\n"
        f"------------------------------------------------------------------------\n"
        f"  [ESTIMATED HOLDING STATE — KNOWN INVENTORY ONLY]\n"
        f"    Known Inventory   : {snap.known_shares:,.0f} shares ({(1.0 - snap.unknown_ratio)*100:.2f}%)\n"
        f"    Unknown Inventory : {snap.unknown_shares:,.0f} shares ({snap.unknown_ratio*100:.2f}%)\n"
        f"    Mean Holding Cost : €{snap.mean_cost_eur:.4f}\n"
        f"    Median Cost (P50) : €{snap.cost_p50_eur:.4f} | Peak Density Cost: €{snap.peak_cost_eur:.2f}\n"
        f"    90% Cost Interval : [€{snap.cost_p05_eur:.4f}, €{snap.cost_p95_eur:.4f}] (Span: €{snap.cost_span_90_eur:.4f})\n"
        f"    Cost Std Dev      : €{snap.cost_std_eur:.4f} | Concentration (Span/Mean): {snap.cost_concentration_90:.3f}\n"
        f"    Profit Shares     : {snap.profit_share_ratio_known*100:.2f}% | Loss Shares: {snap.loss_share_ratio_known*100:.2f}%\n"
        f"    Known Total Cost  : €{snap.known_total_cost_eur/1e9:.3f}B (vs Known Mkt Val €{snap.known_market_value_eur/1e9:.3f}B)\n"
        f"    Known Net P&L     : €{snap.known_unrealized_pnl_eur/1e9:+.3f}B\n"
        f"    Holding Age       : Mean {snap.mean_age_days:.1f}d | Median {snap.median_age_days:.0f}d\n"
        f"  [HOLDING AGE STRUCTURE (KNOWN SHARES)]\n"
        f"{age_lines}\n"
        f"========================================================================"
    )


def execute_phase1_pipeline(
    project_root: Path,
    query_date: str | None = None,
) -> dict[str, Any]:
    """Run complete Phase 1 data collection, preprocessing, holding reconstruction, sensitivity, and plots."""
    cfg_path = project_root / "config" / "defaults.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    raw_manifest = collect_phase1_raw_data(
        project_root=project_root,
        start_date=str(config["data"]["start_date"]),
        allow_overwrite=False,
    )
    cleaned_df, clean_summary = run_phase1_preprocessing(project_root=project_root, config=config)

    h_cfg = config["holdings"]
    c_cfg = h_cfg["cost_grid"]
    a_cfg = h_cfg["age_grid"]
    t_cfg = h_cfg["turnover"]
    w_cfg = h_cfg["warmup"]
    s_cfg = h_cfg["sensitivity"]

    ensemble, envelope_df = run_sensitivity_ensemble(
        df=cleaned_df,
        alphas=[float(x) for x in s_cfg["alphas"]],
        price_distributions=[str(x) for x in s_cfg["price_distributions"]],
        cost_min=float(c_cfg["min_eur"]),
        cost_max=float(c_cfg["max_eur"]),
        cost_step=float(c_cfg["step_eur"]),
        max_age_days=int(a_cfg["max_age_days"]),
        warmup_threshold=float(w_cfg["unknown_inventory_threshold"]),
        age_summary_buckets=a_cfg["summary_buckets"],
    )

    base_key = (float(t_cfg["baseline_alpha"]), str(t_cfg["baseline_price_distribution"]))
    baseline_res = ensemble[base_key]

    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_parquet = results_dir / "phase1_daily_holding_metrics.parquet"
    envelope_parquet = results_dir / "phase1_sensitivity_envelope.parquet"
    baseline_res.metrics_df.to_parquet(metrics_parquet, index=False)
    envelope_df.to_parquet(envelope_parquet, index=False)

    fig_paths = generate_static_output1_figures(
        baseline_res=baseline_res,
        ensemble=ensemble,
        envelope_df=envelope_df,
        out_dir=results_dir,
        snapshot_date=query_date,
    )
    html_path = generate_plotly_dashboard_html(
        baseline_res=baseline_res,
        envelope_df=envelope_df,
        out_html_path=project_root / "dashboard" / "output1_market_holding_state.html",
        snapshot_date=query_date,
    )

    snap = baseline_res.query_state(query_date, allow_previous_trading_day=True)
    warmup_rows = baseline_res.metrics_df[baseline_res.metrics_df["warmup_complete"]]
    first_warmup_date = str(warmup_rows["trade_date"].iloc[0]) if not warmup_rows.empty else None

    run_log = {
        "model_name": config["model"]["name"],
        "model_version": config["model"]["version"],
        "random_seed": int(config["model"]["random_seed"]),
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "raw_data_sha256": {
            "market_ohlcv": raw_manifest["datasets"]["market_ohlcv"]["sha256"],
            "share_structure": raw_manifest["datasets"]["share_structure"]["sha256"],
        },
        "cleaning_summary": clean_summary,
        "reconstruction_summary": {
            "total_trading_days": int(len(baseline_res.metrics_df)),
            "date_range": [
                str(baseline_res.metrics_df["trade_date"].iloc[0]),
                str(baseline_res.metrics_df["trade_date"].iloc[-1]),
            ],
            "first_warmup_complete_date_lt_5pct": first_warmup_date,
            "max_conservation_rel_error": float(baseline_res.metrics_df["conservation_rel_error"].max()),
            "sensitivity_models_count": len(ensemble),
        },
        "queried_snapshot": {
            "trade_date": snap.trade_date,
            "close_price_eur": snap.close_price_eur,
            "mean_cost_eur": snap.mean_cost_eur,
            "profit_share_ratio_known": snap.profit_share_ratio_known,
            "cost_p05_eur": snap.cost_p05_eur,
            "cost_p95_eur": snap.cost_p95_eur,
            "market_cap_eur": snap.market_cap_eur,
            "known_total_cost_eur": snap.known_total_cost_eur,
            "unknown_ratio": snap.unknown_ratio,
            "mean_age_days": snap.mean_age_days,
            "median_age_days": snap.median_age_days,
        },
        "artifacts": {
            "metrics_parquet": str(metrics_parquet),
            "sensitivity_envelope_parquet": str(envelope_parquet),
            "overview_png": fig_paths["overview_png"],
            "sensitivity_png": fig_paths["sensitivity_png"],
            "joint_2d_png": fig_paths["joint_2d_png"],
            "dashboard_html": html_path,
        },
    }
    (results_dir / "phase1_run_metadata.json").write_text(json.dumps(run_log, indent=2), encoding="utf-8")

    return {
        "baseline_result": baseline_res,
        "ensemble": ensemble,
        "envelope_df": envelope_df,
        "snapshot": snap,
        "run_log": run_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MHD-TR Phase 1 Holding Reconstruction & Query State.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to mhd_tr repository root.",
    )
    parser.add_argument(
        "--query-date",
        type=str,
        default=None,
        help="Optional historical date (YYYY-MM-DD) to inspect Output 1 state.",
    )
    args = parser.parse_args()

    out = execute_phase1_pipeline(project_root=args.project_root, query_date=args.query_date)
    print(format_snapshot_report(out["snapshot"]))
    print(f"\nSaved Phase 1 outputs to: {args.project_root / 'results'}")


if __name__ == "__main__":
    main()
