"""End-to-end runner and CLI for MHD-TR Phase 2 (Thermal Risk, Quantile Cone & Purged Walk-Forward)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from thermodynamics.phase2_features import build_phase2_feature_table
from validation.phase2_walkforward import Phase2WalkForwardResult, run_phase2_purged_walkforward
from visualization.phase2_plots import generate_static_output2_figures


def format_phase2_report(wf_res: Phase2WalkForwardResult, query_date: str | None = None) -> str:
    """Format a structured Output 2 + Falsification report."""
    pdf = wf_res.predictions_df
    oos = pdf[pdf["is_oos"]]
    if query_date is None:
        row = oos.iloc[-1]
    else:
        sub = pdf[pdf["trade_date"] <= query_date]
        if sub.empty:
            raise KeyError(f"No Phase 2 record found on or before {query_date}.")
        row = sub.iloc[-1]

    sm = wf_res.summary_metrics
    m_all = sm["all_regimes_oos"]
    m_bull = sm["profitable_regime_oos_gt50pct_profit"]
    q_mhd = sm["quantile_cone_oos"]["mhd_tr_2d_full"]
    bt_all = sm["block_bootstrap_tests"]["all_oos_mhd2d_vs_baseline1"]
    bt_bull = sm["block_bootstrap_tests"]["profitable_regime_mhd2d_vs_baseline1"]

    return (
        f"================================================================================\n"
        f" MHD-TR Phase 2 — Output 2: Thermal Risk & 20d Price Cone ({row['trade_date']})\n"
        f"================================================================================\n"
        f"  [OBSERVED & RECONSTRUCTED STATE]\n"
        f"    Close Price       : €{row['close_raw']:.4f} | Mean Cost: €{row['mean_cost_eur']:.4f} "
        f"({row['price_to_mean_cost']*100:+.1f}%)\n"
        f"    Profit Shares     : {row['profit_ratio']*100:.1f}% | <=60d Profit Crowding: "
        f"{row['short_60d_profit_crowding']*100:.2f}%\n"
        f"    Downside 10% Sup  : {row['support_cushion_10pct']*100:.2f}% | Overhead 10% Young: "
        f"{row['overhead_young_supply_10pct']*100:.2f}%\n"
        f"    Market Temp Pct   : {row['thermal_temp_pct']:.1f}th pct (Z={row['thermal_z']:+.2f}, "
        f"Parkinson20d={row['parkinson_vol_20d']*100:.1f}%)\n"
        f"--------------------------------------------------------------------------------\n"
        f"  [CALIBRATED 20-TRADING-DAY RISK & PROBABILISTIC PRICE CONE]\n"
        f"    Total P(DD>=10%)  : {row['prob_mhd_tr_2d_full']*100:.2f}% "
        f"(Baseline 1 Vol+Illiq: {row['prob_baseline_1_vol_illiq']*100:.2f}%)\n"
        f"    Sub-Channel Alert : Overheating {row['overheat_sub_prob']*100:.2f}% | "
        f"Bear Fragility {row['fragility_sub_prob']*100:.2f}%\n"
        f"    Log-Odds Drivers  : 2D-Overheat {row['logit_overheat_2d']:+.3f} | "
        f"Bear-Frag {row['logit_bear_fragility']:+.3f} | "
        f"Temp/Vol {row['logit_temperature_vol']:+.3f} | Illiq {row['logit_illiquidity']:+.3f}\n"
        f"    20d Return Cone   : P10 {row['q10_ret_20d']*100:+.2f}% | "
        f"P50 {row['q50_ret_20d']*100:+.2f}% | P90 {row['q90_ret_20d']*100:+.2f}%\n"
        f"    20d Price Cone    : P10 €{row['q10_price_20d_eur']:.3f} | "
        f"P50 €{row['q50_price_20d_eur']:.3f} | P90 €{row['q90_price_20d_eur']:.3f}\n"
        f"--------------------------------------------------------------------------------\n"
        f"  [PURGED WALK-FORWARD FALSIFICATION SUMMARY ({sm['oos_date_range'][0]} – {sm['oos_date_range'][1]})]\n"
        f"    Purge Gap         : {sm['purge_gap_days']} trading days (strictly zero overlap leakage)\n"
        f"    All-OOS ROC-AUC   : Base0={m_all['baseline_0_momentum']['roc_auc']:.3f} | "
        f"Base1={m_all['baseline_1_vol_illiq']['roc_auc']:.3f} | "
        f"MHD-1D={m_all['mhd_tr_1d_holdings']['roc_auc']:.3f} | "
        f"MHD-2D={m_all['mhd_tr_2d_full']['roc_auc']:.3f}\n"
        f"    Bull-OOS ROC-AUC  : Base0={m_bull['baseline_0_momentum']['roc_auc']:.3f} | "
        f"Base1={m_bull['baseline_1_vol_illiq']['roc_auc']:.3f} | "
        f"MHD-1D={m_bull['mhd_tr_1d_holdings']['roc_auc']:.3f} | "
        f"MHD-2D={m_bull['mhd_tr_2d_full']['roc_auc']:.3f}\n"
        f"    Top-20% Risk Lift : All-OOS {m_all['mhd_tr_2d_full']['top20_lift']:.2f}x "
        f"(vs Base1 {m_all['baseline_1_vol_illiq']['top20_lift']:.2f}x) | "
        f"Bull-OOS {m_bull['mhd_tr_2d_full']['top20_lift']:.2f}x "
        f"(vs Base1 {m_bull['baseline_1_vol_illiq']['top20_lift']:.2f}x)\n"
        f"    Block Bootstrap   : ΔAUC(All)={bt_all['auc_diff_obs']:+.3f} (p={bt_all['p_value_auc_one_sided']:.3f}) | "
        f"ΔAUC(Bull)={bt_bull['auc_diff_obs']:+.3f} (p={bt_bull['p_value_auc_one_sided']:.3f})\n"
        f"    80% Cone Coverage : {q_mhd['empirical_80pct_coverage']*100:.2f}% "
        f"(Target 80.0%, Empirical <P10 = {q_mhd['empirical_below_q10']*100:.2f}%)\n"
        f"================================================================================"
    )


def execute_phase2_pipeline(project_root: Path, query_date: str | None = None) -> dict[str, Any]:
    """Run full Phase 2 feature extraction, purged walk-forward, alpha-sensitivity propagation, and plots."""
    cfg = yaml.safe_load((project_root / "config" / "defaults.yaml").read_text(encoding="utf-8"))
    clean_parquet = project_root / "data" / "processed" / "nokia_he_daily_clean.parquet"
    if not clean_parquet.exists():
        raise FileNotFoundError(f"Processed Phase 1 Parquet not found at {clean_parquet}. Run run_phase1.py first.")

    cleaned_df = pd.read_parquet(clean_parquet)
    h_cfg = cfg["holdings"]
    p2_cfg = cfg["phase2"]
    wf_cfg = p2_cfg["walkforward"]

    horizon_days = int(p2_cfg["horizon_days"])
    dd_thresh = float(p2_cfg["drawdown_threshold"])
    quantiles = [float(q) for q in p2_cfg["quantiles"]]

    feat_base = build_phase2_feature_table(
        cleaned_df=cleaned_df,
        alpha=float(h_cfg["turnover"]["baseline_alpha"]),
        price_distribution=str(h_cfg["turnover"]["baseline_price_distribution"]),
        cost_min=float(h_cfg["cost_grid"]["min_eur"]),
        cost_max=float(h_cfg["cost_grid"]["max_eur"]),
        cost_step=float(h_cfg["cost_grid"]["step_eur"]),
        max_age_days=int(h_cfg["age_grid"]["max_age_days"]),
        warmup_threshold=float(h_cfg["warmup"]["unknown_inventory_threshold"]),
        horizon_days=horizon_days,
        drawdown_threshold=dd_thresh,
    )

    wf_base = run_phase2_purged_walkforward(
        feature_df=feat_base,
        oos_start_date=str(wf_cfg["oos_start_date"]),
        retrain_step_days=int(wf_cfg["retrain_step_days"]),
        purge_gap_days=int(wf_cfg["purge_gap_days"]),
        horizon_days=horizon_days,
        l2_grid=[float(x) for x in wf_cfg["l2_grid"]],
        quantiles=quantiles,
        quantile_l1_alpha=float(wf_cfg["quantile_l1_alpha"]),
        bootstrap_block_days=int(wf_cfg["bootstrap_block_days"]),
        bootstrap_samples=int(wf_cfg["bootstrap_samples"]),
        seed=int(cfg["model"]["random_seed"]),
    )

    # Propagate Phase 1 holding turnover parameter uncertainty alpha in {0.5, 1.0, 1.5} into Phase 2 risk bounds
    alpha_probs: dict[float, np.ndarray] = {1.0: wf_base.predictions_df["prob_mhd_tr_2d_full"].to_numpy()}
    alpha_aucs: dict[str, float] = {"alpha_1.0": wf_base.summary_metrics["all_regimes_oos"]["mhd_tr_2d_full"]["roc_auc"]}

    for a_sens in (0.5, 1.5):
        f_s = build_phase2_feature_table(
            cleaned_df=cleaned_df,
            alpha=a_sens,
            price_distribution="triangular",
            cost_min=float(h_cfg["cost_grid"]["min_eur"]),
            cost_max=float(h_cfg["cost_grid"]["max_eur"]),
            cost_step=float(h_cfg["cost_grid"]["step_eur"]),
            max_age_days=int(h_cfg["age_grid"]["max_age_days"]),
            warmup_threshold=float(h_cfg["warmup"]["unknown_inventory_threshold"]),
            horizon_days=horizon_days,
            drawdown_threshold=dd_thresh,
        )
        wf_s = run_phase2_purged_walkforward(
            feature_df=f_s,
            oos_start_date=str(wf_cfg["oos_start_date"]),
            retrain_step_days=int(wf_cfg["retrain_step_days"]),
            purge_gap_days=int(wf_cfg["purge_gap_days"]),
            horizon_days=horizon_days,
            l2_grid=[float(x) for x in wf_cfg["l2_grid"]],
            quantiles=quantiles,
            quantile_l1_alpha=float(wf_cfg["quantile_l1_alpha"]),
            bootstrap_block_days=int(wf_cfg["bootstrap_block_days"]),
            bootstrap_samples=200,
            seed=int(cfg["model"]["random_seed"]),
        )
        alpha_probs[a_sens] = wf_s.predictions_df["prob_mhd_tr_2d_full"].to_numpy()
        alpha_aucs[f"alpha_{a_sens:.1f}"] = wf_s.summary_metrics["all_regimes_oos"]["mhd_tr_2d_full"]["roc_auc"]

    prob_stack = np.column_stack(list(alpha_probs.values()))
    valid_row = ~np.isnan(prob_stack).all(axis=1)
    prob_min = np.full(len(prob_stack), np.nan, dtype=np.float64)
    prob_max = np.full(len(prob_stack), np.nan, dtype=np.float64)
    prob_min[valid_row] = np.nanmin(prob_stack[valid_row], axis=1)
    prob_max[valid_row] = np.nanmax(prob_stack[valid_row], axis=1)

    wf_base.predictions_df["prob_mhd_alpha_min"] = prob_min
    wf_base.predictions_df["prob_mhd_alpha_max"] = prob_max
    sens_df = pd.DataFrame(
        {
            "trade_date": wf_base.predictions_df["trade_date"],
            "prob_min": prob_min,
            "prob_max": prob_max,
        }
    )

    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    daily_out = results_dir / "phase2_thermal_risk_daily.parquet"
    wf_base.predictions_df.to_parquet(daily_out, index=False)

    fig_paths = generate_static_output2_figures(
        wf_res=wf_base,
        out_dir=results_dir,
        risk_sensitivity_df=sens_df,
    )

    report_payload = {
        "model_name": cfg["model"]["name"],
        "model_version": cfg["model"]["version"],
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary_metrics": wf_base.summary_metrics,
        "alpha_sensitivity_oos_auc": alpha_aucs,
        "latest_coefficients": wf_base.latest_coefficients,
        "artifacts": {
            "daily_predictions_parquet": str(daily_out),
            **fig_paths,
        },
    }
    (results_dir / "phase2_falsification_report.json").write_text(
        json.dumps(report_payload, indent=2),
        encoding="utf-8",
    )

    return {
        "walkforward_result": wf_base,
        "report": report_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MHD-TR Phase 2 Thermal Risk & Purged Walk-Forward Pipeline.")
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
        help="Optional historical date (YYYY-MM-DD) to inspect Output 2 forecast.",
    )
    args = parser.parse_args()

    out = execute_phase2_pipeline(project_root=args.project_root, query_date=args.query_date)
    print(format_phase2_report(out["walkforward_result"], query_date=args.query_date))
    print(f"\nSaved Phase 2 outputs to: {args.project_root / 'results'}")


if __name__ == "__main__":
    main()
