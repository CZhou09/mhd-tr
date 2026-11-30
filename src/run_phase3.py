"""End-to-end runner and CLI for MHD-TR Phase 3 (Heterogeneous Holdings & Purged Ablation)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from validation.phase3_ablation import Phase3AblationResult, run_phase3_ablation_walkforward
from visualization.phase3_plots import generate_static_output3_figures


def format_phase3_report(ab_res: Phase3AblationResult, query_date: str | None = None) -> str:
    """Format a structured Phase 3 Heterogeneous State & Ablation Falsification report."""
    pdf = ab_res.predictions_df
    oos = pdf[pdf["is_oos"]]
    if query_date is None:
        row = oos.iloc[-1]
    else:
        sub = pdf[pdf["trade_date"] <= query_date]
        if sub.empty:
            raise KeyError(f"No Phase 3 record found on or before {query_date}.")
        row = sub.iloc[-1]

    sm = ab_res.ablation_summary
    m_all = sm["all_oos"]
    m_bull = sm["active_profitable_oos_gt50pct"]
    qc = sm["quantile_cone_3d"]
    bt_2d = sm["bootstrap_3d_vs_2d_uniform_all"]
    bt_b1 = sm["bootstrap_3d_vs_baseline1_all"]

    return (
        f"================================================================================\n"
        f" MHD-TR Phase 3 — Heterogeneous Holdings & Behavioral Ablation ({row['trade_date']})\n"
        f"================================================================================\n"
        f"  [STRUCTURAL INVESTOR ARCHETYPE DECOMPOSITION]\n"
        f"    Observed Close    : €{row['close_raw']:.4f} | Phase 1 Uniform Mean: €{row['mean_cost_eur']:.4f}\n"
        f"    All-Float 3D Mean : €{row['mean_cost_all_3d_eur']:.4f} | Active Float Mean: €{row['mean_cost_active_eur']:.4f}\n"
        f"    Inst Core (k=0)   : {row['inst_share_known']*100:.1f}% of float | Mean Cost €{row['mean_cost_inst_eur']:.4f}\n"
        f"    Retail (k=1)      : {row['retail_share_known']*100:.1f}% of float | Mean Cost €{row['mean_cost_retail_eur']:.4f} "
        f"(Profit={row['profit_ratio_retail']*100:.1f}%)\n"
        f"    Fast/Swing (k=2)  : {row['fast_share_known']*100:.1f}% of float | Mean Cost €{row['mean_cost_fast_eur']:.4f}\n"
        f"    Active Profit     : {row['profit_ratio_active']*100:.1f}% (vs Phase 1 Uniform {row['profit_ratio']*100:.1f}%)\n"
        f"    Micro-Pressures   : Retail +12% Break-Even Wall={row['retail_breakeven_wall_12pct']*100:.2f}% | "
        f"Fast Profit Crowding={row['fast_profit_crowding']*100:.2f}%\n"
        f"--------------------------------------------------------------------------------\n"
        f"  [CALIBRATED 20-TRADING-DAY RISK & CONE (MHD-3D FULL)]\n"
        f"    MHD-3D P(DD>=10%) : {row['prob_mhd_3d_full']*100:.2f}% "
        f"[Prior Scale Band: {row['prob_mhd_3d_sens_min']*100:.2f}% – {row['prob_mhd_3d_sens_max']*100:.2f}%]\n"
        f"    Ref Benchmarks    : MHD-2D Uniform {row['prob_mhd_2d_uniform']*100:.2f}% | "
        f"Baseline 1 Vol+Illiq {row['prob_baseline_1_vol_illiq']*100:.2f}%\n"
        f"    Log-Odds Drivers  : Het-Overheat {row['logit_hetero_overheat']:+.3f} | "
        f"BreakEven-Trap {row['logit_hetero_breakeven_trap']:+.3f} | "
        f"Temp/Vol {row['logit_temperature_vol']:+.3f} | Illiq {row['logit_illiquidity']:+.3f}\n"
        f"    20d Price Cone    : P10 €{row['q10_price_20d_eur']:.3f} ({row['q10_ret_20d']*100:+.2f}%) | "
        f"P50 €{row['q50_price_20d_eur']:.3f} ({row['q50_ret_20d']*100:+.2f}%) | "
        f"P90 €{row['q90_price_20d_eur']:.3f} ({row['q90_ret_20d']*100:+.2f}%)\n"
        f"--------------------------------------------------------------------------------\n"
        f"  [5-MODEL PURGED WALK-FORWARD ABLATION ({sm['oos_date_range'][0]} – {sm['oos_date_range'][1]})]\n"
        f"    All-OOS ROC-AUC   : Base1={m_all['baseline_1_vol_illiq']['roc_auc']:.3f} | "
        f"2D-Uni={m_all['mhd_2d_uniform']['roc_auc']:.3f} | "
        f"3D-Age={m_all['mhd_3d_age_only']['roc_auc']:.3f} | "
        f"3D-Disp={m_all['mhd_3d_disposition_only']['roc_auc']:.3f} | "
        f"3D-Full={m_all['mhd_3d_full']['roc_auc']:.3f}\n"
        f"    All-OOS PR-AUC    : Base1={m_all['baseline_1_vol_illiq']['pr_auc']:.3f} | "
        f"2D-Uni={m_all['mhd_2d_uniform']['pr_auc']:.3f} | "
        f"3D-Age={m_all['mhd_3d_age_only']['pr_auc']:.3f} | "
        f"3D-Disp={m_all['mhd_3d_disposition_only']['pr_auc']:.3f} | "
        f"3D-Full={m_all['mhd_3d_full']['pr_auc']:.3f}\n"
        f"    Active-Bull PR-AUC: Base1={m_bull['baseline_1_vol_illiq']['pr_auc']:.3f} | "
        f"2D-Uni={m_bull['mhd_2d_uniform']['pr_auc']:.3f} | "
        f"3D-Age={m_bull['mhd_3d_age_only']['pr_auc']:.3f} | "
        f"3D-Disp={m_bull['mhd_3d_disposition_only']['pr_auc']:.3f} | "
        f"3D-Full={m_bull['mhd_3d_full']['pr_auc']:.3f}\n"
        f"    Active-Bull Lift  : Base1={m_bull['baseline_1_vol_illiq']['top20_lift']:.2f}x | "
        f"2D-Uni={m_bull['mhd_2d_uniform']['top20_lift']:.2f}x | "
        f"3D-Full={m_bull['mhd_3d_full']['top20_lift']:.2f}x\n"
        f"    Block Bootstrap   : 3D vs 2D ΔAUC={bt_2d['auc_diff_obs']:+.3f} (p={bt_2d['p_value_auc_one_sided']:.3f}) | "
        f"3D vs Base1 ΔAUC={bt_b1['auc_diff_obs']:+.3f} (p={bt_b1['p_value_auc_one_sided']:.3f})\n"
        f"    3D Cone Coverage  : {qc['empirical_80pct_coverage']*100:.2f}% "
        f"(Target 80.0%, Empirical <P10 = {qc['empirical_below_q10']*100:.2f}%)\n"
        f"================================================================================"
    )


def execute_phase3_pipeline(project_root: Path, query_date: str | None = None) -> dict[str, Any]:
    """Run full Phase 3 heterogeneous reconstruction, 5-tier purged walk-forward ablation, and figures."""
    cfg = yaml.safe_load((project_root / "config" / "defaults.yaml").read_text(encoding="utf-8"))
    clean_parquet = project_root / "data" / "processed" / "nokia_he_daily_clean.parquet"
    if not clean_parquet.exists():
        raise FileNotFoundError(f"Processed Phase 1 Parquet not found at {clean_parquet}. Run run_phase1.py first.")

    cleaned_df = pd.read_parquet(clean_parquet)
    ab_res = run_phase3_ablation_walkforward(
        cleaned_df=cleaned_df,
        phase3_cfg=cfg["phase3"],
        holdings_cfg=cfg["holdings"],
        phase2_cfg=cfg["phase2"],
        seed=int(cfg["model"]["random_seed"]),
    )

    out_dir = project_root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    daily_path = out_dir / "phase3_heterogeneous_daily.parquet"
    ab_res.predictions_df.to_parquet(daily_path, index=False)

    fig_paths = generate_static_output3_figures(ab_res=ab_res, out_dir=out_dir)

    pdf = ab_res.predictions_df
    landmark_dates = ["2012-07-18", "2016-01-08", "2021-01-27", "2024-06-27", "2026-06-03"]
    latest_dt = str(pdf.iloc[-1]["trade_date"])
    if latest_dt not in landmark_dates:
        landmark_dates.append(latest_dt)

    landmarks_summary: dict[str, Any] = {}
    for dt in landmark_dates:
        sub = pdf[pdf["trade_date"] <= dt]
        if sub.empty:
            continue
        r = sub.iloc[-1]
        landmarks_summary[str(r["trade_date"])] = {
            "close_eur": float(r["close_raw"]),
            "mean_cost_phase1_uniform_eur": float(r["mean_cost_eur"]),
            "mean_cost_all_3d_eur": float(r["mean_cost_all_3d_eur"]),
            "mean_cost_inst_eur": float(r["mean_cost_inst_eur"]),
            "mean_cost_active_eur": float(r["mean_cost_active_eur"]),
            "mean_cost_retail_eur": float(r["mean_cost_retail_eur"]),
            "mean_cost_fast_eur": float(r["mean_cost_fast_eur"]),
            "inst_share_known": float(r["inst_share_known"]),
            "retail_share_known": float(r["retail_share_known"]),
            "fast_share_known": float(r["fast_share_known"]),
            "profit_ratio_uniform": float(r["profit_ratio"]),
            "profit_ratio_active": float(r["profit_ratio_active"]),
        }

    latest_row = pdf[pdf["is_oos"]].iloc[-1]
    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": str(cfg["data"]["primary_symbol"]),
        "model_version": str(cfg["model"]["version"]),
        "archetype_priors": cfg["phase3"]["archetypes"],
        "landmark_structural_decomposition": landmarks_summary,
        "latest_live_forecast": {
            "trade_date": str(latest_row["trade_date"]),
            "close_eur": float(latest_row["close_raw"]),
            "mean_cost_inst_eur": float(latest_row["mean_cost_inst_eur"]),
            "mean_cost_active_eur": float(latest_row["mean_cost_active_eur"]),
            "mean_cost_fast_eur": float(latest_row["mean_cost_fast_eur"]),
            "prob_mhd_3d_full": float(latest_row["prob_mhd_3d_full"]),
            "prob_mhd_3d_sens_band": [
                float(latest_row["prob_mhd_3d_sens_min"]),
                float(latest_row["prob_mhd_3d_sens_max"]),
            ],
            "prob_mhd_2d_uniform": float(latest_row["prob_mhd_2d_uniform"]),
            "prob_baseline_1_vol_illiq": float(latest_row["prob_baseline_1_vol_illiq"]),
            "q10_price_20d_eur": float(latest_row["q10_price_20d_eur"]),
            "q50_price_20d_eur": float(latest_row["q50_price_20d_eur"]),
            "q90_price_20d_eur": float(latest_row["q90_price_20d_eur"]),
        },
        "ablation_summary": ab_res.ablation_summary,
        "latest_logistic_coefficients": ab_res.latest_coefficients,
        "artifacts": {
            "daily_parquet": str(daily_path),
            **fig_paths,
        },
    }

    json_path = out_dir / "phase3_ablation_report.json"
    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    return {
        "ablation_result": ab_res,
        "report_text": format_phase3_report(ab_res, query_date=query_date),
        "report_payload": report_payload,
        "json_path": str(json_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MHD-TR Phase 3 Heterogeneous Holdings & Ablation Pipeline.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to mhd_tr repository root.",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Optional historical date (YYYY-MM-DD) for point-in-time Output 3 report.",
    )
    args = parser.parse_args()

    out = execute_phase3_pipeline(project_root=args.project_root, query_date=args.date)
    print(out["report_text"])


if __name__ == "__main__":
    main()
