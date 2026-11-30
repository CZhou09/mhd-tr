"""Visualization suite for MHD-TR Phase 2 — Output 2: Thermal Risk, Quantile Cone & Falsification.

Generates:
1. output2_thermal_risk_and_cone.png:
   - Out-of-sample (2018–2026) price evolution with causal 20d forward [P10, P50, P90] quantile fan
     and realized >=10% drawdown regimes.
   - Calibrated 20d drawdown probability (MHD-TR 2D Full vs Baseline 1) + Overheating vs Fragility split.
   - Physical log-odds channel attribution (2D Overheating/Flux, Bear Fragility, Temperature, Illiquidity).
   - Market Effective Temperature percentile & <=60d Short-Age Profit Crowding.
2. output2_falsification_diagnostics.png:
   - Out-of-sample ROC curves across the 4-tier falsification ladder.
   - Reliability / calibration curve (predicted risk vs realized drawdown frequency).
   - All-Regime vs Profitable-Regime (Profit >= 50%) AUC & Brier comparison with block-bootstrap p-values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from validation.phase2_walkforward import Phase2WalkForwardResult


def _roc_curve_points(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    tp = np.cumsum(yt == 1.0)
    fp = np.cumsum(yt == 0.0)
    tpr = np.concatenate([[0.0], tp / max(float(tp[-1]), 1.0), [1.0]])
    fpr = np.concatenate([[0.0], fp / max(float(fp[-1]), 1.0), [1.0]])
    return fpr, tpr


def generate_static_output2_figures(
    wf_res: Phase2WalkForwardResult,
    out_dir: Path,
    risk_sensitivity_df: pd.DataFrame | None = None,
) -> dict[str, str]:
    """Generate publication-grade static PNG figures for Phase 2 Output 2 and falsification report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = wf_res.predictions_df
    oos = pdf[pdf["is_oos"]].copy().reset_index(drop=True)
    dates_oos = pd.to_datetime(oos["trade_date"])

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig = plt.figure(figsize=(16.5, 11.5), dpi=160, constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.05, 0.95], width_ratios=[1.15, 1.0])

    # Panel A (Top Full Width): Observed Price + Forward 20d [P10, P50, P90] Implied Cone + Realized Crash Shading
    ax_px = fig.add_subplot(gs[0, :])
    ax_px.fill_between(
        dates_oos,
        oos["q10_price_20d_eur"],
        oos["q90_price_20d_eur"],
        color="#3b82f6",
        alpha=0.20,
        label="Causal 20d Forward [P10, P90] Price Fan (80% Band)",
    )
    ax_px.plot(dates_oos, oos["q50_price_20d_eur"], color="#2563eb", lw=1.0, ls="--", alpha=0.85, label="20d Forward Median (P50)")
    ax_px.plot(dates_oos, oos["close_raw"], color="#111827", lw=1.45, label="Observed Close (€)")
    ax_px.plot(dates_oos, oos["mean_cost_eur"], color="#dc2626", lw=1.15, ls=":", label="Est. Mean Holding Cost (€)")

    # Shade realized 20d DD >= 10% origins lightly
    crash_mask = (oos["target_dd_20d_gt10"] == 1.0).to_numpy()
    ax_px.fill_between(
        dates_oos,
        0.0,
        1.0,
        where=crash_mask,
        color="#ef4444",
        alpha=0.11,
        transform=ax_px.get_xaxis_transform(),
        label="Realized Forward 20d Drawdown ≥ 10%",
    )
    ax_px.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_px.set_ylabel("Price / Cost (EUR)")
    ax_px.set_title(
        f"NOKIA.HE — Out-of-Sample Purged Walk-Forward Price Evolution Cone & Realized ≥10% Drawdown Origins "
        f"({oos['trade_date'].iloc[0]} – {oos['trade_date'].iloc[-1]})",
        fontweight="bold",
    )
    ax_px.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.92, fontsize=8.5)
    ax_px.grid(True, alpha=0.22, ls="--")

    # Panel B (Middle Left): Calibrated 20d Drawdown Probability + Overheating Sub-Probability + Sensitivity Band
    ax_prob = fig.add_subplot(gs[1, 0], sharex=ax_px)
    if risk_sensitivity_df is not None:
        sens_oos = risk_sensitivity_df[pdf["is_oos"].to_numpy()].reset_index(drop=True)
        ax_prob.fill_between(
            dates_oos,
            sens_oos["prob_min"] * 100.0,
            sens_oos["prob_max"] * 100.0,
            color="#dc2626",
            alpha=0.16,
            label="Holding α∈[0.5,1.5] Uncertainty Band",
        )
    ax_prob.plot(
        dates_oos,
        oos["prob_baseline_1_vol_illiq"] * 100.0,
        color="#6b7280",
        lw=1.05,
        alpha=0.85,
        label="Baseline 1 (Mom + Vol + Illiq)",
    )
    ax_prob.plot(
        dates_oos,
        oos["prob_mhd_tr_2d_full"] * 100.0,
        color="#dc2626",
        lw=1.45,
        label="MHD-TR 2D Full P(20d DD ≥ 10%)",
    )
    ax_prob.plot(
        dates_oos,
        oos["overheat_sub_prob"] * 100.0,
        color="#f59e0b",
        lw=1.15,
        ls="--",
        label="Overheating Alert Sub-Probability",
    )
    base_rate_pct = float(oos["target_dd_20d_gt10"].dropna().mean() * 100.0)
    ax_prob.axhline(base_rate_pct, color="#374151", lw=0.9, ls=":", label=f"OOS Base Rate ({base_rate_pct:.1f}%)")
    ax_prob.set_ylabel("Calibrated Probability (%)")
    ax_prob.set_title("Out-of-Sample 20-Day ≥10% Drawdown Risk Probability", fontweight="bold")
    ax_prob.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.90, fontsize=8)
    ax_prob.grid(True, alpha=0.22, ls="--")

    # Panel C (Middle Right): Physical Channel Log-Odds Attribution (Recent 3-Year Zoom 2024–2026)
    ax_attr = fig.add_subplot(gs[1, 1])
    recent_mask = oos["trade_date"] >= "2024-01-01"
    rec = oos.loc[recent_mask].reset_index(drop=True)
    rec_dates = pd.to_datetime(rec["trade_date"])

    ch_defs = [
        ("logit_overheat_2d", "2D Overheating & Flux ΔC", "#f59e0b"),
        ("logit_bear_fragility", "Bear Underwater Fragility", "#8b5cf6"),
        ("logit_temperature_vol", "Market Temp & Momentum", "#ef4444"),
        ("logit_illiquidity", "Amihud Illiquidity", "#0ea5e9"),
    ]
    pos_acc = np.zeros(len(rec), dtype=np.float64)
    neg_acc = np.zeros(len(rec), dtype=np.float64)
    for col_c, lbl_c, hex_c in ch_defs:
        vals = rec[col_c].to_numpy(dtype=np.float64)
        vp = np.maximum(0.0, vals)
        vn = np.minimum(0.0, vals)
        ax_attr.fill_between(rec_dates, pos_acc, pos_acc + vp, color=hex_c, alpha=0.78, label=lbl_c)
        ax_attr.fill_between(rec_dates, neg_acc, neg_acc + vn, color=hex_c, alpha=0.42)
        pos_acc += vp
        neg_acc += vn

    ax_attr.axhline(0.0, color="#111827", lw=0.9)
    ax_attr.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_attr.set_ylabel("Log-Odds Contribution (Δ logit)")
    ax_attr.set_title("Physical Risk Attribution Decomposition (2024–2026 Cycle)", fontweight="bold")
    ax_attr.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.90, fontsize=8)
    ax_attr.grid(True, alpha=0.22, ls="--")

    # Panel D (Bottom Left): Market Effective Temperature & <=60d Short-Age Profit Crowding
    ax_temp = fig.add_subplot(gs[2, 0], sharex=ax_px)
    ax_temp.plot(dates_oos, oos["thermal_temp_pct"], color="#ef4444", lw=1.15, alpha=0.85, label="Market Temperature Percentile (0–100)")
    ax_temp.set_ylabel("Temperature Pct (%)", color="#b91c1c")
    ax_temp.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_temp.grid(True, alpha=0.22, ls="--")

    ax_cr = ax_temp.twinx()
    ax_cr.fill_between(
        dates_oos,
        0.0,
        oos["short_60d_profit_crowding"] * 100.0,
        color="#10b981",
        alpha=0.30,
        label="≤60d Short-Age Profit Crowding (%)",
    )
    ax_cr.set_ylabel("≤60d Profit Crowding (%)", color="#047857")
    ax_temp.set_title("Market Effective Temperature T_t vs. 2D Short-Age Profit Crowding", fontweight="bold")
    h1, l1 = ax_temp.get_legend_handles_labels()
    h2, l2 = ax_cr.get_legend_handles_labels()
    ax_temp.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    # Panel E (Bottom Right): Latest Forecast & OOS Summary Card
    ax_card = fig.add_subplot(gs[2, 1])
    ax_card.axis("off")
    last_row = oos.iloc[-1]
    sm = wf_res.summary_metrics
    m_all = sm["all_regimes_oos"]
    m_bull = sm["profitable_regime_oos_gt50pct_profit"]
    q_mhd = sm["quantile_cone_oos"]["mhd_tr_2d_full"]

    card_rows = [
        ("Live Forecast Origin", f"{last_row['trade_date']} (Close €{last_row['close_raw']:.3f})"),
        ("Total P(20d DD ≥ 10%)", f"{last_row['prob_mhd_tr_2d_full']*100:.1f}% (Base1: {last_row['prob_baseline_1_vol_illiq']*100:.1f}%)"),
        ("Overheat / Fragility Split", f"Overheat {last_row['overheat_sub_prob']*100:.1f}% | Fragility {last_row['fragility_sub_prob']*100:.1f}%"),
        ("20d Implied Price Cone", f"P10 €{last_row['q10_price_20d_eur']:.2f} | P50 €{last_row['q50_price_20d_eur']:.2f} | P90 €{last_row['q90_price_20d_eur']:.2f}"),
        ("20d Implied Return Cone", f"[{last_row['q10_ret_20d']*100:+.1f}%, {last_row['q50_ret_20d']*100:+.1f}%, {last_row['q90_ret_20d']*100:+.1f}%]"),
        ("--- OOS FALSIFICATION (2018–2026) ---", f"(Purge = {sm['purge_gap_days']}d)"),
        ("All-OOS ROC-AUC", f"MHD-2D {m_all['mhd_tr_2d_full']['roc_auc']:.3f} vs Base1 {m_all['baseline_1_vol_illiq']['roc_auc']:.3f} (Base0 {m_all['baseline_0_momentum']['roc_auc']:.3f})"),
        ("Bull-OOS (Prof≥50%) AUC", f"MHD-2D {m_bull['mhd_tr_2d_full']['roc_auc']:.3f} vs Base1 {m_bull['baseline_1_vol_illiq']['roc_auc']:.3f} (Base0 {m_bull['baseline_0_momentum']['roc_auc']:.3f})"),
        ("All-OOS Brier / Top20 Lift", f"Brier {m_all['mhd_tr_2d_full']['brier_score']:.4f} | Top-20% Lift {m_all['mhd_tr_2d_full']['top20_lift']:.2f}x"),
        ("80% Cone Empirical Cov", f"{q_mhd['empirical_80pct_coverage']*100:.1f}% (Target 80.0%, <P10: {q_mhd['empirical_below_q10']*100:.1f}%)"),
    ]
    y_c = 0.96
    ax_card.set_title("Output 2 — Live Thermal Risk Forecast & OOS Summary", fontweight="bold", pad=4)
    for k, v in card_rows:
        if k.startswith("---"):
            ax_card.text(0.01, y_c, f"{k} {v}", fontsize=8.4, fontweight="bold", color="#374151", transform=ax_card.transAxes)
        else:
            ax_card.text(0.01, y_c, f"{k}:", fontsize=8.3, color="#4b5563", transform=ax_card.transAxes)
            ax_card.text(0.99, y_c, v, fontsize=8.3, fontweight="bold", color="#111827", ha="right", transform=ax_card.transAxes)
        y_c -= 0.095

    overview_path = out_dir / "output2_thermal_risk_and_cone.png"
    fig.savefig(overview_path, dpi=160)
    plt.close(fig)

    # Figure 2: Scientific Falsification & Calibration Diagnostics
    oos_eval = oos[oos["target_dd_20d_gt10"].notna()].reset_index(drop=True)
    yt = oos_eval["target_dd_20d_gt10"].to_numpy(dtype=np.float64)

    fig2, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=160, constrained_layout=True)

    # Panel A: ROC Curves
    model_plot_cfg = [
        ("baseline_0_momentum", "Baseline 0: Mom + RSI", "#9ca3af", "--"),
        ("baseline_1_vol_illiq", "Baseline 1: Mom + Vol + Illiq", "#2563eb", "-."),
        ("mhd_tr_1d_holdings", "MHD-TR 1D: +1D Cost Basis", "#059669", ":"),
        ("mhd_tr_2d_full", "MHD-TR 2D: +2D Phase Space & Flux", "#dc2626", "-"),
    ]
    for m_key, m_lbl, col_m, ls_m in model_plot_cfg:
        yp = oos_eval[f"prob_{m_key}"].to_numpy(dtype=np.float64)
        fpr, tpr = _roc_curve_points(yt, yp)
        auc_v = sm["all_regimes_oos"][m_key]["roc_auc"]
        axes[0].plot(fpr, tpr, color=col_m, ls=ls_m, lw=1.7 if m_key == "mhd_tr_2d_full" else 1.3, label=f"{m_lbl} (AUC={auc_v:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#6b7280", lw=0.9, ls=":")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("A. Out-of-Sample ROC Curves (2018–2026)", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(True, alpha=0.22, ls="--")

    # Panel B: Reliability / Calibration Curve (Quintiles / 8 Quantile Bins)
    for m_key, m_lbl, col_m in [
        ("baseline_1_vol_illiq", "Baseline 1 (Vol+Illiq)", "#2563eb"),
        ("mhd_tr_2d_full", "MHD-TR 2D Full", "#dc2626"),
    ]:
        yp = oos_eval[f"prob_{m_key}"].to_numpy(dtype=np.float64)
        edges = np.quantile(yp, np.linspace(0.0, 1.0, 9))
        edges[0] -= 1e-6
        edges[-1] += 1e-6
        px_mean, py_obs = [], []
        for b_i in range(8):
            mk = (yp > edges[b_i]) & (yp <= edges[b_i + 1])
            if np.sum(mk) >= 10:
                px_mean.append(float(np.mean(yp[mk]) * 100.0))
                py_obs.append(float(np.mean(yt[mk]) * 100.0))
        axes[1].plot(px_mean, py_obs, marker="o", lw=1.5, color=col_m, label=m_lbl)

    max_cal = max(50.0, float(oos_eval["prob_mhd_tr_2d_full"].max() * 100.0))
    axes[1].plot([0, max_cal], [0, max_cal], color="#374151", lw=1.0, ls="--", label="Perfect Calibration (45°)")
    axes[1].set_xlabel("Predicted 20d Drawdown Probability (%)")
    axes[1].set_ylabel("Realized Drawdown Frequency (%)")
    axes[1].set_title("B. Out-of-Sample Probability Calibration", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.5)
    axes[1].grid(True, alpha=0.22, ls="--")

    # Panel C: All-Regime vs Profitable-Regime (Profit >= 50%) ROC-AUC Ladder
    tier_keys = [x[0] for x in model_plot_cfg]
    short_names = ["Base 0\n(Mom)", "Base 1\n(+Vol/Illiq)", "MHD-1D\n(+1D Cost)", "MHD-2D\n(+2D & ΔC)"]
    x_idx = np.arange(len(tier_keys))
    w_bar = 0.36
    aucs_all = [sm["all_regimes_oos"][k]["roc_auc"] for k in tier_keys]
    aucs_bull = [sm["profitable_regime_oos_gt50pct_profit"][k]["roc_auc"] for k in tier_keys]

    axes[2].bar(x_idx - w_bar / 2, aucs_all, width=w_bar, color="#3b82f6", alpha=0.82, label="All OOS Days")
    axes[2].bar(x_idx + w_bar / 2, aucs_bull, width=w_bar, color="#f59e0b", alpha=0.85, label="Profitable Regime (Profit ≥ 50%)")
    axes[2].axhline(0.50, color="#6b7280", lw=0.9, ls=":")
    axes[2].set_xticks(x_idx)
    axes[2].set_xticklabels(short_names, fontsize=8.5)
    axes[2].set_ylim(0.42, max(max(aucs_all), max(aucs_bull)) + 0.08)
    axes[2].set_ylabel("Out-of-Sample ROC-AUC")
    bt_all = sm["block_bootstrap_tests"]["all_oos_mhd2d_vs_baseline1"]
    bt_bull = sm["block_bootstrap_tests"]["profitable_regime_mhd2d_vs_baseline1"]
    lift_bull_mhd = sm["profitable_regime_oos_gt50pct_profit"]["mhd_tr_2d_full"]["top20_lift"]
    lift_bull_b1 = sm["profitable_regime_oos_gt50pct_profit"]["baseline_1_vol_illiq"]["top20_lift"]
    axes[2].set_title(
        f"C. Falsification Ladder (Top20 Lift Bull: {lift_bull_mhd:.2f}x vs {lift_bull_b1:.2f}x)\n"
        f"ΔAUC vs Base1: All {bt_all['auc_diff_obs']:+.3f} (p={bt_all['p_value_auc_one_sided']:.2f}), "
        f"Bull {bt_bull['auc_diff_obs']:+.3f} (p={bt_bull['p_value_auc_one_sided']:.2f})",
        fontsize=9.0,
        fontweight="bold",
    )
    axes[2].legend(loc="upper left", fontsize=8.5)
    axes[2].grid(True, axis="y", alpha=0.22, ls="--")

    fals_path = out_dir / "output2_falsification_diagnostics.png"
    fig2.savefig(fals_path, dpi=160)
    plt.close(fig2)

    return {
        "thermal_risk_png": str(overview_path),
        "falsification_png": str(fals_path),
    }
