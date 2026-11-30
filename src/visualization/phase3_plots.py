"""Visualization suite for MHD-TR Phase 3 — Heterogeneous Holdings & Behavioral Selling Ablation.

Generates:
1. output3_heterogeneous_holdings.png:
   - Structural separation of Institutional Core vs. Active Float (Retail + Fast) cost anchors (2010–2026).
   - Latest cross-sectional cost basis distribution stacked by investor archetype (Inst / Retail / Fast).
   - Dynamic investor archetype share evolution & Active vs. All-Float profit ratio divergence.
   - Literature-grounded behavioral selling hazard curves f_k(r) across unrealized return r.
2. output3_ablation_comparison.png:
   - Out-of-sample (2018–2026) calibrated 20d crash risk: MHD-3D Full vs. MHD-2D Uniform vs. Baseline 1
     with behavioral prior perturbation band (disposition_scale in [0.6, 1.4]).
   - Behavioral microstructure pressure series: Retail Break-Even Wall & Fast-Money Profit Crowding.
   - Head-to-head 5-model Purged Walk-Forward ablation bars (All-OOS & Active Profitable Regime).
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

from validation.phase3_ablation import Phase3AblationResult


def generate_static_output3_figures(
    ab_res: Phase3AblationResult,
    out_dir: Path,
) -> dict[str, str]:
    """Generate publication-grade static PNG figures for Phase 3 heterogeneous holdings & ablation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    het = ab_res.full_het_reconstruction
    pdf = ab_res.predictions_df
    sm = ab_res.ablation_summary

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.2, "axes.labelsize": 9.5})

    # =========================================================================
    # Figure 1: Heterogeneous Holding Reconstruction & Behavioral Anatomy
    # =========================================================================
    fig1 = plt.figure(figsize=(16.5, 10.8), dpi=160, constrained_layout=True)
    gs1 = fig1.add_gridspec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.15, 1.0])

    # Post-warmup slice for clean cost trajectories
    w_mask = het.metrics_df["warmup_complete"].to_numpy(dtype=bool)
    df_w = pdf[w_mask].reset_index(drop=True)
    dates_w = pd.to_datetime(df_w["trade_date"])

    # Panel A: Observed Close vs Archetype Mean Cost Anchors
    ax_a = fig1.add_subplot(gs1[0, 0])
    ax_a.plot(dates_w, df_w["close_raw"], color="#111827", lw=1.35, label="Observed Close (€)")
    ax_a.plot(
        dates_w,
        df_w["mean_cost_eur"],
        color="#9ca3af",
        lw=1.15,
        ls="--",
        label="Phase 1 Uniform Mean Cost (€)",
    )
    ax_a.plot(
        dates_w,
        df_w["mean_cost_inst_eur"],
        color="#2563eb",
        lw=1.35,
        label="Institutional Core (k=0) Mean Cost (€)",
    )
    ax_a.plot(
        dates_w,
        df_w["mean_cost_active_eur"],
        color="#dc2626",
        lw=1.65,
        label="Active Float (Retail + Fast) Mean Cost (€)",
    )
    ax_a.plot(
        dates_w,
        df_w["mean_cost_fast_eur"],
        color="#d97706",
        lw=1.15,
        ls=":",
        label="Fast / Swing Capital (k=2) Mean Cost (€)",
    )
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_a.set_ylabel("Price / Mean Cost Basis (EUR)")
    ax_a.set_title(
        "A. NOKIA.HE — Structural Cost Separation: Institutional Core vs. Active Float\n"
        f"(Post-Warmup {df_w['trade_date'].iloc[0]} – {df_w['trade_date'].iloc[-1]})",
        fontweight="bold",
    )
    ax_a.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)
    ax_a.grid(True, alpha=0.22, ls="--")

    # Panel B: Latest Cross-Sectional Cost Profile Stacked by Archetype
    ax_b = fig1.add_subplot(gs1[0, 1])
    snap = het.get_snapshot()
    centers = snap.cost_centers
    step_w = float(snap.cost_edges[1] - snap.cost_edges[0])
    # Convert shares per bin to % of known float per EUR (density) or % per 0.20 EUR bucket for crisp bar plot
    # Rebin to 0.20 EUR bins for clean visual stacking
    rebin_edges = np.arange(1.0, min(16.2, float(snap.cost_edges[-1]) + 0.2), 0.25)
    b_idx = np.clip(np.digitize(centers, rebin_edges) - 1, 0, len(rebin_edges) - 2)
    nb = len(rebin_edges) - 1
    k_pct = np.zeros((3, nb), dtype=np.float64)
    for k_i in range(3):
        np.add.at(k_pct[k_i], b_idx, snap.cost_shares_by_k[k_i] / max(snap.known_shares, 1.0) * 100.0)
    b_centers = 0.5 * (rebin_edges[:-1] + rebin_edges[1:])
    bw = 0.22

    r_row = snap.metrics_row
    ax_b.bar(
        b_centers,
        k_pct[0],
        width=bw,
        color="#3b82f6",
        alpha=0.88,
        label=f"Institutional Core ({r_row['inst_share_known']*100:.1f}%, μ=€{r_row['mean_cost_inst_eur']:.2f})",
    )
    ax_b.bar(
        b_centers,
        k_pct[1],
        width=bw,
        bottom=k_pct[0],
        color="#10b981",
        alpha=0.88,
        label=f"Disposition Retail ({r_row['retail_share_known']*100:.1f}%, μ=€{r_row['mean_cost_retail_eur']:.2f})",
    )
    ax_b.bar(
        b_centers,
        k_pct[2],
        width=bw,
        bottom=k_pct[0] + k_pct[1],
        color="#f59e0b",
        alpha=0.90,
        label=f"Fast / Swing ({r_row['fast_share_known']*100:.1f}%, μ=€{r_row['mean_cost_fast_eur']:.2f})",
    )
    px_now = snap.close_price_eur
    ax_b.axvline(px_now, color="#111827", lw=1.6, ls="--", label=f"Latest Close (€{px_now:.3f})")
    ax_b.axvline(
        r_row["mean_cost_active_eur"],
        color="#dc2626",
        lw=1.4,
        ls=":",
        label=f"Active Float Mean (€{r_row['mean_cost_active_eur']:.2f})",
    )
    ax_b.axvspan(px_now, px_now * 1.12, color="#ef4444", alpha=0.10, label="Retail +12% Break-Even Wall")
    ax_b.set_xlim(1.5, max(15.2, px_now * 1.3))
    ax_b.set_xlabel("Acquisition Cost Basis (EUR)")
    ax_b.set_ylabel("Share of Known Float (% per €0.25 bin)")
    ax_b.set_title(
        f"B. Cross-Sectional Holding Cost Anatomy by Investor Type ({snap.trade_date})\n"
        f"All-Float Profit={r_row['profit_ratio_all']*100:.1f}% vs. Active-Float Profit={r_row['profit_ratio_active']*100:.1f}%",
        fontweight="bold",
    )
    ax_b.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax_b.grid(True, alpha=0.22, ls="--")

    # Panel C: Archetype Ownership Evolution & Active vs All Profit Ratio Divergence
    ax_c = fig1.add_subplot(gs1[1, 0], sharex=ax_a)
    s_inst = df_w["inst_share_known"].to_numpy() * 100.0
    s_ret = df_w["retail_share_known"].to_numpy() * 100.0
    s_fast = df_w["fast_share_known"].to_numpy() * 100.0
    ax_c.stackplot(
        dates_w,
        s_inst,
        s_ret,
        s_fast,
        colors=["#93c5fd", "#6ee7b7", "#fcd34d"],
        alpha=0.45,
        labels=["Inst Share (%)", "Retail Share (%)", "Fast Share (%)"],
    )
    ax_c.plot(
        dates_w,
        df_w["profit_ratio"] * 100.0,
        color="#4b5563",
        lw=1.15,
        ls="--",
        label="Phase 1 Uniform Profit Ratio (%)",
    )
    ax_c.plot(
        dates_w,
        df_w["profit_ratio_active"] * 100.0,
        color="#dc2626",
        lw=1.5,
        label="Phase 3 Active Float Profit Ratio (%)",
    )
    ax_c.set_ylim(0.0, 102.0)
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_c.set_ylabel("Share / Profit Ratio (%)")
    ax_c.set_title(
        "C. Archetype Ownership Composition & Active Float Profit Ratio Dynamics",
        fontweight="bold",
    )
    ax_c.legend(loc="lower left", ncol=2, fontsize=8.0, frameon=True, framealpha=0.92)
    ax_c.grid(True, alpha=0.22, ls="--")

    # Panel D: Literature-Grounded Behavioral Return Hazard Multipliers f_k(r)
    ax_d = fig1.add_subplot(gs1[1, 1])
    r_grid = np.linspace(-0.55, 1.10, 400)
    f_inst = 1.0 + 0.25 * np.tanh(np.maximum(0.0, r_grid - 0.30) / 0.50)
    loss_ret = 0.55 + 0.25 * np.exp(-np.abs(r_grid) / 0.08)
    gain_ret = 1.45 + 0.45 * np.exp(-np.maximum(0.0, r_grid) / 0.12)
    f_ret = np.where(r_grid < 0.0, loss_ret, gain_ret)
    f_fast = np.where(
        r_grid < 0.0,
        1.0 + 0.90 * np.tanh(np.abs(r_grid) / 0.08),
        1.0 - 0.20 + 0.35 * np.tanh(np.maximum(0.0, r_grid) / 0.25),
    )

    ax_d.plot(r_grid * 100.0, f_inst, color="#2563eb", lw=2.0, label="Institutional Core f_inst(r)  [λ=0.18x]")
    ax_d.plot(
        r_grid * 100.0,
        f_ret,
        color="#059669",
        lw=2.2,
        label="Disposition Retail f_retail(r) [λ=1.00x, Loss Aversion + r=0 Spike]",
    )
    ax_d.plot(
        r_grid * 100.0,
        f_fast,
        color="#d97706",
        lw=2.0,
        ls="-.",
        label="Fast / Swing Capital f_fast(r) [λ=6.50x, Drawdown Stop-Loss]",
    )
    ax_d.axvline(0.0, color="#111827", lw=1.2, ls="--", alpha=0.75, label="Break-Even Reference (r = 0%)")
    ax_d.axhline(1.0, color="#9ca3af", lw=1.0, ls=":")
    ax_d.set_xlabel("Unrealized Return vs. Acquisition Cost Basis r = (P_t - c) / c (%)")
    ax_d.set_ylabel("Relative Cost-Response Hazard Multiplier f_k(r)")
    ax_d.set_title(
        "D. Fixed Literature Priors: Return-Modulated Selling Hazard Curves\n"
        "(Grinblatt & Keloharju 2001; Odean 1998 — Zero Target Optimization)",
        fontweight="bold",
    )
    ax_d.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax_d.grid(True, alpha=0.22, ls="--")

    p_fig1 = out_dir / "output3_heterogeneous_holdings.png"
    fig1.savefig(p_fig1, bbox_inches="tight")
    plt.close(fig1)

    # =========================================================================
    # Figure 2: Purged Walk-Forward Ablation & Microstructure Risk Comparison
    # =========================================================================
    fig2 = plt.figure(figsize=(16.5, 10.4), dpi=160, constrained_layout=True)
    gs2 = fig2.add_gridspec(2, 2, height_ratios=[1.10, 1.0], width_ratios=[1.05, 1.0])

    oos = pdf[pdf["is_oos"]].copy().reset_index(drop=True)
    dates_oos = pd.to_datetime(oos["trade_date"])

    # Panel A: Calibrated 20d Crash Risk Trajectory (MHD-3D vs MHD-2D vs Baseline 1)
    ax2_a = fig2.add_subplot(gs2[0, 0])
    crash_mask = (oos["target_dd_20d_gt10"] == 1.0).to_numpy()
    ax2_a.fill_between(
        dates_oos,
        0.0,
        1.0,
        where=crash_mask,
        color="#ef4444",
        alpha=0.11,
        transform=ax2_a.get_xaxis_transform(),
        label="Realized 20d DD ≥ 10%",
    )
    ax2_a.fill_between(
        dates_oos,
        oos["prob_mhd_3d_sens_min"] * 100.0,
        oos["prob_mhd_3d_sens_max"] * 100.0,
        color="#7c3aed",
        alpha=0.20,
        label="Prior Scale s∈[0.6,1.4] Band",
    )
    ax2_a.plot(
        dates_oos,
        oos["prob_baseline_1_vol_illiq"] * 100.0,
        color="#6b7280",
        lw=1.0,
        alpha=0.85,
        label="Baseline 1 (Vol + Turnover + Illiq)",
    )
    ax2_a.plot(
        dates_oos,
        oos["prob_mhd_2d_uniform"] * 100.0,
        color="#2563eb",
        lw=1.15,
        ls="--",
        label="MHD-2D Uniform (Phase 2)",
    )
    ax2_a.plot(
        dates_oos,
        oos["prob_mhd_3d_full"] * 100.0,
        color="#7c3aed",
        lw=1.45,
        label="MHD-3D Full Heterogeneous (Phase 3)",
    )
    ax2_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2_a.set_ylabel("Calibrated P(20d DD ≥ 10%) [%]")
    ax2_a.set_title(
        f"A. Out-of-Sample 20d Tail-Risk Probability Comparison\n"
        f"({oos['trade_date'].iloc[0]} – {oos['trade_date'].iloc[-1]}, 20d Purge Gap)",
        fontweight="bold",
    )
    ax2_a.legend(loc="upper left", ncol=2, fontsize=7.9, frameon=True, framealpha=0.92)
    ax2_a.grid(True, alpha=0.22, ls="--")

    # Panel B: Behavioral Microstructure Pressure Series
    ax2_b = fig2.add_subplot(gs2[0, 1], sharex=ax2_a)
    ax2_b.plot(
        dates_oos,
        oos["fast_profit_crowding"] * 100.0,
        color="#d97706",
        lw=1.35,
        label="Fast-Money Profit Crowding (% of Active Float)",
    )
    ax2_b.plot(
        dates_oos,
        oos["retail_breakeven_wall_12pct"] * 100.0,
        color="#059669",
        lw=1.35,
        label="Retail +12% Break-Even Resistance Wall (% of Active Float)",
    )
    ax2_b.plot(
        dates_oos,
        oos["active_support_10pct"] * 100.0,
        color="#2563eb",
        lw=1.10,
        ls=":",
        label="Active -10% Downside Support Cushion (% of Active Float)",
    )
    ax2_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2_b.set_ylabel("Share of Active Float (%)")
    ax2_b.set_title(
        "B. Phase 3 Behavioral Microstructure Indicators (Out-of-Sample Window)\n"
        "Fast-Money Crowding Spikes at Rally Tops vs. Retail Break-Even Traps in Drawdowns",
        fontweight="bold",
    )
    ax2_b.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    ax2_b.grid(True, alpha=0.22, ls="--")

    # Panels C & D: 5-Model Ablation Comparison (All-OOS & Active Profitable Regime)
    model_keys = [
        "baseline_1_vol_illiq",
        "mhd_2d_uniform",
        "mhd_3d_age_only",
        "mhd_3d_disposition_only",
        "mhd_3d_full",
    ]
    short_labels = [
        "Base 1\n(Vol+Illiq)",
        "MHD-2D\nUniform",
        "MHD-3D\nAge-Only",
        "MHD-3D\nDisp-Only",
        "MHD-3D\nFull Het",
    ]

    def _plot_ablation_bars(ax: plt.Axes, m_dict: dict[str, Any], title_str: str) -> None:
        x = np.arange(len(model_keys))
        w = 0.25
        roc_v = [m_dict[k]["roc_auc"] for k in model_keys]
        pr_v = [m_dict[k]["pr_auc"] for k in model_keys]
        skill_brier = [1.0 - m_dict[k]["brier_score"] for k in model_keys]

        b1 = ax.bar(x - w, roc_v, width=w, color="#3b82f6", alpha=0.88, label="ROC-AUC (↑)")
        b2 = ax.bar(x, pr_v, width=w, color="#7c3aed", alpha=0.88, label="Tail PR-AUC (↑)")
        b3 = ax.bar(x + w, skill_brier, width=w, color="#10b981", alpha=0.85, label="1 − Brier Score (↑)")

        for bars in (b1, b2, b3):
            for rect in bars:
                h = rect.get_height()
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    h + 0.008,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.3)
        ax.set_ylim(0.18, 0.96)
        ax.set_ylabel("Out-of-Sample Score")
        ax.set_title(title_str, fontweight="bold")
        ax.legend(loc="upper left", ncol=3, fontsize=7.8, frameon=True, framealpha=0.92)
        ax.grid(True, axis="y", alpha=0.22, ls="--")

    bt_2d = sm["bootstrap_3d_vs_2d_uniform_all"]
    bt_b1 = sm["bootstrap_3d_vs_baseline1_all"]

    ax2_c = fig2.add_subplot(gs2[1, 0])
    n_all = sm["all_oos"]["mhd_3d_full"]["n_obs"]
    _plot_ablation_bars(
        ax2_c,
        sm["all_oos"],
        f"C. 5-Model Ablation Ladder — All OOS Regimes (N={n_all}d)\n"
        f"3D vs 2D: ΔAUC={bt_2d['auc_diff_obs']:+.3f} (p={bt_2d['p_value_auc_one_sided']:.3f}), "
        f"ΔBrier={bt_2d['brier_imp_obs']:+.4f}",
    )

    ax2_d = fig2.add_subplot(gs2[1, 1])
    n_bull = sm["active_profitable_oos_gt50pct"]["mhd_3d_full"]["n_obs"]
    l_2d = sm["active_profitable_oos_gt50pct"]["mhd_2d_uniform"]["top20_lift"]
    l_3d = sm["active_profitable_oos_gt50pct"]["mhd_3d_full"]["top20_lift"]
    l_b1 = sm["active_profitable_oos_gt50pct"]["baseline_1_vol_illiq"]["top20_lift"]
    _plot_ablation_bars(
        ax2_d,
        sm["active_profitable_oos_gt50pct"],
        f"D. 5-Model Ablation — Active Profitable Regimes (Active Profit ≥ 50%, N={n_bull}d)\n"
        f"Top-20% Alert Lift: Base1={l_b1:.2f}x | MHD-2D={l_2d:.2f}x | MHD-3D={l_3d:.2f}x",
    )

    p_fig2 = out_dir / "output3_ablation_comparison.png"
    fig2.savefig(p_fig2, bbox_inches="tight")
    plt.close(fig2)

    return {
        "heterogeneous_holdings_png": str(p_fig1),
        "ablation_comparison_png": str(p_fig2),
    }
