"""Visualization suite for MHD-TR Phase 1 — Output 1: Market Holding State.

Strictly adheres to Technical Specification Section 9 (Output 1) & Section 12 (Uncertainty):
- Displays historical holding cost density heatmap (Time x Cost) with price, mean cost, and warmup marker.
- Displays cross-sectional Cost Basis Distribution (with profit/loss split & parameter sensitivity envelope).
- Displays Holding Age Distribution (continuous daily curve + empirical horizon buckets, switchable in interactive HTML).
- Explicitly contrasts Actual Market Cap vs Estimated Known Holding Cost and reports Unknown Inventory ratio.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from holdings.baseline import BaselineReconstructionResult


def generate_static_output1_figures(
    baseline_res: BaselineReconstructionResult,
    ensemble: dict[tuple[float, str], BaselineReconstructionResult],
    envelope_df: pd.DataFrame,
    out_dir: Path,
    snapshot_date: str | None = None,
) -> dict[str, str]:
    """Generate publication-quality static PNG figures for Phase 1 Output 1 and sensitivity diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = baseline_res.query_state(snapshot_date, allow_previous_trading_day=True)
    snap_idx = baseline_res.resolve_date_index(snap.trade_date)

    mdf = baseline_res.metrics_df
    dates_dt = pd.to_datetime(mdf["trade_date"])

    # Normalize each day's cost shares by total float N_t (so pre-warmup low known share density is honest!)
    float_shares_vec = mdf["effective_float_shares"].to_numpy()[:, None]
    # Share density per EUR: (shares / N_t) / step_eur
    step_eur = float(baseline_res.cost_centers[1] - baseline_res.cost_centers[0])
    density_per_eur = (baseline_res.cost_marginal_history / float_shares_vec) / step_eur  # shape (T, M)

    # Restrict vertical axis to active historical range [min_low - 0.3, max_high + 0.3]
    p_min = max(float(baseline_res.cost_centers[0]), float(baseline_res.daily_df["low_raw"].min()) - 0.35)
    p_max = min(float(baseline_res.cost_centers[-1]), float(baseline_res.daily_df["high_raw"].max()) + 0.35)
    c_mask = (baseline_res.cost_centers >= p_min) & (baseline_res.cost_centers <= p_max)
    c_sub = baseline_res.cost_centers[c_mask]

    # Downsample time axis slightly for crisp image rendering (~850 columns)
    t_stride = max(1, len(dates_dt) // 850)
    heat_z = density_per_eur[::t_stride, c_mask].T  # shape (M_sub, T_sub)
    dates_sub = dates_dt.iloc[::t_stride]

    warmup_rows = mdf[mdf["warmup_complete"]]
    warmup_date = pd.to_datetime(warmup_rows["trade_date"].iloc[0]) if not warmup_rows.empty else None

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig = plt.figure(figsize=(16, 10.5), dpi=160, constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], width_ratios=[1.5, 1.5, 1.15])

    # Panel A (Top Left + Center): Historical Cost Density Heatmap + Price + Mean Cost + 90% Band
    ax_heat = fig.add_subplot(gs[0, :2])
    vmax = float(np.percentile(heat_z[heat_z > 0], 98.5)) if np.any(heat_z > 0) else 1.0
    pcm = ax_heat.pcolormesh(
        mdates.date2num(dates_sub),
        c_sub,
        np.clip(heat_z, 0.0, vmax),
        shading="auto",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=vmax,
    )
    cbar = fig.colorbar(pcm, ax=ax_heat, pad=0.012, fraction=0.025)
    cbar.set_label("Holding Fraction Density (1 / EUR)")

    ax_heat.plot(dates_dt, mdf["close_raw"], color="#111827", lw=1.35, label="Observed Close (EUR)")
    valid_mean = mdf["unknown_ratio"] < 0.50
    ax_heat.plot(
        dates_dt[valid_mean],
        mdf.loc[valid_mean, "mean_cost_eur"],
        color="#dc2626",
        lw=1.3,
        ls="--",
        label="Est. Mean Known Cost",
    )
    if warmup_date is not None:
        ax_heat.axvline(warmup_date, color="#7c3aed", lw=1.4, ls=":", label=f"Warmup <5% Unk ({warmup_date.strftime('%Y-%m-%d')})")

    ax_heat.xaxis_date()
    ax_heat.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_heat.set_ylim(p_min, p_max)
    ax_heat.set_ylabel("Cost Basis / Price (EUR)")
    ax_heat.set_title(
        f"NOKIA.HE (XHEL) — Reconstructed Market Holding Cost Density Evolution (2010–{snap.trade_date}) "
        "[Partial Coverage: Helsinki Only]"
    )
    ax_heat.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.5)
    ax_heat.grid(True, alpha=0.22, ls="--")

    # Panel B (Top Right): Cross-Sectional Cost Basis Distribution at snapshot_date + Sensitivity Envelope
    ax_cost = fig.add_subplot(gs[0, 2], sharey=ax_heat)
    cont_models = [r for (_, dist_k), r in ensemble.items() if dist_k != "close"] or list(ensemble.values())
    ens_densities = np.vstack(
        [
            (r.cost_marginal_history[snap_idx, c_mask] / max(float(r.metrics_df.loc[snap_idx, "known_shares"]), 1.0)) / step_eur
            for r in cont_models
        ]
    )
    dens_min = ens_densities.min(axis=0)
    dens_max = ens_densities.max(axis=0)
    base_dens = (snap.cost_density_known[c_mask]) / step_eur

    profit_mask = c_sub <= snap.close_price_eur
    loss_mask = c_sub >= snap.close_price_eur

    ax_cost.fill_betweenx(c_sub, dens_min, dens_max, color="#9ca3af", alpha=0.35, label="Sensitivity (α, Tri/Uni)")
    ax_cost.fill_betweenx(
        c_sub[profit_mask],
        0.0,
        base_dens[profit_mask],
        color="#10b981",
        alpha=0.55,
        label=f"In Profit ({snap.profit_share_ratio_known * 100:.1f}%)",
    )
    ax_cost.fill_betweenx(
        c_sub[loss_mask],
        0.0,
        base_dens[loss_mask],
        color="#ef4444",
        alpha=0.50,
        label=f"In Loss ({snap.loss_share_ratio_known * 100:.1f}%)",
    )
    ax_cost.plot(base_dens, c_sub, color="#1f2937", lw=1.2)
    ax_cost.axhline(snap.close_price_eur, color="#111827", lw=1.4, label=f"Close €{snap.close_price_eur:.3f}")
    ax_cost.axhline(snap.mean_cost_eur, color="#dc2626", lw=1.2, ls="--", label=f"Mean Cost €{snap.mean_cost_eur:.3f}")
    ax_cost.axhspan(snap.cost_p05_eur, snap.cost_p95_eur, color="#3b82f6", alpha=0.08, label="90% Cost Interval")
    ax_cost.set_xlabel("Known Density (1 / EUR)")
    ax_cost.set_title(f"Cost Distribution ({snap.trade_date})")
    ax_cost.legend(loc="upper right", frameon=True, fontsize=8)
    ax_cost.grid(True, alpha=0.22, ls="--")

    # Panel C (Bottom Left): Holding Age Bucket Distribution at snapshot_date + Sensitivity Error Bars
    ax_age = fig.add_subplot(gs[1, 0])
    bucket_labels = [b["label"] for b in snap.age_bucket_summary]
    base_b_weights = np.array([b["known_weight"] * 100.0 for b in snap.age_bucket_summary])

    ens_bucket_mat = []
    for r in ensemble.values():
        s_r = r.query_state(snap.trade_date)
        ens_bucket_mat.append([b["known_weight"] * 100.0 for b in s_r.age_bucket_summary])
    ens_bucket_arr = np.array(ens_bucket_mat)
    b_low = base_b_weights - ens_bucket_arr.min(axis=0)
    b_high = ens_bucket_arr.max(axis=0) - base_b_weights

    x_pos = np.arange(len(bucket_labels))
    ax_age.bar(
        x_pos,
        base_b_weights,
        color="#2563eb",
        alpha=0.78,
        yerr=[np.maximum(b_low, 0.0), np.maximum(b_high, 0.0)],
        capsize=4,
        ecolor="#1e293b",
        label="Baseline (α=1.0, Tri) ± Sensitivity",
    )
    ax_age.set_xticks(x_pos)
    ax_age.set_xticklabels(bucket_labels, rotation=22, ha="right", fontsize=8.5)
    ax_age.set_ylabel("Share of Known Holdings (%)")
    ax_age.set_title(
        f"Holding Age Structure ({snap.trade_date}) | Mean: {snap.mean_age_days:.0f}d, Median: {snap.median_age_days:.0f}d"
    )
    ax_age.legend(loc="upper right", fontsize=8.5)
    ax_age.grid(True, axis="y", alpha=0.25, ls="--")

    # Panel D (Bottom Center): Market Cap vs Estimated Known Holding Cost & Unknown Inventory Decay
    ax_val = fig.add_subplot(gs[1, 1])
    ax_val.plot(dates_dt, mdf["market_cap_eur"] / 1e9, color="#111827", lw=1.4, label="Observed Float Market Cap (€B)")
    ax_val.plot(
        dates_dt,
        mdf["known_total_cost_eur"] / 1e9,
        color="#2563eb",
        lw=1.4,
        label="Est. Known Holding Total Cost (€B)",
    )
    ax_val.fill_between(
        dates_dt,
        envelope_df["known_total_cost_eur_min"] / 1e9,
        envelope_df["known_total_cost_eur_max"] / 1e9,
        color="#2563eb",
        alpha=0.18,
        label="Known Cost Sensitivity Band",
    )
    ax_val.set_ylabel("Value / Cost Basis (EUR Billions)")
    ax_val.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_val.set_title("Observed Market Cap vs. Estimated Known Cost & Unknown Decay")
    ax_val.grid(True, alpha=0.22, ls="--")

    ax_unk = ax_val.twinx()
    ax_unk.plot(dates_dt, mdf["unknown_ratio"] * 100.0, color="#9333ea", lw=1.2, ls="-.", label="Unknown Inventory (%)")
    ax_unk.fill_between(
        dates_dt,
        envelope_df["unknown_ratio_min"] * 100.0,
        envelope_df["unknown_ratio_max"] * 100.0,
        color="#9333ea",
        alpha=0.12,
    )
    ax_unk.axhline(5.0, color="#9333ea", lw=0.9, ls=":")
    ax_unk.set_ylabel("Unknown Inventory (%)", color="#7e22ce")
    lines1, labels1 = ax_val.get_legend_handles_labels()
    lines2, labels2 = ax_unk.get_legend_handles_labels()
    ax_val.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    # Panel E (Bottom Right): Output 1 Structured Summary Table (Observed vs Estimated + Sensitivity Range)
    ax_card = fig.add_subplot(gs[1, 2])
    ax_card.axis("off")

    env_row = envelope_df.iloc[snap_idx]
    summary_lines = [
        ("Snapshot Date", f"{snap.trade_date} (XHEL EUR)"),
        ("Coverage Flag", "Partial (Helsinki Only)"),
        ("Warmup Status", f"{'COMPLETE' if snap.warmup_complete else 'INCOMPLETE'} (Unk {snap.unknown_ratio*100:.2f}%)"),
        ("Unknown Band (α)", f"[{env_row['unknown_ratio_min']*100:.2f}%, {env_row['unknown_ratio_max']*100:.2f}%]"),
        ("--- OBSERVED MARKET ---", ""),
        ("Close Price", f"€{snap.close_price_eur:.3f}"),
        ("Effective Float", f"{snap.effective_float_shares/1e9:.3f}B shares"),
        ("Float Market Cap", f"€{snap.market_cap_eur/1e9:.2f}B"),
        ("--- ESTIMATED HOLDINGS ---", "(Known Only)"),
        ("Mean Holding Cost", f"€{snap.mean_cost_eur:.3f} [{env_row['mean_cost_eur_min']:.2f}, {env_row['mean_cost_eur_max']:.2f}]"),
        ("Profit Share Ratio", f"{snap.profit_share_ratio_known*100:.1f}% [{env_row['profit_share_ratio_known_min']*100:.1f}%, {env_row['profit_share_ratio_known_max']*100:.1f}%]"),
        ("90% Cost Range", f"€{snap.cost_p05_eur:.2f}–€{snap.cost_p95_eur:.2f} (Span €{snap.cost_span_90_eur:.2f})"),
        ("Known Total Cost", f"€{snap.known_total_cost_eur/1e9:.2f}B (MktVal €{snap.known_market_value_eur/1e9:.2f}B)"),
        ("Known Net P&L", f"€{snap.known_unrealized_pnl_eur/1e9:+.2f}B"),
        ("Mean / Med Age", f"{snap.mean_age_days:.0f}d / {snap.median_age_days:.0f}d [{env_row['mean_age_days_min']:.0f}–{env_row['mean_age_days_max']:.0f}d]"),
    ]

    y_cursor = 0.97
    ax_card.set_title("Output 1 — Market Holding State Summary", pad=6)
    for k, v in summary_lines:
        if k.startswith("---"):
            ax_card.text(0.01, y_cursor, f"{k} {v}", fontsize=8.5, fontweight="bold", color="#374151", transform=ax_card.transAxes)
        else:
            ax_card.text(0.01, y_cursor, f"{k}:", fontsize=8.3, color="#4b5563", transform=ax_card.transAxes)
            ax_card.text(0.99, y_cursor, v, fontsize=8.3, fontweight="bold", color="#111827", ha="right", transform=ax_card.transAxes)
        y_cursor -= 0.064

    overview_png = out_dir / "output1_holding_state_overview.png"
    fig.savefig(overview_png, dpi=160)
    plt.close(fig)

    # Secondary Diagnostic Plot: Time-Series Parameter Sensitivity Bands
    fig2, axes = plt.subplots(3, 1, figsize=(13, 8.5), dpi=150, sharex=True, constrained_layout=True)

    axes[0].plot(dates_dt, mdf["close_raw"], color="#111827", lw=1.1, label="Observed Close (€)")
    axes[0].plot(dates_dt[valid_mean], mdf.loc[valid_mean, "mean_cost_eur"], color="#dc2626", lw=1.3, label="Baseline Mean Cost (α=1.0, Tri)")
    axes[0].fill_between(
        dates_dt[valid_mean],
        envelope_df.loc[valid_mean, "mean_cost_eur_min"],
        envelope_df.loc[valid_mean, "mean_cost_eur_max"],
        color="#dc2626",
        alpha=0.22,
        label="Sensitivity Envelope (15 models: α∈[0.5,1.5] × {Tri, Uni, Close})",
    )
    axes[0].set_ylabel("EUR / Share")
    axes[0].set_title("Phase 1 Parameter Sensitivity Diagnostics — Mean Holding Cost, Profit Share Ratio & Unknown Decay")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(True, alpha=0.25, ls="--")

    axes[1].plot(dates_dt[valid_mean], mdf.loc[valid_mean, "profit_share_ratio_known"] * 100.0, color="#059669", lw=1.2, label="Baseline Profit Share Ratio (%)")
    axes[1].fill_between(
        dates_dt[valid_mean],
        envelope_df.loc[valid_mean, "profit_share_ratio_known_min"] * 100.0,
        envelope_df.loc[valid_mean, "profit_share_ratio_known_max"] * 100.0,
        color="#10b981",
        alpha=0.25,
        label="Sensitivity Envelope (%)",
    )
    axes[1].set_ylabel("Profit Shares (%)")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(True, alpha=0.25, ls="--")

    for a_val in sorted({k[0] for k in ensemble.keys()}):
        r_a = ensemble[(a_val, "triangular")]
        axes[2].plot(dates_dt, r_a.metrics_df["unknown_ratio"] * 100.0, lw=1.2, label=f"α = {a_val:.2f}")
    axes[2].axhline(5.0, color="#6b7280", ls=":", lw=1.0, label="5% Warmup Threshold")
    axes[2].set_ylabel("Unknown Inventory (%)")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[2].legend(loc="upper right", ncol=3, fontsize=8.5)
    axes[2].grid(True, alpha=0.25, ls="--")

    sens_png = out_dir / "output1_sensitivity_diagnostics.png"
    fig2.savefig(sens_png, dpi=150)
    plt.close(fig2)

    joint_png = generate_joint_2d_phase_space_figure(
        baseline_res=baseline_res,
        out_dir=out_dir,
        snapshot_date=snap.trade_date,
    )

    return {
        "overview_png": str(overview_png),
        "sensitivity_png": str(sens_png),
        "joint_2d_png": str(joint_png),
    }


JOINT_AGE_BANDS: list[tuple[str, int, int]] = [
    ("0-10d", 0, 10),
    ("11-20d", 11, 20),
    ("21-60d", 21, 60),
    ("61-135d", 61, 135),
    ("136-250d", 136, 250),
    ("251-500d", 251, 500),
    ("501-750d", 501, 750),
    ("751-935d", 751, 935),
    ("936-1249d", 936, 1249),
    ("1250d+", 1250, 1250),
]


def compute_joint_2d_diagnostics(
    joint_2d: np.ndarray,
    cost_centers: np.ndarray,
    age_days_axis: np.ndarray,
    close_price: float,
) -> dict[str, float]:
    """Compute conditional 2D (Cost x Age) diagnostics from exact C_t(c, a) matrix."""
    known_sh = float(joint_2d.sum())
    if known_sh <= 1e-12 or np.isnan(close_price):
        return {
            "short_60d_profit_pct": np.nan,
            "short_60d_loss_pct": np.nan,
            "profit_mean_age_days": np.nan,
            "loss_mean_age_days": np.nan,
            "long_1y_profit_pct": np.nan,
        }

    prof_rows = cost_centers <= close_price
    loss_rows = cost_centers > close_price

    prof_age_sh = joint_2d[prof_rows, :].sum(axis=0)
    loss_age_sh = joint_2d[loss_rows, :].sum(axis=0)
    prof_total = float(prof_age_sh.sum())
    loss_total = float(loss_age_sh.sum())

    short_mask = age_days_axis <= 60
    long_1y_mask = age_days_axis > 250

    return {
        "short_60d_profit_pct": float(prof_age_sh[short_mask].sum() / known_sh * 100.0),
        "short_60d_loss_pct": float(loss_age_sh[short_mask].sum() / known_sh * 100.0),
        "profit_mean_age_days": float((prof_age_sh @ age_days_axis) / prof_total) if prof_total > 1e-12 else 0.0,
        "loss_mean_age_days": float((loss_age_sh @ age_days_axis) / loss_total) if loss_total > 1e-12 else 0.0,
        "long_1y_profit_pct": float(prof_age_sh[long_1y_mask].sum() / known_sh * 100.0),
    }


def generate_joint_2d_phase_space_figure(
    baseline_res: BaselineReconstructionResult,
    out_dir: Path,
    snapshot_date: str | None = None,
) -> Path:
    """Generate 2D (Cost Basis x Holding Age) joint phase-space figure comparing peak crowding vs snapshot."""
    snap_curr = baseline_res.query_state(snapshot_date, allow_previous_trading_day=True, include_joint_2d=True)
    curr_idx = baseline_res.resolve_date_index(snap_curr.trade_date)

    # Identify highest observed close on or after warmup completion (up to curr_idx) for phase-space comparison
    mdf = baseline_res.metrics_df.iloc[: curr_idx + 1]
    warm_sub = mdf[mdf["warmup_complete"]]
    peak_idx = int(warm_sub["close_raw"].idxmax()) if not warm_sub.empty else int(mdf["close_raw"].idxmax())
    peak_date = str(baseline_res.metrics_df.loc[peak_idx, "trade_date"])
    if peak_idx == curr_idx and curr_idx > 250:
        peak_idx = int(mdf.iloc[: max(1, curr_idx - 60)]["close_raw"].idxmax())
        peak_date = str(baseline_res.metrics_df.loc[peak_idx, "trade_date"])
    snap_ref = baseline_res.query_state(peak_date, include_joint_2d=True)

    p_min = max(float(baseline_res.cost_centers[0]), float(baseline_res.daily_df["low_raw"].min()) - 0.30)
    p_max = min(float(baseline_res.cost_centers[-1]), float(baseline_res.daily_df["high_raw"].max()) + 0.30)

    # Aggregate 0.02 EUR fine bins into 0.20 EUR display bins for crisp 2D phase-space rendering
    step_fine = float(baseline_res.cost_centers[1] - baseline_res.cost_centers[0])
    group_k = max(1, int(round(0.20 / step_fine)))
    c_mask = (baseline_res.cost_centers >= p_min) & (baseline_res.cost_centers <= p_max)
    fine_idx = np.flatnonzero(c_mask)
    n_trim = (len(fine_idx) // group_k) * group_k
    fine_idx = fine_idx[:n_trim]
    coarse_centers = baseline_res.cost_centers[fine_idx].reshape(-1, group_k).mean(axis=1)
    coarse_step = step_fine * group_k
    coarse_edges = np.concatenate([coarse_centers - 0.5 * coarse_step, [coarse_centers[-1] + 0.5 * coarse_step]])

    def _build_band_matrix(snap_obj) -> tuple[np.ndarray, dict[str, float]]:
        j2d = snap_obj.joint_2d_shares
        assert j2d is not None
        diag = compute_joint_2d_diagnostics(
            j2d, baseline_res.cost_centers, baseline_res.age_days_axis, snap_obj.close_price_eur
        )
        known = max(float(snap_obj.known_shares), 1.0)
        j_sub = j2d[fine_idx, :].reshape(len(coarse_centers), group_k, -1).sum(axis=1)
        mat = np.zeros((len(coarse_centers), len(JOINT_AGE_BANDS)), dtype=np.float64)
        for b_i, (_, lo_d, hi_d) in enumerate(JOINT_AGE_BANDS):
            hi_c = min(hi_d, j_sub.shape[1] - 1)
            if lo_d <= hi_c:
                # % of Known Holdings per 1 EUR within each quasi-log age band
                mat[:, b_i] = (j_sub[:, lo_d : hi_c + 1].sum(axis=1) / known * 100.0) / coarse_step
        return mat, diag

    mat_ref, diag_ref = _build_band_matrix(snap_ref)
    mat_curr, diag_curr = _build_band_matrix(snap_curr)

    vmax = float(np.percentile(np.concatenate([mat_ref[mat_ref > 0], mat_curr[mat_curr > 0]]), 98.5))
    vmax = max(vmax, 1.0)

    fig = plt.figure(figsize=(16.5, 6.4), dpi=160, constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.35, 1.05])

    band_labels = [b[0] for b in JOINT_AGE_BANDS]
    x_edges = np.arange(len(JOINT_AGE_BANDS) + 1, dtype=np.float64)
    x_centers = np.arange(len(JOINT_AGE_BANDS), dtype=np.float64) + 0.5

    panels = [
        (gs[0, 0], snap_ref, mat_ref, diag_ref, f"A. Peak Regime 2D Phase Space ({snap_ref.trade_date})"),
        (gs[0, 1], snap_curr, mat_curr, diag_curr, f"B. Snapshot 2D Phase Space ({snap_curr.trade_date})"),
    ]
    pcm_last = None
    ax_first = None
    for idx_p, (spec_slot, s_obj, mat, diag, title_str) in enumerate(panels):
        ax = fig.add_subplot(spec_slot, sharey=ax_first)
        if ax_first is None:
            ax_first = ax
        pcm_last = ax.pcolormesh(
            x_edges,
            coarse_edges,
            np.clip(mat, 0.0, vmax),
            cmap="YlGnBu",
            vmin=0.0,
            vmax=vmax,
            shading="flat",
        )
        ax.axhline(
            s_obj.close_price_eur,
            color="#111827",
            lw=1.6,
            label=f"Close €{s_obj.close_price_eur:.3f} (Profit ≤ / Loss >)",
        )
        ax.axhline(
            s_obj.mean_cost_eur,
            color="#dc2626",
            lw=1.35,
            ls="--",
            label=f"Mean Cost €{s_obj.mean_cost_eur:.3f}",
        )
        ax.axvline(3.0, color="#6b7280", lw=1.0, ls=":", alpha=0.8)  # 60d short-age boundary
        ax.set_xticks(x_centers)
        ax.set_xticklabels(band_labels, rotation=30, ha="right", fontsize=8.5)
        ax.set_xlabel("Holding Age Cohort a (Trading Days)")
        if idx_p == 0:
            ax.set_ylabel("Purchase Cost Basis c (EUR)")
        ax.set_ylim(coarse_edges[0], coarse_edges[-1])
        ax.set_title(title_str, fontsize=10.5, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8)
        ax.grid(True, alpha=0.20, ls="--")

        info_txt = (
            f"Profit Ratio: {s_obj.profit_share_ratio_known*100:.1f}%\n"
            f"<60d Profit Crowding: {diag['short_60d_profit_pct']:.1f}%\n"
            f"Profit Mean Age: {diag['profit_mean_age_days']:.0f}d\n"
            f"Loss Mean Age: {diag['loss_mean_age_days']:.0f}d"
        )
        ax.text(
            0.025,
            0.965,
            info_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.90),
        )

    assert pcm_last is not None
    cbar = fig.colorbar(pcm_last, ax=fig.axes[:2], pad=0.012, fraction=0.024)
    cbar.set_label("Joint Mass Density (% of Known / EUR)")

    # Panel C: Age-Stratified Cost Basis Profile at snap_curr
    ax_strat = fig.add_subplot(gs[0, 2], sharey=ax_first)
    j_curr = snap_curr.joint_2d_shares
    assert j_curr is not None
    j_curr_sub = j_curr[fine_idx, :].reshape(len(coarse_centers), group_k, -1).sum(axis=1)
    known_curr = max(float(snap_curr.known_shares), 1.0)

    strata = [
        ("<3M (0–60d)", 0, 60, "#f59e0b"),
        ("3M–1Y (61–250d)", 61, 250, "#ef4444"),
        ("1Y–3Y (251–750d)", 251, 750, "#3b82f6"),
        ("3Y+ (751d+)", 751, j_curr_sub.shape[1] - 1, "#0f766e"),
    ]
    left_acc = np.zeros(len(coarse_centers), dtype=np.float64)
    bar_h = coarse_step * 0.90
    for label_s, lo_s, hi_s, col_s in strata:
        dens_s = (j_curr_sub[:, lo_s : hi_s + 1].sum(axis=1) / known_curr * 100.0) / coarse_step
        pct_s = float(j_curr[:, lo_s : hi_s + 1].sum() / known_curr * 100.0)
        ax_strat.barh(
            coarse_centers,
            dens_s,
            height=bar_h,
            left=left_acc,
            color=col_s,
            alpha=0.84,
            label=f"{label_s}: {pct_s:.1f}%",
        )
        left_acc += dens_s

    ax_strat.axhline(snap_curr.close_price_eur, color="#111827", lw=1.6, label=f"Close €{snap_curr.close_price_eur:.2f}")
    ax_strat.axhline(snap_curr.mean_cost_eur, color="#dc2626", lw=1.3, ls="--")
    ax_strat.set_xlabel("Known Density (% / EUR)")
    ax_strat.set_title(f"C. Age-Stratified Cost Profile ({snap_curr.trade_date})", fontsize=10.5, fontweight="bold")
    ax_strat.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8)
    ax_strat.grid(True, alpha=0.22, ls="--")

    out_png = out_dir / "output1_joint_2d_cost_age.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def generate_plotly_dashboard_html(
    baseline_res: BaselineReconstructionResult,
    envelope_df: pd.DataFrame,
    out_html_path: Path,
    snapshot_date: str | None = None,
) -> str:
    """Generate standalone Plotly interactive HTML dashboard in dashboard/ directory."""
    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    snap = baseline_res.query_state(snapshot_date, allow_previous_trading_day=True)
    mdf = baseline_res.metrics_df

    step_eur = float(baseline_res.cost_centers[1] - baseline_res.cost_centers[0])
    p_min = max(float(baseline_res.cost_centers[0]), float(baseline_res.daily_df["low_raw"].min()) - 0.3)
    p_max = min(float(baseline_res.cost_centers[-1]), float(baseline_res.daily_df["high_raw"].max()) + 0.3)
    c_mask = (baseline_res.cost_centers >= p_min) & (baseline_res.cost_centers <= p_max)
    c_sub = np.round(baseline_res.cost_centers[c_mask], 3)

    t_stride = max(1, len(mdf) // 500)
    float_vec = mdf["effective_float_shares"].to_numpy()[::t_stride, None]
    heat_z = ((baseline_res.cost_marginal_history[::t_stride, c_mask] / float_vec) / step_eur).T
    dates_sub = mdf["trade_date"].iloc[::t_stride].tolist()

    fig = make_subplots(
        rows=2,
        cols=2,
        column_widths=[0.65, 0.35],
        row_heights=[0.58, 0.42],
        subplot_titles=(
            "Historical Holding Cost Density Heatmap & Price (NOKIA.HE, EUR)",
            f"Current Cost Basis / Age Distribution ({snap.trade_date}) — Use Dropdown Above",
            "Observed Market Cap vs. Estimated Known Holding Cost (€B)",
            "Unknown Inventory Decay & Profit Share Ratio (%)",
        ),
        specs=[[{}, {}], [{"secondary_y": False}, {"secondary_y": True}]],
    )

    vmax = float(np.percentile(heat_z[heat_z > 0], 98.5)) if np.any(heat_z > 0) else 1.0
    fig.add_trace(
        go.Heatmap(
            x=dates_sub,
            y=c_sub,
            z=np.round(np.clip(heat_z, 0.0, vmax), 4),
            colorscale="YlGnBu",
            colorbar=dict(title="Density", x=0.61, len=0.52, y=0.78),
            name="Holding Density",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=mdf["trade_date"],
            y=mdf["close_raw"],
            mode="lines",
            line=dict(color="#111827", width=1.6),
            name="Close Price (€)",
        ),
        row=1,
        col=1,
    )
    valid_m = mdf["unknown_ratio"] < 0.50
    fig.add_trace(
        go.Scatter(
            x=mdf.loc[valid_m, "trade_date"],
            y=mdf.loc[valid_m, "mean_cost_eur"],
            mode="lines",
            line=dict(color="#dc2626", width=1.5, dash="dash"),
            name="Est. Mean Known Cost (€)",
        ),
        row=1,
        col=1,
    )

    # Trace 3 (Cost Distribution) and Trace 4 (Age Distribution, initially hidden; switchable via buttons)
    cost_dens = np.round(snap.cost_density_known[c_mask] / step_eur, 4)
    fig.add_trace(
        go.Bar(
            x=c_sub,
            y=cost_dens,
            marker_color=["#10b981" if c <= snap.close_price_eur else "#ef4444" for c in c_sub],
            name=f"Cost Basis Dist ({snap.trade_date})",
            visible=True,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=[b["label"] for b in snap.age_bucket_summary],
            y=[round(b["known_weight"] * 100.0, 2) for b in snap.age_bucket_summary],
            marker_color="#2563eb",
            name=f"Holding Age Dist ({snap.trade_date}, %)",
            visible=False,
        ),
        row=1,
        col=2,
    )

    # Bottom Left: Market Cap vs Known Cost
    fig.add_trace(
        go.Scatter(
            x=mdf["trade_date"],
            y=np.round(mdf["market_cap_eur"] / 1e9, 3),
            mode="lines",
            line=dict(color="#111827", width=1.6),
            name="Observed Market Cap (€B)",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=mdf["trade_date"],
            y=np.round(mdf["known_total_cost_eur"] / 1e9, 3),
            mode="lines",
            line=dict(color="#2563eb", width=1.6),
            name="Est. Known Total Cost (€B)",
        ),
        row=2,
        col=1,
    )

    # Bottom Right: Profit Ratio & Unknown Ratio
    fig.add_trace(
        go.Scatter(
            x=mdf.loc[valid_m, "trade_date"],
            y=np.round(mdf.loc[valid_m, "profit_share_ratio_known"] * 100.0, 2),
            mode="lines",
            line=dict(color="#059669", width=1.4),
            name="Profit Share Ratio (%)",
        ),
        row=2,
        col=2,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=mdf["trade_date"],
            y=np.round(mdf["unknown_ratio"] * 100.0, 2),
            mode="lines",
            line=dict(color="#9333ea", width=1.4, dash="dot"),
            name="Unknown Inventory (%)",
        ),
        row=2,
        col=2,
        secondary_y=True,
    )

    # Toggle button for Cost Basis vs Holding Age in Panel (1, 2)
    n_traces = len(fig.data)
    vis_cost = [True] * n_traces
    vis_cost[3] = True
    vis_cost[4] = False

    vis_age = [True] * n_traces
    vis_age[3] = False
    vis_age[4] = True

    fig.update_layout(
        title=(
            f"MHD-TR Output 1: Market Holding State — NOKIA.HE ({snap.trade_date}) | "
            f"Close €{snap.close_price_eur:.3f} | Mean Cost €{snap.mean_cost_eur:.3f} | "
            f"Profit Shares {snap.profit_share_ratio_known*100:.1f}% | "
            f"90% Range €{snap.cost_p05_eur:.2f}–€{snap.cost_p95_eur:.2f} | "
            f"Unknown {snap.unknown_ratio*100:.2f}% [Helsinki Partial Coverage]"
        ),
        height=880,
        template="plotly_white",
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.99,
                y=1.06,
                xanchor="right",
                buttons=[
                    dict(label="View Cost Distribution", method="update", args=[{"visible": vis_cost}]),
                    dict(label="View Age Distribution", method="update", args=[{"visible": vis_age}]),
                ],
            )
        ],
    )

    fig.write_html(str(out_html_path), include_plotlyjs="cdn")
    return str(out_html_path)
