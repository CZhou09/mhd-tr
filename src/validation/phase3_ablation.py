"""Phase 3 Purged Walk-Forward Ablation & Head-to-Head Comparison vs. Phase 2 Uniform Model.

Compares five strictly causal models on identical 2018–2026 out-of-sample blocks (20d purge gap):
1. Baseline 1 (Vol + Turnover + Amihud Illiquidity)
2. MHD-2D Uniform (Phase 2 uniform-turnover 2D phase-space features)
3. MHD-3D Age-Only (Ablation A: heterogeneous turnover rates + tenure aging only, f_k(r) = 1)
4. MHD-3D Disposition-Only (Ablation B: retail disposition effect only, uniform turnover/age)
5. MHD-3D Full Heterogeneous (Full K=3 Inst / Retail / Fast behavioral engine)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from holdings.heterogeneous import HeterogeneousHoldingEngine, HeterogeneousReconstructionResult
from prediction.thermal_risk_model import (
    RegularizedLogisticRiskModel,
    RegularizedQuantileConeModel,
    select_l2_via_purged_cv,
)
from thermodynamics.phase2_features import build_phase2_feature_table
from validation.phase2_walkforward import (
    MODEL_SPECS as PHASE2_SPECS,
    evaluate_binary_predictions,
    moving_block_bootstrap_diff,
    pinball_loss,
)


PHASE3_HETERO_FEATURES: list[str] = [
    "ret_20d",
    "rsi_centered",
    "parkinson_vol_20d",
    "abnormal_turnover_log",
    "amihud_illiq_20d_log",
    "active_cost_premium",
    "active_underwater_depth",
    "fast_profit_crowding",
    "retail_breakeven_wall_12pct",
    "active_vacuum_fragility",
    "latent_sell_surge_20d",
    "hetero_thermal_interaction",
]

PHASE3_CHANNEL_MAP: dict[str, str] = {
    "active_cost_premium": "hetero_overheat",
    "fast_profit_crowding": "hetero_overheat",
    "active_vacuum_fragility": "hetero_overheat",
    "latent_sell_surge_20d": "hetero_overheat",
    "hetero_thermal_interaction": "hetero_overheat",
    "active_underwater_depth": "hetero_breakeven_trap",
    "retail_breakeven_wall_12pct": "hetero_breakeven_trap",
    "ret_20d": "temperature_vol",
    "rsi_centered": "temperature_vol",
    "parkinson_vol_20d": "temperature_vol",
    "abnormal_turnover_log": "temperature_vol",
    "amihud_illiq_20d_log": "illiquidity",
}


def merge_phase3_features(
    base_p2_feat_df: pd.DataFrame,
    het_res: HeterogeneousReconstructionResult,
) -> pd.DataFrame:
    """Attach strictly causal Phase 3 heterogeneous active-float features onto Phase 2 base table."""
    df = base_p2_feat_df.copy()
    hm = het_res.metrics_df

    px = df["close_raw"].to_numpy(dtype=np.float64)
    mc_act = hm["mean_cost_active_eur"].to_numpy(dtype=np.float64)
    rel_act = (px - mc_act) / mc_act

    df["inst_share_known"] = hm["inst_share_known"].to_numpy(dtype=np.float64)
    df["retail_share_known"] = hm["retail_share_known"].to_numpy(dtype=np.float64)
    df["fast_share_known"] = hm["fast_share_known"].to_numpy(dtype=np.float64)
    df["active_float_ratio"] = hm["active_float_ratio"].to_numpy(dtype=np.float64)
    df["mean_cost_all_3d_eur"] = hm["mean_cost_all_eur"].to_numpy(dtype=np.float64)
    df["mean_cost_active_eur"] = mc_act
    df["mean_cost_inst_eur"] = hm["mean_cost_inst_eur"].to_numpy(dtype=np.float64)
    df["mean_cost_retail_eur"] = hm["mean_cost_retail_eur"].to_numpy(dtype=np.float64)
    df["mean_cost_fast_eur"] = hm["mean_cost_fast_eur"].to_numpy(dtype=np.float64)
    df["profit_ratio_active"] = hm["profit_ratio_active"].to_numpy(dtype=np.float64)
    df["profit_ratio_retail"] = hm["profit_ratio_retail"].to_numpy(dtype=np.float64)
    df["mean_age_active_days"] = hm["mean_age_active_days"].to_numpy(dtype=np.float64)

    df["active_cost_premium"] = np.maximum(0.0, rel_act)
    df["active_underwater_depth"] = np.maximum(0.0, -rel_act)
    df["fast_profit_crowding"] = hm["fast_profit_crowding"].to_numpy(dtype=np.float64)
    df["retail_breakeven_wall_12pct"] = hm["retail_breakeven_wall_12pct"].to_numpy(dtype=np.float64)
    act_sup = hm["active_support_10pct"].to_numpy(dtype=np.float64)
    df["active_support_10pct"] = act_sup
    df["active_vacuum_fragility"] = -np.log(act_sup + 0.02)

    lat_s = pd.Series(hm["latent_sell_pressure_active"].to_numpy(dtype=np.float64))
    df["latent_sell_pressure_active"] = lat_s.to_numpy(dtype=np.float64)
    df["latent_sell_surge_20d"] = lat_s.pct_change(20).to_numpy(dtype=np.float64)

    therm_z = df["thermal_z"].to_numpy(dtype=np.float64)
    pos_temp = np.maximum(0.0, np.nan_to_num(therm_z, nan=0.0))
    df["hetero_thermal_interaction"] = np.where(
        np.isnan(df["fast_profit_crowding"]) | np.isnan(therm_z),
        np.nan,
        (df["fast_profit_crowding"].to_numpy() + 0.5 * df["active_cost_premium"].to_numpy()) * pos_temp,
    )
    return df


@dataclass
class Phase3AblationResult:
    """Complete Phase 3 reconstruction + purged walk-forward ablation comparison."""

    full_het_reconstruction: HeterogeneousReconstructionResult
    predictions_df: pd.DataFrame
    ablation_summary: dict[str, Any]
    latest_coefficients: dict[str, float]


def run_phase3_ablation_walkforward(
    cleaned_df: pd.DataFrame,
    phase3_cfg: dict[str, Any],
    holdings_cfg: dict[str, Any],
    phase2_cfg: dict[str, Any],
    seed: int = 42,
) -> Phase3AblationResult:
    """Run Phase 3 3D reconstructions (full + ablations + sensitivity) and head-to-head purged walk-forward."""
    wf_cfg = phase2_cfg["walkforward"]
    horizon_days = int(phase2_cfg["horizon_days"])
    dd_thresh = float(phase2_cfg["drawdown_threshold"])
    oos_start = str(wf_cfg["oos_start_date"])
    retrain_step = int(wf_cfg["retrain_step_days"])
    purge_gap = int(wf_cfg["purge_gap_days"])
    l2_grid = [float(x) for x in wf_cfg["l2_grid"]]
    quantiles = [float(q) for q in phase2_cfg["quantiles"]]
    q_alpha = float(wf_cfg["quantile_l1_alpha"])

    # 1. Base Phase 2 feature table (for Baseline 1 and MHD-2D Uniform reference)
    base_p2_df = build_phase2_feature_table(
        cleaned_df=cleaned_df,
        alpha=float(holdings_cfg["turnover"]["baseline_alpha"]),
        price_distribution=str(holdings_cfg["turnover"]["baseline_price_distribution"]),
        cost_min=float(holdings_cfg["cost_grid"]["min_eur"]),
        cost_max=float(holdings_cfg["cost_grid"]["max_eur"]),
        cost_step=float(holdings_cfg["cost_grid"]["step_eur"]),
        max_age_days=int(holdings_cfg["age_grid"]["max_age_days"]),
        warmup_threshold=float(holdings_cfg["warmup"]["unknown_inventory_threshold"]),
        horizon_days=horizon_days,
        drawdown_threshold=dd_thresh,
    )

    c3_cfg = phase3_cfg["cost_grid"]
    arch_cfg = phase3_cfg["archetypes"]

    # Snapshot dates where we store full 3D grids for visualization
    key_dates = {"2012-07-18", "2016-01-08", "2021-01-27", "2024-06-27", "2026-06-03"}
    ckpt_idx = {i for i, d in enumerate(cleaned_df["trade_date"].astype(str)) if d in key_dates}

    # 2. Run Phase 3 reconstructions across ablation ladder
    ablation_modes = ["age_only", "disposition_only", "full_heterogeneous"]
    het_tables: dict[str, pd.DataFrame] = {}
    full_het_res: HeterogeneousReconstructionResult | None = None

    for mode_name in ablation_modes:
        eng = HeterogeneousHoldingEngine(
            cost_min=float(c3_cfg["min_eur"]),
            cost_max=float(c3_cfg["max_eur"]),
            cost_step=float(c3_cfg["step_eur"]),
            alpha=float(holdings_cfg["turnover"]["baseline_alpha"]),
            price_distribution=str(holdings_cfg["turnover"]["baseline_price_distribution"]),
            warmup_threshold=float(holdings_cfg["warmup"]["unknown_inventory_threshold"]),
            mode=mode_name,
            disposition_scale=1.0,
            archetype_cfg=arch_cfg,
            checkpoint_indices=ckpt_idx if mode_name == "full_heterogeneous" else set(),
        )
        r_m = eng.reconstruct(cleaned_df)
        het_tables[mode_name] = merge_phase3_features(base_p2_df, r_m)
        if mode_name == "full_heterogeneous":
            full_het_res = r_m

    assert full_het_res is not None
    main_df = het_tables["full_heterogeneous"]
    n_total = len(main_df)

    # Common valid feature mask across all models so OOS sample is 100% identical row-for-row!
    b1_cols = PHASE2_SPECS["baseline_1_vol_illiq"]
    m2_cols = PHASE2_SPECS["mhd_tr_2d_full"]
    p3_cols = PHASE3_HETERO_FEATURES

    valid_mask = (
        main_df["warmup_complete"].to_numpy(dtype=bool)
        & main_df[m2_cols].notna().all(axis=1).to_numpy()
        & main_df[p3_cols].notna().all(axis=1).to_numpy()
        & het_tables["age_only"][p3_cols].notna().all(axis=1).to_numpy()
        & het_tables["disposition_only"][p3_cols].notna().all(axis=1).to_numpy()
    )
    has_target = main_df["target_dd_20d_gt10"].notna().to_numpy() & main_df["fwd_ret_20d"].notna().to_numpy()
    oos_indices = np.flatnonzero((main_df["trade_date"] >= oos_start).to_numpy() & valid_mask)
    first_oos_idx = int(oos_indices[0])

    out_df = main_df[
        [
            "trade_date",
            "close_raw",
            "mean_cost_eur",
            "mean_cost_all_3d_eur",
            "mean_cost_active_eur",
            "mean_cost_inst_eur",
            "mean_cost_retail_eur",
            "mean_cost_fast_eur",
            "inst_share_known",
            "retail_share_known",
            "fast_share_known",
            "active_float_ratio",
            "profit_ratio",
            "profit_ratio_active",
            "profit_ratio_retail",
            "fast_profit_crowding",
            "retail_breakeven_wall_12pct",
            "active_support_10pct",
            "latent_sell_pressure_active",
            "mean_age_active_days",
            "thermal_temp_pct",
            "fwd_ret_20d",
            "fwd_max_dd_20d",
            "target_dd_20d_gt10",
        ]
    ].copy()
    out_df["is_oos"] = False

    model_names = [
        "baseline_1_vol_illiq",
        "mhd_2d_uniform",
        "mhd_3d_age_only",
        "mhd_3d_disposition_only",
        "mhd_3d_full",
    ]
    for mn in model_names:
        out_df[f"prob_{mn}"] = np.nan

    for extra_col in (
        "logit_hetero_overheat",
        "logit_hetero_breakeven_trap",
        "logit_temperature_vol",
        "logit_illiquidity",
        "q10_ret_20d",
        "q50_ret_20d",
        "q90_ret_20d",
    ):
        out_df[extra_col] = np.nan

    latest_coefs: dict[str, float] = {}

    def _fit_and_pred(df_src: pd.DataFrame, cols: list[str], tr_idx: np.ndarray, te_idx: np.ndarray):
        x_tr = df_src.loc[tr_idx, cols].to_numpy(dtype=np.float64)
        y_tr = df_src.loc[tr_idx, "target_dd_20d_gt10"].to_numpy(dtype=np.float64)
        x_te = df_src.loc[te_idx, cols].to_numpy(dtype=np.float64)
        prec = select_l2_via_purged_cv(x_tr, y_tr, cols, l2_grid, purge_gap_days=purge_gap, horizon_days=horizon_days)
        clf = RegularizedLogisticRiskModel(cols, prior_precision=prec, horizon_days=horizon_days).fit(x_tr, y_tr)
        return clf, clf.predict_proba(x_te), prec

    for block_start in range(first_oos_idx, n_total, retrain_step):
        block_end = min(n_total, block_start + retrain_step)
        max_tr = block_start - purge_gap
        tr_mask = np.zeros(n_total, dtype=bool)
        if max_tr > 0:
            tr_mask[:max_tr] = True
        tr_idx = np.flatnonzero(tr_mask & valid_mask & has_target)
        if len(tr_idx) < 200:
            continue

        pred_slice = np.arange(block_start, block_end)
        te_idx = pred_slice[valid_mask[pred_slice]]
        if len(te_idx) == 0:
            continue
        out_df.loc[te_idx, "is_oos"] = True

        _, p_b1, _ = _fit_and_pred(main_df, b1_cols, tr_idx, te_idx)
        _, p_m2, _ = _fit_and_pred(main_df, m2_cols, tr_idx, te_idx)
        _, p_age, _ = _fit_and_pred(het_tables["age_only"], p3_cols, tr_idx, te_idx)
        _, p_disp, _ = _fit_and_pred(het_tables["disposition_only"], p3_cols, tr_idx, te_idx)
        clf_3d, p_full, prec_3d = _fit_and_pred(main_df, p3_cols, tr_idx, te_idx)

        out_df.loc[te_idx, "prob_baseline_1_vol_illiq"] = p_b1
        out_df.loc[te_idx, "prob_mhd_2d_uniform"] = p_m2
        out_df.loc[te_idx, "prob_mhd_3d_age_only"] = p_age
        out_df.loc[te_idx, "prob_mhd_3d_disposition_only"] = p_disp
        out_df.loc[te_idx, "prob_mhd_3d_full"] = p_full

        # Channel attribution for MHD-3D Full
        assert clf_3d.scaler_ is not None
        z_te = clf_3d.scaler_.transform(main_df.loc[te_idx, p3_cols].to_numpy(dtype=np.float64))
        terms = z_te * clf_3d.coef_[None, :]
        ch_acc = {k: np.zeros(len(te_idx), dtype=np.float64) for k in ("hetero_overheat", "hetero_breakeven_trap", "temperature_vol", "illiquidity")}
        for j, fn in enumerate(p3_cols):
            ch_acc[PHASE3_CHANNEL_MAP[fn]] += terms[:, j]
        out_df.loc[te_idx, "logit_hetero_overheat"] = ch_acc["hetero_overheat"]
        out_df.loc[te_idx, "logit_hetero_breakeven_trap"] = ch_acc["hetero_breakeven_trap"]
        out_df.loc[te_idx, "logit_temperature_vol"] = ch_acc["temperature_vol"]
        out_df.loc[te_idx, "logit_illiquidity"] = ch_acc["illiquidity"]

        # Quantile cone on MHD-3D Full
        q_mdl = RegularizedQuantileConeModel(p3_cols, quantiles=quantiles, l1_alpha=q_alpha).fit(
            main_df.loc[tr_idx, p3_cols].to_numpy(dtype=np.float64),
            main_df.loc[tr_idx, "fwd_ret_20d"].to_numpy(dtype=np.float64),
        )
        qp = q_mdl.predict(main_df.loc[te_idx, p3_cols].to_numpy(dtype=np.float64))
        out_df.loc[te_idx, "q10_ret_20d"] = qp[:, 0]
        out_df.loc[te_idx, "q50_ret_20d"] = qp[:, 1]
        out_df.loc[te_idx, "q90_ret_20d"] = qp[:, 2]

        if block_end == n_total:
            latest_coefs = {"intercept": clf_3d.intercept_, "prior_precision": prec_3d}
            for fn, cv in zip(p3_cols, clf_3d.coef_):
                latest_coefs[fn] = float(cv)

    # Prior perturbation sensitivity band across disposition_scales [0.6, 1.0, 1.4]
    disp_scales = [float(s) for s in phase3_cfg.get("sensitivity", {}).get("disposition_scales", [0.6, 1.0, 1.4])]
    sens_probs = [out_df["prob_mhd_3d_full"].to_numpy()]
    for s_val in disp_scales:
        if np.isclose(s_val, 1.0):
            continue
        r_s = HeterogeneousHoldingEngine(
            cost_min=float(c3_cfg["min_eur"]),
            cost_max=float(c3_cfg["max_eur"]),
            cost_step=float(c3_cfg["step_eur"]),
            alpha=float(holdings_cfg["turnover"]["baseline_alpha"]),
            price_distribution=str(holdings_cfg["turnover"]["baseline_price_distribution"]),
            warmup_threshold=float(holdings_cfg["warmup"]["unknown_inventory_threshold"]),
            mode="full_heterogeneous",
            disposition_scale=s_val,
            archetype_cfg=arch_cfg,
        ).reconstruct(cleaned_df)
        df_s = merge_phase3_features(base_p2_df, r_s)
        p_vec_s = np.full(n_total, np.nan, dtype=np.float64)
        for block_start in range(first_oos_idx, n_total, retrain_step):
            block_end = min(n_total, block_start + retrain_step)
            max_tr = block_start - purge_gap
            tr_mask = np.zeros(n_total, dtype=bool)
            if max_tr > 0:
                tr_mask[:max_tr] = True
            tr_idx = np.flatnonzero(tr_mask & valid_mask & has_target)
            te_idx = np.arange(block_start, block_end)[valid_mask[block_start:block_end]]
            if len(tr_idx) < 200 or len(te_idx) == 0:
                continue
            _, p_s, _ = _fit_and_pred(df_s, p3_cols, tr_idx, te_idx)
            p_vec_s[te_idx] = p_s
        sens_probs.append(p_vec_s)

    p_mat = np.column_stack(sens_probs)
    v_rows = ~np.isnan(p_mat).all(axis=1)
    p_lo = np.full(n_total, np.nan)
    p_hi = np.full(n_total, np.nan)
    p_lo[v_rows] = np.nanmin(p_mat[v_rows], axis=1)
    p_hi[v_rows] = np.nanmax(p_mat[v_rows], axis=1)
    out_df["prob_mhd_3d_sens_min"] = p_lo
    out_df["prob_mhd_3d_sens_max"] = p_hi

    out_df["q10_price_20d_eur"] = out_df["close_raw"] * (1.0 + out_df["q10_ret_20d"])
    out_df["q50_price_20d_eur"] = out_df["close_raw"] * (1.0 + out_df["q50_ret_20d"])
    out_df["q90_price_20d_eur"] = out_df["close_raw"] * (1.0 + out_df["q90_ret_20d"])

    oos_eval = out_df[out_df["is_oos"] & out_df["target_dd_20d_gt10"].notna()].copy()
    yt = oos_eval["target_dd_20d_gt10"].to_numpy(dtype=np.float64)
    rt = oos_eval["fwd_ret_20d"].to_numpy(dtype=np.float64)
    bull_mask = (oos_eval["profit_ratio_active"] >= 0.50).to_numpy()

    all_metrics: dict[str, Any] = {}
    bull_metrics: dict[str, Any] = {}
    for mn in model_names:
        pv = oos_eval[f"prob_{mn}"].to_numpy(dtype=np.float64)
        all_metrics[mn] = evaluate_binary_predictions(yt, pv)
        bull_metrics[mn] = evaluate_binary_predictions(yt[bull_mask], pv[bull_mask])

    q10 = oos_eval["q10_ret_20d"].to_numpy(dtype=np.float64)
    q50 = oos_eval["q50_ret_20d"].to_numpy(dtype=np.float64)
    q90 = oos_eval["q90_ret_20d"].to_numpy(dtype=np.float64)

    summary = {
        "oos_date_range": [str(oos_eval["trade_date"].iloc[0]), str(oos_eval["trade_date"].iloc[-1])],
        "latest_live_date": str(out_df.loc[out_df["is_oos"], "trade_date"].iloc[-1]),
        "purge_gap_days": purge_gap,
        "all_oos": all_metrics,
        "active_profitable_oos_gt50pct": bull_metrics,
        "quantile_cone_3d": {
            "pinball_q10": pinball_loss(rt, q10, 0.10),
            "pinball_q50": pinball_loss(rt, q50, 0.50),
            "pinball_q90": pinball_loss(rt, q90, 0.90),
            "empirical_below_q10": float(np.mean(rt < q10)),
            "empirical_80pct_coverage": float(np.mean((rt >= q10) & (rt <= q90))),
        },
        "bootstrap_3d_vs_2d_uniform_all": moving_block_bootstrap_diff(
            yt,
            oos_eval["prob_mhd_3d_full"].to_numpy(),
            oos_eval["prob_mhd_2d_uniform"].to_numpy(),
            block_days=int(wf_cfg["bootstrap_block_days"]),
            n_samples=int(wf_cfg["bootstrap_samples"]),
            seed=seed,
        ),
        "bootstrap_3d_vs_baseline1_all": moving_block_bootstrap_diff(
            yt,
            oos_eval["prob_mhd_3d_full"].to_numpy(),
            oos_eval["prob_baseline_1_vol_illiq"].to_numpy(),
            block_days=int(wf_cfg["bootstrap_block_days"]),
            n_samples=int(wf_cfg["bootstrap_samples"]),
            seed=seed,
        ),
    }

    return Phase3AblationResult(
        full_het_reconstruction=full_het_res,
        predictions_df=out_df,
        ablation_summary=summary,
        latest_coefficients=latest_coefs,
    )
