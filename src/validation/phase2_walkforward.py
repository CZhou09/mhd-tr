"""Purged Expanding Walk-Forward Validation & Falsification Suite for MHD-TR Phase 2.

Strictly enforces:
1. 20-trading-day Purge Gap (`purge_gap_days >= horizon_days`) between the end of every training
   window and the start of every out-of-sample test block, guaranteeing zero target overlap leakage.
2. Four-tier scientific falsification ladder:
   - Baseline 0: Pure Momentum & RSI (`ret_20d`, `rsi_centered`)
   - Baseline 1: Strong Price + Volatility + Turnover + Amihud Illiquidity (zero holding features)
   - MHD-TR 1D: Baseline 1 + 1D Holding Cost Basis (overheat/underwater split + concentration)
   - MHD-TR 2D Full: Baseline 1 + 2D (Cost x Age) Static Potential & Dynamic Phase-Space Flux
3. Moving-Block Bootstrap (`block_days = 25`) paired hypothesis tests & confidence intervals to
   account for serial autocorrelation across overlapping 20-day evaluation horizons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from prediction.thermal_risk_model import (
    RegularizedLogisticRiskModel,
    RegularizedQuantileConeModel,
    select_l2_via_purged_cv,
)


MODEL_SPECS: dict[str, list[str]] = {
    "baseline_0_momentum": [
        "ret_20d",
        "rsi_centered",
    ],
    "baseline_1_vol_illiq": [
        "ret_20d",
        "rsi_centered",
        "parkinson_vol_20d",
        "abnormal_turnover_log",
        "amihud_illiq_20d_log",
    ],
    "mhd_tr_1d_holdings": [
        "ret_20d",
        "rsi_centered",
        "parkinson_vol_20d",
        "abnormal_turnover_log",
        "amihud_illiq_20d_log",
        "overheat_cost_premium",
        "bear_underwater_depth",
        "cost_concentration_90",
    ],
    "mhd_tr_2d_full": [
        "ret_20d",
        "rsi_centered",
        "parkinson_vol_20d",
        "abnormal_turnover_log",
        "amihud_illiq_20d_log",
        "overheat_cost_premium",
        "bear_underwater_depth",
        "short_60d_profit_crowding",
        "vacuum_fragility",
        "asymmetric_impedance_log",
        "overheat_hollow_surge",
        "overheat_thermal_interaction",
    ],
}


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC handling ties without sklearn."""
    pos = y_true == 1.0
    n_pos = int(np.sum(pos))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    u_stat = float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0
    return u_stat / float(n_pos * n_neg)


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact average precision / area under Precision-Recall curve."""
    n_pos = float(np.sum(y_true == 1.0))
    if n_pos == 0.0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1.0)
    fp = np.cumsum(y_sorted == 0.0)
    precision = tp / np.maximum(tp + fp, 1.0)
    return float(np.sum(precision[y_sorted == 1.0]) / n_pos)


def compute_brier_and_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Compute Brier score and quantile-binned Expected Calibration Error (ECE)."""
    if len(y_true) == 0:
        return float("nan"), float("nan")
    brier = float(np.mean(np.square(y_prob - y_true)))
    quant_edges = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
    quant_edges[0] = -1e-9
    quant_edges[-1] = 1.0 + 1e-9
    ece = 0.0
    n_tot = float(len(y_true))
    for i in range(n_bins):
        mask = (y_prob > quant_edges[i]) & (y_prob <= quant_edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n_tot) * abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))
    return brier, float(ece)


def evaluate_binary_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Evaluate probabilistic binary risk predictions."""
    mask = (~np.isnan(y_true)) & (~np.isnan(y_prob))
    yt = y_true[mask]
    yp = np.clip(y_prob[mask], 1e-6, 1.0 - 1e-6)
    if len(yt) == 0:
        return {}

    base_rate = float(np.mean(yt))
    auc = compute_roc_auc(yt, yp)
    pr_auc = compute_pr_auc(yt, yp)
    brier, ece = compute_brier_and_ece(yt, yp)
    logloss = float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))

    q80 = float(np.quantile(yp, 0.80))
    top_mask = yp >= q80
    top20_hit = float(np.mean(yt[top_mask])) if np.any(top_mask) else float("nan")
    lift_top20 = top20_hit / base_rate if base_rate > 1e-9 else float("nan")

    return {
        "n_obs": int(len(yt)),
        "base_rate": base_rate,
        "roc_auc": auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "log_loss": logloss,
        "ece_10bin": ece,
        "top20_event_rate": top20_hit,
        "top20_lift": lift_top20,
    }


def pinball_loss(y_true: np.ndarray, y_q: np.ndarray, tau: float) -> float:
    diff = y_true - y_q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def moving_block_bootstrap_diff(
    y_true: np.ndarray,
    prob_candidate: np.ndarray,
    prob_baseline: np.ndarray,
    block_days: int = 25,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired moving-block bootstrap for (Candidate - Baseline) AUC and Brier improvement."""
    mask = (~np.isnan(y_true)) & (~np.isnan(prob_candidate)) & (~np.isnan(prob_baseline))
    yt = y_true[mask]
    pc = prob_candidate[mask]
    pb = prob_baseline[mask]
    n = len(yt)
    if n < block_days * 3:
        return {"auc_diff_mean": float("nan"), "p_value_auc_gt_0": float("nan")}

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_days))
    max_start = n - block_days + 1

    auc_diffs: list[float] = []
    brier_improvements: list[float] = []  # Baseline Brier - Candidate Brier (>0 means Candidate is better)

    for _ in range(n_samples):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_days) for s in starts])[:n]
        yt_b = yt[idx]
        if np.unique(yt_b).size < 2:
            continue
        auc_c = compute_roc_auc(yt_b, pc[idx])
        auc_b = compute_roc_auc(yt_b, pb[idx])
        auc_diffs.append(auc_c - auc_b)

        br_c = float(np.mean(np.square(pc[idx] - yt_b)))
        br_b = float(np.mean(np.square(pb[idx] - yt_b)))
        brier_improvements.append(br_b - br_c)

    arr_auc = np.asarray(auc_diffs, dtype=np.float64)
    arr_br = np.asarray(brier_improvements, dtype=np.float64)
    return {
        "auc_diff_obs": compute_roc_auc(yt, pc) - compute_roc_auc(yt, pb),
        "auc_diff_ci95_lo": float(np.quantile(arr_auc, 0.025)),
        "auc_diff_ci95_hi": float(np.quantile(arr_auc, 0.975)),
        "p_value_auc_one_sided": float(np.mean(arr_auc <= 0.0)),
        "brier_imp_obs": float(np.mean(np.square(pb - yt)) - np.mean(np.square(pc - yt))),
        "brier_imp_ci95_lo": float(np.quantile(arr_br, 0.025)),
        "brier_imp_ci95_hi": float(np.quantile(arr_br, 0.975)),
        "p_value_brier_one_sided": float(np.mean(arr_br <= 0.0)),
    }


@dataclass
class Phase2WalkForwardResult:
    """Container for out-of-sample predictions, channel attributions, and validation report."""

    predictions_df: pd.DataFrame
    summary_metrics: dict[str, Any]
    latest_coefficients: dict[str, dict[str, float]]


def run_phase2_purged_walkforward(
    feature_df: pd.DataFrame,
    oos_start_date: str = "2018-01-01",
    retrain_step_days: int = 63,
    purge_gap_days: int = 20,
    horizon_days: int = 20,
    l2_grid: Sequence[float] = (1.5, 4.0, 10.0, 25.0),
    quantiles: Sequence[float] = (0.10, 0.50, 0.90),
    quantile_l1_alpha: float = 0.015,
    bootstrap_block_days: int = 25,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> Phase2WalkForwardResult:
    """Run strictly purged expanding walk-forward validation across all 4 model tiers."""
    if purge_gap_days < horizon_days:
        raise ValueError(
            f"purge_gap_days ({purge_gap_days}) MUST be >= horizon_days ({horizon_days}) to prevent target leakage!"
        )

    df = feature_df.reset_index(drop=True).copy()
    n_total = len(df)

    all_needed_cols = sorted({c for cols in MODEL_SPECS.values() for c in cols})
    valid_feat_mask = df["warmup_complete"].to_numpy(dtype=bool) & df[all_needed_cols].notna().all(axis=1).to_numpy()
    has_target_mask = df["target_dd_20d_gt10"].notna().to_numpy() & df["fwd_ret_20d"].notna().to_numpy()

    oos_indices = np.flatnonzero((df["trade_date"] >= oos_start_date).to_numpy() & valid_feat_mask)
    if len(oos_indices) == 0:
        raise ValueError(f"No valid out-of-sample feature rows found on or after {oos_start_date}.")

    first_oos_idx = int(oos_indices[0])
    out_df = df[
        [
            "trade_date",
            "close_raw",
            "mean_cost_eur",
            "profit_ratio",
            "price_to_mean_cost",
            "short_60d_profit_crowding",
            "support_cushion_10pct",
            "overhead_young_supply_10pct",
            "vacuum_fragility",
            "asymmetric_impedance_log",
            "cost_lag_divergence_20d",
            "parkinson_vol_20d",
            "thermal_z",
            "thermal_temp_pct",
            "amihud_illiq_20d_log",
            "unknown_ratio",
            "warmup_complete",
            "fwd_ret_20d",
            "fwd_max_dd_20d",
            "target_dd_20d_gt10",
        ]
    ].copy()
    out_df["is_oos"] = False

    for m_name in MODEL_SPECS:
        out_df[f"prob_{m_name}"] = np.nan

    for ch_col in (
        "overheat_sub_prob",
        "fragility_sub_prob",
        "logit_overheat_2d",
        "logit_bear_fragility",
        "logit_temperature_vol",
        "logit_illiquidity",
        "q10_ret_20d",
        "q50_ret_20d",
        "q90_ret_20d",
        "q10_base1_ret_20d",
        "q50_base1_ret_20d",
        "q90_base1_ret_20d",
    ):
        out_df[ch_col] = np.nan

    latest_coefs: dict[str, dict[str, float]] = {}

    for block_start in range(first_oos_idx, n_total, retrain_step_days):
        block_end = min(n_total, block_start + retrain_step_days)
        # STRICT PURGE: latest permissible training index is block_start - purge_gap_days - 1
        # Because row `i` uses prices up to `i + horizon_days`, requiring `i + horizon_days <= block_start`
        # means `i <= block_start - horizon_days`. Using `i < block_start - purge_gap_days` is even stricter!
        max_train_exclusive = block_start - purge_gap_days
        train_mask = np.zeros(n_total, dtype=bool)
        if max_train_exclusive > 0:
            train_mask[:max_train_exclusive] = True
        train_idx = np.flatnonzero(train_mask & valid_feat_mask & has_target_mask)
        if len(train_idx) < 200:
            continue

        pred_slice = np.arange(block_start, block_end)
        pred_valid = pred_slice[valid_feat_mask[pred_slice]]
        if len(pred_valid) == 0:
            continue
        out_df.loc[pred_valid, "is_oos"] = True

        y_tr_bin = df.loc[train_idx, "target_dd_20d_gt10"].to_numpy(dtype=np.float64)
        y_tr_ret = df.loc[train_idx, "fwd_ret_20d"].to_numpy(dtype=np.float64)

        for m_name, f_cols in MODEL_SPECS.items():
            x_tr = df.loc[train_idx, f_cols].to_numpy(dtype=np.float64)
            x_te = df.loc[pred_valid, f_cols].to_numpy(dtype=np.float64)

            chosen_prec = select_l2_via_purged_cv(
                x_train=x_tr,
                y_train=y_tr_bin,
                feature_names=f_cols,
                l2_grid=l2_grid,
                purge_gap_days=purge_gap_days,
                horizon_days=horizon_days,
            )
            clf = RegularizedLogisticRiskModel(
                feature_names=f_cols,
                prior_precision=chosen_prec,
                horizon_days=horizon_days,
            ).fit(x_tr, y_tr_bin)
            probs = clf.predict_proba(x_te)
            out_df.loc[pred_valid, f"prob_{m_name}"] = probs

            if block_end == n_total:
                coef_dict = {"intercept": clf.intercept_, "prior_precision": chosen_prec}
                for fn, cv in zip(f_cols, clf.coef_):
                    coef_dict[fn] = float(cv)
                latest_coefs[m_name] = coef_dict

            if m_name == "mhd_tr_2d_full":
                decomp = clf.decompose_channels(x_te)
                out_df.loc[pred_valid, "overheat_sub_prob"] = decomp["overheat_sub_prob"]
                out_df.loc[pred_valid, "fragility_sub_prob"] = decomp["fragility_sub_prob"]
                out_df.loc[pred_valid, "logit_overheat_2d"] = decomp["overheat_2d"]
                out_df.loc[pred_valid, "logit_bear_fragility"] = decomp["bear_fragility"]
                out_df.loc[pred_valid, "logit_temperature_vol"] = decomp["temperature_vol"]
                out_df.loc[pred_valid, "logit_illiquidity"] = decomp["illiquidity"]

                q_mdl = RegularizedQuantileConeModel(
                    feature_names=f_cols,
                    quantiles=quantiles,
                    l1_alpha=quantile_l1_alpha,
                ).fit(x_tr, y_tr_ret)
                q_preds = q_mdl.predict(x_te)
                out_df.loc[pred_valid, "q10_ret_20d"] = q_preds[:, 0]
                out_df.loc[pred_valid, "q50_ret_20d"] = q_preds[:, 1]
                out_df.loc[pred_valid, "q90_ret_20d"] = q_preds[:, 2]

            elif m_name == "baseline_1_vol_illiq":
                q_b1 = RegularizedQuantileConeModel(
                    feature_names=f_cols,
                    quantiles=quantiles,
                    l1_alpha=quantile_l1_alpha,
                ).fit(x_tr, y_tr_ret)
                qb_preds = q_b1.predict(x_te)
                out_df.loc[pred_valid, "q10_base1_ret_20d"] = qb_preds[:, 0]
                out_df.loc[pred_valid, "q50_base1_ret_20d"] = qb_preds[:, 1]
                out_df.loc[pred_valid, "q90_base1_ret_20d"] = qb_preds[:, 2]

    # Implied 20d forward price fan in EUR from current raw close
    out_df["q10_price_20d_eur"] = out_df["close_raw"] * (1.0 + out_df["q10_ret_20d"])
    out_df["q50_price_20d_eur"] = out_df["close_raw"] * (1.0 + out_df["q50_ret_20d"])
    out_df["q90_price_20d_eur"] = out_df["close_raw"] * (1.0 + out_df["q90_ret_20d"])

    # Evaluate strictly on OOS rows that have realized 20d forward targets
    oos_eval = out_df[out_df["is_oos"] & out_df["target_dd_20d_gt10"].notna()].copy()
    y_oos = oos_eval["target_dd_20d_gt10"].to_numpy(dtype=np.float64)
    r_oos = oos_eval["fwd_ret_20d"].to_numpy(dtype=np.float64)

    tier_metrics_all: dict[str, dict[str, float]] = {}
    tier_metrics_bull: dict[str, dict[str, float]] = {}
    bull_mask = (oos_eval["profit_ratio"] >= 0.50).to_numpy()

    for m_name in MODEL_SPECS:
        p_vec = oos_eval[f"prob_{m_name}"].to_numpy(dtype=np.float64)
        tier_metrics_all[m_name] = evaluate_binary_predictions(y_oos, p_vec)
        if np.sum(bull_mask) > 50:
            tier_metrics_bull[m_name] = evaluate_binary_predictions(y_oos[bull_mask], p_vec[bull_mask])

    # Quantile Cone Evaluation (80% interval empirical coverage [P10, P90] & Pinball Loss)
    q10_mhd = oos_eval["q10_ret_20d"].to_numpy(dtype=np.float64)
    q50_mhd = oos_eval["q50_ret_20d"].to_numpy(dtype=np.float64)
    q90_mhd = oos_eval["q90_ret_20d"].to_numpy(dtype=np.float64)

    q10_b1 = oos_eval["q10_base1_ret_20d"].to_numpy(dtype=np.float64)
    q50_b1 = oos_eval["q50_base1_ret_20d"].to_numpy(dtype=np.float64)
    q90_b1 = oos_eval["q90_base1_ret_20d"].to_numpy(dtype=np.float64)

    quantile_eval = {
        "mhd_tr_2d_full": {
            "pinball_q10": pinball_loss(r_oos, q10_mhd, 0.10),
            "pinball_q50": pinball_loss(r_oos, q50_mhd, 0.50),
            "pinball_q90": pinball_loss(r_oos, q90_mhd, 0.90),
            "pinball_mean": float(
                np.mean(
                    [
                        pinball_loss(r_oos, q10_mhd, 0.10),
                        pinball_loss(r_oos, q50_mhd, 0.50),
                        pinball_loss(r_oos, q90_mhd, 0.90),
                    ]
                )
            ),
            "empirical_below_q10": float(np.mean(r_oos < q10_mhd)),
            "empirical_80pct_coverage": float(np.mean((r_oos >= q10_mhd) & (r_oos <= q90_mhd))),
        },
        "baseline_1_vol_illiq": {
            "pinball_q10": pinball_loss(r_oos, q10_b1, 0.10),
            "pinball_q50": pinball_loss(r_oos, q50_b1, 0.50),
            "pinball_q90": pinball_loss(r_oos, q90_b1, 0.90),
            "pinball_mean": float(
                np.mean(
                    [
                        pinball_loss(r_oos, q10_b1, 0.10),
                        pinball_loss(r_oos, q50_b1, 0.50),
                        pinball_loss(r_oos, q90_b1, 0.90),
                    ]
                )
            ),
            "empirical_below_q10": float(np.mean(r_oos < q10_b1)),
            "empirical_80pct_coverage": float(np.mean((r_oos >= q10_b1) & (r_oos <= q90_b1))),
        },
    }

    boot_all_vs_b1 = moving_block_bootstrap_diff(
        y_true=y_oos,
        prob_candidate=oos_eval["prob_mhd_tr_2d_full"].to_numpy(dtype=np.float64),
        prob_baseline=oos_eval["prob_baseline_1_vol_illiq"].to_numpy(dtype=np.float64),
        block_days=bootstrap_block_days,
        n_samples=bootstrap_samples,
        seed=seed,
    )
    boot_all_vs_b0 = moving_block_bootstrap_diff(
        y_true=y_oos,
        prob_candidate=oos_eval["prob_mhd_tr_2d_full"].to_numpy(dtype=np.float64),
        prob_baseline=oos_eval["prob_baseline_0_momentum"].to_numpy(dtype=np.float64),
        block_days=bootstrap_block_days,
        n_samples=bootstrap_samples,
        seed=seed,
    )
    boot_bull_vs_b1 = moving_block_bootstrap_diff(
        y_true=y_oos[bull_mask],
        prob_candidate=oos_eval.loc[bull_mask, "prob_mhd_tr_2d_full"].to_numpy(dtype=np.float64),
        prob_baseline=oos_eval.loc[bull_mask, "prob_baseline_1_vol_illiq"].to_numpy(dtype=np.float64),
        block_days=bootstrap_block_days,
        n_samples=bootstrap_samples,
        seed=seed,
    )

    summary = {
        "oos_date_range": [str(oos_eval["trade_date"].iloc[0]), str(oos_eval["trade_date"].iloc[-1])],
        "latest_live_forecast_date": str(out_df.loc[out_df["is_oos"], "trade_date"].iloc[-1]),
        "purge_gap_days": purge_gap_days,
        "retrain_step_days": retrain_step_days,
        "all_regimes_oos": tier_metrics_all,
        "profitable_regime_oos_gt50pct_profit": tier_metrics_bull,
        "quantile_cone_oos": quantile_eval,
        "block_bootstrap_tests": {
            "all_oos_mhd2d_vs_baseline1": boot_all_vs_b1,
            "all_oos_mhd2d_vs_baseline0": boot_all_vs_b0,
            "profitable_regime_mhd2d_vs_baseline1": boot_bull_vs_b1,
        },
    }

    return Phase2WalkForwardResult(
        predictions_df=out_df,
        summary_metrics=summary,
        latest_coefficients=latest_coefs,
    )
