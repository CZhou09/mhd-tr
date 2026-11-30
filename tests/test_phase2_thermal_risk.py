"""Unit and falsification tests for MHD-TR Phase 2 (Thermal Risk & Quantile Cone Prototype).

Verifies:
1. Strict zero look-ahead / truncation invariance across all Phase 2 1D, 2D, flux, temperature, and illiquidity features.
2. Strict NaN masking of forward targets on the final `horizon_days` observations.
3. Purged walk-forward isolation: corrupting future outcomes within the 20-day overlap horizon cannot alter OOS predictions.
4. Exact additive log-odds channel decomposition and strict quantile non-crossing (q10 <= q50 <= q90).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from prediction.thermal_risk_model import (
    RegularizedLogisticRiskModel,
    RegularizedQuantileConeModel,
)
from thermodynamics.phase2_features import build_phase2_feature_table
from validation.phase2_walkforward import run_phase2_purged_walkforward


def _make_synthetic_phase2_market_df(n_days: int = 520, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=n_days)
    rets = rng.normal(0.0004, 0.018, size=n_days)
    if n_days >= 220:
        rets[180:200] = rng.normal(0.018, 0.025, size=20)
        rets[200:215] = rng.normal(-0.022, 0.030, size=15)
    if n_days >= 420:
        rets[380:400] = rng.normal(0.016, 0.022, size=20)
        rets[400:418] = rng.normal(-0.020, 0.028, size=18)

    closes = 4.5 * np.exp(np.cumsum(rets))
    closes = np.clip(closes, 1.5, 18.0)
    intraday_span = closes * rng.uniform(0.01, 0.045, size=n_days)
    lows = np.maximum(0.5, closes - 0.55 * intraday_span)
    highs = closes + 0.45 * intraday_span
    opens = rng.uniform(lows, highs)
    vols = rng.integers(8_000_000, 45_000_000, size=n_days).astype(float)

    return pd.DataFrame(
        {
            "trade_date": dates.strftime("%Y-%m-%d"),
            "open_raw": opens,
            "high_raw": highs,
            "low_raw": lows,
            "close_raw": closes,
            "total_return_index": closes / closes[0],
            "volume_shares": vols,
            "effective_float_shares": np.full(n_days, 1_200_000_000.0),
            "split_ratio": np.ones(n_days, dtype=float),
            "is_valid_market_bar": np.ones(n_days, dtype=bool),
        }
    )


def test_phase2_features_strict_no_lookahead() -> None:
    df_full = _make_synthetic_phase2_market_df(n_days=340, seed=77)
    df_full.loc[270:290, ["open_raw", "high_raw", "low_raw", "close_raw", "total_return_index"]] *= 1.85

    cut_idx = 240
    df_trunc = df_full.iloc[: cut_idx + 1].copy()

    f_full = build_phase2_feature_table(
        df_full,
        cost_min=0.50,
        cost_max=35.00,
        cost_step=0.05,
        max_age_days=300,
        horizon_days=20,
        auto_expand_grid=False,
    )
    f_trunc = build_phase2_feature_table(
        df_trunc,
        cost_min=0.50,
        cost_max=35.00,
        cost_step=0.05,
        max_age_days=300,
        horizon_days=20,
        auto_expand_grid=False,
    )

    feature_cols = [
        c
        for c in f_full.columns
        if c not in {"trade_date", "fwd_ret_20d", "fwd_max_dd_20d", "fwd_intraday_max_dd_20d", "target_dd_20d_gt10"}
    ]
    for col in feature_cols:
        a = f_full.loc[:cut_idx, col].to_numpy(dtype=float)
        b = f_trunc.loc[:cut_idx, col].to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-13, err_msg=f"Look-ahead leak in feature {col}")

    assert f_trunc["target_dd_20d_gt10"].iloc[-20:].isna().all()
    assert f_trunc["fwd_ret_20d"].iloc[-20:].isna().all()


def test_logistic_attribution_and_quantile_noncrossing() -> None:
    rng = np.random.default_rng(99)
    f_names = [
        "ret_20d",
        "parkinson_vol_20d",
        "amihud_illiq_20d_log",
        "overheat_cost_premium",
        "short_60d_profit_crowding",
        "bear_underwater_depth",
    ]
    x = rng.normal(0.0, 1.0, size=(300, len(f_names)))
    logits_true = -1.1 + 0.6 * x[:, 1] + 0.8 * x[:, 4] - 0.3 * x[:, 0]
    y_bin = (rng.uniform(size=300) < expit(logits_true)).astype(float)
    y_ret = 0.01 - 0.04 * x[:, 4] + rng.normal(0.0, 0.08, size=300)

    clf = RegularizedLogisticRiskModel(feature_names=f_names, prior_precision=3.0).fit(x, y_bin)
    probs = clf.predict_proba(x)
    decomp = clf.decompose_channels(x)

    reconstructed_logit = (
        decomp["intercept"]
        + decomp["overheat_2d"]
        + decomp["bear_fragility"]
        + decomp["temperature_vol"]
        + decomp["illiquidity"]
    )
    np.testing.assert_allclose(expit(reconstructed_logit), probs, rtol=1e-13, atol=1e-13)
    assert np.all((decomp["overheat_sub_prob"] > 0.0) & (decomp["overheat_sub_prob"] < 1.0))

    q_mdl = RegularizedQuantileConeModel(feature_names=f_names, quantiles=(0.10, 0.50, 0.90), l1_alpha=0.02).fit(x, y_ret)
    q_preds = q_mdl.predict(x)
    assert q_preds.shape == (300, 3)
    assert np.all(q_preds[:, 0] <= q_preds[:, 1] + 1e-12)
    assert np.all(q_preds[:, 1] <= q_preds[:, 2] + 1e-12)


def test_purged_walkforward_enforces_horizon_gap() -> None:
    df = _make_synthetic_phase2_market_df(n_days=720, seed=202)
    feat = build_phase2_feature_table(
        df,
        cost_min=0.50,
        cost_max=30.00,
        cost_step=0.05,
        max_age_days=300,
        warmup_threshold=0.25,
        horizon_days=20,
        auto_expand_grid=False,
    )

    with pytest.raises(ValueError, match="purge_gap_days"):
        run_phase2_purged_walkforward(feat, oos_start_date="2017-06-01", purge_gap_days=10, horizon_days=20)

    oos_idx = 540
    oos_start = str(feat["trade_date"].iloc[oos_idx])
    res_clean = run_phase2_purged_walkforward(
        feat,
        oos_start_date=oos_start,
        retrain_step_days=250,
        purge_gap_days=20,
        horizon_days=20,
        bootstrap_samples=80,
    )

    # Corrupt targets in [oos_idx - 20 .. end] (the overlap purge zone + OOS zone); first OOS block must NOT change!
    feat_corrupted = feat.copy()
    feat_corrupted.loc[oos_idx - 20 :, "target_dd_20d_gt10"] = (
        1.0 - feat_corrupted.loc[oos_idx - 20 :, "target_dd_20d_gt10"].fillna(0.0)
    )
    feat_corrupted.loc[oos_idx - 20 :, "fwd_ret_20d"] = -0.99

    res_corrupt = run_phase2_purged_walkforward(
        feat_corrupted,
        oos_start_date=oos_start,
        retrain_step_days=250,
        purge_gap_days=20,
        horizon_days=20,
        bootstrap_samples=80,
    )

    p1 = res_clean.predictions_df.loc[oos_idx : oos_idx + 140, "prob_mhd_tr_2d_full"].to_numpy()
    p2 = res_corrupt.predictions_df.loc[oos_idx : oos_idx + 140, "prob_mhd_tr_2d_full"].to_numpy()
    assert not np.isnan(p1).any()
    np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-13)
