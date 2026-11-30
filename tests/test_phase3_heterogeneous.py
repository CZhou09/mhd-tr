"""Unit, behavioral, falsification, and Nokia integration tests for MHD-TR Phase 3.

Verifies:
1. Exact share conservation (< 1e-12 relative error) and strict non-negativity even under extreme 300% daily
   turnover, corporate splits, float rescaling, and missing holiday bars.
2. Exact machine-precision equivalence (< 1e-12) between HeterogeneousHoldingEngine(mode='uniform_check')
   and Phase 1 BaselineHoldingEngine on identical cost grids.
3. Behavioral selling hazard asymmetries:
   - Retail Disposition Effect: higher selling hazard at break-even / small gains than deep losses.
   - Fast-Money Stop-Loss: higher selling hazard on drawdowns than moderate gains.
   - Structural cost separation during rallies: Institutional Core cost < Active Float cost < Fast-Money cost.
4. Strict zero look-ahead / truncation invariance across all Phase 3 heterogeneous features.
5. Real-data Nokia Phase 3 output artifacts & purged walk-forward ablation integrity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from holdings.baseline import BaselineHoldingEngine
from holdings.heterogeneous import HeterogeneousHoldingEngine
from thermodynamics.phase2_features import build_phase2_feature_table
from validation.phase3_ablation import PHASE3_HETERO_FEATURES, merge_phase3_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_market_df(n_days: int = 360, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=n_days)
    rets = rng.normal(0.001, 0.018, size=n_days)
    if n_days >= 240:
        # Inject sustained bull rally so investor archetypes separate in cost basis
        rets[120:210] = rng.normal(0.012, 0.012, size=90)
    closes = np.clip(3.2 * np.exp(np.cumsum(rets)), 1.2, 22.0)
    span = closes * rng.uniform(0.012, 0.04, size=n_days)
    lows = np.maximum(0.6, closes - 0.52 * span)
    highs = closes + 0.48 * span
    opens = rng.uniform(lows, highs)
    vols = rng.integers(6_000_000, 35_000_000, size=n_days).astype(float)

    return pd.DataFrame(
        {
            "trade_date": dates.strftime("%Y-%m-%d"),
            "open_raw": opens,
            "high_raw": highs,
            "low_raw": lows,
            "close_raw": closes,
            "total_return_index": closes / closes[0],
            "volume_shares": vols,
            "effective_float_shares": np.full(n_days, 1_000_000_000.0),
            "split_ratio": np.ones(n_days, dtype=float),
            "is_valid_market_bar": np.ones(n_days, dtype=bool),
        }
    )


def test_phase3_conservation_and_nonnegativity_under_extreme_stress() -> None:
    df = _make_synthetic_market_df(n_days=140, seed=11)
    # Inject extreme 300% turnover panic day, 2-for-1 split, 1-for-2 reverse split, float jump, and invalid bar
    df.loc[25, "volume_shares"] = 3.0 * df.loc[25, "effective_float_shares"]
    df.loc[50, "split_ratio"] = 2.0
    df.loc[50:, ["open_raw", "high_raw", "low_raw", "close_raw"]] *= 0.5
    df.loc[50:, "effective_float_shares"] *= 2.0
    df.loc[80, "effective_float_shares"] *= 1.15  # Secondary issuance
    df.loc[95, "is_valid_market_bar"] = False
    df.loc[95, "volume_shares"] = np.nan
    df.loc[110, "split_ratio"] = 0.5
    df.loc[110:, ["open_raw", "high_raw", "low_raw", "close_raw"]] *= 2.0
    df.loc[110:, "effective_float_shares"] *= 0.5

    eng = HeterogeneousHoldingEngine(
        cost_min=0.50,
        cost_max=28.00,
        cost_step=0.05,
        mode="full_heterogeneous",
        store_checkpoints=True,
        auto_expand_grid=False,
    )
    res = eng.reconstruct(df)

    assert res.metrics_df["conservation_rel_error"].max() < 1e-12
    for t_idx, (g3, unk_k) in res.checkpoints_3d.items():
        assert g3.min() >= 0.0, f"Negative known holding at index {t_idx}"
        assert unk_k.min() >= 0.0, f"Negative unknown inventory at index {t_idx}"
        tot = float(g3.sum() + unk_k.sum())
        np.testing.assert_allclose(tot, float(df.loc[t_idx, "effective_float_shares"]), rtol=1e-12, atol=1e-6)


def test_phase3_uniform_check_matches_phase1_baseline_exactly() -> None:
    df = _make_synthetic_market_df(n_days=180, seed=42)
    b1 = BaselineHoldingEngine(
        cost_min=0.50,
        cost_max=25.00,
        cost_step=0.05,
        max_age_days=500,
        auto_expand_grid=False,
    ).reconstruct(df)

    p3_uni = HeterogeneousHoldingEngine(
        cost_min=0.50,
        cost_max=25.00,
        cost_step=0.05,
        mode="uniform_check",
        auto_expand_grid=False,
    ).reconstruct(df)

    np.testing.assert_allclose(
        p3_uni.metrics_df["unknown_ratio"].to_numpy(),
        b1.metrics_df["unknown_ratio"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        p3_uni.metrics_df["mean_cost_all_eur"].to_numpy(),
        b1.metrics_df["mean_cost_eur"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )
    p3_tot_cost_hist = p3_uni.cost_history_inst + p3_uni.cost_history_retail + p3_uni.cost_history_fast
    np.testing.assert_allclose(
        p3_tot_cost_hist,
        b1.cost_marginal_history,
        rtol=1e-12,
        atol=1e-4,
    )


def test_phase3_behavioral_hazard_asymmetry_and_rally_cost_ordering() -> None:
    eng = HeterogeneousHoldingEngine(cost_min=1.0, cost_max=25.0, cost_step=0.05, mode="full_heterogeneous")
    lambdas = np.array([0.18, 1.0, 6.5], dtype=np.float64)
    # Fix close_px = 10.0 EUR; cost = 9.50 (+5.3% small gain) vs cost = 12.50 (-20% deep loss)
    costs = np.array([9.50, 12.50], dtype=np.float64)
    phi = eng._compute_cost_hazard_phi(close_px=10.0, cost_centers=costs, lambdas=lambdas)

    # Retail (k=1): Disposition effect => higher hazard on +5.3% gain than -20% loss
    assert phi[1, 0] > 1.8 * phi[1, 1]
    # Fast-money (k=2): Stop-loss => higher hazard on -20% loss than +5.3% gain
    assert phi[2, 1] > 1.5 * phi[2, 0]

    # Structural cost separation after a sustained rally
    df = _make_synthetic_market_df(n_days=260, seed=2026)
    res = eng.reconstruct(df)
    row_top = res.metrics_df.iloc[210]
    assert row_top["mean_cost_inst_eur"] < row_top["mean_cost_active_eur"] < row_top["mean_cost_fast_eur"]


def test_phase3_features_strict_no_lookahead() -> None:
    df_full = _make_synthetic_market_df(n_days=340, seed=88)
    # Corrupt post-cutoff bars violently
    cut_idx = 240
    df_full.loc[260:310, ["open_raw", "high_raw", "low_raw", "close_raw", "total_return_index"]] *= 2.4
    df_trunc = df_full.iloc[: cut_idx + 1].copy()

    p2_full = build_phase2_feature_table(
        df_full, cost_min=0.5, cost_max=60.0, cost_step=0.05, max_age_days=300, auto_expand_grid=False
    )
    p2_trunc = build_phase2_feature_table(
        df_trunc, cost_min=0.5, cost_max=60.0, cost_step=0.05, max_age_days=300, auto_expand_grid=False
    )

    het_full = HeterogeneousHoldingEngine(
        cost_min=0.5, cost_max=60.0, cost_step=0.05, mode="full_heterogeneous", auto_expand_grid=False
    ).reconstruct(df_full)
    het_trunc = HeterogeneousHoldingEngine(
        cost_min=0.5, cost_max=60.0, cost_step=0.05, mode="full_heterogeneous", auto_expand_grid=False
    ).reconstruct(df_trunc)

    m_full = merge_phase3_features(p2_full, het_full)
    m_trunc = merge_phase3_features(p2_trunc, het_trunc)

    for col in PHASE3_HETERO_FEATURES + ["mean_cost_inst_eur", "mean_cost_active_eur", "mean_cost_fast_eur"]:
        np.testing.assert_allclose(
            m_full.loc[:cut_idx, col].to_numpy(dtype=float),
            m_trunc.loc[:cut_idx, col].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-13,
            err_msg=f"Look-ahead leak detected in Phase 3 column {col}",
        )


def test_phase3_nokia_integration_artifacts() -> None:
    parquet_p = PROJECT_ROOT / "results" / "phase3_heterogeneous_daily.parquet"
    report_p = PROJECT_ROOT / "results" / "phase3_ablation_report.json"
    fig1_p = PROJECT_ROOT / "results" / "output3_heterogeneous_holdings.png"
    fig2_p = PROJECT_ROOT / "results" / "output3_ablation_comparison.png"

    assert parquet_p.exists()
    assert report_p.exists()
    assert fig1_p.exists() and fig1_p.stat().st_size > 40_000
    assert fig2_p.exists() and fig2_p.stat().st_size > 40_000

    pdf = pd.read_parquet(parquet_p)
    oos = pdf[pdf["is_oos"]].copy()
    assert len(oos) > 2000

    for col in ("prob_baseline_1_vol_illiq", "prob_mhd_2d_uniform", "prob_mhd_3d_full"):
        vals = oos[col].to_numpy(dtype=float)
        assert np.all((vals > 0.0) & (vals < 1.0))

    assert np.all(oos["q10_price_20d_eur"] <= oos["q50_price_20d_eur"] + 1e-12)
    assert np.all(oos["q50_price_20d_eur"] <= oos["q90_price_20d_eur"] + 1e-12)

    latest = oos.iloc[-1]
    assert latest["mean_cost_inst_eur"] < latest["mean_cost_active_eur"] < latest["mean_cost_fast_eur"]

    rep = json.loads(report_p.read_text(encoding="utf-8"))
    assert rep["ablation_summary"]["purge_gap_days"] == 20
    assert 0.70 <= rep["ablation_summary"]["quantile_cone_3d"]["empirical_80pct_coverage"] <= 0.90
