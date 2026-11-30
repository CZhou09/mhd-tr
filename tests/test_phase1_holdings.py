"""Acceptance and unit tests for MHD-TR Phase 1 (Technical Specification Section 15).

Covers all mandatory Phase 1 invariants:
1. Exact share conservation (constant float and corporate share-count changes).
2. Strict non-negativity of known holdings and unknown inventory.
3. Zero-volume invariance: cost distribution unchanged, holding age advances +1 day.
4. New holdings strictly confined within daily [Low, High] transaction range.
5. Stock split invariance: exact conservation of economic holding value; dividends never alter cost basis.
6. Missing data integrity: missing/corrupted volume never replaced with zero; unreliable dates flagged.
7. Zero look-ahead bias: truncation invariance across future prices, splits, dividends, and share filings.
8. Deterministic reproducibility.
9. Unknown inventory analytical decay & multi-parameter sensitivity traceability.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from collectors.nokia_collector import _guard_immutable
from holdings.baseline import (
    BaselineHoldingEngine,
    apply_split_barycentric_2d,
    run_sensitivity_ensemble,
)
from holdings.distribution import build_daily_price_distribution, make_cost_grid
from preprocessing.cleaner import clean_nokia_phase1_data


def _make_synthetic_market_df(
    n_days: int = 60,
    n_float: float = 1_000_000.0,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    closes = 5.0 + np.cumsum(rng.normal(0.0, 0.08, size=n_days))
    closes = np.clip(closes, 2.0, 10.0)
    spreads = rng.uniform(0.04, 0.20, size=n_days)
    lows = closes - 0.5 * spreads
    highs = closes + 0.5 * spreads
    opens = rng.uniform(lows, highs)
    vols = rng.integers(5_000, 40_000, size=n_days).astype(float)

    return pd.DataFrame(
        {
            "trade_date": dates.strftime("%Y-%m-%d"),
            "open_raw": opens,
            "high_raw": highs,
            "low_raw": lows,
            "close_raw": closes,
            "volume_shares": vols,
            "effective_float_shares": np.full(n_days, n_float, dtype=float),
            "split_ratio": np.ones(n_days, dtype=float),
            "is_valid_market_bar": np.ones(n_days, dtype=bool),
        }
    )


def test_share_conservation_constant_and_varying_float() -> None:
    df = _make_synthetic_market_df(n_days=80, n_float=10_000_000.0, seed=7)
    # Inject buyback cancellation (-8%) at day 25 and M&A share issuance (+45%) at day 55
    df.loc[25:54, "effective_float_shares"] = 9_200_000.0
    df.loc[55:, "effective_float_shares"] = 13_340_000.0

    engine = BaselineHoldingEngine(cost_min=1.0, cost_max=12.0, cost_step=0.02, max_age_days=50, checkpoint_stride=15)
    res = engine.reconstruct(df)

    for t in range(len(df)):
        expected_n = float(df.loc[t, "effective_float_shares"])
        snap = res.query_state(df.loc[t, "trade_date"], include_joint_2d=(t in (0, 25, 37, 55, 79)))
        total_from_marginals = snap.cost_shares.sum() + snap.unknown_shares
        assert np.isclose(total_from_marginals, expected_n, rtol=1e-12, atol=1e-6)
        assert np.isclose(snap.age_shares.sum(), snap.known_shares, rtol=1e-12, atol=1e-6)
        if snap.joint_2d_shares is not None:
            assert np.allclose(snap.joint_2d_shares.sum(axis=1), snap.cost_shares, rtol=1e-12, atol=1e-8)
            assert np.allclose(snap.joint_2d_shares.sum(axis=0), snap.age_shares, rtol=1e-12, atol=1e-8)


def test_holding_quantities_strictly_non_negative() -> None:
    df = _make_synthetic_market_df(n_days=40, n_float=1_000_000.0, seed=11)
    # Test extreme turnover regimes: near-zero and >300% intraday churn
    df.loc[5, "volume_shares"] = 1.0
    df.loc[15, "volume_shares"] = 3_500_000.0
    df.loc[25, "volume_shares"] = 0.0

    engine = BaselineHoldingEngine(cost_min=1.0, cost_max=12.0, cost_step=0.05, max_age_days=30, alpha=1.5)
    res = engine.reconstruct(df)

    assert (res.cost_marginal_history >= 0.0).all()
    assert (res.age_marginal_history >= 0.0).all()
    assert (res.metrics_df["unknown_shares"] >= 0.0).all()
    snap_end = res.query_state(include_joint_2d=True)
    assert snap_end.joint_2d_shares is not None and (snap_end.joint_2d_shares >= 0.0).all()


def test_zero_volume_cost_invariant_and_age_advances() -> None:
    df = _make_synthetic_market_df(n_days=20, n_float=1_000_000.0, seed=19)
    # Days 10, 11, 12 have strictly zero volume
    df.loc[10:12, "volume_shares"] = 0.0
    for idx in (10, 11, 12):
        px = float(df.loc[9, "close_raw"])
        df.loc[idx, ["open_raw", "high_raw", "low_raw", "close_raw"]] = px

    engine = BaselineHoldingEngine(cost_min=1.0, cost_max=12.0, cost_step=0.02, max_age_days=50)
    res = engine.reconstruct(df)

    s9 = res.query_state(df.loc[9, "trade_date"], include_joint_2d=True)
    s10 = res.query_state(df.loc[10, "trade_date"], include_joint_2d=True)
    s12 = res.query_state(df.loc[12, "trade_date"], include_joint_2d=True)

    # Cost distribution and unknown inventory must remain 100% invariant
    np.testing.assert_allclose(s10.cost_shares, s9.cost_shares, rtol=1e-14, atol=1e-12)
    np.testing.assert_allclose(s12.cost_shares, s9.cost_shares, rtol=1e-14, atol=1e-12)
    assert np.isclose(s12.unknown_shares, s9.unknown_shares, rtol=1e-14)
    assert np.isclose(s12.mean_cost_eur, s9.mean_cost_eur, rtol=1e-14)

    # Holding ages must shift strictly by +1 day per zero-volume session (and age 0 has 0 shares)
    assert s10.age_shares[0] == 0.0
    np.testing.assert_allclose(s10.age_shares[1:25], s9.age_shares[0:24], rtol=1e-14, atol=1e-12)
    assert np.isclose(s12.mean_age_days, s9.mean_age_days + 3.0, rtol=1e-12)


@pytest.mark.parametrize("method", ["triangular", "uniform", "close"])
def test_new_chips_strictly_within_daily_price_range(method: str) -> None:
    centers, edges = make_cost_grid(1.0, 10.0, 0.02)
    low, high, close = 4.23, 4.67, 4.51
    dist = build_daily_price_distribution(low=low, high=high, close=close, cost_edges=edges, method=method, vwap=4.48)

    assert np.isclose(dist.sum(), 1.0, rtol=1e-14)
    assert (dist >= 0.0).all()

    # Every bin completely disjoint from [low, high] must have strictly 0 mass
    bin_lows = edges[:-1]
    bin_highs = edges[1:]
    disjoint = (bin_highs <= low) | (bin_lows >= high)
    assert np.all(dist[disjoint] == 0.0)

    # Also test degenerate flat bar Low == High
    flat_dist = build_daily_price_distribution(low=5.10, high=5.10, close=5.10, cost_edges=edges, method=method)
    assert np.isclose(flat_dist.sum(), 1.0, rtol=1e-14)
    assert np.count_nonzero(flat_dist) == 1


def test_split_economic_value_invariance_and_dividend_independence() -> None:
    centers, _ = make_cost_grid(0.50, 25.00, 0.02)
    rng = np.random.default_rng(123)
    grid = np.zeros((len(centers), 20), dtype=np.float64)
    # Populate arbitrary non-grid-aligned rows between €4.00 and €12.00
    active_mask = (centers >= 4.0) & (centers <= 12.0)
    grid[active_mask, :10] = rng.uniform(0.0, 500.0, size=(active_mask.sum(), 10))

    pre_shares = float(grid.sum())
    pre_economic_value = float(np.dot(grid.sum(axis=1), centers))

    for split_ratio in (2.0, 3.0, 0.5):
        remapped = apply_split_barycentric_2d(grid, cost_centers=centers, split_ratio=split_ratio)
        post_shares = float(remapped.sum())
        post_economic_value = float(np.dot(remapped.sum(axis=1), centers))
        assert (remapped >= 0.0).all()
        assert np.isclose(post_shares, pre_shares * split_ratio, rtol=1e-12)
        assert np.isclose(post_economic_value, pre_economic_value, rtol=1e-12)

    # Verify end-to-end engine across a 2-for-1 split with zero volume on split day preserves economic value
    df = _make_synthetic_market_df(n_days=15, n_float=1_000_000.0, seed=99)
    df.loc[10:, ["open_raw", "high_raw", "low_raw", "close_raw"]] *= 0.5
    df.loc[10:, "effective_float_shares"] = 2_000_000.0
    df.loc[10, "split_ratio"] = 2.0
    df.loc[10, "volume_shares"] = 0.0  # Isolate pure split transformation on day 10

    engine = BaselineHoldingEngine(cost_min=0.5, cost_max=15.0, cost_step=0.02, max_age_days=30)
    res = engine.reconstruct(df)
    s_pre = res.query_state(df.loc[9, "trade_date"])
    s_post = res.query_state(df.loc[10, "trade_date"])
    assert np.isclose(s_post.known_shares, 2.0 * s_pre.known_shares, rtol=1e-12)
    assert np.isclose(s_post.known_total_cost_eur, s_pre.known_total_cost_eur, rtol=1e-12)
    assert np.isclose(s_post.mean_cost_eur, 0.5 * s_pre.mean_cost_eur, rtol=1e-12)

    # Verify cash dividends do NOT alter reconstructed cost basis (Spec Section 3.2)
    raw_ohlcv = pd.DataFrame(
        {
            "local_timestamp": pd.date_range("2021-03-01", periods=10, freq="B", tz="Europe/Helsinki"),
            "Open": np.linspace(4.0, 4.5, 10),
            "High": np.linspace(4.1, 4.6, 10),
            "Low": np.linspace(3.9, 4.4, 10),
            "Close": np.linspace(4.05, 4.55, 10),
            "Volume": np.full(10, 50_000.0),
            "Dividends": np.zeros(10),
            "Stock Splits": np.zeros(10),
        }
    )
    raw_ohlcv_div = raw_ohlcv.copy()
    raw_ohlcv_div.loc[5, "Dividends"] = 0.40

    raw_shares = pd.DataFrame(
        {
            "economic_date": ["2020-12-31"],
            "available_date": ["2020-12-31"],
            "shares_issued": [1_000_000],
            "treasury_shares": [0],
            "effective_float_shares": [1_000_000],
            "source": ["test"],
        }
    )
    clean_no_div, _ = clean_nokia_phase1_data(raw_ohlcv, raw_shares, exclude_incomplete_intraday_bar=False)
    clean_with_div, _ = clean_nokia_phase1_data(raw_ohlcv_div, raw_shares, exclude_incomplete_intraday_bar=False)

    r_no_div = engine.reconstruct(clean_no_div).query_state()
    r_with_div = engine.reconstruct(clean_with_div).query_state()
    np.testing.assert_allclose(r_with_div.cost_shares, r_no_div.cost_shares, rtol=1e-14)
    assert clean_with_div["total_return_index"].iloc[-1] > clean_no_div["total_return_index"].iloc[-1]


def test_missing_volume_never_filled_with_zero_and_raw_immutability(tmp_path: Path) -> None:
    # 1. Raw immutability guard
    dummy_raw = tmp_path / "immutable.parquet"
    dummy_raw.write_bytes(b"raw_bytes")
    with pytest.raises(FileExistsError):
        _guard_immutable(dummy_raw, allow_overwrite=False)

    # 2. Missing volume & corrupted zero-volume-with-price-range must remain NaN, never 0
    raw_ohlcv = pd.DataFrame(
        {
            "local_timestamp": pd.date_range("2022-05-02", periods=6, freq="B", tz="Europe/Helsinki"),
            "Open": [5.0, 5.1, 5.2, 5.2, 5.3, 5.4],
            "High": [5.2, 5.4, 5.5, 5.2, 5.5, 5.6],
            "Low": [4.9, 5.0, 5.1, 5.2, 5.2, 5.3],
            "Close": [5.1, 5.3, 5.4, 5.2, 5.4, 5.5],
            # Index 1 has NaN volume; Index 2 has 0 volume despite High(5.5) > Low(5.1) -> corrupted!
            # Index 3 has legitimate 0 volume halt with O=H=L=C=5.2.
            "Volume": [10_000.0, np.nan, 0.0, 0.0, 12_000.0, 15_000.0],
            "Dividends": np.zeros(6),
            "Stock Splits": np.zeros(6),
        }
    )
    raw_shares = pd.DataFrame(
        {
            "economic_date": ["2021-12-31"],
            "available_date": ["2021-12-31"],
            "shares_issued": [1_000_000],
            "treasury_shares": [0],
            "effective_float_shares": [1_000_000],
            "source": ["test"],
        }
    )
    cleaned, summary = clean_nokia_phase1_data(raw_ohlcv, raw_shares, exclude_incomplete_intraday_bar=False)

    assert np.isnan(cleaned.loc[1, "volume_shares"])
    assert np.isnan(cleaned.loc[2, "volume_shares"])
    assert cleaned.loc[3, "volume_shares"] == 0.0
    assert summary["missing_or_corrupted_volume_count"] == 2
    assert summary["valid_zero_volume_halt_count"] == 1

    engine = BaselineHoldingEngine(cost_min=1.0, cost_max=10.0, cost_step=0.05, max_age_days=20)
    res = engine.reconstruct(cleaned)

    s1 = res.query_state(cleaned.loc[1, "trade_date"])
    s3 = res.query_state(cleaned.loc[3, "trade_date"])
    s5 = res.query_state(cleaned.loc[5, "trade_date"])
    assert not s1.is_reliable
    assert s3.is_reliable
    assert s5.has_prior_missing_bar_gap


def test_strict_no_lookahead_truncation_invariance() -> None:
    raw_ohlcv = pd.DataFrame(
        {
            "local_timestamp": pd.date_range("2021-01-04", periods=30, freq="B", tz="Europe/Helsinki"),
            "Open": np.linspace(6.0, 8.0, 30),
            "High": np.linspace(6.2, 8.3, 30),
            "Low": np.linspace(5.8, 7.8, 30),
            "Close": np.linspace(6.1, 8.1, 30),
            "Volume": np.full(30, 25_000.0),
            "Dividends": np.zeros(30),
            "Stock Splits": np.zeros(30),
        }
    )
    # Inject future dividend at index 20 and future 2-for-1 split at index 25
    raw_ohlcv.loc[20, "Dividends"] = 0.50
    raw_ohlcv.loc[25, "Stock Splits"] = 2.0
    raw_ohlcv.loc[25:, ["Open", "High", "Low", "Close"]] *= 0.5

    # Inject a future share issuance available only at 2021-02-05 (after cut date 2021-01-22)
    raw_shares = pd.DataFrame(
        {
            "economic_date": ["2020-12-31", "2021-02-05"],
            "available_date": ["2020-12-31", "2021-02-05"],
            "shares_issued": [1_000_000, 1_500_000],
            "treasury_shares": [0, 0],
            "effective_float_shares": [1_000_000, 1_500_000],
            "source": ["test", "test"],
        }
    )

    cut_idx = 14  # 2021-01-22
    clean_full, _ = clean_nokia_phase1_data(raw_ohlcv, raw_shares, exclude_incomplete_intraday_bar=False)
    clean_trunc, _ = clean_nokia_phase1_data(
        raw_ohlcv.iloc[: cut_idx + 1].copy(),
        raw_shares,
        exclude_incomplete_intraday_bar=False,
    )

    # Fixed grid so grid auto-expansion cannot leak future min/max bounds
    engine = BaselineHoldingEngine(
        cost_min=1.0,
        cost_max=12.0,
        cost_step=0.02,
        max_age_days=50,
        auto_expand_grid=False,
    )
    res_full = engine.reconstruct(clean_full)
    res_trunc = engine.reconstruct(clean_trunc)

    cut_date = clean_trunc["trade_date"].iloc[-1]
    snap_from_full = res_full.query_state(cut_date, include_joint_2d=True)
    snap_from_trunc = res_trunc.query_state(cut_date, include_joint_2d=True)

    np.testing.assert_allclose(snap_from_full.cost_shares, snap_from_trunc.cost_shares, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(snap_from_full.age_shares, snap_from_trunc.age_shares, rtol=0.0, atol=1e-14)
    assert snap_from_full.joint_2d_shares is not None and snap_from_trunc.joint_2d_shares is not None
    np.testing.assert_allclose(snap_from_full.joint_2d_shares, snap_from_trunc.joint_2d_shares, rtol=0.0, atol=1e-14)
    assert np.isclose(snap_from_full.unknown_shares, snap_from_trunc.unknown_shares, rtol=0.0, atol=1e-14)
    assert np.isclose(
        clean_full.loc[cut_idx, "total_return_index"],
        clean_trunc.loc[cut_idx, "total_return_index"],
        rtol=0.0,
        atol=1e-14,
    )


def test_deterministic_reproducibility_and_sensitivity_traceability() -> None:
    df = _make_synthetic_market_df(n_days=50, n_float=2_000_000.0, seed=314)
    engine1 = BaselineHoldingEngine(cost_min=1.0, cost_max=12.0, cost_step=0.02, max_age_days=60, alpha=1.0)
    engine2 = BaselineHoldingEngine(cost_min=1.0, cost_max=12.0, cost_step=0.02, max_age_days=60, alpha=1.0)

    r1 = engine1.reconstruct(df)
    r2 = engine2.reconstruct(df)
    np.testing.assert_array_equal(r1.cost_marginal_history, r2.cost_marginal_history)
    np.testing.assert_array_equal(r1.age_marginal_history, r2.age_marginal_history)

    # Verify analytical unknown inventory product S_0(t) = prod (1 - u_j)
    u_vec = 1.0 - np.exp(-1.0 * (df["volume_shares"].to_numpy() / df["effective_float_shares"].to_numpy()))
    expected_s0 = np.cumprod(1.0 - u_vec)
    np.testing.assert_allclose(r1.metrics_df["unknown_ratio"].to_numpy(), expected_s0, rtol=1e-13)

    # Verify sensitivity ensemble ordering: higher alpha -> faster decay of unknown_ratio
    ensemble, env_df = run_sensitivity_ensemble(
        df=df,
        alphas=[0.5, 1.0, 1.5],
        price_distributions=["triangular", "uniform", "close"],
        cost_min=1.0,
        cost_max=12.0,
        cost_step=0.02,
        max_age_days=60,
    )
    assert len(ensemble) == 9
    u_low_alpha = ensemble[(0.5, "triangular")].metrics_df["unknown_ratio"].iloc[-1]
    u_mid_alpha = ensemble[(1.0, "triangular")].metrics_df["unknown_ratio"].iloc[-1]
    u_high_alpha = ensemble[(1.5, "triangular")].metrics_df["unknown_ratio"].iloc[-1]
    assert u_low_alpha > u_mid_alpha > u_high_alpha
    assert (env_df["mean_cost_eur_spread"] >= 0.0).all()


def test_fetched_at_utc_prevents_partial_intraday_bar_leakage_and_2d_diagnostics() -> None:
    from visualization.phase1_plots import compute_joint_2d_diagnostics

    # Bar 2 is 2023-06-05 (close 18:30 Europe/Helsinki = 15:30 UTC in EEST summer time).
    # If snapshot was fetched at 12:00 UTC on 2023-06-05, Bar 2 must be dropped even when cleaned years later!
    raw_ohlcv = pd.DataFrame(
        {
            "local_timestamp": pd.to_datetime(
                ["2023-06-01", "2023-06-02", "2023-06-05"]
            ).tz_localize("Europe/Helsinki"),
            "Open": [3.80, 3.85, 3.90],
            "High": [3.90, 3.95, 4.00],
            "Low": [3.75, 3.80, 3.88],
            "Close": [3.85, 3.90, 3.96],
            "Volume": [100_000.0, 120_000.0, 40_000.0],
            "Dividends": [0.0, 0.0, 0.0],
            "Stock Splits": [0.0, 0.0, 0.0],
            "fetched_at_utc": ["2023-06-05T12:00:00+00:00"] * 3,
        }
    )
    raw_shares = pd.DataFrame(
        {
            "economic_date": ["2022-12-31"],
            "available_date": ["2022-12-31"],
            "shares_issued": [1_000_000],
            "treasury_shares": [0],
            "effective_float_shares": [1_000_000],
            "source": ["test"],
        }
    )
    cleaned, summary = clean_nokia_phase1_data(raw_ohlcv, raw_shares, exclude_incomplete_intraday_bar=True)
    assert list(cleaned["trade_date"]) == ["2023-06-01", "2023-06-02"]
    assert summary["dropped_incomplete_intraday_dates"] == ["2023-06-05"]

    # Verify 2D conditional diagnostics exact math
    cost_centers = np.array([3.0, 5.0, 8.0])
    age_axis = np.arange(101, dtype=np.float64)
    j2d = np.zeros((3, 101), dtype=np.float64)
    j2d[0, 10] = 200.0   # in profit (<=6.0), short age (<=60d)
    j2d[1, 100] = 600.0  # in profit (<=6.0), long age (100d)
    j2d[2, 30] = 200.0   # in loss (>6.0), short age (30d)
    diag = compute_joint_2d_diagnostics(j2d, cost_centers, age_axis, close_price=6.0)
    assert np.isclose(diag["short_60d_profit_pct"], 20.0)
    assert np.isclose(diag["short_60d_loss_pct"], 20.0)
    assert np.isclose(diag["profit_mean_age_days"], (200.0 * 10.0 + 600.0 * 100.0) / 800.0)
    assert np.isclose(diag["loss_mean_age_days"], 30.0)

