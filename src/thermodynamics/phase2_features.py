"""Strictly causal Phase 2 feature & target engineering for MHD-TR Thermal Risk & Distribution Model.

Extracts four interpretable physical feature groups from daily market & 2D holding phase-space data:
1. Static 2D Phase-Space Potential: profit ratio, price-to-mean-cost premium/underwater split,
   <=60d short-age profit crowding, and dimensionless entropy cost spread.
2. Dynamic 2D Phase-Space Flux (Delta C_t): young-chip influx velocity, short-age crowding surge,
   price-vs-cost migration lag (hollow surge detector), 10% downside support cushion (vacuum fragility),
   10% overhead young trapped supply, and log asymmetric supply impedance.
3. Market Effective Temperature (T_t): 20d Parkinson intraday range volatility, 20d return volatility,
   log abnormal effective turnover (5d vs 120d), and causal expanding thermal Z-score / percentile.
4. Microstructure Carrying Capacity / Illiquidity (Lambda_t): log 20d Amihud illiquidity (% move per €1M)
   and acute illiquidity surge (20d vs 60d).

Guarantees zero look-ahead bias: every feature at index t depends strictly on observations <= t.
Forward targets at index t use strictly future indices [t + 1 .. t + horizon_days].
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from holdings.baseline import (
    BaselineHoldingEngine,
    _UniformRingState,
    _advance_ring_state_step,
    _compute_cost_metrics_from_marginal,
)


def _sub_bin_interval_mass(
    shares_vec: np.ndarray,
    cost_edges: np.ndarray,
    lo_price: float,
    hi_price: float,
) -> float:
    """Compute exact continuous-interpolated share mass inside [lo_price, hi_price]."""
    if np.isnan(lo_price) or np.isnan(hi_price) or hi_price <= lo_price:
        return 0.0
    bin_lows = cost_edges[:-1]
    bin_highs = cost_edges[1:]
    widths = bin_highs - bin_lows
    overlap = np.clip(np.minimum(bin_highs, hi_price) - np.maximum(bin_lows, lo_price), 0.0, widths)
    frac = overlap / widths
    return float(np.dot(shares_vec, frac))


def _causal_expanding_zscore_and_pct(
    series: np.ndarray,
    min_periods: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal expanding Z-score and percentile [0, 100] in O(T log T) with zero look-ahead."""
    from bisect import bisect_right, insort

    n = len(series)
    z_out = np.full(n, np.nan, dtype=np.float64)
    pct_out = np.full(n, np.nan, dtype=np.float64)

    sorted_vals: list[float] = []
    running_sum = 0.0
    running_sq = 0.0

    for t in range(n):
        val = float(series[t])
        if np.isnan(val):
            continue
        insort(sorted_vals, val)
        running_sum += val
        running_sq += val * val
        cnt = len(sorted_vals)
        if cnt >= min_periods:
            mean_v = running_sum / cnt
            var_v = max((running_sq / cnt) - mean_v * mean_v, 1e-12)
            z_out[t] = (val - mean_v) / np.sqrt(var_v)
            pct_out[t] = (bisect_right(sorted_vals, val) / float(cnt)) * 100.0

    return z_out, pct_out


def _causal_wilder_rsi(tri: np.ndarray, period: int = 14) -> np.ndarray:
    """Compute strictly causal Wilder RSI on causal total_return_index."""
    n = len(tri)
    rsi = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return rsi

    rets = np.diff(tri) / np.maximum(tri[:-1], 1e-12)
    gains = np.where(np.isnan(rets), 0.0, np.maximum(rets, 0.0))
    losses = np.where(np.isnan(rets), 0.0, np.maximum(-rets, 0.0))

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    denom = avg_gain + avg_loss
    rsi[period] = 50.0 if denom <= 1e-15 else 100.0 * avg_gain / denom

    for i in range(period, len(rets)):
        avg_gain = (avg_gain * (period - 1) + float(gains[i])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[i])) / period
        denom = avg_gain + avg_loss
        rsi[i + 1] = 50.0 if denom <= 1e-15 else 100.0 * avg_gain / denom

    return rsi


def build_phase2_feature_table(
    cleaned_df: pd.DataFrame,
    alpha: float = 1.0,
    price_distribution: str = "triangular",
    cost_min: float = 1.00,
    cost_max: float = 13.00,
    cost_step: float = 0.02,
    max_age_days: int = 1250,
    warmup_threshold: float = 0.05,
    horizon_days: int = 20,
    drawdown_threshold: float = 0.10,
    auto_expand_grid: bool = True,
) -> pd.DataFrame:
    """Construct complete Phase 2 daily feature & forward-target DataFrame without look-ahead."""
    if cleaned_df.empty:
        raise ValueError("cleaned_df cannot be empty.")

    work_df = cleaned_df.reset_index(drop=True).copy()
    n_steps = len(work_df)

    engine = BaselineHoldingEngine(
        cost_min=cost_min,
        cost_max=cost_max,
        cost_step=cost_step,
        max_age_days=max_age_days,
        alpha=alpha,
        price_distribution=price_distribution,
        warmup_threshold=warmup_threshold,
        auto_expand_grid=auto_expand_grid,
        store_checkpoints=False,
    )
    cost_centers, cost_edges = engine._resolve_cost_grid_for_data(work_df)
    n_cost = len(cost_centers)
    step_eur = float(cost_centers[1] - cost_centers[0])

    state = _UniformRingState(
        cost_sh=np.zeros(n_cost, dtype=np.float64),
        tail_cost_sh=np.zeros(n_cost, dtype=np.float64),
        age_sh=np.zeros(max_age_days + 1, dtype=np.float64),
        cohort_d=np.zeros((max_age_days, n_cost), dtype=np.float64),
        head=0,
        unknown_shares=float(work_df.loc[0, "effective_float_shares"]),
    )

    splits_arr = work_df.get("split_ratio", pd.Series(1.0, index=work_df.index)).to_numpy(dtype=np.float64)
    float_arr = work_df["effective_float_shares"].to_numpy(dtype=np.float64)
    valid_arr = work_df.get(
        "is_valid_market_bar",
        work_df["volume_shares"].notna() & work_df["close_raw"].notna(),
    ).to_numpy(dtype=bool)
    vol_arr = work_df["volume_shares"].to_numpy(dtype=np.float64)
    low_arr = work_df["low_raw"].to_numpy(dtype=np.float64)
    high_arr = work_df["high_raw"].to_numpy(dtype=np.float64)
    close_arr = work_df["close_raw"].to_numpy(dtype=np.float64)
    vwap_arr = work_df["vwap_raw"].to_numpy(dtype=np.float64) if "vwap_raw" in work_df.columns else None

    if "total_return_index" in work_df.columns:
        tri_arr = work_df["total_return_index"].to_numpy(dtype=np.float64)
    else:
        cum_sp = np.cumprod(np.where(np.isnan(splits_arr), 1.0, splits_arr))
        tri_arr = close_arr * cum_sp

    # Preallocate exact 2D phase-space state arrays
    u_arr = np.full(n_steps, np.nan, dtype=np.float64)
    unk_ratio_arr = np.full(n_steps, np.nan, dtype=np.float64)
    warmup_arr = np.zeros(n_steps, dtype=bool)
    mean_cost_arr = np.full(n_steps, np.nan, dtype=np.float64)
    profit_ratio_arr = np.full(n_steps, np.nan, dtype=np.float64)
    conc_90_arr = np.full(n_steps, np.nan, dtype=np.float64)
    entropy_spread_ratio_arr = np.full(n_steps, np.nan, dtype=np.float64)
    young_20d_weight_arr = np.full(n_steps, np.nan, dtype=np.float64)
    short_20d_prof_arr = np.full(n_steps, np.nan, dtype=np.float64)
    short_60d_prof_arr = np.full(n_steps, np.nan, dtype=np.float64)
    short_60d_loss_arr = np.full(n_steps, np.nan, dtype=np.float64)
    support_10pct_arr = np.full(n_steps, np.nan, dtype=np.float64)
    overhead_young_10pct_arr = np.full(n_steps, np.nan, dtype=np.float64)

    age_idx_135 = np.arange(min(136, max_age_days), dtype=np.int64)
    c_min_edge = float(cost_edges[0])
    c_max_edge = float(cost_edges[-1])

    for t in range(n_steps):
        sp_t = 1.0 if t == 0 else float(splits_arr[t])
        vwap_v = float(vwap_arr[t]) if (vwap_arr is not None and not np.isnan(vwap_arr[t])) else None
        _, u_t, bar_ok = _advance_ring_state_step(
            state=state,
            split_ratio=sp_t,
            n_t=float(float_arr[t]),
            is_valid_bar=bool(valid_arr[t]),
            vol=float(vol_arr[t]),
            low_px=float(low_arr[t]),
            high_px=float(high_arr[t]),
            close_px=float(close_arr[t]),
            vwap_px=vwap_v,
            cost_centers=cost_centers,
            cost_edges=cost_edges,
            alpha=alpha,
            price_distribution=price_distribution,
            share_change_policy="pro_rata",
        )
        u_arr[t] = u_t
        n_t = float(float_arr[t])
        unk_r = float(state.unknown_shares / n_t)
        unk_ratio_arr[t] = unk_r
        warmup_arr[t] = bool(unk_r < warmup_threshold)

        known_sh = float(state.cost_sh.sum())
        px_t = float(close_arr[t]) if bar_ok else np.nan
        if known_sh <= 1e-12 or np.isnan(px_t):
            continue

        (
            _,
            mean_c,
            _,
            prof_r,
            _,
            _,
            _,
            _,
            _,
            conc_90,
            _,
            _,
        ) = _compute_cost_metrics_from_marginal(
            cost_shares=state.cost_sh,
            cost_centers=cost_centers,
            cost_edges=cost_edges,
            current_price=px_t,
        )
        mean_cost_arr[t] = mean_c
        profit_ratio_arr[t] = prof_r
        conc_90_arr[t] = conc_90

        # Scale-free differential entropy spread ratio: exp(H_diff) / mean_cost (100% grid-bound invariant!)
        p_vec = state.cost_sh / known_sh
        nz = p_vec > 1e-15
        h_diff = -float(np.dot(p_vec[nz], np.log(p_vec[nz] / step_eur)))
        entropy_spread_ratio_arr[t] = float(np.exp(h_diff) / max(mean_c, 1e-9))

        # Exact O(M) 2D cohort slices for a <= 20, a <= 60, and a <= 135
        slots_135 = (state.head - age_idx_135) % max_age_days
        w_135 = state.age_sh[: len(age_idx_135)]
        w_20 = w_135[: min(21, len(w_135))]
        w_60 = w_135[: min(61, len(w_135))]

        cost_20 = w_20 @ state.cohort_d[slots_135[: len(w_20)]]
        cost_60 = w_60 @ state.cohort_d[slots_135[: len(w_60)]]
        cost_135 = w_135 @ state.cohort_d[slots_135]

        young_20d_weight_arr[t] = float(w_20.sum() / known_sh)
        sh_prof_20 = _sub_bin_interval_mass(cost_20, cost_edges, c_min_edge, px_t)
        sh_prof_60 = _sub_bin_interval_mass(cost_60, cost_edges, c_min_edge, px_t)
        sh_loss_60 = float(max(0.0, w_60.sum() - sh_prof_60))

        short_20d_prof_arr[t] = sh_prof_20 / known_sh
        short_60d_prof_arr[t] = sh_prof_60 / known_sh
        short_60d_loss_arr[t] = sh_loss_60 / known_sh

        # 10% immediate downside support cushion vs 10% overhead young (<=135d) trapped resistance
        sh_sup_10 = _sub_bin_interval_mass(state.cost_sh, cost_edges, 0.90 * px_t, px_t)
        sh_ovh_10 = _sub_bin_interval_mass(cost_135, cost_edges, px_t, min(c_max_edge, 1.10 * px_t))
        support_10pct_arr[t] = sh_sup_10 / known_sh
        overhead_young_10pct_arr[t] = sh_ovh_10 / known_sh

    # Price, Volatility, Temperature & Illiquidity time-series features (strictly causal)
    tri_s = pd.Series(tri_arr)
    ret_1d = tri_s.pct_change(1).to_numpy(dtype=np.float64)
    ret_5d = tri_s.pct_change(5).to_numpy(dtype=np.float64)
    ret_20d = tri_s.pct_change(20).to_numpy(dtype=np.float64)
    ret_60d = tri_s.pct_change(60).to_numpy(dtype=np.float64)
    rsi_14d = _causal_wilder_rsi(tri_arr, period=14)
    rsi_centered = (rsi_14d - 50.0) / 50.0

    vol_20d_ann = pd.Series(ret_1d).rolling(20, min_periods=20).std().to_numpy(dtype=np.float64) * np.sqrt(252.0)
    hl_log_sq = np.where(
        (high_arr > 0.0) & (low_arr > 0.0) & (high_arr >= low_arr),
        np.square(np.log(high_arr / low_arr)),
        np.nan,
    )
    parkinson_vol_20d = np.sqrt(
        (252.0 / (4.0 * np.log(2.0)))
        * pd.Series(hl_log_sq).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    )

    u_s = pd.Series(u_arr)
    u_ma5 = u_s.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
    u_ma120 = u_s.rolling(120, min_periods=60).mean().to_numpy(dtype=np.float64)
    abnormal_turnover_log = np.log((u_ma5 + 1e-6) / (u_ma120 + 1e-6))

    # Causal expanding Z-scores for composite Market Effective Temperature T_t
    pk_z, _ = _causal_expanding_zscore_and_pct(parkinson_vol_20d, min_periods=120)
    ab_tau_z, _ = _causal_expanding_zscore_and_pct(abnormal_turnover_log, min_periods=120)
    raw_temp = 0.65 * pk_z + 0.35 * ab_tau_z
    thermal_z, thermal_temp_pct = _causal_expanding_zscore_and_pct(raw_temp, min_periods=120)

    # Microstructure Amihud illiquidity: |r_t| / (Turnover_EUR_Millions)
    typical_px = (high_arr + low_arr + close_arr) / 3.0
    turnover_eur_m = (vol_arr * typical_px) / 1e6
    daily_illiq = np.where(turnover_eur_m > 1e-6, np.abs(ret_1d) / turnover_eur_m, np.nan)
    illiq_s = pd.Series(daily_illiq)
    amihud_20 = illiq_s.rolling(20, min_periods=15).mean().to_numpy(dtype=np.float64)
    amihud_60 = illiq_s.rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    amihud_illiq_20d_log = np.log(amihud_20 + 1e-6)
    amihud_surge_20d = amihud_illiq_20d_log - np.log(amihud_60 + 1e-6)

    # Derived 1D & 2D Phase-Space Potential + Flux features
    price_to_mean_cost = (close_arr - mean_cost_arr) / mean_cost_arr
    mean_cost_growth_20d = pd.Series(mean_cost_arr).pct_change(20).to_numpy(dtype=np.float64)
    cost_lag_divergence_20d = ret_20d - mean_cost_growth_20d

    young_20d_flux_10d = pd.Series(young_20d_weight_arr).diff(10).to_numpy(dtype=np.float64)
    crowding_flux_10d = pd.Series(short_60d_prof_arr).diff(10).to_numpy(dtype=np.float64)
    vacuum_fragility = -np.log(support_10pct_arr + 0.02)
    asymmetric_impedance_log = np.log((overhead_young_10pct_arr + 0.01) / (support_10pct_arr + 0.01))

    # Dual-Channel Decomposition Basis (resolves U-shape between Bull Overheating vs Bear Panic!)
    overheat_cost_premium = np.maximum(0.0, price_to_mean_cost)
    bear_underwater_depth = np.maximum(0.0, -price_to_mean_cost)
    overheat_hollow_surge = np.maximum(0.0, cost_lag_divergence_20d)
    pos_temp = np.maximum(0.0, np.nan_to_num(thermal_z, nan=0.0))
    overheat_thermal_interaction = np.where(
        np.isnan(short_60d_prof_arr) | np.isnan(thermal_z),
        np.nan,
        (short_60d_prof_arr + 0.5 * overheat_cost_premium) * pos_temp,
    )
    bear_panic_interaction = np.where(
        np.isnan(profit_ratio_arr) | np.isnan(thermal_z),
        np.nan,
        np.maximum(0.0, 0.45 - profit_ratio_arr) * pos_temp,
    )

    # Strictly future targets over [t + 1 .. t + horizon_days] (NaN on final `horizon_days` rows)
    fwd_ret_h = np.full(n_steps, np.nan, dtype=np.float64)
    fwd_max_dd_close_h = np.full(n_steps, np.nan, dtype=np.float64)
    fwd_max_dd_low_h = np.full(n_steps, np.nan, dtype=np.float64)
    tri_low_arr = tri_arr * np.where(close_arr > 0.0, low_arr / close_arr, 1.0)

    for t in range(n_steps - horizon_days):
        base_tri = tri_arr[t]
        if np.isnan(base_tri) or base_tri <= 0.0:
            continue
        future_slice_close = tri_arr[t + 1 : t + 1 + horizon_days]
        future_slice_low = tri_low_arr[t + 1 : t + 1 + horizon_days]
        if np.any(np.isnan(future_slice_close)):
            continue
        fwd_ret_h[t] = float(future_slice_close[-1] / base_tri - 1.0)
        fwd_max_dd_close_h[t] = float(np.min(future_slice_close) / base_tri - 1.0)
        fwd_max_dd_low_h[t] = float(np.min(future_slice_low) / base_tri - 1.0)

    target_dd_event = np.where(
        np.isnan(fwd_max_dd_close_h),
        np.nan,
        (fwd_max_dd_close_h <= -abs(drawdown_threshold)).astype(np.float64),
    )

    out_df = pd.DataFrame(
        {
            "trade_date": work_df["trade_date"].astype(str),
            "close_raw": close_arr,
            "total_return_index": tri_arr,
            "effective_float_shares": float_arr,
            "unknown_ratio": unk_ratio_arr,
            "warmup_complete": warmup_arr,
            "is_valid_market_bar": valid_arr,
            # Baseline technical & microstructure features
            "ret_5d": ret_5d,
            "ret_20d": ret_20d,
            "ret_60d": ret_60d,
            "rsi_14d": rsi_14d,
            "rsi_centered": rsi_centered,
            "vol_20d_ann": vol_20d_ann,
            "parkinson_vol_20d": parkinson_vol_20d,
            "abnormal_turnover_log": abnormal_turnover_log,
            "thermal_z": thermal_z,
            "thermal_temp_pct": thermal_temp_pct,
            "amihud_illiq_20d_log": amihud_illiq_20d_log,
            "amihud_surge_20d": amihud_surge_20d,
            # 1D Holding features
            "mean_cost_eur": mean_cost_arr,
            "profit_ratio": profit_ratio_arr,
            "price_to_mean_cost": price_to_mean_cost,
            "overheat_cost_premium": overheat_cost_premium,
            "bear_underwater_depth": bear_underwater_depth,
            "cost_concentration_90": conc_90_arr,
            "entropy_spread_ratio": entropy_spread_ratio_arr,
            # 2D (Cost x Age) Phase-Space & Flux features
            "young_20d_weight": young_20d_weight_arr,
            "short_20d_profit_crowding": short_20d_prof_arr,
            "short_60d_profit_crowding": short_60d_prof_arr,
            "short_60d_loss_trapped": short_60d_loss_arr,
            "support_cushion_10pct": support_10pct_arr,
            "overhead_young_supply_10pct": overhead_young_10pct_arr,
            "vacuum_fragility": vacuum_fragility,
            "asymmetric_impedance_log": asymmetric_impedance_log,
            "young_20d_flux_10d": young_20d_flux_10d,
            "crowding_flux_10d": crowding_flux_10d,
            "cost_lag_divergence_20d": cost_lag_divergence_20d,
            "overheat_hollow_surge": overheat_hollow_surge,
            "overheat_thermal_interaction": overheat_thermal_interaction,
            "bear_panic_interaction": bear_panic_interaction,
            # Forward targets (strictly future [t+1 .. t+H])
            "fwd_ret_20d": fwd_ret_h,
            "fwd_max_dd_20d": fwd_max_dd_close_h,
            "fwd_intraday_max_dd_20d": fwd_max_dd_low_h,
            "target_dd_20d_gt10": target_dd_event,
        }
    )
    return out_df
