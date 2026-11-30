"""Phase 1 Baseline Market Holding Reconstruction Engine (Uniform Poisson Turnover).

Strictly implements MHD-TR Technical Specification Sections 5.1, 5.2, 5.3, 5.5, 5.6, 9, and 12:
- Evolves 2D holding distribution C_t(c, a) + explicit Unknown Inventory U_t in exact linear O(T * (M + A)) complexity
  (Section 5.3: "基础模型计算复杂度应尽量保持线性，并支持向量化") via an exact cohort ring buffer + absorbing tail vector,
  mathematically identical to full O(T * M * A) 2D grid updates to machine precision (~1e-15).
- Preserves exact share conservation (U_t + sum_{c,a} C_t(c,a) == N_t) and non-negativity.
- Preserves exact economic holding value across stock splits via moment-preserving barycentric remapping.
- Never fabricates turnover on missing/corrupted bars; never conflates Unknown Inventory into mean/total cost.
- Supports arbitrary historical date state queries and multi-parameter sensitivity envelopes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from holdings.distribution import build_daily_price_distribution, make_cost_grid


@dataclass(frozen=True)
class HoldingSnapshot:
    """Queryable market holding state at a single historical date (Output 1 data contract)."""

    trade_date: str
    close_time_utc: str
    venue: str
    currency: str
    coverage_mode: str
    alpha: float
    price_distribution: str
    share_change_policy: str
    is_reliable: bool
    has_prior_missing_bar_gap: bool
    warmup_complete: bool

    # Observed market quantities
    close_price_eur: float
    effective_float_shares: float
    market_cap_eur: float
    daily_volume_shares: float
    observed_turnover_tau: float

    # Estimated holding state summary (strictly separating known vs unknown inventory)
    effective_turnover_u: float
    known_shares: float
    unknown_shares: float
    unknown_ratio: float
    mean_cost_eur: float
    known_total_cost_eur: float
    known_market_value_eur: float
    known_unrealized_pnl_eur: float
    profit_share_ratio_known: float
    loss_share_ratio_known: float
    cost_p05_eur: float
    cost_p50_eur: float
    cost_p95_eur: float
    cost_span_90_eur: float
    cost_concentration_90: float
    cost_std_eur: float
    peak_cost_eur: float
    mean_age_days: float
    median_age_days: float

    # Marginal & optional joint distributions
    cost_centers: np.ndarray
    cost_edges: np.ndarray
    cost_shares: np.ndarray
    cost_density_known: np.ndarray
    age_days_axis: np.ndarray
    age_shares: np.ndarray
    age_density_known: np.ndarray
    age_bucket_summary: list[dict[str, Any]]
    joint_2d_shares: np.ndarray | None = None


@dataclass
class _UniformRingState:
    """Exact O(M + A) factored state for uniform-turnover C_t(c, a) + Unknown Inventory."""

    cost_sh: np.ndarray       # shape (M,)
    tail_cost_sh: np.ndarray  # shape (M,), absorbing tail column a = max_age_days
    age_sh: np.ndarray        # shape (A_max + 1,)
    cohort_d: np.ndarray      # shape (A_max, M), circular buffer of unit cost distributions for 0 <= a < A_max
    head: int                 # slot index in [0, A_max - 1] corresponding to age a = 0
    unknown_shares: float

    def copy(self) -> "_UniformRingState":
        return _UniformRingState(
            cost_sh=self.cost_sh.copy(),
            tail_cost_sh=self.tail_cost_sh.copy(),
            age_sh=self.age_sh.copy(),
            cohort_d=self.cohort_d.copy(),
            head=int(self.head),
            unknown_shares=float(self.unknown_shares),
        )

    def materialize_joint_2d(self) -> np.ndarray:
        """Materialize exact 2D matrix C_t(c, a) of shape (M, A_max + 1)."""
        max_age = self.cohort_d.shape[0]
        n_cost = self.cost_sh.shape[0]
        slots = (self.head - np.arange(max_age, dtype=np.int64)) % max_age
        joint = np.empty((n_cost, max_age + 1), dtype=np.float64)
        joint[:, :max_age] = self.cohort_d[slots].T * self.age_sh[:max_age][None, :]
        joint[:, max_age] = self.tail_cost_sh
        return joint


def apply_split_barycentric_2d(
    grid: np.ndarray,
    cost_centers: np.ndarray,
    split_ratio: float,
) -> np.ndarray:
    """Remap 2D holding grid across a stock split while preserving exact share count and economic value."""
    if split_ratio <= 0.0:
        raise ValueError(f"split_ratio must be strictly positive, got {split_ratio}.")
    if np.isclose(split_ratio, 1.0, rtol=0.0, atol=1e-15):
        return grid.copy()

    n_cost = grid.shape[0]
    step = float(cost_centers[1] - cost_centers[0])
    c_min = float(cost_centers[0])
    c_max = float(cost_centers[-1])

    row_sums = grid.sum(axis=1)
    nonzero_rows = np.flatnonzero(row_sums > 0.0)
    out = np.zeros_like(grid, dtype=np.float64)
    if len(nonzero_rows) == 0:
        return out

    target_costs = cost_centers[nonzero_rows] / split_ratio
    if np.any(target_costs < c_min - 1e-12) or np.any(target_costs > c_max + 1e-12):
        raise ValueError(
            f"Post-split cost range [{target_costs.min():.4f}, {target_costs.max():.4f}] "
            f"exceeds grid centers [{c_min:.4f}, {c_max:.4f}]. Expand cost_grid bounds."
        )

    target_costs = np.clip(target_costs, c_min, c_max)
    frac_idx = (target_costs - c_min) / step
    k_low = np.minimum(np.floor(frac_idx).astype(np.int64), n_cost - 2)
    w_high = frac_idx - k_low
    w_low = 1.0 - w_high

    scaled_rows = grid[nonzero_rows, :] * split_ratio
    np.add.at(out, k_low, scaled_rows * w_low[:, None])
    np.add.at(out, k_low + 1, scaled_rows * w_high[:, None])
    return out


def _advance_ring_state_step(
    state: _UniformRingState,
    split_ratio: float,
    n_t: float,
    is_valid_bar: bool,
    vol: float,
    low_px: float,
    high_px: float,
    close_px: float,
    vwap_px: float | None,
    cost_centers: np.ndarray,
    cost_edges: np.ndarray,
    alpha: float,
    price_distribution: str,
    share_change_policy: str,
) -> tuple[float, float, bool]:
    """Advance _UniformRingState in-place from t-1 to t in O(M + A) operations."""
    max_age = state.cohort_d.shape[0]

    # 1. Corporate split adjustment (preserves exact share count * split_ratio and exact economic value)
    if not np.isnan(split_ratio) and not np.isclose(split_ratio, 1.0, rtol=0.0, atol=1e-15):
        state.cost_sh = apply_split_barycentric_2d(state.cost_sh[:, None], cost_centers, split_ratio)[:, 0]
        state.tail_cost_sh = apply_split_barycentric_2d(state.tail_cost_sh[:, None], cost_centers, split_ratio)[:, 0]
        remapped_cohorts = apply_split_barycentric_2d(state.cohort_d.T, cost_centers, split_ratio) / split_ratio
        state.cohort_d = remapped_cohorts.T
        state.age_sh *= split_ratio
        state.unknown_shares *= split_ratio

    if np.isnan(n_t) or n_t <= 0.0:
        raise ValueError(f"Invalid effective_float_shares ({n_t}).")

    # 2. Pre-trade float share reconciliation (buyback cancellation / issuance)
    current_total = float(state.cost_sh.sum() + state.unknown_shares)
    if current_total > 0.0 and not np.isclose(current_total, n_t, rtol=1e-13, atol=1e-6):
        if share_change_policy == "pro_rata":
            scale = n_t / current_total
            state.cost_sh *= scale
            state.tail_cost_sh *= scale
            state.age_sh *= scale
            state.unknown_shares *= scale
        else:
            raise ValueError(f"Unsupported share_change_policy: {share_change_policy!r}")

    new_head = (state.head + 1) % max_age  # Also equals the oldest slot (currently age = max_age - 1)!
    graduating_shares = float(state.age_sh[max_age - 1])

    # 3. Missing/corrupted bar: do NOT fabricate volume=0 turnover; advance calendar age by +1 day
    if not is_valid_bar or np.isnan(vol):
        if graduating_shares > 0.0:
            state.tail_cost_sh += graduating_shares * state.cohort_d[new_head]
        state.age_sh[max_age] += graduating_shares
        state.age_sh[1:max_age] = state.age_sh[0 : max_age - 1]
        state.age_sh[0] = 0.0
        state.cohort_d[new_head].fill(0.0)
        state.head = new_head
        return np.nan, np.nan, False

    tau_t = vol / n_t
    u_t = float(1.0 - np.exp(-alpha * tau_t))
    surv = 1.0 - u_t

    if u_t == 0.0:
        # Valid zero-volume day: cost distribution strictly invariant, holding age advances +1 day
        if graduating_shares > 0.0:
            state.tail_cost_sh += graduating_shares * state.cohort_d[new_head]
        state.age_sh[max_age] += graduating_shares
        state.age_sh[1:max_age] = state.age_sh[0 : max_age - 1]
        state.age_sh[0] = 0.0
        state.cohort_d[new_head].fill(0.0)
        state.head = new_head
    else:
        d_t = build_daily_price_distribution(
            low=low_px,
            high=high_px,
            close=close_px,
            cost_edges=cost_edges,
            method=price_distribution,
            vwap=vwap_px,
        )
        new_shares = n_t * u_t

        if graduating_shares > 0.0:
            state.tail_cost_sh = surv * (state.tail_cost_sh + graduating_shares * state.cohort_d[new_head])
        else:
            state.tail_cost_sh *= surv

        state.cost_sh = surv * state.cost_sh + new_shares * d_t
        state.age_sh[max_age] = surv * (state.age_sh[max_age] + graduating_shares)
        state.age_sh[1:max_age] = surv * state.age_sh[0 : max_age - 1]
        state.age_sh[0] = new_shares
        state.cohort_d[new_head] = d_t
        state.head = new_head
        state.unknown_shares = surv * state.unknown_shares

    return tau_t, u_t, True


def _compute_cost_metrics_from_marginal(
    cost_shares: np.ndarray,
    cost_centers: np.ndarray,
    cost_edges: np.ndarray,
    current_price: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
    """Fast tuple-returning cost metrics over known shares using continuous sub-bin CDF interpolation."""
    known_shares = float(cost_shares.sum())
    if known_shares <= 1e-12 or np.isnan(current_price):
        nan = np.nan
        total_c = 0.0 if known_shares <= 1e-12 else nan
        return (known_shares, nan, total_c, nan, nan, nan, nan, nan, nan, nan, nan, nan)

    weights = cost_shares / known_shares
    total_cost = float(np.dot(cost_shares, cost_centers))
    mean_cost = total_cost / known_shares
    variance = float(np.dot(weights, (cost_centers - mean_cost) ** 2))
    cost_std = float(np.sqrt(max(variance, 0.0)))
    peak_cost = float(cost_centers[int(np.argmax(cost_shares))])

    cdf_edges = np.empty(len(cost_edges), dtype=np.float64)
    cdf_edges[0] = 0.0
    cdf_edges[1:] = np.cumsum(weights)
    cdf_edges[-1] = 1.0

    if current_price <= cost_edges[0]:
        profit_ratio = 0.0
    elif current_price >= cost_edges[-1]:
        profit_ratio = 1.0
    else:
        profit_ratio = float(np.interp(current_price, cost_edges, cdf_edges))
    profit_ratio = float(np.clip(profit_ratio, 0.0, 1.0))

    keep = np.ones(len(cdf_edges), dtype=bool)
    keep[1:] = np.diff(cdf_edges) > 0.0
    first_pos = int(np.argmax(cdf_edges > 0.0))
    if first_pos > 0:
        keep[: first_pos - 1] = False
        keep[first_pos - 1] = True

    p05, p50, p95 = np.interp([0.05, 0.50, 0.95], cdf_edges[keep], cost_edges[keep])
    span_90 = float(p95 - p05)
    conc_90 = float(span_90 / mean_cost) if mean_cost > 0 else np.nan

    return (
        known_shares,
        float(mean_cost),
        total_cost,
        profit_ratio,
        float(1.0 - profit_ratio),
        float(p05),
        float(p50),
        float(p95),
        span_90,
        conc_90,
        cost_std,
        peak_cost,
    )


def _compute_age_metrics_from_marginal(
    age_shares: np.ndarray,
    age_days_axis: np.ndarray,
) -> tuple[float, float]:
    """Compute mean and median holding age (in trading days) over known shares."""
    known_shares = float(age_shares.sum())
    if known_shares <= 1e-12:
        return np.nan, np.nan

    weights = age_shares / known_shares
    mean_age = float(np.dot(weights, age_days_axis))
    cdf = np.cumsum(weights)
    median_idx = int(np.clip(np.searchsorted(cdf, 0.50, side="left"), 0, len(age_days_axis) - 1))
    return mean_age, float(age_days_axis[median_idx])


class BaselineReconstructionResult:
    """Stores full Phase 1 reconstruction history and provides O(1) arbitrary-date state queries."""

    def __init__(
        self,
        daily_df: pd.DataFrame,
        metrics_df: pd.DataFrame,
        cost_centers: np.ndarray,
        cost_edges: np.ndarray,
        age_days_axis: np.ndarray,
        cost_marginal_history: np.ndarray,
        age_marginal_history: np.ndarray,
        checkpoints_ring: dict[int, _UniformRingState],
        alpha: float,
        price_distribution: str,
        share_change_policy: str,
        warmup_threshold: float,
        age_summary_buckets: list[dict[str, Any]],
    ) -> None:
        self.daily_df = daily_df.reset_index(drop=True)
        self.metrics_df = metrics_df.reset_index(drop=True)
        self.cost_centers = cost_centers
        self.cost_edges = cost_edges
        self.age_days_axis = age_days_axis
        self.cost_marginal_history = cost_marginal_history
        self.age_marginal_history = age_marginal_history
        self._checkpoints_ring = checkpoints_ring
        self.alpha = alpha
        self.price_distribution = price_distribution
        self.share_change_policy = share_change_policy
        self.warmup_threshold = warmup_threshold
        self.age_summary_buckets = age_summary_buckets

        self._date_to_idx: dict[str, int] = {
            str(d): idx for idx, d in enumerate(self.metrics_df["trade_date"])
        }

    @property
    def available_dates(self) -> list[str]:
        return list(self.metrics_df["trade_date"])

    def resolve_date_index(self, query_date: str, allow_previous_trading_day: bool = False) -> int:
        q_str = pd.Timestamp(query_date).strftime("%Y-%m-%d")
        if q_str in self._date_to_idx:
            return self._date_to_idx[q_str]
        if not allow_previous_trading_day:
            raise KeyError(
                f"Trade date {q_str!r} not in trading calendar. "
                "Set allow_previous_trading_day=True to resolve to latest closed trading day <= query_date."
            )
        dates = self.metrics_df["trade_date"].to_numpy()
        pos = int(np.searchsorted(dates, q_str, side="right") - 1)
        if pos < 0:
            raise KeyError(f"Query date {q_str!r} precedes start of reconstruction ({dates[0]}).")
        return pos

    def _reconstruct_joint_2d_at_index(self, target_idx: int) -> np.ndarray:
        ckpt_indices = [k for k in self._checkpoints_ring.keys() if k <= target_idx]
        start_idx = max(ckpt_indices)
        state = self._checkpoints_ring[start_idx].copy()

        splits_arr = self.daily_df["split_ratio"].to_numpy(dtype=np.float64)
        float_arr = self.daily_df["effective_float_shares"].to_numpy(dtype=np.float64)
        valid_arr = self.daily_df["is_valid_market_bar"].to_numpy(dtype=bool)
        vol_arr = self.daily_df["volume_shares"].to_numpy(dtype=np.float64)
        low_arr = self.daily_df["low_raw"].to_numpy(dtype=np.float64)
        high_arr = self.daily_df["high_raw"].to_numpy(dtype=np.float64)
        close_arr = self.daily_df["close_raw"].to_numpy(dtype=np.float64)
        has_vwap = "vwap_raw" in self.daily_df.columns
        vwap_arr = self.daily_df["vwap_raw"].to_numpy(dtype=np.float64) if has_vwap else None

        for idx in range(start_idx + 1, target_idx + 1):
            vwap_v = float(vwap_arr[idx]) if (vwap_arr is not None and not np.isnan(vwap_arr[idx])) else None
            _advance_ring_state_step(
                state=state,
                split_ratio=float(splits_arr[idx]),
                n_t=float(float_arr[idx]),
                is_valid_bar=bool(valid_arr[idx]),
                vol=float(vol_arr[idx]),
                low_px=float(low_arr[idx]),
                high_px=float(high_arr[idx]),
                close_px=float(close_arr[idx]),
                vwap_px=vwap_v,
                cost_centers=self.cost_centers,
                cost_edges=self.cost_edges,
                alpha=self.alpha,
                price_distribution=self.price_distribution,
                share_change_policy=self.share_change_policy,
            )
        return state.materialize_joint_2d()

    def query_state(
        self,
        query_date: str | None = None,
        allow_previous_trading_day: bool = False,
        include_joint_2d: bool = False,
    ) -> HoldingSnapshot:
        """Query reconstructed market holding state for any historical date (defaults to latest date)."""
        if query_date is None:
            idx = len(self.metrics_df) - 1
        else:
            idx = self.resolve_date_index(query_date, allow_previous_trading_day=allow_previous_trading_day)

        m = self.metrics_df.iloc[idx]
        cost_sh = self.cost_marginal_history[idx].copy()
        age_sh = self.age_marginal_history[idx].copy()
        known_sh = float(m["known_shares"])

        cost_density = cost_sh / known_sh if known_sh > 1e-12 else np.zeros_like(cost_sh)
        age_density = age_sh / known_sh if known_sh > 1e-12 else np.zeros_like(age_sh)

        bucket_summary: list[dict[str, Any]] = []
        for b in self.age_summary_buckets:
            lo = int(b["min_days"])
            hi = min(int(b["max_days"]), len(age_sh) - 1)
            b_shares = float(age_sh[lo : hi + 1].sum()) if lo <= hi else 0.0
            bucket_summary.append(
                {
                    "label": str(b["label"]),
                    "min_days": lo,
                    "max_days": hi,
                    "shares": b_shares,
                    "known_weight": float(b_shares / known_sh) if known_sh > 1e-12 else np.nan,
                    "total_float_weight": float(b_shares / float(m["effective_float_shares"])),
                }
            )

        joint_2d = self._reconstruct_joint_2d_at_index(idx) if include_joint_2d else None

        return HoldingSnapshot(
            trade_date=str(m["trade_date"]),
            close_time_utc=str(m["close_time_utc"]),
            venue=str(m["venue"]),
            currency=str(m["currency"]),
            coverage_mode=str(m["coverage_mode"]),
            alpha=self.alpha,
            price_distribution=self.price_distribution,
            share_change_policy=self.share_change_policy,
            is_reliable=bool(m["is_reliable"]),
            has_prior_missing_bar_gap=bool(m["has_prior_missing_bar_gap"]),
            warmup_complete=bool(m["warmup_complete"]),
            close_price_eur=float(m["close_raw"]),
            effective_float_shares=float(m["effective_float_shares"]),
            market_cap_eur=float(m["market_cap_eur"]),
            daily_volume_shares=float(m["volume_shares"]),
            observed_turnover_tau=float(m["observed_turnover_tau"]),
            effective_turnover_u=float(m["effective_turnover_u"]),
            known_shares=known_sh,
            unknown_shares=float(m["unknown_shares"]),
            unknown_ratio=float(m["unknown_ratio"]),
            mean_cost_eur=float(m["mean_cost_eur"]),
            known_total_cost_eur=float(m["known_total_cost_eur"]),
            known_market_value_eur=float(m["known_market_value_eur"]),
            known_unrealized_pnl_eur=float(m["known_unrealized_pnl_eur"]),
            profit_share_ratio_known=float(m["profit_share_ratio_known"]),
            loss_share_ratio_known=float(m["loss_share_ratio_known"]),
            cost_p05_eur=float(m["cost_p05_eur"]),
            cost_p50_eur=float(m["cost_p50_eur"]),
            cost_p95_eur=float(m["cost_p95_eur"]),
            cost_span_90_eur=float(m["cost_span_90_eur"]),
            cost_concentration_90=float(m["cost_concentration_90"]),
            cost_std_eur=float(m["cost_std_eur"]),
            peak_cost_eur=float(m["peak_cost_eur"]),
            mean_age_days=float(m["mean_age_days"]),
            median_age_days=float(m["median_age_days"]),
            cost_centers=self.cost_centers.copy(),
            cost_edges=self.cost_edges.copy(),
            cost_shares=cost_sh,
            cost_density_known=cost_density,
            age_days_axis=self.age_days_axis.copy(),
            age_shares=age_sh,
            age_density_known=age_density,
            age_bucket_summary=bucket_summary,
            joint_2d_shares=joint_2d,
        )


class BaselineHoldingEngine:
    """Phase 1 Baseline Market Holding Reconstruction Engine."""

    def __init__(
        self,
        cost_min: float = 1.00,
        cost_max: float = 13.00,
        cost_step: float = 0.02,
        max_age_days: int = 1250,
        alpha: float = 1.0,
        price_distribution: str = "triangular",
        share_change_policy: str = "pro_rata",
        warmup_threshold: float = 0.05,
        auto_expand_grid: bool = True,
        auto_expand_margin: float = 0.10,
        checkpoint_stride: int = 250,
        store_checkpoints: bool = True,
        age_summary_buckets: list[dict[str, Any]] | None = None,
    ) -> None:
        if alpha <= 0.0:
            raise ValueError("Turnover calibration parameter alpha must be strictly positive.")
        if max_age_days < 2:
            raise ValueError("max_age_days must be at least 2.")

        self.cost_min = float(cost_min)
        self.cost_max = float(cost_max)
        self.cost_step = float(cost_step)
        self.max_age_days = int(max_age_days)
        self.alpha = float(alpha)
        self.price_distribution = str(price_distribution)
        self.share_change_policy = str(share_change_policy)
        self.warmup_threshold = float(warmup_threshold)
        self.auto_expand_grid = bool(auto_expand_grid)
        self.auto_expand_margin = float(auto_expand_margin)
        self.checkpoint_stride = int(max(1, checkpoint_stride))
        self.store_checkpoints = bool(store_checkpoints)
        self.age_summary_buckets = age_summary_buckets or [
            {"label": "<1M (0-20d)", "min_days": 0, "max_days": 20},
            {"label": "1-6M (21-135d)", "min_days": 21, "max_days": 135},
            {"label": "6M-2Y (136-500d)", "min_days": 136, "max_days": 500},
            {"label": "2-4Y (501-935d)", "min_days": 501, "max_days": 935},
            {"label": "4-5Y (936-1249d)", "min_days": 936, "max_days": max(2, max_age_days - 1)},
            {"label": f"5Y+ ({max_age_days}d+)", "min_days": max_age_days, "max_days": max_age_days},
        ]

    def _resolve_cost_grid_for_data(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        c_min = self.cost_min
        c_max = self.cost_max
        if self.auto_expand_grid:
            valid_lows = df["low_raw"].dropna()
            valid_highs = df["high_raw"].dropna()
            cum_splits = df.get("split_ratio", pd.Series(1.0, index=df.index)).fillna(1.0).cumprod()
            max_split = float(max(1.0, cum_splits.max() / max(cum_splits.min(), 1e-9)))
            min_split = float(min(1.0, cum_splits.min() / max(cum_splits.max(), 1e-9)))
            if len(valid_lows) > 0 and len(valid_highs) > 0:
                obs_min = float(valid_lows.min()) * min(1.0, min_split) / max_split
                obs_max = float(valid_highs.max()) / min(1.0, min_split)
                if obs_min < c_min + self.cost_step:
                    c_min = max(
                        self.cost_step,
                        np.floor(obs_min * (1.0 - self.auto_expand_margin) / self.cost_step) * self.cost_step,
                    )
                if obs_max > c_max - self.cost_step:
                    c_max = np.ceil(obs_max * (1.0 + self.auto_expand_margin) / self.cost_step) * self.cost_step
        return make_cost_grid(c_min, c_max, self.cost_step)

    def reconstruct(self, df: pd.DataFrame) -> BaselineReconstructionResult:
        """Run full historical holding reconstruction in linear O(T * (M + A)) time."""
        if df.empty:
            raise ValueError("Input DataFrame cannot be empty.")

        required_cols = {"trade_date", "low_raw", "high_raw", "close_raw", "volume_shares", "effective_float_shares"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

        work_df = df.reset_index(drop=True).copy()
        if "close_time_utc" not in work_df.columns:
            work_df["close_time_utc"] = pd.to_datetime(work_df["trade_date"], utc=True)
        if "venue" not in work_df.columns:
            work_df["venue"] = "XHEL"
        if "currency" not in work_df.columns:
            work_df["currency"] = "EUR"
        if "coverage_mode" not in work_df.columns:
            work_df["coverage_mode"] = "partial_market_coverage_helsinki_only"
        if "split_ratio" not in work_df.columns:
            work_df["split_ratio"] = 1.0
        if "is_valid_market_bar" not in work_df.columns:
            work_df["is_valid_market_bar"] = work_df["volume_shares"].notna() & work_df["close_raw"].notna()

        cost_centers, cost_edges = self._resolve_cost_grid_for_data(work_df)
        n_cost = len(cost_centers)
        n_age = self.max_age_days + 1
        age_days_axis = np.arange(n_age, dtype=np.float64)

        n_steps = len(work_df)
        n_0 = float(work_df.loc[0, "effective_float_shares"])
        if np.isnan(n_0) or n_0 <= 0.0:
            raise ValueError("Initial effective_float_shares at t=0 must be positive and non-NaN.")

        state = _UniformRingState(
            cost_sh=np.zeros(n_cost, dtype=np.float64),
            tail_cost_sh=np.zeros(n_cost, dtype=np.float64),
            age_sh=np.zeros(n_age, dtype=np.float64),
            cohort_d=np.zeros((self.max_age_days, n_cost), dtype=np.float64),
            head=0,
            unknown_shares=n_0,
        )

        # Pre-extract contiguous arrays to avoid per-row Pandas overhead
        trade_dates = work_df["trade_date"].astype(str).tolist()
        close_utcs = work_df["close_time_utc"].astype(str).tolist()
        venues = work_df["venue"].astype(str).tolist()
        currencies = work_df["currency"].astype(str).tolist()
        coverages = work_df["coverage_mode"].astype(str).tolist()
        splits_arr = work_df["split_ratio"].to_numpy(dtype=np.float64)
        float_arr = work_df["effective_float_shares"].to_numpy(dtype=np.float64)
        valid_arr = work_df["is_valid_market_bar"].to_numpy(dtype=bool)
        vol_arr = work_df["volume_shares"].to_numpy(dtype=np.float64)
        low_arr = work_df["low_raw"].to_numpy(dtype=np.float64)
        high_arr = work_df["high_raw"].to_numpy(dtype=np.float64)
        close_arr = work_df["close_raw"].to_numpy(dtype=np.float64)
        vwap_arr = work_df["vwap_raw"].to_numpy(dtype=np.float64) if "vwap_raw" in work_df.columns else None

        cost_marginal_history = np.empty((n_steps, n_cost), dtype=np.float64)
        age_marginal_history = np.empty((n_steps, n_age), dtype=np.float64)
        checkpoints_ring: dict[int, _UniformRingState] = {}

        metric_rows: list[dict[str, Any]] = []
        ever_had_missing_bar = False

        for t in range(n_steps):
            sp_t = 1.0 if t == 0 else float(splits_arr[t])
            vwap_v = float(vwap_arr[t]) if (vwap_arr is not None and not np.isnan(vwap_arr[t])) else None

            tau_t, u_t, bar_ok = _advance_ring_state_step(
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
                alpha=self.alpha,
                price_distribution=self.price_distribution,
                share_change_policy=self.share_change_policy,
            )
            if not bar_ok:
                ever_had_missing_bar = True

            n_t = float(float_arr[t])
            cost_sum = float(state.cost_sh.sum())
            age_sum = float(state.age_sh.sum())
            total_reconstructed = cost_sum + state.unknown_shares
            rel_err = max(abs(total_reconstructed - n_t) / n_t, abs(cost_sum - age_sum) / n_t)
            if rel_err > 1e-10:
                raise AssertionError(
                    f"Share conservation violated at step {t} ({trade_dates[t]}): "
                    f"reconstructed={total_reconstructed}, expected={n_t}, rel_err={rel_err:.3e}"
                )
            if state.cost_sh.min() < -1e-15 or state.age_sh.min() < -1e-15 or state.unknown_shares < -1e-15:
                raise AssertionError(f"Negative holding quantity encountered at step {t} ({trade_dates[t]}).")

            cost_marginal_history[t] = state.cost_sh
            age_marginal_history[t] = state.age_sh
            if (self.store_checkpoints and (t == 0 or (t % self.checkpoint_stride == 0))) or (t == n_steps - 1):
                checkpoints_ring[t] = state.copy()

            close_px_metric = float(close_arr[t]) if bar_ok else np.nan
            (
                known_sh,
                mean_cost,
                known_total_cost,
                profit_ratio,
                loss_ratio,
                p05,
                p50,
                p95,
                span_90,
                conc_90,
                cost_std,
                peak_cost,
            ) = _compute_cost_metrics_from_marginal(
                cost_shares=state.cost_sh,
                cost_centers=cost_centers,
                cost_edges=cost_edges,
                current_price=close_px_metric,
            )
            mean_age, median_age = _compute_age_metrics_from_marginal(
                age_shares=state.age_sh,
                age_days_axis=age_days_axis,
            )

            unk_ratio = float(state.unknown_shares / n_t)
            warmup_done = bool(unk_ratio < self.warmup_threshold)
            mkt_cap = float(n_t * close_px_metric) if not np.isnan(close_px_metric) else np.nan
            known_mkt_val = float(known_sh * close_px_metric) if not np.isnan(close_px_metric) else np.nan
            known_pnl = (
                float(known_mkt_val - known_total_cost)
                if not np.isnan(known_mkt_val) and not np.isnan(known_total_cost)
                else np.nan
            )

            metric_rows.append(
                {
                    "trade_date": trade_dates[t],
                    "close_time_utc": close_utcs[t],
                    "venue": venues[t],
                    "currency": currencies[t],
                    "coverage_mode": coverages[t],
                    "close_raw": float(close_arr[t]),
                    "volume_shares": float(vol_arr[t]),
                    "effective_float_shares": n_t,
                    "market_cap_eur": mkt_cap,
                    "observed_turnover_tau": tau_t,
                    "effective_turnover_u": u_t,
                    "known_shares": known_sh,
                    "unknown_shares": float(state.unknown_shares),
                    "unknown_ratio": unk_ratio,
                    "warmup_complete": warmup_done,
                    "is_reliable": bool(bar_ok),
                    "has_prior_missing_bar_gap": ever_had_missing_bar,
                    "mean_cost_eur": mean_cost,
                    "known_total_cost_eur": known_total_cost,
                    "known_market_value_eur": known_mkt_val,
                    "known_unrealized_pnl_eur": known_pnl,
                    "profit_share_ratio_known": profit_ratio,
                    "loss_share_ratio_known": loss_ratio,
                    "cost_p05_eur": p05,
                    "cost_p50_eur": p50,
                    "cost_p95_eur": p95,
                    "cost_span_90_eur": span_90,
                    "cost_concentration_90": conc_90,
                    "cost_std_eur": cost_std,
                    "peak_cost_eur": peak_cost,
                    "mean_age_days": mean_age,
                    "median_age_days": median_age,
                    "conservation_rel_error": rel_err,
                }
            )

        metrics_df = pd.DataFrame(metric_rows)
        return BaselineReconstructionResult(
            daily_df=work_df,
            metrics_df=metrics_df,
            cost_centers=cost_centers,
            cost_edges=cost_edges,
            age_days_axis=age_days_axis,
            cost_marginal_history=cost_marginal_history,
            age_marginal_history=age_marginal_history,
            checkpoints_ring=checkpoints_ring,
            alpha=self.alpha,
            price_distribution=self.price_distribution,
            share_change_policy=self.share_change_policy,
            warmup_threshold=self.warmup_threshold,
            age_summary_buckets=self.age_summary_buckets,
        )


def run_sensitivity_ensemble(
    df: pd.DataFrame,
    alphas: list[float],
    price_distributions: list[str],
    cost_min: float = 1.00,
    cost_max: float = 13.00,
    cost_step: float = 0.02,
    max_age_days: int = 1250,
    warmup_threshold: float = 0.05,
    age_summary_buckets: list[dict[str, Any]] | None = None,
) -> tuple[dict[tuple[float, str], BaselineReconstructionResult], pd.DataFrame]:
    """Run multi-parameter sensitivity grid over (alpha, price_distribution) (Spec Section 12)."""
    results: dict[tuple[float, str], BaselineReconstructionResult] = {}
    for a_val in alphas:
        for dist_name in price_distributions:
            is_default_baseline = np.isclose(a_val, 1.0) and dist_name == "triangular"
            engine = BaselineHoldingEngine(
                cost_min=cost_min,
                cost_max=cost_max,
                cost_step=cost_step,
                max_age_days=max_age_days,
                alpha=a_val,
                price_distribution=dist_name,
                warmup_threshold=warmup_threshold,
                store_checkpoints=is_default_baseline,
                age_summary_buckets=age_summary_buckets,
            )
            results[(float(a_val), str(dist_name))] = engine.reconstruct(df)

    tracked_cols = [
        "mean_cost_eur",
        "profit_share_ratio_known",
        "cost_p05_eur",
        "cost_p95_eur",
        "cost_span_90_eur",
        "unknown_ratio",
        "mean_age_days",
        "known_total_cost_eur",
    ]
    ref_df = next(iter(results.values())).metrics_df[["trade_date", "close_raw", "market_cap_eur"]].copy()

    for col in tracked_cols:
        mat = np.column_stack([res.metrics_df[col].to_numpy() for res in results.values()])
        ref_df[f"{col}_min"] = np.nanmin(mat, axis=1)
        ref_df[f"{col}_max"] = np.nanmax(mat, axis=1)
        ref_df[f"{col}_median"] = np.nanmedian(mat, axis=1)
        ref_df[f"{col}_spread"] = ref_df[f"{col}_max"] - ref_df[f"{col}_min"]

    return results, ref_df
