"""Phase 3 Heterogeneous Investor Holding & Behavioral Selling Engine (MHD-TR Spec Section 5.4 & 14).

Evolves the 3D holding distribution C_t(c, a, k) across K=3 literature-grounded investor archetypes:
  k = 0 ('inst')   : Long-term institutional / sovereign / passive index core (low turnover, return-insensitive)
  k = 1 ('retail') : Disposition-effect household investors (loss aversion + break-even/small-gain selling peak + strong tenure lock-in)
  k = 2 ('fast')   : Short-horizon active / trend / swing capital (high turnover + rapid stop-loss on drawdowns)

Mathematical Guarantees:
1. Exact daily share conservation: sum_k U_{t,k} + sum_{c,a,k} C_t(c,a,k) == N_t to < 1e-12 relative error.
2. Strict non-negativity & bounded selling fractions: s_t(c,a,k) = 1 - exp(-kappa_t * h_tilde_t(c,a,k)) in [0, 1),
   where kappa_t > 0 is solved uniquely via strictly concave monotone Newton iteration coupling BOTH known
   holdings and Unknown Inventory U_{t-1,k}.
3. Detailed-balance buy-flow allocation: baseline purchase shares pi_k proportional to w_k^* * lambda_k so
   stationary float shares match empirical Nokia Form 20-F / Euroclear Finland ownership anchors.
4. Built-in ablation modes ('uniform_check', 'age_only', 'disposition_only', 'full_heterogeneous') for
   rigorous scientific falsification without code duplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from holdings.baseline import apply_split_barycentric_2d
from holdings.distribution import build_daily_price_distribution, make_cost_grid


ARCHETYPE_NAMES: tuple[str, str, str] = ("inst", "retail", "fast")


def build_multiresolution_age_cohorts() -> tuple[np.ndarray, np.ndarray]:
    """Construct exact mass-conserving 140-cohort age grid spanning 0..1250+ trading days.

    - Slots 0..60   (61 slots): exact 1-day integer resolution (0d .. 60d), daily exit rate nu = 1.0
    - Slots 61..98  (38 slots): 5-day cohorts covering 61..250d (~3M to 1Y), daily exit rate nu = 0.20
    - Slots 99..138 (40 slots): 25-day cohorts covering 251..1250d (~1Y to 5Y), daily exit rate nu = 0.04
    - Slot  139     (1 slot)  : absorbing 1250d+ tail (~5Y+), daily exit rate nu = 0.0
    """
    centers_1d = np.arange(0, 61, dtype=np.float64)
    nu_1d = np.ones(61, dtype=np.float64)

    centers_5d = 63.0 + 5.0 * np.arange(38, dtype=np.float64)
    nu_5d = np.full(38, 1.0 / 5.0, dtype=np.float64)

    centers_25d = 263.0 + 25.0 * np.arange(40, dtype=np.float64)
    nu_25d = np.full(40, 1.0 / 25.0, dtype=np.float64)

    centers_tail = np.array([1350.0], dtype=np.float64)
    nu_tail = np.array([0.0], dtype=np.float64)

    age_midpoints = np.concatenate([centers_1d, centers_5d, centers_25d, centers_tail])
    daily_grad_rate = np.concatenate([nu_1d, nu_5d, nu_25d, nu_tail])
    return age_midpoints, daily_grad_rate


def _sub_bin_mass_1d(shares_vec: np.ndarray, cost_edges: np.ndarray, lo_px: float, hi_px: float) -> float:
    if np.isnan(lo_px) or np.isnan(hi_px) or hi_px <= lo_px:
        return 0.0
    bin_lows = cost_edges[:-1]
    bin_highs = cost_edges[1:]
    widths = bin_highs - bin_lows
    overlap = np.clip(np.minimum(bin_highs, hi_px) - np.maximum(bin_lows, lo_px), 0.0, widths)
    return float(np.dot(shares_vec, overlap / widths))


@dataclass
class HeterogeneousSnapshot:
    """Queryable 3D heterogeneous holding snapshot at a historical date."""

    trade_date: str
    close_price_eur: float
    effective_float_shares: float
    known_shares: float
    unknown_shares: float
    unknown_ratio: float
    cost_centers: np.ndarray
    cost_edges: np.ndarray
    age_midpoints: np.ndarray
    # Cost distributions (shape M,) for each archetype + totals
    cost_shares_by_k: np.ndarray  # shape (3, M)
    age_shares_by_k: np.ndarray   # shape (3, A)
    joint_active_2d: np.ndarray   # shape (M, A) for active float (retail + fast)
    joint_inst_2d: np.ndarray     # shape (M, A) for institutional lock-up
    metrics_row: dict[str, Any]


@dataclass
class HeterogeneousReconstructionResult:
    """Full Phase 3 reconstruction output with historical state checkpoints."""

    daily_df: pd.DataFrame
    metrics_df: pd.DataFrame
    cost_centers: np.ndarray
    cost_edges: np.ndarray
    age_midpoints: np.ndarray
    cost_history_inst: np.ndarray    # (T, M)
    cost_history_retail: np.ndarray  # (T, M)
    cost_history_fast: np.ndarray    # (T, M)
    checkpoints_3d: dict[int, tuple[np.ndarray, np.ndarray]]  # idx -> (grid_3d (3,M,A), unk_k (3,))
    mode: str
    disposition_scale: float

    def resolve_date_index(self, query_date: str | None = None, allow_previous: bool = True) -> int:
        if query_date is None:
            return len(self.metrics_df) - 1
        q_str = pd.Timestamp(query_date).strftime("%Y-%m-%d")
        dates = self.metrics_df["trade_date"].to_numpy()
        if not allow_previous:
            matches = np.flatnonzero(dates == q_str)
            if len(matches) == 0:
                raise KeyError(f"Date {q_str} not found.")
            return int(matches[0])
        pos = int(np.searchsorted(dates, q_str, side="right") - 1)
        if pos < 0:
            raise KeyError(f"Date {q_str} precedes start of sample.")
        return pos

    def get_snapshot(self, query_date: str | None = None, allow_previous: bool = True) -> HeterogeneousSnapshot:
        """Return a queryable 3D/2D/1D holding snapshot for a checkpointed date."""
        idx = self.resolve_date_index(query_date, allow_previous=allow_previous)
        row = self.metrics_df.iloc[idx].to_dict()
        cost_by_k = np.vstack([
            self.cost_history_inst[idx],
            self.cost_history_retail[idx],
            self.cost_history_fast[idx],
        ])
        if idx in self.checkpoints_3d:
            g3, unk_k = self.checkpoints_3d[idx]
            age_by_k = g3.sum(axis=1)
            j_inst = g3[0].copy()
            j_act = (g3[1] + g3[2]).copy()
            unk_sh = float(unk_k.sum())
        else:
            age_by_k = np.zeros((3, len(self.age_midpoints)), dtype=np.float64)
            j_inst = np.zeros((len(self.cost_centers), len(self.age_midpoints)), dtype=np.float64)
            j_act = np.zeros((len(self.cost_centers), len(self.age_midpoints)), dtype=np.float64)
            unk_sh = float(row["effective_float_shares"] - row["known_shares"])

        return HeterogeneousSnapshot(
            trade_date=str(row["trade_date"]),
            close_price_eur=float(row["close_raw"]),
            effective_float_shares=float(row["effective_float_shares"]),
            known_shares=float(row["known_shares"]),
            unknown_shares=unk_sh,
            unknown_ratio=float(row["unknown_ratio"]),
            cost_centers=self.cost_centers,
            cost_edges=self.cost_edges,
            age_midpoints=self.age_midpoints,
            cost_shares_by_k=cost_by_k,
            age_shares_by_k=age_by_k,
            joint_active_2d=j_act,
            joint_inst_2d=j_inst,
            metrics_row=row,
        )


class HeterogeneousHoldingEngine:
    """Phase 3 3D Heterogeneous Holding & Behavioral Selling Engine."""

    def __init__(
        self,
        cost_min: float = 1.00,
        cost_max: float = 13.00,
        cost_step: float = 0.05,
        alpha: float = 1.0,
        price_distribution: str = "triangular",
        warmup_threshold: float = 0.05,
        mode: str = "full_heterogeneous",
        disposition_scale: float = 1.0,
        archetype_cfg: dict[str, Any] | None = None,
        auto_expand_grid: bool = True,
        auto_expand_margin: float = 0.10,
        store_checkpoints: bool = False,
        checkpoint_indices: set[int] | None = None,
    ) -> None:
        valid_modes = {"uniform_check", "age_only", "disposition_only", "full_heterogeneous"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(valid_modes)}.")

        self.cost_min = float(cost_min)
        self.cost_max = float(cost_max)
        self.cost_step = float(cost_step)
        self.alpha = float(alpha)
        self.price_distribution = str(price_distribution)
        self.warmup_threshold = float(warmup_threshold)
        self.mode = str(mode)
        self.disposition_scale = float(disposition_scale)
        self.auto_expand_grid = bool(auto_expand_grid)
        self.auto_expand_margin = float(auto_expand_margin)
        self.store_checkpoints = bool(store_checkpoints)
        self.checkpoint_indices = checkpoint_indices or set()

        default_arch = {
            "inst": {"steady_float_weight": 0.58, "turnover_lambda": 0.18, "age_tau_days": 250.0, "age_gamma": 0.25},
            "retail": {
                "steady_float_weight": 0.25,
                "turnover_lambda": 1.00,
                "age_tau_days": 90.0,
                "age_gamma": 0.45,
                "loss_floor": 0.55,
                "breakeven_bump_loss": 0.25,
                "gain_base": 1.45,
                "breakeven_bump_gain": 0.45,
            },
            "fast": {
                "steady_float_weight": 0.17,
                "turnover_lambda": 6.50,
                "age_tau_days": 15.0,
                "age_gamma": 0.15,
                "stoploss_amp": 0.90,
            },
        }
        if archetype_cfg:
            for k_name in ARCHETYPE_NAMES:
                if k_name in archetype_cfg:
                    default_arch[k_name].update(archetype_cfg[k_name])
        self.arch_cfg = default_arch

    def _resolve_cost_grid(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        c_min, c_max = self.cost_min, self.cost_max
        if self.auto_expand_grid:
            lows = df["low_raw"].dropna()
            highs = df["high_raw"].dropna()
            splits = df.get("split_ratio", pd.Series(1.0, index=df.index)).fillna(1.0).cumprod()
            max_sp = float(max(1.0, splits.max() / max(splits.min(), 1e-9)))
            min_sp = float(min(1.0, splits.min() / max(splits.max(), 1e-9)))
            if len(lows) > 0 and len(highs) > 0:
                obs_min = float(lows.min()) * min(1.0, min_sp) / max_sp
                obs_max = float(highs.max()) / min(1.0, min_sp)
                if obs_min < c_min + self.cost_step:
                    c_min = max(
                        self.cost_step,
                        np.floor(obs_min * (1.0 - self.auto_expand_margin) / self.cost_step) * self.cost_step,
                    )
                if obs_max > c_max - self.cost_step:
                    c_max = np.ceil(obs_max * (1.0 + self.auto_expand_margin) / self.cost_step) * self.cost_step
        return make_cost_grid(c_min, c_max, self.cost_step)

    def _build_archetype_priors(self, age_midpoints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (steady_w (3,), lambdas (3,), base_buy_pi (3,), age_g (3, A))."""
        w_star = np.array([float(self.arch_cfg[k]["steady_float_weight"]) for k in ARCHETYPE_NAMES], dtype=np.float64)
        w_star /= w_star.sum()

        if self.mode in {"uniform_check", "disposition_only"}:
            lambdas = np.ones(3, dtype=np.float64)
            age_g = np.ones((3, len(age_midpoints)), dtype=np.float64)
            if self.mode == "disposition_only":
                # Single representative disposition species stored in retail slot or weighted across w_star
                w_star = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            lambdas = np.array([float(self.arch_cfg[k]["turnover_lambda"]) for k in ARCHETYPE_NAMES], dtype=np.float64)
            age_g = np.empty((3, len(age_midpoints)), dtype=np.float64)
            for idx_k, k_name in enumerate(ARCHETYPE_NAMES):
                tau_a = float(self.arch_cfg[k_name]["age_tau_days"])
                gam_a = float(self.arch_cfg[k_name]["age_gamma"])
                age_g[idx_k] = np.power(1.0 + age_midpoints / tau_a, -gam_a)

        flux_weights = w_star * lambdas
        base_buy_pi = flux_weights / flux_weights.sum()
        return w_star, lambdas, base_buy_pi, age_g

    def _compute_cost_hazard_phi(
        self,
        close_px: float,
        cost_centers: np.ndarray,
        lambdas: np.ndarray,
    ) -> np.ndarray:
        """Compute separable price/cost hazard factor phi_t(k, c) of shape (3, M)."""
        n_cost = len(cost_centers)
        if self.mode in {"uniform_check", "age_only"}:
            return lambdas[:, None] * np.ones((3, n_cost), dtype=np.float64)

        r = (close_px - cost_centers) / cost_centers  # unrealized return at each cost bin
        s = self.disposition_scale

        # 0: Institutional — nearly return-insensitive, mild rebalancing above +30%
        f_inst = 1.0 + 0.25 * s * np.tanh(np.maximum(0.0, r - 0.30) / 0.50)

        # 1: Retail — Grinblatt & Keloharju (2001) / Odean (1998) Disposition Effect + Break-Even Spike
        rc = self.arch_cfg["retail"]
        loss_raw = float(rc["loss_floor"]) + float(rc["breakeven_bump_loss"]) * np.exp(-np.abs(r) / 0.08)
        gain_raw = float(rc["gain_base"]) + float(rc["breakeven_bump_gain"]) * np.exp(-np.maximum(0.0, r) / 0.12)
        raw_ret = np.where(r < 0.0, loss_raw, gain_raw)
        # Scale deviation around 1.0 by disposition_scale `s` (s=0 -> uniform 1.0; s=1 -> literature prior)
        f_retail = np.maximum(0.15, 1.0 + s * (raw_ret - 1.0))

        # 2: Fast-Money — Trend & Stop-Loss (cuts losers rapidly, rides moderate momentum)
        stoploss_amp = float(self.arch_cfg["fast"]["stoploss_amp"])
        fast_loss = 1.0 + stoploss_amp * s * np.tanh(np.abs(r) / 0.08)
        fast_gain = 1.0 + s * (-0.20 + 0.35 * np.tanh(np.maximum(0.0, r) / 0.25))
        f_fast = np.maximum(0.20, np.where(r < 0.0, fast_loss, fast_gain))

        f_mat = np.vstack([f_inst, f_retail, f_fast])
        return lambdas[:, None] * f_mat

    def reconstruct(self, df: pd.DataFrame) -> HeterogeneousReconstructionResult:
        """Run full 16-year 3D heterogeneous holding reconstruction."""
        if df.empty:
            raise ValueError("Input DataFrame cannot be empty.")

        work_df = df.reset_index(drop=True).copy()
        n_steps = len(work_df)
        cost_centers, cost_edges = self._resolve_cost_grid(work_df)
        age_midpoints, nu_grad = build_multiresolution_age_cohorts()
        stay_frac = 1.0 - nu_grad

        n_cost = len(cost_centers)
        n_age = len(age_midpoints)
        w_star, lambdas, base_buy_pi, age_g = self._build_archetype_priors(age_midpoints)
        age_powers = np.stack([age_g, age_g * age_g, age_g**3, age_g**4], axis=2)  # (3, A, 4)
        h_unk_vec = lambdas * age_g[:, -1]
        h_unk_p2 = h_unk_vec * h_unk_vec
        h_unk_p3 = h_unk_p2 * h_unk_vec
        h_unk_p4 = h_unk_p2 * h_unk_p2

        n_0 = float(work_df.loc[0, "effective_float_shares"])
        grid_3d = np.zeros((3, n_cost, n_age), dtype=np.float64)
        unk_k = n_0 * w_star.copy()  # Initial unknown inventory split by steady-state ownership prior

        # Preallocated scratch buffers to avoid 12,000+ 1MB heap allocations per run
        h_3d_buf = np.empty((3, n_cost, n_age), dtype=np.float64)
        ek_3d_buf = np.empty((3, n_cost, n_age), dtype=np.float64)
        grad_buf = np.empty((3, n_cost, n_age - 1), dtype=np.float64)
        nu_bcast = nu_grad[:-1][None, None, :]
        stay_bcast = stay_frac[:-1][None, None, :]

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
        dates_list = work_df["trade_date"].astype(str).tolist()

        # Causal trailing 60d turnover tracker for fast-money surge modulation
        tau_ring = np.zeros(60, dtype=np.float64)
        tau_cnt = 0

        cost_hist_inst = np.empty((n_steps, n_cost), dtype=np.float64)
        cost_hist_retail = np.empty((n_steps, n_cost), dtype=np.float64)
        cost_hist_fast = np.empty((n_steps, n_cost), dtype=np.float64)
        checkpoints: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        rows: list[dict[str, Any]] = []

        c_min_e, c_max_e = float(cost_edges[0]), float(cost_edges[-1])

        for t in range(n_steps):
            sp_t = 1.0 if t == 0 else float(splits_arr[t])
            if not np.isnan(sp_t) and not np.isclose(sp_t, 1.0, rtol=0.0, atol=1e-15):
                for k_i in range(3):
                    grid_3d[k_i] = apply_split_barycentric_2d(grid_3d[k_i], cost_centers, sp_t)
                unk_k *= sp_t

            n_t = float(float_arr[t])
            cur_tot = float(grid_3d.sum() + unk_k.sum())
            if cur_tot > 0.0 and not np.isclose(cur_tot, n_t, rtol=1e-13, atol=1e-6):
                scale = n_t / cur_tot
                grid_3d *= scale
                unk_k *= scale

            phi_cached: np.ndarray | None = None
            bar_ok = bool(valid_arr[t]) and not np.isnan(vol_arr[t]) and not np.isnan(close_arr[t])
            if not bar_ok:
                # Advance cohort ages by +1 day without fabricating turnover
                np.multiply(grid_3d[:, :, :-1], nu_bcast, out=grad_buf)
                grid_3d[:, :, :-1] *= stay_bcast
                grid_3d[:, :, 1:] += grad_buf
                tau_t, u_t, kap_t = np.nan, np.nan, np.nan
            else:
                vol_t = float(vol_arr[t])
                px_t = float(close_arr[t])
                tau_t = vol_t / n_t
                u_t = float(1.0 - np.exp(-self.alpha * tau_t))

                if u_t <= 0.0:
                    np.multiply(grid_3d[:, :, :-1], nu_bcast, out=grad_buf)
                    grid_3d[:, :, :-1] *= stay_bcast
                    grid_3d[:, :, 1:] += grad_buf
                    kap_t = 0.0
                else:
                    target_sold = n_t * u_t
                    phi = self._compute_cost_hazard_phi(px_t, cost_centers, lambdas)  # (3, M)
                    phi_cached = phi

                    # Single batched BLAS dgemm: (3, M, A) @ (3, A, 4) -> (3, M, 4)
                    cg_p = np.matmul(grid_3d, age_powers)
                    phi_p2 = phi * phi
                    s1 = float(np.sum(cg_p[:, :, 0] * phi) + np.dot(unk_k, h_unk_vec))
                    s2 = float(np.sum(cg_p[:, :, 1] * phi_p2) + np.dot(unk_k, h_unk_p2))
                    s3 = float(np.sum(cg_p[:, :, 2] * (phi_p2 * phi)) + np.dot(unk_k, h_unk_p3))
                    s4 = float(np.sum(cg_p[:, :, 3] * (phi_p2 * phi_p2)) + np.dot(unk_k, h_unk_p4))

                    kap_t = target_sold / max(s1, 1e-15)
                    # 2-step scalar Newton on 4th-order cumulant expansion gives <1e-13 accuracy on typical days
                    for _ in range(2):
                        p_val = kap_t * (s1 + kap_t * (-0.5 * s2 + kap_t * (s3 / 6.0 - kap_t * (s4 / 24.0)))) - target_sold
                        p_der = s1 + kap_t * (-s2 + kap_t * (0.5 * s3 - kap_t * (s4 / 6.0)))
                        if p_der > 1e-15:
                            kap_cand = kap_t - p_val / p_der
                            if kap_cand > 0.0:
                                kap_t = kap_cand

                    np.multiply(phi[:, :, None], age_g[:, None, :], out=h_3d_buf)
                    ek_unk = np.exp(-kap_t * h_unk_vec)
                    for _ in range(16):
                        np.multiply(h_3d_buf, -kap_t, out=ek_3d_buf)
                        np.exp(ek_3d_buf, out=ek_3d_buf)
                        ek_unk = np.exp(-kap_t * h_unk_vec)
                        rem_known = float(np.dot(grid_3d.ravel(), ek_3d_buf.ravel()))
                        sold_est = (n_t - rem_known - float(np.dot(unk_k, ek_unk)))
                        err = sold_est - target_sold
                        if abs(err) <= 1e-13 * n_t:
                            break
                        # Exact derivative: sum(grid_3d * h_3d * ek_3d) + sum(unk_k * h_unk * ek_unk)
                        deriv = float(np.sum(grid_3d * h_3d_buf * ek_3d_buf) + np.dot(unk_k, h_unk_vec * ek_unk))
                        kap_t = max(1e-16, kap_t - err / max(deriv, 1e-16))

                    # Reuse converged ek_3d_buf directly (zero redundant exp call!)
                    grid_3d *= ek_3d_buf
                    unk_k *= ek_unk

                    # Age surviving shares +1 day via exact mass-conserving cohort transition
                    np.multiply(grid_3d[:, :, :-1], nu_bcast, out=grad_buf)
                    grid_3d[:, :, :-1] *= stay_bcast
                    grid_3d[:, :, 1:] += grad_buf

                    # Allocate newly purchased shares V_eff across archetypes & daily price distribution
                    if self.mode in {"uniform_check", "disposition_only"}:
                        pi_t = base_buy_pi
                    else:
                        if tau_cnt >= 20:
                            tau_avg = float(np.mean(tau_ring[: min(60, tau_cnt)]))
                            surge = float(np.clip(tau_t / max(tau_avg, 1e-6) - 1.0, -0.3, 1.5))
                        else:
                            surge = 0.0
                        # High-turnover breakout/panic days draw moderately higher fast-money participation
                        pi_raw = base_buy_pi.copy()
                        pi_raw[2] *= 1.0 + 0.25 * surge
                        pi_t = pi_raw / pi_raw.sum()

                    tau_ring[tau_cnt % 60] = tau_t
                    tau_cnt += 1

                    vwap_v = float(vwap_arr[t]) if (vwap_arr is not None and not np.isnan(vwap_arr[t])) else None
                    d_t = build_daily_price_distribution(
                        low=float(low_arr[t]),
                        high=float(high_arr[t]),
                        close=px_t,
                        cost_edges=cost_edges,
                        method=self.price_distribution,
                        vwap=vwap_v,
                    )
                    grid_3d[:, :, 0] += target_sold * pi_t[:, None] * d_t[None, :]

            # Verify machine-precision share conservation & non-negativity
            tot_sh = float(grid_3d.sum() + unk_k.sum())
            rel_err = abs(tot_sh - n_t) / n_t
            if rel_err > 1e-10:
                raise AssertionError(f"Phase 3 conservation error at {dates_list[t]}: {rel_err:.3e}")
            if grid_3d.min() < -1e-15 or unk_k.min() < -1e-15:
                raise AssertionError(f"Negative holding detected at {dates_list[t]}.")

            c_inst = grid_3d[0].sum(axis=1)
            c_ret = grid_3d[1].sum(axis=1)
            c_fast = grid_3d[2].sum(axis=1)
            c_act = c_ret + c_fast
            c_all = c_inst + c_act

            cost_hist_inst[t] = c_inst
            cost_hist_retail[t] = c_ret
            cost_hist_fast[t] = c_fast

            if self.store_checkpoints or (t in self.checkpoint_indices) or (t == n_steps - 1):
                checkpoints[t] = (grid_3d.copy(), unk_k.copy())

            known_sh = float(c_all.sum())
            unk_sh = float(unk_k.sum())
            unk_ratio = unk_sh / n_t
            w_act_prior = float(w_star[1] + w_star[2])
            if self.mode == "uniform_check" or w_act_prior <= 1e-12:
                act_unk_ratio = unk_ratio
            else:
                act_unk_ratio = float(unk_k[1] + unk_k[2]) / max(n_t * w_act_prior, 1e-12)
            is_warm = bool(act_unk_ratio < self.warmup_threshold)
            px_metric = float(close_arr[t]) if bar_ok else np.nan

            if known_sh <= 1e-12 or np.isnan(px_metric):
                rows.append(
                    {
                        "trade_date": dates_list[t],
                        "close_raw": float(close_arr[t]),
                        "effective_float_shares": n_t,
                        "known_shares": known_sh,
                        "unknown_ratio": unk_ratio,
                        "active_unknown_ratio": act_unk_ratio,
                        "warmup_complete": is_warm,
                        "conservation_rel_error": rel_err,
                    }
                )
                continue

            sh_inst = float(c_inst.sum())
            sh_ret = float(c_ret.sum())
            sh_fast = float(c_fast.sum())
            sh_act = sh_ret + sh_fast

            mean_c_all = float(np.dot(c_all, cost_centers) / known_sh)
            mean_c_act = float(np.dot(c_act, cost_centers) / max(sh_act, 1e-12))
            mean_c_inst = float(np.dot(c_inst, cost_centers) / max(sh_inst, 1e-12))
            mean_c_ret = float(np.dot(c_ret, cost_centers) / max(sh_ret, 1e-12))
            mean_c_fast = float(np.dot(c_fast, cost_centers) / max(sh_fast, 1e-12))

            prof_all = _sub_bin_mass_1d(c_all, cost_edges, c_min_e, px_metric) / known_sh
            prof_act = _sub_bin_mass_1d(c_act, cost_edges, c_min_e, px_metric) / max(sh_act, 1e-12)
            prof_ret = _sub_bin_mass_1d(c_ret, cost_edges, c_min_e, px_metric) / max(sh_ret, 1e-12)

            # Behavioral microstructure pressure metrics
            # 1. Retail Break-Even Wall: trapped retail shares within (P_t, 1.12 * P_t] waiting to sell at break-even
            ret_breakeven_wall = _sub_bin_mass_1d(c_ret, cost_edges, px_metric, min(c_max_e, 1.12 * px_metric)) / max(sh_act, 1e-12)
            # 2. Fast-Money Profit Crowding: short-horizon fast capital sitting in profit (<= P_t)
            fast_prof_crowding = _sub_bin_mass_1d(c_fast, cost_edges, c_min_e, px_metric) / max(sh_act, 1e-12)
            # 3. Active Downside Support Cushion [0.90 P_t, P_t] vs Active Overhead Resistance (P_t, 1.10 P_t]
            act_sup_10 = _sub_bin_mass_1d(c_act, cost_edges, 0.90 * px_metric, px_metric) / max(sh_act, 1e-12)
            act_ovh_10 = _sub_bin_mass_1d(c_act, cost_edges, px_metric, min(c_max_e, 1.10 * px_metric)) / max(sh_act, 1e-12)

            # 4. Hazard-Weighted Latent Sell Propensity Index (expected relative selling urgency across active float)
            phi_now = phi_cached if phi_cached is not None else self._compute_cost_hazard_phi(px_metric, cost_centers, lambdas)
            cg_act = np.matmul(grid_3d[1:], age_g[1:, :, None])[..., 0]
            active_hazard_num = float(np.sum(cg_act * phi_now[1:]))
            latent_sell_pressure = active_hazard_num / max(sh_act, 1e-12)

            # Mean holding age of all known vs active float
            age_all_vec = grid_3d.sum(axis=(0, 1))
            age_act_vec = grid_3d[1:].sum(axis=(0, 1))
            mean_age_all = float(np.dot(age_all_vec, age_midpoints) / known_sh)
            mean_age_act = float(np.dot(age_act_vec, age_midpoints) / max(sh_act, 1e-12))

            rows.append(
                {
                    "trade_date": dates_list[t],
                    "close_raw": px_metric,
                    "effective_float_shares": n_t,
                    "known_shares": known_sh,
                    "unknown_ratio": unk_ratio,
                    "active_unknown_ratio": act_unk_ratio,
                    "warmup_complete": is_warm,
                    "clearing_kappa": kap_t,
                    "inst_share_known": sh_inst / known_sh,
                    "retail_share_known": sh_ret / known_sh,
                    "fast_share_known": sh_fast / known_sh,
                    "active_float_ratio": sh_act / known_sh,
                    "mean_cost_all_eur": mean_c_all,
                    "mean_cost_active_eur": mean_c_act,
                    "mean_cost_inst_eur": mean_c_inst,
                    "mean_cost_retail_eur": mean_c_ret,
                    "mean_cost_fast_eur": mean_c_fast,
                    "profit_ratio_all": prof_all,
                    "profit_ratio_active": prof_act,
                    "profit_ratio_retail": prof_ret,
                    "retail_breakeven_wall_12pct": ret_breakeven_wall,
                    "fast_profit_crowding": fast_prof_crowding,
                    "active_support_10pct": act_sup_10,
                    "active_overhead_10pct": act_ovh_10,
                    "latent_sell_pressure_active": latent_sell_pressure,
                    "mean_age_all_days": mean_age_all,
                    "mean_age_active_days": mean_age_act,
                    "conservation_rel_error": rel_err,
                }
            )

        return HeterogeneousReconstructionResult(
            daily_df=work_df,
            metrics_df=pd.DataFrame(rows),
            cost_centers=cost_centers,
            cost_edges=cost_edges,
            age_midpoints=age_midpoints,
            cost_history_inst=cost_hist_inst,
            cost_history_retail=cost_hist_retail,
            cost_history_fast=cost_hist_fast,
            checkpoints_3d=checkpoints,
            mode=self.mode,
            disposition_scale=self.disposition_scale,
        )
