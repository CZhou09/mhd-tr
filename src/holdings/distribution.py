"""Intraday transaction price probability distributions D_t(c) over discrete cost grids.

Strictly follows MHD-TR Technical Specification Section 5.2:
- Integrates exact analytic CDFs across bin edges [e_i, e_{i+1}] so total probability sums strictly to 1.0.
- Supports 'triangular' (matching observed VWAP when available, otherwise typical price),
  'uniform' on [Low, High], and 'close' (Dirac delta at Close).
- Zero probability mass outside bins intersecting [Low, High].
"""

from __future__ import annotations

import numpy as np


def make_cost_grid(min_price: float, max_price: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Construct cost bin centers and bin edges.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (centers, edges) where len(edges) == len(centers) + 1.
    """
    if step <= 0.0:
        raise ValueError("Cost grid step must be positive.")
    if max_price <= min_price:
        raise ValueError("max_price must be strictly greater than min_price.")

    n_bins = int(np.round((max_price - min_price) / step)) + 1
    centers = min_price + np.arange(n_bins, dtype=np.float64) * step
    edges = np.empty(n_bins + 1, dtype=np.float64)
    edges[:-1] = centers - 0.5 * step
    edges[-1] = centers[-1] + 0.5 * step
    return centers, edges


def _triangular_cdf(x: np.ndarray, low: float, mode: float, high: float) -> np.ndarray:
    """Exact analytic CDF of Triangular(low, mode, high) evaluated at array x."""
    span = high - low
    out = np.zeros_like(x, dtype=np.float64)
    out[x >= high] = 1.0

    in_range = (x > low) & (x < high)
    if not np.any(in_range):
        return out

    xi = x[in_range]
    res = np.empty_like(xi)

    left_span = mode - low
    right_span = high - mode

    left_mask = xi <= mode
    if left_span > 0.0 and np.any(left_mask):
        res[left_mask] = ((xi[left_mask] - low) ** 2) / (span * left_span)
    elif np.any(left_mask):
        res[left_mask] = 0.0

    right_mask = ~left_mask
    if right_span > 0.0 and np.any(right_mask):
        res[right_mask] = 1.0 - ((high - xi[right_mask]) ** 2) / (span * right_span)
    elif np.any(right_mask):
        res[right_mask] = 1.0

    out[in_range] = res
    return out


def build_daily_price_distribution(
    low: float,
    high: float,
    close: float,
    cost_edges: np.ndarray,
    method: str = "triangular",
    vwap: float | None = None,
) -> np.ndarray:
    """Compute normalized discrete price distribution D_t(c) on the given cost grid.

    Parameters
    ----------
    low, high, close : float
        Daily price range and closing price (must satisfy 0 < low <= close <= high, up to float rounding).
    cost_edges : np.ndarray
        Monotonically increasing bin edges of shape (M + 1,).
    method : str
        One of {'triangular', 'uniform', 'close'}.
    vwap : float | None
        Observed exchange VWAP if available; if None or NaN, falls back to typical price (H + L + C) / 3.

    Returns
    -------
    np.ndarray
        Normalized probability vector of shape (M,) summing to 1.0, non-negative, and strictly 0
        for bins completely disjoint from [low, high] (or not containing `close` when method='close').
    """
    n_bins = len(cost_edges) - 1
    if high < low - 1e-9:
        raise ValueError(f"Invalid bar: high ({high}) < low ({low}).")

    low_c = float(min(low, high))
    high_c = float(max(low, high))
    close_c = float(np.clip(close, low_c, high_c))

    if low_c < cost_edges[0] or high_c > cost_edges[-1]:
        raise ValueError(
            f"Bar price range [{low_c:.4f}, {high_c:.4f}] exceeds cost grid bounds "
            f"[{cost_edges[0]:.4f}, {cost_edges[-1]:.4f}]."
        )

    method_key = method.lower().strip()
    if method_key not in ("triangular", "uniform", "close"):
        raise ValueError(f"Unsupported price distribution method: {method!r}")

    # Degenerate flat bar (high == low) or explicit Dirac delta at close
    if method_key == "close" or (high_c - low_c) <= 1e-12:
        target = close_c if method_key == "close" else 0.5 * (low_c + high_c)
        bin_idx = int(np.searchsorted(cost_edges, target, side="right") - 1)
        bin_idx = int(np.clip(bin_idx, 0, n_bins - 1))
        dist = np.zeros(n_bins, dtype=np.float64)
        dist[bin_idx] = 1.0
        return dist

    if method_key == "uniform":
        clipped = np.clip(cost_edges, low_c, high_c)
        cdf = (clipped - low_c) / (high_c - low_c)
        dist = np.diff(cdf)
    else:
        # Triangular distribution: match VWAP mean = (L + mode + H)/3 when observed, else typical price
        if vwap is not None and not np.isnan(vwap):
            inferred_mode = 3.0 * float(vwap) - low_c - high_c
            mode_c = float(np.clip(inferred_mode, low_c, high_c))
        else:
            mode_c = (low_c + high_c + close_c) / 3.0
            mode_c = float(np.clip(mode_c, low_c, high_c))

        cdf = _triangular_cdf(cost_edges, low=low_c, mode=mode_c, high=high_c)
        dist = np.diff(cdf)

    # Guard against tiny negative float rounding and ensure exact normalization
    dist = np.maximum(dist, 0.0)
    total = float(dist.sum())
    if total <= 0.0:
        bin_idx = int(np.clip(np.searchsorted(cost_edges, close_c, side="right") - 1, 0, n_bins - 1))
        dist[bin_idx] = 1.0
    else:
        dist /= total
    return dist
