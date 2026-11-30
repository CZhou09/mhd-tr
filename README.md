# Market Holding Dynamics & Thermal Risk Model (MHD-TR) — Phase 1, Phase 2 & Phase 3

**Phase 1: Data Collection, Standardization & 2D Market Holding Reconstruction (`NOKIA.HE`)**  
**Phase 2: Thermal Risk Prototype, 20-Day Probabilistic Price Cone & Purged Walk-Forward Falsification**  
**Phase 3: $K=3$ Heterogeneous Investor Archetypes, Behavioral Selling Hazards & Ablation Suite**

## 1. Overview & Epistemological Separation

This repository implements **Phases 1–3** of the MHD-TR Technical Specification v1.0. It reconstructs both the uniform 2D holding state $C_t(c, a)$ and the 3D heterogeneous investor holding state $C_t(c, a, k)$ (Cost Basis $c \times$ Holding Age $a \times$ Investor Archetype $k$) together with explicit **Unknown Inventory** $U_{t,k}$ for **Nokia Oyj (`NOKIA.HE`, Nasdaq Helsinki)** from `2010-01-04` to the latest closed trading session.

Every output strictly separates:
- **Observed Data**: Unadjusted EUR OHLC prices, primary-venue share volume (`XHEL`), cash dividends, stock splits, and audited SEC EDGAR (`Form 20-F` / XBRL `CIK 0000924613`) issued & treasury share counts.
- **Estimated State**: Intraday transaction price distribution $D_t(c)$, Poisson-deduplicated effective turnover $u_t = 1 - \exp(-\alpha \tau_t)$, known holding density $C_t(c, a)$ / $C_t(c, a, k)$, unknown pre-sample inventory $U_t$, conditioned mean/quantile cost basis, profit share ratio, and holding age distribution.
- **Uncertainty Envelopes**: Multi-parameter sensitivity bounds across $\alpha \in \{0.50, 0.75, 1.00, 1.25, 1.50\}$, $D_t(c) \in \{\text{Triangular}, \text{Uniform}, \text{Close}\}$, and behavioral prior scaling $s \in \{0.6, 1.0, 1.4\}$.

## 2. Explicit Model Assumptions & Coverage Flags (Phase 1)

1. **Partial Market Coverage (`partial_market_coverage_helsinki_only`)**:
   Phase 1 uses **Nasdaq Helsinki (`NOKIA.HE`, EUR)** primary-lit volume only. NYSE ADR (`NOK`) and European MTF/dark-pool volumes are not merged in Phase 1; therefore observed turnover $\tau_t = V_t^{\text{XHEL}} / N_t$ represents a lower bound on global consolidated turnover (explored via the $\alpha$ sensitivity envelope).
2. **Price Scale & Corporate Actions**:
   - Cash dividends are **never** subtracted from historical purchase cost basis (preserving behavioral/tax break-even anchoring), while a causal `total_return_index` is maintained separately.
   - Stock splits apply exact moment-preserving barycentric remapping ($c' = c/s$, $Q' = sQ$), guaranteeing machine-precision invariance of total economic holding cost $\sum c \cdot C_t(c, a)$.
   - Share count changes ($\Delta N_t \neq 0$, e.g. buyback cancellations or the `2016-01-07` Alcatel-Lucent exchange offer share settlement) rescale pre-trade inventory pro-rata so $U_t + \sum_{c,a} C_t(c, a) \equiv N_t$ holds on every trading day to $< 10^{-12}$ relative error.
3. **Unknown Initial Inventory (`Unknown Inventory`)**:
   At $t = 0$ (`2010-01-04`), 100% of float shares initialize in $U_0 = N_0$. All cost and age summary metrics are computed strictly over **known** inventory $N_t^{\text{known}} = N_t - U_t$; unknown shares are never assigned fabricated prices.
4. **Holding Age Grid**:
   Exact daily integer holding ages `0..1249` trading days (~5 years, covering >75% of Finnish retail exchange-traded holding spells documented in Keloharju & Lehtinen 2021) plus an absorbing `1250d+` tail bucket.

## 3. Phase 2 Architecture & Scientific Falsification Protocol

- **Four Causal Physical Feature Dimensions** (`src/thermodynamics/phase2_features.py`):
  1. *Static 2D Phase-Space Potential*: Profit ratio, overheat cost premium vs. underwater depth split, `<=60d` short-age profit crowding, and grid-invariant differential entropy spread.
  2. *Dynamic 2D Phase-Space Flux ($\Delta C_t$)*: Young-chip influx velocity, price-vs-cost migration lag (hollow surge), `10%` downside support cushion (vacuum fragility), `10%` overhead young trapped supply, and log asymmetric impedance.
  3. *Market Effective Temperature ($T_t$)*: 20d Parkinson high-low volatility, abnormal turnover surge, and strictly causal expanding thermal Z-score / percentile.
  4. *Microstructure Illiquidity ($\Lambda_t$)*: Log 20d Amihud illiquidity (`%` return impact per `€1M` traded).
- **Purged Expanding Walk-Forward Validation** (`src/validation/phase2_walkforward.py`):
  - Enforces a strict `20`-trading-day Purge Gap (`purge_gap_days >= horizon_days`) before every out-of-sample test block (`2018-01-02` to present).
  - Evaluates a 4-tier falsification ladder (`Baseline 0: Mom+RSI` -> `Baseline 1: +Vol+Turnover+Amihud` -> `MHD-TR 1D` -> `MHD-TR 2D Full`) with 25-day Moving-Block Bootstrap tests and `α ∈ {0.5, 1.0, 1.5}` holding uncertainty propagation.

## 4. Phase 3 Heterogeneous Investor Engine & Behavioral Ablation

- **$K=3$ Literature-Grounded Investor Archetypes** (`src/holdings/heterogeneous.py`):
  1. **Institutional / Sovereign / Index Core (`k=0`, `w*=0.58`, `λ=0.18`)**: Low turnover, nearly return-insensitive holding core anchored to Nokia `Form 20-F` / Solidium / Nordic institutional ownership disclosures.
  2. **Disposition-Effect Retail (`k=1`, `w*=0.25`, `λ=1.00`)**: Loss aversion below cost basis, break-even / small-gain selling spike near $r=0$, and power-law tenure lock-in (Grinblatt & Keloharju 2001; Odean 1998; Keloharju & Lehtinen 2021).
  3. **Fast / Swing Capital (`k=2`, `w*=0.17`, `λ=6.50`)**: Short-horizon active float with rapid stop-loss selling hazard on drawdowns.
- **Exact Concave Monotone Clearing Solver**:
  Solves $s_t(c, a, k) = 1 - \exp(-\kappa_t \tilde{h}_t(c, a, k)) \in [0, 1)$ each day so total sold shares across **both** known cohorts and unknown pre-sample inventory $U_{t-1,k}$ match $V_t^{\text{eff}} = N_t u_t$ to $< 10^{-13}$ relative error.
- **Zero Target Optimization & 5-Tier Purged Ablation** (`src/validation/phase3_ablation.py`):
  All behavioral parameters are strictly fixed to external empirical priors with zero tuning on crash labels, evaluated head-to-head across `Baseline 1`, `MHD-2D Uniform`, `MHD-3D Age-Only`, `MHD-3D Disposition-Only`, and `MHD-3D Full Heterogeneous`.

## 5. Usage

```bash
# Run Phase 1 pipeline (collect -> clean -> 2D reconstruct -> 15-model sensitivity -> plots)
PYTHONPATH=src .venv/bin/python src/run_phase1.py

# Run Phase 2 pipeline (2D features -> 20d purged walk-forward -> quantile cone -> falsification plots)
PYTHONPATH=src .venv/bin/python src/run_phase2.py --date 2026-06-03

# Run Phase 3 pipeline (3D heterogeneous reconstruction -> 5-model purged ablation -> plots)
PYTHONPATH=src .venv/bin/python src/run_phase3.py --date 2026-11-27

# Run full Phase 1 + Phase 2 + Phase 3 unit & real-data integration test suite
.venv/bin/pytest -q
```


