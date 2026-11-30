"""Real-data integration tests for MHD-TR Phase 1 on Nokia (NOKIA.HE, 2010–present)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from holdings.baseline import BaselineHoldingEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_real_nokia_processed_data_and_holding_invariants() -> None:
    clean_parquet = PROJECT_ROOT / "data" / "processed" / "nokia_he_daily_clean.parquet"
    assert clean_parquet.exists(), "Processed Nokia Parquet file must exist after Phase 1 run."

    df = pd.read_parquet(clean_parquet)
    assert len(df) > 4000
    assert df["trade_date"].iloc[0].startswith("2010-01")
    # Ensure phantom Dec 31 zero-volume bars (2010-12-31, 2012-12-31) were removed
    assert "2010-12-31" not in set(df["trade_date"])
    assert "2012-12-31" not in set(df["trade_date"])

    # Ensure Point-in-Time pre-Alcatel-Lucent share count (~3.71B) vs post-2016 (~5.7B) is respected
    sh_2010 = float(df.loc[df["trade_date"].str.startswith("2010-01"), "effective_float_shares"].iloc[0])
    sh_2017 = float(df.loc[df["trade_date"].str.startswith("2017-01"), "effective_float_shares"].iloc[0])
    assert 3.5e9 < sh_2010 < 4.0e9
    assert 5.4e9 < sh_2017 < 6.0e9

    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "defaults.yaml").read_text(encoding="utf-8"))
    c_cfg = cfg["holdings"]["cost_grid"]
    a_cfg = cfg["holdings"]["age_grid"]

    engine = BaselineHoldingEngine(
        cost_min=float(c_cfg["min_eur"]),
        cost_max=float(c_cfg["max_eur"]),
        cost_step=float(c_cfg["step_eur"]),
        max_age_days=int(a_cfg["max_age_days"]),
        alpha=1.0,
        price_distribution="triangular",
        age_summary_buckets=a_cfg["summary_buckets"],
    )
    res = engine.reconstruct(df)

    # 1. Exact share conservation across entire 16-year real history
    assert float(res.metrics_df["conservation_rel_error"].max()) < 1e-12

    # 2. Warmup completed well before recent evaluation years
    assert bool(res.metrics_df["warmup_complete"].iloc[-1]) is True
    assert float(res.metrics_df["unknown_ratio"].iloc[-1]) < 0.01

    # 3. Arbitrary historical date query works for any point in 2010-2026
    for target_dt in ("2012-07-18", "2016-01-08", "2021-01-27", df["trade_date"].iloc[-1]):
        snap = res.query_state(target_dt, allow_previous_trading_day=True, include_joint_2d=True)
        assert snap.joint_2d_shares is not None
        assert np.isclose(
            snap.joint_2d_shares.sum() + snap.unknown_shares,
            snap.effective_float_shares,
            rtol=1e-12,
        )
        assert snap.cost_p05_eur <= snap.cost_p50_eur <= snap.cost_p95_eur
        assert 0.0 <= snap.profit_share_ratio_known <= 1.0
