"""Real-data integration tests for MHD-TR Phase 2 on Nokia (NOKIA.HE, 2018–2026 OOS)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_real_nokia_phase2_outputs_and_calibration() -> None:
    daily_parquet = PROJECT_ROOT / "results" / "phase2_thermal_risk_daily.parquet"
    report_json = PROJECT_ROOT / "results" / "phase2_falsification_report.json"
    assert daily_parquet.exists(), "phase2_thermal_risk_daily.parquet must exist after run_phase2.py."
    assert report_json.exists(), "phase2_falsification_report.json must exist after run_phase2.py."

    pdf = pd.read_parquet(daily_parquet)
    rep = json.loads(report_json.read_text(encoding="utf-8"))

    oos = pdf[pdf["is_oos"]].copy()
    assert len(oos) > 2000
    assert str(oos["trade_date"].iloc[0]).startswith("2018-01")

    # 1. Valid probabilities and alpha-sensitivity bounds on all OOS rows
    for col in ("prob_baseline_0_momentum", "prob_baseline_1_vol_illiq", "prob_mhd_tr_2d_full"):
        vals = oos[col].to_numpy(dtype=float)
        assert not np.isnan(vals).any()
        assert np.all((vals > 0.0) & (vals < 1.0))

    assert np.all(oos["prob_mhd_alpha_min"] <= oos["prob_mhd_tr_2d_full"] + 1e-12)
    assert np.all(oos["prob_mhd_tr_2d_full"] <= oos["prob_mhd_alpha_max"] + 1e-12)

    # 2. Strict quantile non-crossing on real Nokia OOS price & return cones
    assert np.all(oos["q10_ret_20d"] <= oos["q50_ret_20d"] + 1e-12)
    assert np.all(oos["q50_ret_20d"] <= oos["q90_ret_20d"] + 1e-12)
    assert np.all(oos["q10_price_20d_eur"] <= oos["q50_price_20d_eur"] + 1e-12)
    assert np.all(oos["q50_price_20d_eur"] <= oos["q90_price_20d_eur"] + 1e-12)

    # 3. Final 20 rows must have live OOS forecasts while realized forward targets remain strictly NaN
    assert oos["prob_mhd_tr_2d_full"].iloc[-20:].notna().all()
    assert oos["target_dd_20d_gt10"].iloc[-20:].isna().all()

    # 4. Empirical 80% cone coverage should be reasonably calibrated (within [70%, 90%])
    cov_80 = float(rep["summary_metrics"]["quantile_cone_oos"]["mhd_tr_2d_full"]["empirical_80pct_coverage"])
    assert 0.70 <= cov_80 <= 0.90
