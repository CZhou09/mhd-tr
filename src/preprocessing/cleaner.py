"""Data cleaning, calendar alignment, price triple-track, and Point-in-Time share alignment.

Strictly follows MHD-TR Technical Specification Section 3:
- Time stored in UTC while preserving local exchange timezone (Europe/Helsinki).
- Distinguishes economic_date, available_date, and earliest_model_time_utc (strictly causal).
- Preserves raw prices, split-adjusted unified scale (excluding cash dividends!), and causal total return index.
- Never replaces missing or corrupted volume with zero.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def clean_nokia_phase1_data(
    raw_ohlcv_df: pd.DataFrame,
    raw_shares_df: pd.DataFrame,
    local_tz: str = "Europe/Helsinki",
    market_close_hhmm: str = "18:30",
    exclude_incomplete_intraday_bar: bool = True,
    drop_exchange_holiday_phantom_bars: bool = True,
    reference_now_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and align daily market data with Point-in-Time share structure.

    Parameters
    ----------
    raw_ohlcv_df : pd.DataFrame
        Raw daily OHLCV + Dividends + Stock Splits table.
    raw_shares_df : pd.DataFrame
        Point-in-Time share structure events table with `economic_date`, `available_date`,
        and `effective_float_shares`.
    reference_now_utc : pd.Timestamp | None
        Current UTC reference time used to exclude incomplete live intraday bars.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Cleaned daily DataFrame and diagnostic cleaning summary.
    """
    if raw_ohlcv_df.empty:
        raise ValueError("raw_ohlcv_df cannot be empty.")

    df = raw_ohlcv_df.copy()

    # 1. Parse local timestamps and construct exact market-close UTC timestamps
    if "local_timestamp" in df.columns:
        local_ts = pd.to_datetime(df["local_timestamp"])
    else:
        local_ts = pd.to_datetime(df.index)

    if local_ts.dt.tz is None:
        local_ts = local_ts.dt.tz_localize(local_tz)
    else:
        local_ts = local_ts.dt.tz_convert(local_tz)

    df["trade_date"] = local_ts.dt.strftime("%Y-%m-%d")
    close_h, close_m = (int(x) for x in market_close_hhmm.split(":"))
    local_close_ts = local_ts.dt.normalize() + pd.Timedelta(hours=close_h, minutes=close_m)
    # Handle any DST transition safety
    close_utc = local_close_ts.dt.tz_convert("UTC")

    df["local_timezone"] = local_tz
    df["close_time_utc"] = close_utc
    # Daily signal can earliest access bar at primary venue market close
    df["earliest_available_utc"] = close_utc

    df = df.sort_values("close_time_utc").drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)

    # 2. Exclude unfinished live intraday bar if snapshot was fetched before market close
    dropped_incomplete_dates: list[str] = []
    if exclude_incomplete_intraday_bar:
        if reference_now_utc is not None:
            cutoff_utc = reference_now_utc
        elif "fetched_at_utc" in df.columns and df["fetched_at_utc"].notna().all():
            cutoff_utc = pd.to_datetime(df["fetched_at_utc"], utc=True)
        else:
            cutoff_utc = pd.Timestamp.now(tz="UTC")
        incomplete_mask = df["close_time_utc"] > cutoff_utc
        if incomplete_mask.any():
            dropped_incomplete_dates = df.loc[incomplete_mask, "trade_date"].tolist()
            df = df.loc[~incomplete_mask].reset_index(drop=True)

    # Standardize raw numeric columns
    open_raw = pd.to_numeric(df["Open"], errors="coerce").astype("float64")
    high_raw = pd.to_numeric(df["High"], errors="coerce").astype("float64")
    low_raw = pd.to_numeric(df["Low"], errors="coerce").astype("float64")
    close_raw = pd.to_numeric(df["Close"], errors="coerce").astype("float64")
    vol_raw = pd.to_numeric(df["Volume"], errors="coerce").astype("float64")
    div_raw = pd.to_numeric(df.get("Dividends", 0.0), errors="coerce").fillna(0.0).astype("float64")
    split_col = pd.to_numeric(df.get("Stock Splits", 0.0), errors="coerce").fillna(0.0).astype("float64")
    # Convert Yahoo's 0.0 = "no split" convention to multiplicative split_ratio (1.0 = no split)
    split_ratio = np.where(split_col > 0.0, split_col, 1.0)

    df["open_raw"] = open_raw
    df["high_raw"] = high_raw
    df["low_raw"] = low_raw
    df["close_raw"] = close_raw
    df["volume_raw"] = vol_raw
    df["dividend_eur"] = div_raw
    df["split_ratio"] = split_ratio

    # 3. Drop exchange holiday phantom bars (e.g. Dec 31 New Year's Eve on Nasdaq Helsinki)
    dropped_holiday_dates: list[str] = []
    if drop_exchange_holiday_phantom_bars and len(df) > 1:
        prev_close = df["close_raw"].shift(1)
        is_dec31 = df["trade_date"].str.endswith("-12-31")
        is_flat_stale = (
            (df["volume_raw"] == 0.0)
            & (df["open_raw"] == df["high_raw"])
            & (df["high_raw"] == df["low_raw"])
            & (df["low_raw"] == df["close_raw"])
            & np.isclose(df["close_raw"], prev_close, rtol=1e-6, equal_nan=False)
            & (df["dividend_eur"] == 0.0)
            & (df["split_ratio"] == 1.0)
        )
        phantom_mask = is_dec31 & is_flat_stale
        if phantom_mask.any():
            dropped_holiday_dates = df.loc[phantom_mask, "trade_date"].tolist()
            df = df.loc[~phantom_mask].reset_index(drop=True)

    # 4. Validate price & volume integrity WITHOUT filling missing volume with zero (Spec Section 3.4)
    price_missing = (
        df["open_raw"].isna()
        | df["high_raw"].isna()
        | df["low_raw"].isna()
        | df["close_raw"].isna()
        | (df["low_raw"] <= 0.0)
        | (df["high_raw"] < df["low_raw"])
    )
    # Volume is corrupted/missing if NaN, negative, OR reported as 0 while intraday range High > Low
    intraday_moved = (df["high_raw"] - df["low_raw"]) > 1e-9
    volume_corrupted_zero = (df["volume_raw"] == 0.0) & intraday_moved
    volume_missing = df["volume_raw"].isna() | (df["volume_raw"] < 0.0) | volume_corrupted_zero

    df["volume_shares"] = df["volume_raw"].copy()
    df.loc[volume_missing, "volume_shares"] = np.nan

    # Approximate daily turnover value in EUR when true exchange turnover/VWAP is absent
    typical_price_raw = (df["high_raw"] + df["low_raw"] + df["close_raw"]) / 3.0
    df["typical_price_raw"] = typical_price_raw
    df["vwap_raw"] = np.nan  # Yahoo Finance does not provide true exchange VWAP
    df["vwap_is_observed"] = False
    df["approx_turnover_eur"] = df["volume_shares"] * typical_price_raw

    # Quality flags
    quality_flags = np.full(len(df), "ok_approx_intraday_vwap", dtype=object)
    quality_flags = np.where(df["volume_shares"] == 0.0, "valid_zero_volume_halt", quality_flags)
    quality_flags = np.where(volume_missing, "missing_or_corrupted_volume", quality_flags)
    quality_flags = np.where(price_missing, "missing_or_invalid_price", quality_flags)
    df["quality_flag"] = quality_flags
    df["is_valid_market_bar"] = ~(price_missing | volume_missing)

    # 5. Price Triple-Track (Spec Section 3.2)
    # (a) Causal cumulative split factor from start of series (100% look-ahead-free)
    df["causal_cum_split_factor"] = df["split_ratio"].cumprod()

    # (b) Unified split-adjusted prices aligned to end of provided sample (ONLY splits, NEVER dividends!)
    total_split = float(df["causal_cum_split_factor"].iloc[-1])
    post_split_factor = total_split / df["causal_cum_split_factor"]
    df["open_split_adj"] = df["open_raw"] / post_split_factor
    df["high_split_adj"] = df["high_raw"] / post_split_factor
    df["low_split_adj"] = df["low_raw"] / post_split_factor
    df["close_split_adj"] = df["close_raw"] / post_split_factor

    # (c) Strictly causal Total Return Index (base 100.0, reinvesting cash dividends on ex-date)
    tri = np.full(len(df), np.nan, dtype="float64")
    valid_close = df["close_raw"].to_numpy()
    splits_arr = df["split_ratio"].to_numpy()
    divs_arr = df["dividend_eur"].to_numpy()

    first_valid_idx = int(np.argmax(~np.isnan(valid_close)))
    tri[first_valid_idx] = 100.0
    last_valid_close = valid_close[first_valid_idx]
    last_tri = 100.0
    for i in range(first_valid_idx + 1, len(df)):
        if not np.isnan(valid_close[i]) and last_valid_close > 0:
            gross_ret = (valid_close[i] * splits_arr[i] + divs_arr[i]) / last_valid_close
            last_tri = last_tri * gross_ret
            tri[i] = last_tri
            last_valid_close = valid_close[i]
        else:
            tri[i] = last_tri
    df["total_return_index"] = tri

    # 6. Point-in-Time Share Structure Alignment (Spec Section 3.1 & 3.3 — strictly backward merge_asof)
    sh = raw_shares_df.copy()
    sh["available_dt"] = pd.to_datetime(sh["available_date"]).dt.tz_localize(None)
    sh["economic_dt"] = pd.to_datetime(sh["economic_date"]).dt.tz_localize(None)
    sh = sh.sort_values("available_dt").reset_index(drop=True)

    df["trade_dt"] = pd.to_datetime(df["trade_date"]).dt.tz_localize(None)
    merged = pd.merge_asof(
        df.sort_values("trade_dt"),
        sh[["available_dt", "economic_date", "available_date", "shares_issued", "treasury_shares", "effective_float_shares", "source"]].rename(
            columns={
                "economic_date": "share_economic_date",
                "available_date": "share_available_date",
                "source": "share_source",
            }
        ),
        left_on="trade_dt",
        right_on="available_dt",
        direction="backward",
    )

    merged["share_data_age_days"] = (merged["trade_dt"] - merged["available_dt"]).dt.days.astype("float64")
    merged["is_valid_for_holdings"] = merged["is_valid_market_bar"] & merged["effective_float_shares"].notna() & (
        merged["effective_float_shares"] > 0
    )
    merged["observed_turnover_tau"] = np.where(
        merged["is_valid_for_holdings"],
        merged["volume_shares"] / merged["effective_float_shares"],
        np.nan,
    )
    merged["coverage_mode"] = "partial_market_coverage_helsinki_only"
    merged["venue"] = "XHEL"
    merged["currency"] = "EUR"

    merged = merged.drop(columns=["trade_dt", "available_dt"])

    summary = {
        "cleaned_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_rows": int(len(raw_ohlcv_df)),
        "output_rows": int(len(merged)),
        "first_trade_date": str(merged["trade_date"].iloc[0]) if len(merged) else None,
        "last_trade_date": str(merged["trade_date"].iloc[-1]) if len(merged) else None,
        "dropped_incomplete_intraday_dates": dropped_incomplete_dates,
        "dropped_exchange_holiday_phantom_dates": dropped_holiday_dates,
        "missing_or_corrupted_volume_count": int(volume_missing.sum()),
        "missing_or_invalid_price_count": int(price_missing.sum()),
        "valid_zero_volume_halt_count": int((merged["quality_flag"] == "valid_zero_volume_halt").sum()),
        "dividend_events_count": int((merged["dividend_eur"] > 0).sum()),
        "split_events_count": int((merged["split_ratio"] != 1.0).sum()),
        "coverage_mode": "partial_market_coverage_helsinki_only",
    }
    return merged, summary


def run_phase1_preprocessing(project_root: Path, config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw Phase 1 files, run cleaning pipeline, and write Parquet + metadata manifest."""
    raw_dir = project_root / "data" / "raw"
    proc_dir = project_root / "data" / "processed"
    meta_dir = project_root / "data" / "metadata"
    proc_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    raw_ohlcv = pd.read_parquet(raw_dir / "nokia_he_daily_raw.parquet")
    raw_shares = pd.read_parquet(raw_dir / "nokia_share_structure_raw.parquet")

    data_cfg = config.get("data", {})
    cleaned_df, summary = clean_nokia_phase1_data(
        raw_ohlcv_df=raw_ohlcv,
        raw_shares_df=raw_shares,
        local_tz=data_cfg.get("local_timezone", "Europe/Helsinki"),
        market_close_hhmm=data_cfg.get("market_close_local", "18:30"),
        exclude_incomplete_intraday_bar=bool(data_cfg.get("exclude_incomplete_intraday_bar", True)),
        drop_exchange_holiday_phantom_bars=bool(data_cfg.get("drop_exchange_holiday_phantom_bars", True)),
    )

    out_parquet = proc_dir / "nokia_he_daily_clean.parquet"
    cleaned_df.to_parquet(out_parquet, index=False)

    shares_parquet = proc_dir / "nokia_share_events_clean.parquet"
    raw_shares.sort_values("available_date").to_parquet(shares_parquet, index=False)

    summary["processed_daily_parquet"] = str(out_parquet)
    summary["processed_shares_parquet"] = str(shares_parquet)
    (meta_dir / "processed_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return cleaned_df, summary
