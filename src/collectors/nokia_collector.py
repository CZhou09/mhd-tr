"""Data collector for Nokia (NOKIA.HE) historical market and share structure data.

Strictly follows MHD-TR Technical Specification Section 2 & Section 13:
- Preserves raw immutable files in data/raw/ (never overwrites existing raw snapshots unless explicitly forced).
- Records provenance metadata: source, URL/endpoint, fetch timestamp (UTC), SHA-256 checksum, currency, venue, and quality notes.
- Never fabricates market records.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

SEC_USER_AGENT = "MHD-TR-Research/0.1 (computational-physics-research@university.fi)"
SEC_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000924613.json"
SEC_2012_20F_URL = "https://www.sec.gov/Archives/edgar/data/924613/000119312513095072/d484054d20f.htm"
SEC_2016_20F_URL = "https://www.sec.gov/Archives/edgar/data/924613/000119312517093200/d283248d20f.htm"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_immutable(path: Path, allow_overwrite: bool = False) -> None:
    if path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Raw data file already exists and is immutable by spec: {path}. "
            "Use existing raw data or create a new versioned snapshot."
        )


def fetch_nokia_he_ohlcv(
    raw_dir: Path,
    start_date: str = "2010-01-01",
    symbol: str = "NOKIA.HE",
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Fetch unadjusted daily OHLCV, Dividends, and Stock Splits for NOKIA.HE."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "nokia_he_daily_raw.parquet"

    fetched_at = datetime.now(timezone.utc).isoformat()
    if out_path.exists() and not allow_overwrite:
        return {
            "dataset": "nokia_he_daily_raw",
            "path": str(out_path),
            "reused_existing": True,
            "sha256": _sha256_file(out_path),
        }

    _guard_immutable(out_path, allow_overwrite=allow_overwrite)

    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start_date, auto_adjust=False, actions=True)
    if df.empty:
        raise RuntimeError(f"Failed to retrieve market history for {symbol} starting {start_date}.")

    df = df.copy()
    df.index.name = "local_timestamp"
    df = df.reset_index()
    df["local_timestamp_iso"] = df["local_timestamp"].astype(str)
    df["utc_timestamp"] = pd.to_datetime(df["local_timestamp"], utc=True)
    df["source"] = "yahoo_finance_yfinance"
    df["symbol"] = symbol
    df["venue"] = "XHEL"
    df["currency"] = "EUR"
    df["fetched_at_utc"] = fetched_at

    df.to_parquet(out_path, index=False)

    return {
        "dataset": "nokia_he_daily_raw",
        "path": str(out_path),
        "source": "yahoo_finance_yfinance",
        "symbol": symbol,
        "venue": "XHEL",
        "currency": "EUR",
        "coverage_mode": "partial_market_coverage_helsinki_only",
        "fetched_at_utc": fetched_at,
        "row_count": int(len(df)),
        "first_date": str(df["local_timestamp"].iloc[0]),
        "last_date": str(df["local_timestamp"].iloc[-1]),
        "sha256": _sha256_file(out_path),
        "quality_note": (
            "Unadjusted OHLCV + Dividends + Stock Splits on Nasdaq Helsinki (XHEL). "
            "VWAP not provided by Yahoo Finance; intraday distribution must be marked approximate."
        ),
    }


def _parse_sec_historical_20f_shares(headers: dict[str, str]) -> list[dict[str, Any]]:
    """Extract audited pre-XBRL (2009-2016) share counts directly from Nokia SEC Form 20-F filings."""
    records: list[dict[str, Any]] = []

    # 1. Extract 2009-2012 Consolidated Statements of Changes in Shareholders' Equity from 2012 Form 20-F
    r_2012 = requests.get(SEC_2012_20F_URL, headers=headers, timeout=30)
    r_2012.raise_for_status()
    text_2012 = BeautifulSoup(r_2012.text, "lxml").get_text(" ", strip=True)

    # Pattern matches e.g. "Balance at December 31, 2009 3 708 262 246"
    for year in (2009, 2010, 2011, 2012):
        m = re.search(
            rf"Balance\s+at\s+December\s+31,\s*{year}\s+(3[\s,\xa0]*\d{{3}}[\s,\xa0]*\d{{3}})\s+246",
            text_2012,
        )
        if m:
            thousands_val = int(re.sub(r"[\s,\xa0]", "", m.group(1)))
            records.append(
                {
                    "economic_date": f"{year}-12-31",
                    # Year-end Trade Register share counts in Finland are publicly disclosed at year-end
                    "available_date": f"{year}-12-31",
                    "sec_filing_date": "2013-03-07",
                    "shares_issued": None,
                    "treasury_shares": None,
                    "effective_float_shares": thousands_val * 1000,
                    "event_type": "annual_balance_sheet",
                    "source": "SEC_EDGAR_Form_20F_2012",
                    "source_url": SEC_2012_20F_URL,
                }
            )

    # 2. Extract 2012-2016 5-year share table and Jan 7, 2016 Alcatel-Lucent settlement from 2016 Form 20-F
    r_2016 = requests.get(SEC_2016_20F_URL, headers=headers, timeout=30)
    r_2016.raise_for_status()
    text_2016 = BeautifulSoup(r_2016.text, "lxml").get_text(" ", strip=True)

    table_match = re.search(
        r"As\s+of\s+December\s+31\s+2016\s+2015\s+2014\s+2013\s+2012.*?"
        r"Shares,\s*\(000s\)\s+([\d\s\xa0]+?)\s+Shares\s+owned\s+by\s+the\s+Group,\s*\(000s\)\s+([\d\s\xa0]+?)\s+"
        r"Number\s+of\s+shares\s+excluding\s+shares\s+owned\s+by\s+the\s+Group,\s*\(000s\)\s+([\d\s\xa0]+)",
        text_2016,
    )
    if not table_match:
        raise RuntimeError("Could not parse 2012-2016 share table from Nokia 2016 Form 20-F.")

    def _parse_5_cols(raw_str: str, count: int = 5) -> list[int]:
        # Numbers formatted as space-grouped thousands, e.g. "5 836 055 3 992 864 ..."
        tokens = re.findall(r"\d+", raw_str)
        # Reconstruct 5 integers: issued/excl are 7-digit thousands (3 groups: X XXX XXX),
        # treasury are 5-6 digit thousands (2 groups: XXX XXX or XX XXX).
        vals: list[int] = []
        idx = 0
        while len(vals) < count and idx < len(tokens):
            if len(tokens[idx]) == 1 and idx + 2 < len(tokens) and len(tokens[idx + 1]) == 3 and len(tokens[idx + 2]) == 3:
                vals.append(int(tokens[idx] + tokens[idx + 1] + tokens[idx + 2]))
                idx += 3
            elif len(tokens[idx]) in (2, 3) and idx + 1 < len(tokens) and len(tokens[idx + 1]) == 3:
                vals.append(int(tokens[idx] + tokens[idx + 1]))
                idx += 2
            else:
                break
        return vals

    issued_5 = _parse_5_cols(table_match.group(1), 5)
    treasury_5 = _parse_5_cols(table_match.group(2), 5)
    excl_5 = _parse_5_cols(table_match.group(3), 5)

    years_desc = [2016, 2015, 2014, 2013, 2012]
    if len(issued_5) == 5 and len(treasury_5) == 5:
        for idx, yr in enumerate(years_desc):
            issued_sh = issued_5[idx] * 1000
            treas_sh = treasury_5[idx] * 1000
            excl_sh = excl_5[idx] * 1000 if idx < len(excl_5) else (issued_sh - treas_sh)
            records.append(
                {
                    "economic_date": f"{yr}-12-31",
                    "available_date": f"{yr}-12-31",
                    "sec_filing_date": "2017-03-23",
                    "shares_issued": issued_sh,
                    "treasury_shares": treas_sh,
                    "effective_float_shares": excl_sh,
                    "event_type": "annual_balance_sheet",
                    "source": "SEC_EDGAR_Form_20F_2016",
                    "source_url": SEC_2016_20F_URL,
                }
            )

    # Extract exact Alcatel-Lucent initial exchange offer share issuance disclosed in 2016 Form 20-F
    alu_match = re.search(
        r"consisted\s+of\s+(1[\s,\xa0]*831[\s,\xa0]*136[\s,\xa0]*063)\s+new\s+shares\s+and\s+"
        r"(11[\s,\xa0]*021[\s,\xa0]*968)\s+treasury\s+shares",
        text_2016,
    )
    alu_date_match = re.search(
        r"(January\s+7,\s*2016)\s+the\s+Group\s+announced\s+that\s+it\s+had\s+settled\s+the\s+offer\s+and\s+registered\s+the\s+new\s+shares",
        text_2016,
    )
    if alu_match and alu_date_match:
        alu_new = int(re.sub(r"[\s,\xa0]", "", alu_match.group(1)))
        alu_treas = int(re.sub(r"[\s,\xa0]", "", alu_match.group(2)))
        # Base at 2015-12-31 plus newly delivered Alcatel-Lucent consideration shares registered on 2016-01-07
        base_2015 = next(r for r in records if r["economic_date"] == "2015-12-31" and r["shares_issued"] is not None)
        records.append(
            {
                "economic_date": "2016-01-07",
                "available_date": "2016-01-07",
                "sec_filing_date": "2017-03-23",
                "shares_issued": int(base_2015["shares_issued"]) + alu_new,
                "treasury_shares": int(base_2015["treasury_shares"]) - alu_treas,
                "effective_float_shares": int(base_2015["effective_float_shares"]) + alu_new + alu_treas,
                "event_type": "corporate_action_alcatel_lucent_exchange_settlement",
                "source": "SEC_EDGAR_Form_20F_2016_Event_Disclosure",
                "source_url": SEC_2016_20F_URL,
            }
        )

    return records


def fetch_nokia_share_structure(
    raw_dir: Path,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Fetch official Nokia share counts from SEC EDGAR XBRL + 20-F filings and diagnostic YF series."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    sec_json_path = raw_dir / "sec_cik0000924613_companyfacts.json"
    shares_raw_path = raw_dir / "nokia_share_structure_raw.parquet"
    yf_shares_path = raw_dir / "nokia_yf_shares_diagnostic_raw.parquet"

    if shares_raw_path.exists() and not allow_overwrite:
        return {
            "dataset": "nokia_share_structure_raw",
            "path": str(shares_raw_path),
            "reused_existing": True,
            "sha256": _sha256_file(shares_raw_path),
        }

    _guard_immutable(shares_raw_path, allow_overwrite=allow_overwrite)

    fetched_at = datetime.now(timezone.utc).isoformat()
    headers = {"User-Agent": SEC_USER_AGENT}

    r_facts = requests.get(SEC_COMPANY_FACTS_URL, headers=headers, timeout=30)
    r_facts.raise_for_status()
    company_facts = r_facts.json()
    if not sec_json_path.exists() or allow_overwrite:
        sec_json_path.write_text(json.dumps(company_facts), encoding="utf-8")

    # 1. Pre-2017 audited records from SEC Form 20-F
    records = _parse_sec_historical_20f_shares(headers=headers)

    # 2. 2017-2025 XBRL audited IFRS share counts
    ifrs = company_facts.get("facts", {}).get("ifrs-full", {})
    dei = company_facts.get("facts", {}).get("dei", {})

    # Keep earliest filing for each economic_date for Point-in-Time accuracy
    outstanding_by_end: dict[str, dict[str, Any]] = {}
    for rec in ifrs.get("NumberOfSharesOutstanding", {}).get("units", {}).get("shares", []):
        end_dt = rec.get("end")
        filed_dt = rec.get("filed")
        if end_dt and filed_dt:
            if end_dt not in outstanding_by_end or filed_dt < outstanding_by_end[end_dt]["filed"]:
                outstanding_by_end[end_dt] = rec

    treasury_by_end: dict[str, dict[str, Any]] = {}
    for rec in ifrs.get("SharesInEntityHeldByEntityOrByItsSubsidiariesOrAssociates", {}).get("units", {}).get("shares", []):
        end_dt = rec.get("end")
        filed_dt = rec.get("filed")
        if end_dt and filed_dt:
            if end_dt not in treasury_by_end or filed_dt < treasury_by_end[end_dt]["filed"]:
                treasury_by_end[end_dt] = rec

    dei_issued_by_end: dict[str, dict[str, Any]] = {}
    for rec in dei.get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", []):
        end_dt = rec.get("end")
        filed_dt = rec.get("filed")
        if end_dt and filed_dt:
            if end_dt not in dei_issued_by_end or filed_dt < dei_issued_by_end[end_dt]["filed"]:
                dei_issued_by_end[end_dt] = rec

    for end_dt in sorted(set(outstanding_by_end.keys()) | set(dei_issued_by_end.keys())):
        out_rec = outstanding_by_end.get(end_dt)
        treas_rec = treasury_by_end.get(end_dt)
        issued_rec = dei_issued_by_end.get(end_dt)

        issued_val = int(issued_rec["val"]) if issued_rec else None
        treas_val = int(treas_rec["val"]) if treas_rec else None
        if out_rec is not None:
            eff_val = int(out_rec["val"])
            filed_dt = out_rec["filed"]
        elif issued_val is not None and treas_val is not None:
            eff_val = issued_val - treas_val
            filed_dt = issued_rec["filed"]
        else:
            continue

        # In Finland, year-end Trade Register total/treasury share counts are public at year-end via Nasdaq Helsinki releases
        records.append(
            {
                "economic_date": end_dt,
                "available_date": end_dt,
                "sec_filing_date": filed_dt,
                "shares_issued": issued_val,
                "treasury_shares": treas_val,
                "effective_float_shares": eff_val,
                "event_type": "annual_xbrl_balance_sheet",
                "source": "SEC_EDGAR_XBRL_CIK0000924613",
                "source_url": SEC_COMPANY_FACTS_URL,
            }
        )

    df_shares = pd.DataFrame(records)
    # Deduplicate overlapping economic_date (preferring records that include explicit issued & treasury breakdown)
    df_shares["has_breakdown"] = df_shares["shares_issued"].notna().astype(int)
    df_shares = (
        df_shares.sort_values(["economic_date", "has_breakdown"], ascending=[True, False])
        .drop_duplicates(subset=["economic_date"], keep="first")
        .drop(columns=["has_breakdown"])
        .reset_index(drop=True)
    )
    df_shares["fetched_at_utc"] = fetched_at
    df_shares.to_parquet(shares_raw_path, index=False)

    # Also save Yahoo Finance get_shares_full purely as an archived diagnostic series
    yf_sh = yf.Ticker("NOKIA.HE").get_shares_full(start="2010-01-01")
    if yf_sh is not None and len(yf_sh) > 0:
        df_yf_sh = pd.DataFrame(
            {
                "timestamp_local": yf_sh.index.astype(str),
                "utc_timestamp": pd.to_datetime(yf_sh.index, utc=True),
                "shares_raw_yf": yf_sh.values.astype("int64"),
                "source": "yahoo_finance_get_shares_full",
                "fetched_at_utc": fetched_at,
            }
        )
        if not yf_shares_path.exists() or allow_overwrite:
            df_yf_sh.to_parquet(yf_shares_path, index=False)

    return {
        "dataset": "nokia_share_structure_raw",
        "path": str(shares_raw_path),
        "sec_companyfacts_path": str(sec_json_path),
        "source": "SEC_EDGAR_Official_20F_and_XBRL",
        "fetched_at_utc": fetched_at,
        "record_count": int(len(df_shares)),
        "first_economic_date": str(df_shares["economic_date"].min()),
        "last_economic_date": str(df_shares["economic_date"].max()),
        "sha256": _sha256_file(shares_raw_path),
    }


def collect_phase1_raw_data(project_root: Path, start_date: str = "2010-01-01", allow_overwrite: bool = False) -> dict[str, Any]:
    """Run all Phase 1 raw data collectors and persist metadata manifest."""
    raw_dir = project_root / "data" / "raw"
    meta_dir = project_root / "data" / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    ohlcv_meta = fetch_nokia_he_ohlcv(raw_dir=raw_dir, start_date=start_date, allow_overwrite=allow_overwrite)
    shares_meta = fetch_nokia_share_structure(raw_dir=raw_dir, allow_overwrite=allow_overwrite)

    manifest = {
        "manifest_version": "1.0",
        "phase": "Phase 1 - Data & Holding Reconstruction",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "market_ohlcv": ohlcv_meta,
            "share_structure": shares_meta,
        },
    }
    manifest_path = meta_dir / "raw_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
