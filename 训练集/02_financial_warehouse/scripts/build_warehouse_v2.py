"""
Warehouse v2.0 Builder — Ingests all newly acquired official public datasets from
`E:\\智能投顾平台\\训练集\\01_raw_external\\` into strictly point-in-time (bitemporal),
commercial-safe tables under `E:\\智能投顾平台\\训练集\\02_financial_warehouse\\`,
while strictly quarantining non-commercial research datasets (D14 JST + GMD) under
`02_financial_warehouse\\non_commercial_research\\`.

Writes ONLY inside `E:\\智能投顾平台\\训练集\\02_financial_warehouse\\`.
Strictly READ-ONLY on all source files!
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import sys
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

WAREHOUSE_ROOT = Path(r"E:\智能投顾平台\训练集\02_financial_warehouse")
RAW_EXT = Path(r"E:\智能投顾平台\训练集\01_raw_external")
LOCAL_IMPORTED_RISK = Path(r"E:\输入性金融风险-三条研究变量下载清单")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# =============================================================================
# 1. Official 2026-2028 Exchange Holiday Calendars (F11 SZSE + F05 NYSE)
# =============================================================================
def build_market_calendars() -> Dict[str, Any]:
    """Parse F11_szse_holiday_2026.txt and F05_nyse_hours_calendars.txt into market_calendars_2026_2028.json."""
    szse_path = RAW_EXT / "regulatory_sources" / "F11_szse_holiday_2026.txt"
    nyse_path = RAW_EXT / "regulatory_sources" / "F05_nyse_hours_calendars.txt"

    szse_txt = szse_path.read_text(encoding="utf-8")
    nyse_txt = nyse_path.read_text(encoding="utf-8")

    # Parse all 7 official 2026 China A-share holiday blocks from F11_szse_holiday_2026.txt
    cn_2026_blocks: List[Dict[str, Any]] = []
    cn_2026_holidays_all: List[str] = []
    cn_2026_weekday_holidays: List[str] = []
    cn_2026_holiday_names: Dict[str, str] = {}

    pattern_cn = re.compile(
        r"（[一二三四五六七]）([^：]+)：(\d{1,2})月(\d{1,2})日（星期[一二三四五六日]）至(\d{1,2})月(\d{1,2})日（星期[一二三四五六日]）休市，(\d{1,2})月(\d{1,2})日（星期[一二三四五六日]）起照常开市"
    )
    for m in pattern_cn.finditer(szse_txt):
        name = m.group(1).strip()
        m1, d1, m2, d2, mr, dr = map(int, m.groups()[1:])
        start_d = date(2026, m1, d1)
        end_d = date(2026, m2, d2)
        resume_d = date(2026, mr, dr)
        dates_in_block = []
        weekdays_in_block = []
        cur = start_d
        while cur <= end_d:
            iso = cur.isoformat()
            dates_in_block.append(iso)
            cn_2026_holidays_all.append(iso)
            cn_2026_holiday_names[iso] = name
            if cur.weekday() < 5:
                weekdays_in_block.append(iso)
                cn_2026_weekday_holidays.append(iso)
            cur += timedelta(days=1)
        cn_2026_blocks.append({
            "holiday_name": name,
            "closed_from": start_d.isoformat(),
            "closed_to": end_d.isoformat(),
            "reopen_date": resume_d.isoformat(),
            "all_closed_dates": dates_in_block,
            "weekday_closed_dates": weekdays_in_block,
        })

    assert len(cn_2026_blocks) == 7, f"Expected 7 official 2026 CN holiday blocks, parsed {len(cn_2026_blocks)}"

    # Parse 2026-2028 NYSE holidays & early-close dates from F05_nyse_hours_calendars.txt
    month_map = {
        "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
        "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
    }
    nyse_holidays_by_year: Dict[str, List[Dict[str, Any]]] = {"2026": [], "2027": [], "2028": []}
    nyse_holiday_names: Dict[str, str] = {}

    # Extract holiday table section between "Holiday1" and "1    NYSE Arca"
    m_tbl = re.search(r"Holiday1\s+2026\s+2027\s+2028(.*?)1\s+NYSE Arca", nyse_txt, re.S)
    assert m_tbl, "Could not locate NYSE 2026-2028 holiday table in F05_nyse_hours_calendars.txt"
    tbl_text = m_tbl.group(1)

    holiday_order = [
        "New Year’s Day",
        "Martin Luther King, Jr. Day",
        "Washington's Birthday",
        "Good Friday",
        "Memorial Day",
        "Juneteenth National Independence Day",
        "Independence Day",
        "Labor Day",
        "Thanksgiving Day",
        "Christmas Day",
    ]
    date_re = re.compile(
        r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),\s+"
        r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})(?:\d)?(?:\s*\([^)]+\))?"
    )

    for idx, hname in enumerate(holiday_order):
        m_start = re.search(rf"(?:^|\n){re.escape(hname)}", tbl_text)
        assert m_start is not None, f"Missing NYSE holiday row: {hname}"
        start_pos = m_start.end()
        if idx + 1 < len(holiday_order):
            m_next = re.search(rf"\n{re.escape(holiday_order[idx + 1])}", tbl_text[start_pos:])
            assert m_next is not None, f"Missing next NYSE holiday row: {holiday_order[idx + 1]}"
            end_pos = start_pos + m_next.start()
        else:
            end_pos = len(tbl_text)
        chunk = tbl_text[start_pos:end_pos]
        # Find date tokens + dash markers for missing observed holiday (e.g. Jan 1 2028 Saturday)
        # Split tokens in order: either date_re match or em-dash "—"
        tok_re = re.compile(
            r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),\s+"
            r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})"
            r"|—\d?"
        )
        matches = list(tok_re.finditer(chunk))
        assert len(matches) == 3, f"Expected 3 year slots for {hname}, got {len(matches)} in {chunk!r}"
        for yr_idx, yr in enumerate(("2026", "2027", "2028")):
            mt = matches[yr_idx]
            if mt.group(1) is None:
                continue  # Not observed (e.g. Saturday Jan 1, 2028)
            mo = month_map[mt.group(1)]
            day = int(mt.group(2))
            # Footnote digit could be glued onto day in text like "March 263" or "November 266" or "December 257"!
            # Wait: check if day > 31 (e.g. 263 -> day 26 + footnote 3, 257 -> day 25 + footnote 7)!
            if day > 31:
                day = int(str(day)[:-1])
            d_obj = date(int(yr), mo, day)
            # Verify weekday matches printed weekday!
            expected_wd = mt.group(0).split(",")[0].strip()
            actual_wd = d_obj.strftime("%A")
            if actual_wd != expected_wd:
                # Could be a single-digit day glued with footnote, e.g. July 45 -> July 4 + footnote 5!
                if len(mt.group(2)) >= 2:
                    d_alt = date(int(yr), mo, int(mt.group(2)[:-1]))
                    if d_alt.strftime("%A") == expected_wd:
                        d_obj = d_alt
            assert d_obj.strftime("%A") == expected_wd, f"Weekday mismatch for {hname} {yr}: {d_obj} is {d_obj.strftime('%A')} != {expected_wd}"
            iso = d_obj.isoformat()
            clean_name = hname.replace("’", "'")
            nyse_holidays_by_year[yr].append({"date": iso, "holiday_name": clean_name})
            nyse_holiday_names[iso] = clean_name

    # Parse 1:00 p.m. ET early-close dates from footnotes 5, 6, 7
    nyse_early_closes: List[Dict[str, Any]] = []
    # Footnote 5: Monday, July 3, 2028
    # Footnote 6: Friday, November 27, 2026, November 26, 2027, and November 24, 2028
    # Footnote 7: Thursday, December 24, 2026
    early_specs = [
        ("2026-11-27", "Day After Thanksgiving (1:00 p.m. ET Early Close)", "Footnote 6"),
        ("2026-12-24", "Christmas Eve (1:00 p.m. ET Early Close)", "Footnote 7"),
        ("2027-11-26", "Day After Thanksgiving (1:00 p.m. ET Early Close)", "Footnote 6"),
        ("2028-07-03", "Day Before Independence Day (1:00 p.m. ET Early Close)", "Footnote 5"),
        ("2028-11-24", "Day After Thanksgiving (1:00 p.m. ET Early Close)", "Footnote 6"),
    ]
    for iso_ec, label, fn_ref in early_specs:
        d_ec = date.fromisoformat(iso_ec)
        month_name = d_ec.strftime("%B")
        check_phrase = f"{month_name} {d_ec.day}, {d_ec.year}"
        assert check_phrase in nyse_txt, f"Early close phrase '{check_phrase}' not found in F05_nyse_hours_calendars.txt"
        nyse_early_closes.append({
            "date": iso_ec,
            "close_time_et": "13:00",
            "options_close_time_et": "13:15",
            "late_session_close_time_et": "17:00",
            "reason": label,
            "source_ref": fn_ref,
        })

    # Include verified historical 2020-2025 calendars so PIT engine reads one unified calendar JSON
    cal_payload = {
        "schema_version": "market_calendars.v2",
        "generated_at_utc": _utc_now(),
        "sources": {
            "CN_2026": {
                "catalog_id": "F11",
                "file": str(szse_path),
                "sha256": _sha256(szse_path),
                "notice_id": "深证会〔2025〕481号 / 证监办发〔2025〕130号",
                "published_date": "2025-12-22",
            },
            "US_NYSE_2026_2028": {
                "catalog_id": "F05",
                "file": str(nyse_path),
                "sha256": _sha256(nyse_path),
                "url": "https://www.nyse.com/trade/hours-calendars",
            },
        },
        "CN_A_SHARE": {
            "2026_official_blocks": cn_2026_blocks,
            "2026_weekday_holidays": sorted(set(cn_2026_weekday_holidays)),
            "2026_all_closed_dates": sorted(set(cn_2026_holidays_all)),
            "2026_holiday_names": cn_2026_holiday_names,
            "historical_weekday_holidays_2024_2025": sorted([
                "2024-01-01", "2024-02-09", "2024-02-12", "2024-02-13", "2024-02-14", "2024-02-15", "2024-02-16",
                "2024-04-04", "2024-04-05", "2024-05-01", "2024-05-02", "2024-05-03", "2024-06-10",
                "2024-09-16", "2024-09-17", "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-07",
                "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31", "2025-02-03", "2025-02-04",
                "2025-04-04", "2025-05-01", "2025-05-02", "2025-05-05", "2025-06-02",
                "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08",
            ]),
        },
        "US_NYSE": {
            "holidays_by_year_2026_2028": nyse_holidays_by_year,
            "holidays_2026_2028_flat": sorted(nyse_holiday_names.keys()),
            "holiday_names_2026_2028": nyse_holiday_names,
            "early_close_dates_2026_2028": nyse_early_closes,
            "core_trading_hours_et": "09:30-16:00 ET",
            "historical_holidays_2020_2025": sorted([
                "2020-01-01", "2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25",
                "2020-07-03", "2020-09-07", "2020-11-26", "2020-12-25",
                "2021-01-01", "2021-01-18", "2021-02-15", "2021-04-02", "2021-05-31",
                "2021-07-05", "2021-09-06", "2021-11-25", "2021-12-24",
                "2022-01-17", "2022-02-21", "2022-04-15", "2022-05-30", "2022-06-20",
                "2022-07-04", "2022-09-05", "2022-11-24", "2022-12-26",
                "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29",
                "2023-06-19", "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25",
                "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
                "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
                "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18",
                "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
            ]),
            "us_bank_only_settlement_holidays_2020_2028": sorted([
                "2020-10-12", "2020-11-11", "2021-10-11", "2021-11-11",
                "2022-10-10", "2022-11-11", "2023-10-09", "2023-11-10",
                "2024-10-14", "2024-11-11", "2025-10-13", "2025-11-11",
                "2026-10-12", "2026-11-11", "2027-10-11", "2027-11-11",
                "2028-10-09", "2028-11-10",
            ]),
        },
        "HK_HKEX": {
            "holidays_2024_2026": sorted([
                "2024-01-01", "2024-02-12", "2024-02-13", "2024-03-29", "2024-04-01",
                "2024-04-04", "2024-05-01", "2024-05-15", "2024-06-10", "2024-07-01",
                "2024-09-18", "2024-10-01", "2024-10-11", "2024-12-25", "2024-12-26",
                "2025-01-01", "2025-01-29", "2025-01-30", "2025-01-31", "2025-04-04",
                "2025-04-18", "2025-04-21", "2025-05-01", "2025-05-05", "2025-07-01",
                "2025-10-01", "2025-10-07", "2025-10-29", "2025-12-25", "2025-12-26",
                "2026-01-01", "2026-02-17", "2026-02-18", "2026-02-19", "2026-04-03",
                "2026-04-06", "2026-04-07", "2026-05-01", "2026-05-25", "2026-06-19",
                "2026-07-01", "2026-10-01", "2026-10-19", "2026-12-25",
            ]),
        },
    }

    out_path = WAREHOUSE_ROOT / "market_calendars_2026_2028.json"
    out_path.write_text(json.dumps(cal_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "path": str(out_path),
        "cn_2026_blocks": len(cn_2026_blocks),
        "cn_2026_weekday_holidays": len(cal_payload["CN_A_SHARE"]["2026_weekday_holidays"]),
        "nyse_2026_2028_holidays": len(cal_payload["US_NYSE"]["holidays_2026_2028_flat"]),
        "nyse_early_closes": len(nyse_early_closes),
    }


# =============================================================================
# 2. D09 ALFRED Bitemporal Macro Vintages + D11 FOMC + D12 BIS + D13 FF + D02 FX
# =============================================================================
def build_alfred_macro_vintages() -> Dict[str, Any]:
    """Ingest all 30 CSVs in D09_ALFRED into market_macro_pit/macro_vintages_pit.parquet."""
    d09_dir = RAW_EXT / "market_disclosures_and_macro" / "D09_ALFRED"
    csvs = sorted(d09_dir.glob("*.csv"))
    assert len(csvs) == 30, f"Expected 30 ALFRED CSVs, found {len(csvs)}"

    latest_vintage_date = "2026-12-23"
    rows_frames: List[pd.DataFrame] = []
    for fp in csvs:
        m_v = re.match(r"^D09_([A-Z0-9]+)_vintage_(\d{4}-\d{2}-\d{2})\.csv$", fp.name)
        m_l = re.match(r"^D09_([A-Z0-9]+)_latest\.csv$", fp.name)
        if m_v:
            series_id, v_date = m_v.group(1), m_v.group(2)
            is_latest = False
        elif m_l:
            series_id, v_date = m_l.group(1), latest_vintage_date
            is_latest = True
        else:
            continue

        df = pd.read_csv(fp)
        obs_col = df.columns[0]
        val_col = df.columns[1]
        sub = pd.DataFrame({
            "series_id": series_id,
            "observation_date": pd.to_datetime(df[obs_col], errors="coerce").dt.strftime("%Y-%m-%d"),
            "vintage_date": v_date,
            "value": pd.to_numeric(df[val_col], errors="coerce"),
            "is_latest": is_latest,
            "source_id": "D09",
            "available_at": f"{v_date}T13:30:00Z",
            "source_file": fp.name,
            "source_origin": "ALFRED_FRED_StLouisFed_Official_CSV",
            "is_proxy": False,
            "data_category": "real_observed",
            "license_scope": "public_us_macro_fred_alfred_terms",
        }).dropna(subset=["observation_date", "value"])
        # Strictly enforce zero future observation leakage inside each vintage (obs_date <= vintage_date)
        sub = sub[sub["observation_date"] <= sub["vintage_date"]].copy()
        rows_frames.append(sub)

    full = pd.concat(rows_frames, ignore_index=True)
    full = full.sort_values(["series_id", "observation_date", "vintage_date"]).reset_index(drop=True)

    out_path = WAREHOUSE_ROOT / "market_macro_pit" / "macro_vintages_pit.parquet"
    pq.write_table(pa.Table.from_pandas(full, preserve_index=False), out_path, compression="snappy")

    # Compute exact revision stats for sanity
    rev_counts = {}
    for sid, grp in full.groupby("series_id"):
        obs_revs = grp.groupby("observation_date")["value"].nunique()
        rev_counts[str(sid)] = {
            "total_vintage_rows": int(len(grp)),
            "unique_obs_dates": int(grp["observation_date"].nunique()),
            "vintages": sorted(grp["vintage_date"].unique().tolist()),
            "revised_obs_count": int((obs_revs > 1).sum()),
        }

    return {
        "table_name": "macro_vintages_pit",
        "path": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
        "row_count": int(len(full)),
        "date_min": str(full["observation_date"].min()),
        "date_max": str(full["observation_date"].max()),
        "series_summary": rev_counts,
        "source_origin": "ALFRED_FRED_StLouisFed_Official_CSV",
        "is_proxy": False,
        "license_scope": "public_us_macro_fred_alfred_terms",
        "data_category": "real_observed",
    }


def _parse_frac_rate(token: str) -> Optional[float]:
    s = token.strip().replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-").replace("\u202f", " ").replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s)
    # Match e.g. "4-1/4", "4 1/4", "4", "1/2", "0"
    m = re.match(r"^(\d+)\s*[- ]\s*(\d+)/(\d+)$", s)
    if m:
        return round(int(m.group(1)) + int(m.group(2)) / int(m.group(3)), 6)
    m2 = re.match(r"^(\d+)/(\d+)$", s)
    if m2:
        return round(int(m2.group(1)) / int(m2.group(2)), 6)
    m3 = re.match(r"^(\d+(?:\.\d+)?)$", s)
    if m3:
        return float(m3.group(1))
    return None


def build_fomc_policy_events() -> Dict[str, Any]:
    """Ingest all 61 FOMC statements from D11_FOMC into market_macro_pit/fomc_policy_events_pit.json."""
    d11_dir = RAW_EXT / "market_disclosures_and_macro" / "D11_FOMC"
    files = sorted(d11_dir.glob("FOMC_statement_*.txt"))
    assert len(files) == 61, f"Expected 61 FOMC statement txt files, found {len(files)}"

    events: List[Dict[str, Any]] = []
    num_pat = r"(?:\d+\s*-\s*\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"
    range_re = re.compile(
        rf"target range for the federal funds rate(?:\s+by\s+({num_pat})\s+percentage\s+point(?:s)?)?\s+(?:at|to)\s+({num_pat})\s+to\s+({num_pat})\s+percent",
        re.I,
    )

    for fp in files:
        m_dt = re.match(r"^FOMC_statement_(\d{4}-\d{2}-\d{2})\.txt$", fp.name)
        rel_date = m_dt.group(1) if m_dt else ""
        raw_txt = fp.read_text(encoding="utf-8", errors="replace")
        # Normalize special Unicode dashes/spaces
        norm = (
            raw_txt.replace("\u2011", "-")
            .replace("\u2013", "-")
            .replace("\u2014", "-")
            .replace("\u202f", " ")
            .replace("\xa0", " ")
        )

        # Header metadata
        url_m = re.search(r"^#\s*URL:\s*(.+)$", norm, re.M)
        title_m = re.search(r"^#\s*Title:\s*(.+)$", norm, re.M)
        source_url = url_m.group(1).strip() if url_m else ""
        title = title_m.group(1).strip() if title_m else f"FOMC Statement {rel_date}"

        # Extract statement body
        body_m = re.search(
            r"(For release at.*?)(?:Voting for the monetary|For media inquiries|Last Update)",
            norm,
            re.S | re.I,
        )
        if not body_m:
            body_m = re.search(r"(The Federal Reserve.*?)(?:For media inquiries|Last Update)", norm, re.S | re.I)
        body_clean = re.sub(r"\s+", " ", body_m.group(1)).strip() if body_m else re.sub(r"\s+", " ", norm[:1200]).strip()
        # Strip leading "For release at ... Share "
        rel_time_m = re.search(r"For release at\s+(\d{1,2}:\d{2}\s*[ap]\.m\.\s*(?:EDT|EST))", body_clean, re.I)
        rel_time_str = rel_time_m.group(1) if rel_time_m else "2:00 p.m. ET"
        # Convert EDT (UTC-4) / EST (UTC-5) to UTC available_at
        if "EST" in rel_time_str.upper():
            avail_utc = f"{rel_date}T19:00:00Z"
        else:
            avail_utc = f"{rel_date}T18:00:00Z"

        # Determine policy action & target range
        rate_sent_m = re.search(r"[^.]*target range for the federal funds rate[^.]*\.", body_clean, re.I)
        rate_sent = rate_sent_m.group(0).strip() if rate_sent_m else ""

        action = "statement_or_facility_update"
        low_pct: Optional[float] = None
        high_pct: Optional[float] = None
        delta_bps: Optional[int] = None

        if rate_sent:
            rs_low = rate_sent.lower()
            if any(k in rs_low for k in ("decided to raise", "raise the target range")):
                action = "raise"
            elif any(k in rs_low for k in ("decided to lower", "lower the target range")):
                action = "lower"
            elif any(k in rs_low for k in ("decided to maintain", "maintain the target range", "decided to keep", "keep the target range")):
                action = "maintain"

            rm = range_re.search(rate_sent)
            if rm:
                step_tok, lo_tok, hi_tok = rm.group(1), rm.group(2), rm.group(3)
                low_pct = _parse_frac_rate(lo_tok)
                high_pct = _parse_frac_rate(hi_tok)
                if step_tok:
                    step_val = _parse_frac_rate(step_tok)
                    if step_val is not None:
                        sign = 1 if action == "raise" else (-1 if action == "lower" else 0)
                        delta_bps = int(round(sign * step_val * 100))
                elif action == "maintain":
                    delta_bps = 0

        # Concise stance summary (first 2 meaningful sentences after Share)
        after_share = re.sub(r"^.*?Share\s+", "", body_clean, count=1)
        summary_snippet = after_share[:360].strip()

        events.append({
            "event_id": f"FOMC-{rel_date}",
            "meeting_date": rel_date,
            "release_date": rel_date,
            "release_time_local": rel_time_str,
            "available_at": avail_utc,
            "title": title,
            "policy_action": action,
            "target_range_low_pct": low_pct,
            "target_range_high_pct": high_pct,
            "rate_change_bps": delta_bps,
            "rate_sentence": rate_sent,
            "stance_summary": summary_snippet,
            "source_id": "D11",
            "source_url": source_url,
            "source_file": fp.name,
            "source_sha256": _sha256(fp),
            "license_scope": "us_federal_reserve_public_domain",
        })

    # Fill implied delta_bps for emergency cuts/hikes where phrase didn't explicitly state "by X percentage point"
    prev_mid: Optional[float] = None
    for ev in events:
        if ev["target_range_low_pct"] is not None and ev["target_range_high_pct"] is not None:
            mid = (ev["target_range_low_pct"] + ev["target_range_high_pct"]) / 2.0
            if ev["rate_change_bps"] is None and prev_mid is not None:
                ev["rate_change_bps"] = int(round((mid - prev_mid) * 100))
            prev_mid = mid

    payload = {
        "schema_version": "fomc_policy_events_pit.v1",
        "generated_at_utc": _utc_now(),
        "event_count": len(events),
        "date_min": events[0]["release_date"],
        "date_max": events[-1]["release_date"],
        "action_counts": {
            act: sum(1 for e in events if e["policy_action"] == act)
            for act in sorted({e["policy_action"] for e in events})
        },
        "events": events,
    }
    out_path = WAREHOUSE_ROOT / "market_macro_pit" / "fomc_policy_events_pit.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "path": str(out_path),
        "event_count": len(events),
        "date_min": payload["date_min"],
        "date_max": payload["date_max"],
        "action_counts": payload["action_counts"],
        "sha256": _sha256(out_path),
    }


def build_bis_tables() -> List[Dict[str, Any]]:
    """Ingest D12 BIS WS_CBPOL (central bank policy rates) & WS_EER (effective exchange rates)."""
    d12_dir = RAW_EXT / "market_disclosures_and_macro" / "D12_BIS"
    out_metas: List[Dict[str, Any]] = []

    # 1. WS_CBPOL (keep Daily & Monthly from 1990-01-01 onward for clean size & full modern history)
    cbpol_zip = d12_dir / "D12_BIS_CBPOL_WS_CBPOL_csv_col.zip"
    with zipfile.ZipFile(cbpol_zip) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            raw_cb = pd.read_csv(fh, low_memory=False)

    meta_cols = ["FREQ", "Frequency", "REF_AREA", "Reference area", "TITLE", "Series"]
    date_cols = [c for c in raw_cb.columns if re.match(r"^\d{4}-\d{2}(?:-\d{2})?$", str(c)) and str(c) >= "1990-01"]
    melted = raw_cb[meta_cols + date_cols].melt(
        id_vars=meta_cols, value_vars=date_cols, var_name="obs_raw", value_name="policy_rate_pct"
    )
    melted["policy_rate_pct"] = pd.to_numeric(melted["policy_rate_pct"], errors="coerce")
    melted = melted.dropna(subset=["policy_rate_pct"]).copy()

    # Normalize YYYY-MM monthly dates to month-end YYYY-MM-DD (or keep exact YYYY-MM-DD for Daily)
    def _norm_bis_date(s: str) -> str:
        if len(s) == 10:
            return s
        y, m = int(s[:4]), int(s[5:7])
        if m == 12:
            return f"{y:04d}-12-31"
        return (date(y, m + 1, 1) - timedelta(days=1)).isoformat()

    melted["observation_date"] = melted["obs_raw"].map(_norm_bis_date)
    cb_pit = pd.DataFrame({
        "country_code": melted["REF_AREA"].astype(str).str.upper(),
        "country_name": melted["Reference area"].astype(str),
        "freq": melted["FREQ"].astype(str),
        "observation_date": melted["observation_date"].astype(str),
        "available_at": melted["observation_date"].astype(str) + "T23:59:59Z",
        "policy_rate_pct": melted["policy_rate_pct"].astype(float),
        "series_key": melted["Series"].astype(str),
        "source_id": "D12",
        "source_origin": "BIS_Data_Portal_WS_CBPOL",
        "is_proxy": False,
        "data_category": "real_observed",
        "license_scope": "bis_public_statistics_attribution",
    }).sort_values(["country_code", "freq", "observation_date"]).reset_index(drop=True)

    cb_path = WAREHOUSE_ROOT / "market_macro_pit" / "bis_cbpol_pit.parquet"
    pq.write_table(pa.Table.from_pandas(cb_pit, preserve_index=False), cb_path, compression="snappy")
    out_metas.append({
        "table_name": "bis_cbpol_pit",
        "path": str(cb_path),
        "size_bytes": cb_path.stat().st_size,
        "sha256": _sha256(cb_path),
        "row_count": int(len(cb_pit)),
        "date_min": str(cb_pit["observation_date"].min()),
        "date_max": str(cb_pit["observation_date"].max()),
        "country_count": int(cb_pit["country_code"].nunique()),
        "source_origin": "BIS_Data_Portal_WS_CBPOL",
        "is_proxy": False,
        "license_scope": "bis_public_statistics_attribution",
        "data_category": "real_observed",
    })

    # 2. WS_EER (Monthly Broad Real & Nominal Effective Exchange Rates from 1994-01 onward)
    eer_zip = d12_dir / "D12_BIS_EER_WS_EER_csv_col.zip"
    with zipfile.ZipFile(eer_zip) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            raw_eer = pd.read_csv(fh, low_memory=False)
    # Keep Monthly ("M") broad ("B") + narrow ("N") Real/Nominal series
    raw_eer_m = raw_eer[raw_eer["FREQ"] == "M"].copy()
    eer_meta = ["FREQ", "EER_TYPE", "Type", "EER_BASKET", "Basket", "REF_AREA", "Reference area", "Series"]
    eer_dates = [c for c in raw_eer_m.columns if re.match(r"^\d{4}-\d{2}$", str(c)) and str(c) >= "1994-01"]
    m_eer = raw_eer_m[eer_meta + eer_dates].melt(
        id_vars=eer_meta, value_vars=eer_dates, var_name="obs_ym", value_name="eer_index"
    )
    m_eer["eer_index"] = pd.to_numeric(m_eer["eer_index"], errors="coerce")
    m_eer = m_eer.dropna(subset=["eer_index"]).copy()
    m_eer["observation_date"] = m_eer["obs_ym"].map(_norm_bis_date)

    eer_pit = pd.DataFrame({
        "country_code": m_eer["REF_AREA"].astype(str).str.upper(),
        "country_name": m_eer["Reference area"].astype(str),
        "eer_type": m_eer["EER_TYPE"].astype(str),
        "eer_basket": m_eer["EER_BASKET"].astype(str),
        "observation_date": m_eer["observation_date"].astype(str),
        "available_at": m_eer["observation_date"].astype(str) + "T23:59:59Z",
        "eer_index": m_eer["eer_index"].astype(float),
        "series_key": m_eer["Series"].astype(str),
        "source_id": "D12",
        "source_origin": "BIS_Data_Portal_WS_EER",
        "is_proxy": False,
        "data_category": "real_observed",
        "license_scope": "bis_public_statistics_attribution",
    }).sort_values(["country_code", "eer_type", "eer_basket", "observation_date"]).reset_index(drop=True)

    eer_path = WAREHOUSE_ROOT / "market_macro_pit" / "bis_eer_pit.parquet"
    pq.write_table(pa.Table.from_pandas(eer_pit, preserve_index=False), eer_path, compression="snappy")
    out_metas.append({
        "table_name": "bis_eer_pit",
        "path": str(eer_path),
        "size_bytes": eer_path.stat().st_size,
        "sha256": _sha256(eer_path),
        "row_count": int(len(eer_pit)),
        "date_min": str(eer_pit["observation_date"].min()),
        "date_max": str(eer_pit["observation_date"].max()),
        "country_count": int(eer_pit["country_code"].nunique()),
        "source_origin": "BIS_Data_Portal_WS_EER",
        "is_proxy": False,
        "license_scope": "bis_public_statistics_attribution",
        "data_category": "real_observed",
    })
    return out_metas


def _parse_ken_french_csv(zip_path: Path, is_daily: bool) -> pd.DataFrame:
    """Parse Kenneth French CSV inside ZIP, stopping before annual summary table."""
    with zipfile.ZipFile(zip_path) as zf:
        raw_text = zf.read(zf.namelist()[0]).decode("utf-8", errors="replace")

    lines = raw_text.splitlines()
    header_idx = None
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(",") and any(k in ln for k in ("Mkt-RF", "Mom")):
            header_idx = i
            break
    assert header_idx is not None, f"Could not find header row in {zip_path.name}"
    cols = ["date_raw"] + [c.strip() for c in lines[header_idx].split(",")[1:]]

    date_re = re.compile(r"^\d{8}$") if is_daily else re.compile(r"^\d{6}$")
    records = []
    for ln in lines[header_idx + 1:]:
        s = ln.strip()
        if not s:
            if records:
                break  # Stop before annual summary table
            continue
        parts = [p.strip() for p in s.split(",")]
        if not date_re.match(parts[0]):
            if records:
                break
            continue
        if len(parts) < len(cols):
            continue
        row = {"date_raw": parts[0]}
        for ci in range(1, len(cols)):
            val = float(parts[ci])
            # Ken French missing sentinel is -99.99 or -999
            row[cols[ci]] = np.nan if val <= -99.0 else val
        records.append(row)

    df = pd.DataFrame(records)
    if is_daily:
        df["observation_date"] = pd.to_datetime(df["date_raw"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    else:
        # Month-end date for YYYYMM
        def _ym_to_end(ym: str) -> str:
            y, m = int(ym[:4]), int(ym[4:6])
            if m == 12:
                return f"{y:04d}-12-31"
            return (date(y, m + 1, 1) - timedelta(days=1)).isoformat()
        df["observation_date"] = df["date_raw"].map(_ym_to_end)
    return df.drop(columns=["date_raw"])


def build_ken_french_tables() -> List[Dict[str, Any]]:
    """Ingest D13 Kenneth French 5-Factor + Momentum daily & monthly tables."""
    mf_dir = RAW_EXT / "macro_and_factors"
    metas: List[Dict[str, Any]] = []

    for freq, is_daily, f5_name, mom_name in [
        ("daily", True, "D13_F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "D13_F-F_Momentum_Factor_daily_CSV.zip"),
        ("monthly", False, "D13_F-F_Research_Data_5_Factors_2x3_CSV.zip", "D13_F-F_Momentum_Factor_CSV.zip"),
    ]:
        df5 = _parse_ken_french_csv(mf_dir / f5_name, is_daily=is_daily)
        dfm = _parse_ken_french_csv(mf_dir / mom_name, is_daily=is_daily)
        merged = pd.merge(df5, dfm, on="observation_date", how="outer").sort_values("observation_date").reset_index(drop=True)
        merged = merged.rename(columns={
            "Mkt-RF": "mkt_rf_pct", "SMB": "smb_pct", "HML": "hml_pct",
            "RMW": "rmw_pct", "CMA": "cma_pct", "RF": "rf_pct", "Mom": "mom_pct",
        })
        for col in ["mkt_rf_pct", "smb_pct", "hml_pct", "rmw_pct", "cma_pct", "rf_pct", "mom_pct"]:
            if col in merged.columns:
                merged[col.replace("_pct", "_dec")] = (merged[col] / 100.0).round(8)
        merged["available_at"] = merged["observation_date"] + "T23:59:59Z"
        merged["freq"] = freq
        merged["currency"] = "USD"
        merged["unit"] = "percent_and_decimal_explicit"
        merged["source_id"] = "D13"
        merged["source_origin"] = "Kenneth_French_Data_Library_Official"
        merged["is_proxy"] = False
        merged["data_category"] = "real_observed"
        merged["license_scope"] = "ken_french_public_research_library"

        tname = f"ken_french_factors_{freq}_pit"
        out_p = WAREHOUSE_ROOT / "market_macro_pit" / f"{tname}.parquet"
        pq.write_table(pa.Table.from_pandas(merged, preserve_index=False), out_p, compression="snappy")
        metas.append({
            "table_name": tname,
            "path": str(out_p),
            "size_bytes": out_p.stat().st_size,
            "sha256": _sha256(out_p),
            "row_count": int(len(merged)),
            "date_min": str(merged["observation_date"].min()),
            "date_max": str(merged["observation_date"].max()),
            "source_origin": "Kenneth_French_Data_Library_Official",
            "is_proxy": False,
            "license_scope": "ken_french_public_research_library",
            "data_category": "real_observed",
        })
    return metas


def build_fed_h10_fx_and_reconcile() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Parse D02 Fed H.10 USD/CNY & USD/HKD HTML tables and reconcile USD/CNY vs local CFETS midpoint."""
    mf_dir = RAW_EXT / "macro_and_factors"
    row_re = re.compile(
        r"<tr[^>]*>\s*<th[^>]*>\s*([0-9]{1,2}-[A-Z]{3}-[0-9]{2})\s*</th>\s*<td[^>]*>\s*([^<\s]+)\s*</td>",
        re.I | re.S,
    )

    frames = []
    for pair, fname in [
        ("USD/CNY", "D02_fed_h10_china_usd_cny.htm"),
        ("USD/HKD", "D02_fed_h10_hongkong_usd_hkd.htm"),
    ]:
        fp = mf_dir / fname
        html = fp.read_text(encoding="utf-8", errors="replace")
        recs = []
        for m in row_re.finditer(html):
            dt_raw, val_raw = m.group(1).strip(), m.group(2).strip()
            dt_iso = datetime.strptime(dt_raw, "%d-%b-%y").strftime("%Y-%m-%d")
            val = np.nan if val_raw.upper() in ("ND", "N/A", "") else float(val_raw)
            recs.append({
                "pair": pair,
                "observation_date": dt_iso,
                "available_at": f"{dt_iso}T17:00:00Z",  # NY noon certified buying rates published ~12:00 ET / 17:00Z
                "rate": val,
                "quote_convention": f"1 USD in {pair.split('/')[1]}",
                "is_holiday_nd": bool(pd.isna(val)),
                "source_id": "D02",
                "source_origin": "Federal_Reserve_H10_NY_Noon_Rates",
                "is_proxy": False,
                "data_category": "real_observed",
                "license_scope": "us_federal_reserve_public_domain",
            })
        frames.append(pd.DataFrame(recs))

    fx_df = pd.concat(frames, ignore_index=True)
    fx_df = fx_df.drop_duplicates(subset=["pair", "observation_date"], keep="last").sort_values(["pair", "observation_date"]).reset_index(drop=True)

    out_path = WAREHOUSE_ROOT / "market_macro_pit" / "fed_h10_fx_pit.parquet"
    pq.write_table(pa.Table.from_pandas(fx_df, preserve_index=False), out_path, compression="snappy")

    # Cross-source reconciliation: Fed H.10 USD/CNY (NY noon) vs Local CFETS USD/CNY Midpoint (Beijing 09:15)
    local_fx_xlsx = LOCAL_IMPORTED_RISK / "新建文件夹" / "美元兑人民币中间价_日度_2006-12至2025-12.xlsx"
    fx_recon: Dict[str, Any] = {"local_source": str(local_fx_xlsx), "exists": local_fx_xlsx.exists()}
    if local_fx_xlsx.exists():
        loc_df = pd.read_excel(local_fx_xlsx)
        loc_df = loc_df.rename(columns={loc_df.columns[0]: "date_raw", loc_df.columns[1]: "cfets_mid"})
        loc_df["observation_date"] = pd.to_datetime(loc_df["date_raw"], errors="coerce").dt.strftime("%Y-%m-%d")
        loc_df["cfets_mid"] = pd.to_numeric(loc_df["cfets_mid"], errors="coerce")
        loc_df = loc_df.dropna(subset=["observation_date", "cfets_mid"]).drop_duplicates(subset=["observation_date"])

        h10_cny = fx_df[(fx_df["pair"] == "USD/CNY") & (fx_df["rate"].notna())][["observation_date", "rate"]].rename(columns={"rate": "fed_h10_cny"})
        mg = pd.merge(loc_df[["observation_date", "cfets_mid"]], h10_cny, on="observation_date", how="inner")
        mg["abs_diff"] = (mg["cfets_mid"] - mg["fed_h10_cny"]).abs()
        mg["rel_diff_bps"] = (mg["abs_diff"] / mg["cfets_mid"]) * 10000.0
        fx_recon.update({
            "official_source": str(mf_dir / "D02_fed_h10_china_usd_cny.htm"),
            "methodology_note": "CFETS CNY midpoint is fixed at 09:15 Beijing Time whereas Fed H.10 is 12:00 Noon NY Time (~15 hours later); small intraday FX spread is structurally expected and confirms timezone separation.",
            "local_row_count": int(len(loc_df)),
            "fed_h10_non_null_row_count": int(len(h10_cny)),
            "overlap_row_count": int(len(mg)),
            "overlap_date_range": [str(mg["observation_date"].min()), str(mg["observation_date"].max())],
            "pearson_correlation": round(float(mg["cfets_mid"].corr(mg["fed_h10_cny"])), 6),
            "mean_abs_diff_cny": round(float(mg["abs_diff"].mean()), 5),
            "median_abs_diff_cny": round(float(mg["abs_diff"].median()), 5),
            "p95_abs_diff_cny": round(float(mg["abs_diff"].quantile(0.95)), 5),
            "max_abs_diff_cny": round(float(mg["abs_diff"].max()), 5),
            "mean_rel_diff_bps": round(float(mg["rel_diff_bps"].mean()), 2),
        })

    table_meta = {
        "table_name": "fed_h10_fx_pit",
        "path": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
        "row_count": int(len(fx_df)),
        "non_null_rows": int(fx_df["rate"].notna().sum()),
        "date_min": str(fx_df["observation_date"].min()),
        "date_max": str(fx_df["observation_date"].max()),
        "pairs": sorted(fx_df["pair"].unique().tolist()),
        "source_origin": "Federal_Reserve_H10_NY_Noon_Rates",
        "is_proxy": False,
        "license_scope": "us_federal_reserve_public_domain",
        "data_category": "real_observed",
    }
    return table_meta, fx_recon


# =============================================================================
# 3. E02 SEC EDGAR Point-in-Time Corporate Financials + ETF Trust Metadata
# =============================================================================
def build_sec_edgar_pit() -> Dict[str, Any]:
    """
    Parse E02 SEC EDGAR Company Facts + Submissions into true Point-in-Time
    sec_company_financials_pit.parquet & .json, strictly aligning each fact to its
    exact original 10-K / 10-Q filing (`filed_date` = `available_at`, `accession_number`).
    """
    e02_dir = RAW_EXT / "market_disclosures_and_macro" / "E02_SEC_EDGAR"
    e03_dir = RAW_EXT / "market_disclosures_and_macro" / "E03_SEC_FSDS"

    # Preferred XBRL tag priority per issuer (accounting for bank/conglomerate/tech GAAP tags)
    corp_configs = [
        ("AAPL", "0000320193", "E02_companyfacts_AAPL_CIK0000320193.json", "E02_submissions_AAPL_CIK0000320193.json",
         ["RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "Revenues"],
         ["PaymentsToAcquirePropertyPlantAndEquipment"]),
        ("MSFT", "0000789019", "E02_companyfacts_MSFT_CIK0000789019.json", "E02_submissions_MSFT_CIK0000789019.json",
         ["RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "Revenues"],
         ["PaymentsToAcquirePropertyPlantAndEquipment"]),
        ("NVDA", "0001045810", "E02_companyfacts_NVDA_CIK0001045810.json", "E02_submissions_NVDA_CIK0001045810.json",
         ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
         ["PaymentsToAcquireProductiveAssets", "PaymentsToAcquirePropertyPlantAndEquipment"]),
        ("AMZN", "0001018724", "E02_companyfacts_AMZN_CIK0001018724.json", "E02_submissions_AMZN_CIK0001018724.json",
         ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
         ["PaymentsToAcquireProductiveAssets", "PaymentsToAcquirePropertyPlantAndEquipment"]),
        ("JPM", "0000019617", "E02_companyfacts_JPM_CIK0000019617.json", "E02_submissions_JPM_CIK0000019617.json",
         ["Revenues", "RevenuesNetOfInterestExpense"],
         ["PaymentsToAcquirePropertyPlantAndEquipment"]),
        ("BRK-B", "0001067983", "E02_companyfacts_BRK-B_CIK0001067983.json", "E02_submissions_BRK-B_CIK0001067983.json",
         ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"],
         ["PaymentsToAcquirePropertyPlantAndEquipment"]),
    ]

    all_records: List[Dict[str, Any]] = []

    for ticker, cik, cf_name, sub_name, rev_tags, capex_tags in corp_configs:
        cf_path = e02_dir / cf_name
        sub_path = e02_dir / sub_name
        cf = json.loads(cf_path.read_text(encoding="utf-8"))
        sub = json.loads(sub_path.read_text(encoding="utf-8"))
        entity_name = cf.get("entityName") or sub.get("name") or ticker
        gaap = cf.get("facts", {}).get("us-gaap", {})
        dei = cf.get("facts", {}).get("dei", {})

        # Build canonical 10-K / 10-Q filing map from submissions (2018-01-01 onward)
        rec_sub = sub.get("filings", {}).get("recent", {})
        forms = rec_sub.get("form", [])
        accs = rec_sub.get("accessionNumber", [])
        file_dates = rec_sub.get("filingDate", [])
        rep_dates = rec_sub.get("reportDate", [])

        filings: List[Dict[str, str]] = []
        for f_form, f_acc, f_filed, f_rep in zip(forms, accs, file_dates, rep_dates):
            if f_form in ("10-K", "10-Q") and f_rep and f_rep >= "2018-01-01" and f_filed:
                filings.append({
                    "form": f_form,
                    "accession_number": f_acc,
                    "filed_date": f_filed,
                    "report_date": f_rep,
                })

        # Index all XBRL facts by (tag, accn) for O(1) lookup
        def _index_tag(tag_name: str, unit_pref: Tuple[str, ...]) -> Dict[str, List[Dict[str, Any]]]:
            src = gaap.get(tag_name) or dei.get(tag_name)
            if not src:
                return {}
            units = src.get("units", {})
            chosen_list: List[Dict[str, Any]] = []
            for u in unit_pref:
                if u in units:
                    chosen_list = units[u]
                    break
            if not chosen_list and units:
                chosen_list = next(iter(units.values()))
            by_acc: Dict[str, List[Dict[str, Any]]] = {}
            for item in chosen_list:
                a = item.get("accn")
                if a:
                    by_acc.setdefault(a, []).append(item)
            return by_acc

        tag_specs = {
            "revenues": (rev_tags, ("USD",), "flow"),
            "net_income": (["NetIncomeLoss", "ProfitLoss"], ("USD",), "flow"),
            "operating_cash_flow": (["NetCashProvidedByUsedInOperatingActivities"], ("USD",), "flow"),
            "capex": (capex_tags, ("USD",), "flow"),
            "total_assets": (["Assets"], ("USD",), "instant"),
            "total_liabilities": (["Liabilities"], ("USD",), "instant"),
            "stockholders_equity": (["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], ("USD",), "instant"),
            "eps_diluted": (["EarningsPerShareDiluted"], ("USD/shares",), "flow"),
            "shares_outstanding": (["WeightedAverageNumberOfDilutedSharesOutstanding", "CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"], ("shares",), "either"),
        }

        indexed: Dict[str, List[Tuple[str, Dict[str, List[Dict[str, Any]]]]]] = {}
        for field_name, (tags, u_pref, _) in tag_specs.items():
            indexed[field_name] = [(t, _index_tag(t, u_pref)) for t in tags]

        def _pick_fact(field_name: str, accn: str, rep_date: str, form: str, kind: str) -> Tuple[Optional[float], Optional[str], Optional[int], Optional[str]]:
            target_end = date.fromisoformat(rep_date)
            for tag_name, by_acc in indexed[field_name]:
                cands = by_acc.get(accn, [])
                if not cands:
                    continue
                # Filter end date within +/- 7 days of report_date (handles 52/53-week fiscal calendars like AAPL/NVDA)
                near_end = []
                for c in cands:
                    e_str = c.get("end")
                    if not e_str:
                        continue
                    try:
                        ed = date.fromisoformat(e_str)
                    except Exception:
                        continue
                    if abs((ed - target_end).days) <= 10:
                        near_end.append(c)
                if not near_end:
                    continue

                if kind == "instant":
                    best = max(near_end, key=lambda x: x.get("end", ""))
                    return float(best["val"]), tag_name, best.get("fy"), best.get("fp")

                # For flow items:
                # - 10-K: require annual duration (~330..390 days)
                # - 10-Q: prefer single-quarter duration (~70..115 days) for income/EPS; for cash flows (YTD cumulative in 10-Q!), accept 70..310 days if single-quarter unavailable
                scored = []
                for c in near_end:
                    s_str, e_str = c.get("start"), c.get("end")
                    if not s_str or not e_str:
                        if kind == "either":
                            scored.append((0, c))
                        continue
                    dur = (date.fromisoformat(e_str) - date.fromisoformat(s_str)).days
                    if form == "10-K":
                        if 330 <= dur <= 395:
                            scored.append((abs(dur - 365), c))
                    else:  # 10-Q
                        if 70 <= dur <= 115:
                            scored.append((abs(dur - 91), c))
                        elif field_name in ("operating_cash_flow", "capex") and 160 <= dur <= 310:
                            # 10-Q cash flow statement is YTD; keep lower priority and note via duration
                            scored.append((500 + dur, c))
                if scored:
                    scored.sort(key=lambda t: t[0])
                    best = scored[0][1]
                    return float(best["val"]), tag_name, best.get("fy"), best.get("fp")
            return None, None, None, None

        for fl in filings:
            accn = fl["accession_number"]
            rep_d = fl["report_date"]
            f_d = fl["filed_date"]
            frm = fl["form"]
            # Must satisfy filed_date >= report_date
            if f_d < rep_d:
                continue

            vals: Dict[str, Optional[float]] = {}
            tags_used: Dict[str, Optional[str]] = {}
            fy_found: Optional[int] = None
            fp_found: Optional[str] = None

            for field_name, (_, _, kind) in tag_specs.items():
                v, t_used, fy_c, fp_c = _pick_fact(field_name, accn, rep_d, frm, kind)
                vals[field_name] = v
                tags_used[field_name] = t_used
                if fy_found is None and fy_c is not None:
                    fy_found = int(fy_c)
                if fp_found is None and fp_c is not None:
                    fp_found = str(fp_c)

            # Skip empty shell filings where neither revenue nor assets matched
            if vals["revenues"] is None and vals["total_assets"] is None:
                continue

            # Derive total_liabilities = total_assets - stockholders_equity ONLY when Liabilities tag absent (e.g., AMZN)
            liab_derived = False
            if vals["total_liabilities"] is None and vals["total_assets"] is not None and vals["stockholders_equity"] is not None:
                vals["total_liabilities"] = round(vals["total_assets"] - vals["stockholders_equity"], 2)
                tags_used["total_liabilities"] = "DERIVED(Assets-StockholdersEquity)"
                liab_derived = True

            # Compute FCF = OCF - CapEx when both present (leave null for banks like JPM where CapEx isn't standard)
            fcf = None
            if vals["operating_cash_flow"] is not None and vals["capex"] is not None:
                fcf = round(vals["operating_cash_flow"] - abs(vals["capex"]), 2)

            # Determine fiscal_year / fiscal_period fallback
            if fy_found is None:
                fy_found = int(rep_d[:4])
            if fp_found is None:
                fp_found = "FY" if frm == "10-K" else f"Q{((int(rep_d[5:7]) - 1) // 3) + 1}"

            # Compute DuPont / profitability / solvency ratios for 10-K (and clean ratios for 10-Q)
            net_margin = (vals["net_income"] / vals["revenues"]) if (vals["net_income"] is not None and vals["revenues"] and vals["revenues"] != 0) else None
            roe = (vals["net_income"] / vals["stockholders_equity"]) if (vals["net_income"] is not None and vals["stockholders_equity"] and vals["stockholders_equity"] > 0) else None
            roa = (vals["net_income"] / vals["total_assets"]) if (vals["net_income"] is not None and vals["total_assets"] and vals["total_assets"] > 0) else None
            debt_to_assets = (vals["total_liabilities"] / vals["total_assets"]) if (vals["total_liabilities"] is not None and vals["total_assets"] and vals["total_assets"] > 0) else None

            all_records.append({
                "cik": cik,
                "ticker": ticker,
                "entity_name": entity_name,
                "fiscal_year": int(fy_found),
                "fiscal_period": fp_found,
                "form": frm,
                "period_end": rep_d,
                "filed_date": f_d,
                "available_at": f"{f_d}T21:30:00Z",
                "accession_number": accn,
                "currency": "USD",
                "revenues": vals["revenues"],
                "net_income": vals["net_income"],
                "operating_cash_flow": vals["operating_cash_flow"],
                "capex": vals["capex"],
                "free_cash_flow": fcf,
                "total_assets": vals["total_assets"],
                "total_liabilities": vals["total_liabilities"],
                "stockholders_equity": vals["stockholders_equity"],
                "eps_diluted": vals["eps_diluted"],
                "shares_outstanding": vals["shares_outstanding"],
                "net_margin": round(net_margin, 6) if net_margin is not None else None,
                "roe": round(roe, 6) if roe is not None else None,
                "roa": round(roa, 6) if roa is not None else None,
                "liabilities_to_assets": round(debt_to_assets, 6) if debt_to_assets is not None else None,
                "liabilities_derived_from_identity": liab_derived,
                "revenue_xbrl_tag": tags_used["revenues"],
                "capex_xbrl_tag": tags_used["capex"],
                "source_id": "E02",
                "source_origin": "SEC_EDGAR_XBRL_CompanyFacts_Official",
                "is_proxy": False,
                "data_category": "real_observed",
                "license_scope": "us_sec_edgar_public_domain",
            })

    sec_df = pd.DataFrame(all_records)
    sec_df = sec_df.sort_values(["ticker", "filed_date", "period_end"]).reset_index(drop=True)
    # Double-check zero filed_date < period_end anomalies
    assert (sec_df["filed_date"] >= sec_df["period_end"]).all()

    out_pq = WAREHOUSE_ROOT / "market_macro_pit" / "sec_company_financials_pit.parquet"
    pq.write_table(pa.Table.from_pandas(sec_df, preserve_index=False), out_pq, compression="snappy")

    # Parse ETF Trust submissions metadata (4 trusts: Vanguard Index Funds, iShares Trust, Invesco QQQ Trust, SPDR Gold Trust)
    etf_trusts = [
        ("VANGUARD_INDEX_FUNDS", "0000036405", "E02_submissions_VANGUARD_INDEX_FUNDS_CIK0000036405.json", None),
        ("ISHARES_TRUST", "0001100663", "E02_submissions_ISHARES_TRUST_CIK0001100663.json", "E02_companyfacts_ISHARES_TRUST_CIK0001100663.json"),
        ("INVESCO_QQQ_TRUST", "0001067839", "E02_submissions_INVESCO_QQQ_TRUST_CIK0001067839.json", "E02_companyfacts_INVESCO_QQQ_TRUST_CIK0001067839.json"),
        ("SPDR_GOLD_TRUST", "0001222333", "E02_submissions_SPDR_GOLD_TRUST_CIK0001222333.json", "E02_companyfacts_SPDR_GOLD_TRUST_CIK0001222333.json"),
    ]
    trust_meta: List[Dict[str, Any]] = []
    for label, cik, s_fn, cf_fn in etf_trusts:
        sp = e02_dir / s_fn
        sdata = json.loads(sp.read_text(encoding="utf-8"))
        rec = sdata.get("filings", {}).get("recent", {})
        recent_forms = rec.get("form", [])[:15]
        recent_dates = rec.get("filingDate", [])[:15]
        recent_accs = rec.get("accessionNumber", [])[:15]
        xbrl_available = False
        spdr_gold_latest_10k = None
        if cf_fn and (e02_dir / cf_fn).exists() and (e02_dir / cf_fn).stat().st_size > 1000:
            xbrl_available = True
            cf_g = json.loads((e02_dir / cf_fn).read_text(encoding="utf-8"))
            assets_list = cf_g.get("facts", {}).get("us-gaap", {}).get("Assets", {}).get("units", {}).get("USD", [])
            tenk = [x for x in assets_list if x.get("form") == "10-K"]
            if tenk:
                lt = max(tenk, key=lambda x: (x.get("end", ""), x.get("filed", "")))
                spdr_gold_latest_10k = {
                    "period_end": lt.get("end"),
                    "filed_date": lt.get("filed"),
                    "accession_number": lt.get("accn"),
                    "total_assets_usd": lt.get("val"),
                }
        trust_meta.append({
            "trust_key": label,
            "cik": cik,
            "entity_name": sdata.get("name"),
            "sic_description": sdata.get("sicDescription"),
            "xbrl_companyfacts_populated": xbrl_available,
            "latest_filing_date": recent_dates[0] if recent_dates else None,
            "latest_form": recent_forms[0] if recent_forms else None,
            "latest_accession_number": recent_accs[0] if recent_accs else None,
            "recent_forms_sample": list(dict.fromkeys(recent_forms))[:8],
            "spdr_gold_latest_10k_assets": spdr_gold_latest_10k,
            "source_file": s_fn,
            "source_sha256": _sha256(sp),
        })

    # Also catalog E03 SEC FSDS ZIP archives
    e03_catalog = []
    if e03_dir.exists():
        for zp in sorted(e03_dir.glob("*.zip")):
            with zipfile.ZipFile(zp) as zf:
                e03_catalog.append({
                    "filename": zp.name,
                    "size_bytes": zp.stat().st_size,
                    "sha256": _sha256(zp),
                    "members": zf.namelist(),
                })

    # Save JSON mirror (latest 10-K summary + all records + trust metadata + E03 index)
    json_payload = {
        "schema_version": "sec_company_financials_pit.v1",
        "generated_at_utc": _utc_now(),
        "total_filing_rows": int(len(sec_df)),
        "tickers": sorted(sec_df["ticker"].unique().tolist()),
        "form_counts": sec_df["form"].value_counts().to_dict(),
        "filed_date_min": str(sec_df["filed_date"].min()),
        "filed_date_max": str(sec_df["filed_date"].max()),
        "etf_trust_submissions_metadata": trust_meta,
        "e03_fsds_archives": e03_catalog,
        "records": sec_df.replace({np.nan: None}).to_dict(orient="records"),
    }
    out_json = WAREHOUSE_ROOT / "market_macro_pit" / "sec_company_financials_pit.json"
    out_json.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "table_name": "sec_company_financials_pit",
        "path": str(out_pq),
        "json_path": str(out_json),
        "size_bytes": out_pq.stat().st_size,
        "sha256": _sha256(out_pq),
        "row_count": int(len(sec_df)),
        "date_min": str(sec_df["filed_date"].min()),
        "date_max": str(sec_df["filed_date"].max()),
        "tickers": json_payload["tickers"],
        "form_counts": json_payload["form_counts"],
        "etf_trusts_cataloged": len(trust_meta),
        "source_origin": "SEC_EDGAR_XBRL_CompanyFacts_Official",
        "is_proxy": False,
        "license_scope": "us_sec_edgar_public_domain",
        "data_category": "real_observed",
    }


# =============================================================================
# 4. US Household Calibration Benchmarks (B03 SHED 2025 + B05 SCF 2025)
# =============================================================================
def _weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: List[float]) -> Dict[str, float]:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    out = {}
    for q in qs:
        out[f"p{int(round(q * 100))}"] = round(float(np.interp(q, cdf, v)), 2)
    return out


def build_household_calibration() -> Dict[str, Any]:
    """Extract real US population-weighted household calibration benchmarks from B03 SHED 2025 & B05 SCF 2025."""
    hs_dir = RAW_EXT / "household_surveys"
    shed_zip = hs_dir / "SHED_public_use_data_2025_(CSV).zip"
    scf_zip = hs_dir / "B05_SCF_2025_summary_extract_csv.zip"

    # --- B03 SHED 2025 ---
    with zipfile.ZipFile(shed_zip) as zf:
        raw_shed = zf.read("public2025.csv").decode("latin1")
    import csv as _csv
    rdr = _csv.reader(io.StringIO(raw_shed))
    shed_hdr = next(rdr)
    n_hdr = len(shed_hdr)
    valid_shed_rows = []
    malformed_shed_lines = []
    for line_no, r in enumerate(rdr, start=2):
        if len(r) == n_hdr:
            valid_shed_rows.append(r)
        else:
            malformed_shed_lines.append({"line": line_no, "fields_seen": len(r), "expected_fields": n_hdr})
    shed = pd.DataFrame(valid_shed_rows, columns=shed_hdr).replace({"": np.nan})

    w_col = "weight"
    w = pd.to_numeric(shed[w_col], errors="coerce").fillna(0.0)
    w_sum = float(w.sum())

    def _shed_share(col: str, target_values: Tuple[str, ...]) -> Optional[float]:
        if col not in shed.columns:
            return None
        s = shed[col].astype(str).str.strip()
        valid = ~s.isin(["nan", "None", ""])
        denom = float(w[valid].sum())
        if denom <= 0:
            return None
        hit = s.isin(target_values) & valid
        return round(float(w[hit].sum() / denom), 4)

    def _shed_dist(col: str) -> Dict[str, float]:
        if col not in shed.columns:
            return {}
        s = shed[col].astype(str).str.strip()
        valid = ~s.isin(["nan", "None", ""])
        denom = float(w[valid].sum())
        if denom <= 0:
            return {}
        dist = {}
        for val in sorted(s[valid].unique()):
            dist[val] = round(float(w[valid & (s == val)].sum() / denom), 4)
        return dist

    # EF3_a = Put on credit card and pay in full next statement; EF3_c = Cash/checking/savings
    # Official Fed $400 "cash or equivalent" = EF3_a == Yes OR EF3_c == Yes!
    ef3_cash_or_equiv = None
    if {"EF3_a", "EF3_c"}.issubset(shed.columns):
        a_yes = shed["EF3_a"].astype(str).str.strip() == "Yes"
        c_yes = shed["EF3_c"].astype(str).str.strip() == "Yes"
        # Valid respondents who answered at least one EF3 item
        ef3_cols = [c for c in shed.columns if c.startswith("EF3_")]
        answered = shed[ef3_cols].notna().any(axis=1)
        ef3_cash_or_equiv = round(float(w[answered & (a_yes | c_yes)].sum() / w[answered].sum()), 4)

    shed_summary = {
        "source_id": "B03",
        "source_file": shed_zip.name,
        "source_sha256": _sha256(shed_zip),
        "sample_respondents": int(len(shed)),
        "raw_csv_malformed_lines_skipped": malformed_shed_lines,
        "weight_column": w_col,
        "financial_wellbeing_B2_distribution": _shed_dist("B2"),
        "doing_okay_or_living_comfortably_B2_share": _shed_share("B2", ("Doing okay", "Living comfortably")),
        "has_3_month_rainy_day_fund_EF1_yes_share": _shed_share("EF1", ("Yes",)),
        "cover_400_emergency_cash_or_card_paid_in_full_EF3ac_share": ef3_cash_or_equiv,
        "cannot_pay_400_at_all_EF3h_share": _shed_share("EF3_h", ("Yes",)),
        "largest_emergency_expense_from_savings_EF7_distribution": _shed_dist("EF7"),
        "can_cover_2000_from_savings_EF7_share": _shed_share("EF7", ("$2,000 or more",)),
        "monthly_bill_hardship_EF5A_distribution": _shed_dist("EF5A"),
        "monthly_bill_hardship_EF5B_distribution": _shed_dist("EF5B"),
        "bill_skip_or_unable_EF6A_distribution": _shed_dist("EF6A"),
    }

    # --- B05 SCF 2025 (multiple imputation aware: 5 implicates per household YY1) ---
    with zipfile.ZipFile(scf_zip) as zf:
        with zf.open("SCFP2025.csv") as fh:
            scf = pd.read_csv(fh, low_memory=False)

    n_rows_scf = int(len(scf))
    n_households_scf = int(scf["YY1"].nunique())
    n_implicates = int(round(n_rows_scf / max(1, n_households_scf)))
    # Dividing WGT by n_implicates gives exact population-weighted distribution across all 5 implicates
    w_scf = pd.to_numeric(scf["WGT"], errors="coerce").fillna(0.0).to_numpy() / float(n_implicates)
    qs = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

    scf_quantiles = {}
    for col in ["NETWORTH", "ASSET", "FIN", "LIQ", "DEBT", "INCOME", "HOUSES", "RETQLIQ"]:
        if col in scf.columns:
            arr = pd.to_numeric(scf[col], errors="coerce").to_numpy(dtype=float)
            scf_quantiles[col] = _weighted_quantile(arr, w_scf, qs)

    # Ratios: liquid_to_networth (among positive networth), debt_to_asset (among positive assets), housing_to_asset
    nw = pd.to_numeric(scf["NETWORTH"], errors="coerce").to_numpy(dtype=float)
    liq = pd.to_numeric(scf["LIQ"], errors="coerce").to_numpy(dtype=float)
    asset = pd.to_numeric(scf["ASSET"], errors="coerce").to_numpy(dtype=float)
    debt = pd.to_numeric(scf["DEBT"], errors="coerce").to_numpy(dtype=float)
    houses = pd.to_numeric(scf["HOUSES"], errors="coerce").to_numpy(dtype=float)

    pos_a = asset > 0
    pos_nw = nw > 0
    dta = np.where(pos_a, debt / np.maximum(asset, 1.0), np.nan)
    hta = np.where(pos_a, houses / np.maximum(asset, 1.0), np.nan)
    ltnw = np.where(pos_nw, np.clip(liq / np.maximum(nw, 1.0), 0.0, 5.0), np.nan)
    lti = np.where(scf["INCOME"].to_numpy(dtype=float) > 0, np.clip(liq / (np.maximum(scf["INCOME"].to_numpy(dtype=float), 1.0) / 12.0), 0.0, 120.0), np.nan)

    # Net worth buckets vs median liquid assets (demonstrating illiquid wealth vs liquid cash gap!)
    buckets = [
        ("lt_50k", -1e12, 50_000),
        ("50k_to_250k", 50_000, 250_000),
        ("250k_to_1m", 250_000, 1_000_000),
        ("1m_plus", 1_000_000, 1e15),
    ]
    nw_bucket_liq = {}
    for bname, lo, hi in buckets:
        m = (nw >= lo) & (nw < hi)
        if m.any():
            nw_bucket_liq[bname] = {
                "weighted_household_share": round(float(w_scf[m].sum() / w_scf.sum()), 4),
                "liq_usd_quantiles": _weighted_quantile(liq[m], w_scf[m], [0.25, 0.50, 0.75]),
                "debt_to_asset_quantiles": _weighted_quantile(dta[m], w_scf[m], [0.25, 0.50, 0.75]),
            }

    scf_summary = {
        "source_id": "B05",
        "source_file": scf_zip.name,
        "source_sha256": _sha256(scf_zip),
        "total_implicate_rows": n_rows_scf,
        "unique_households_YY1": n_households_scf,
        "implicates_per_household": n_implicates,
        "multiple_imputation_handling": "Weights divided by n_implicates=5 so total weight equals US household population without treating 5 implicates as independent households.",
        "currency_base": "USD (2025 survey dollars)",
        "weighted_usd_quantiles": scf_quantiles,
        "debt_to_asset_ratio_quantiles_pos_assets": _weighted_quantile(dta, w_scf, qs),
        "housing_to_asset_ratio_quantiles_pos_assets": _weighted_quantile(hta, w_scf, qs),
        "liquid_to_networth_ratio_quantiles_pos_nw": _weighted_quantile(ltnw, w_scf, qs),
        "liquid_months_of_gross_income_quantiles": _weighted_quantile(lti, w_scf, qs),
        "liquid_assets_by_networth_bucket": nw_bucket_liq,
        "share_with_debt": round(float(w_scf[debt > 0].sum() / w_scf.sum()), 4),
        "share_with_zero_or_neg_networth": round(float(w_scf[nw <= 0].sum() / w_scf.sum()), 4),
    }

    calib_dir = WAREHOUSE_ROOT / "household_calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)
    calib_payload = {
        "schema_version": "us_household_calibration.v1",
        "generated_at_utc": _utc_now(),
        "jurisdiction": "US",
        "never_substitute_for_china_incidence": True,
        "usage_guardrail": (
            "US Federal Reserve SHED 2025 & SCF 2025 population-weighted benchmarks ONLY. "
            "Use for structural calibration of liquidity stress, illiquid-net-worth vs liquid-cash dispersion, and US advisory scenarios. "
            "NEVER substitute US incidence rates as China household incidence rates (await CHFS/CFPS for China population distributions)."
        ),
        "shed_2025": shed_summary,
        "scf_2025": scf_summary,
    }
    out_path = calib_dir / "us_shed_scf_distributions.json"
    out_path.write_text(json.dumps(calib_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "path": str(out_path),
        "sha256": _sha256(out_path),
        "shed_respondents": shed_summary["sample_respondents"],
        "scf_households": scf_summary["unique_households_YY1"],
        "ef3_400_cash_share": shed_summary["cover_400_emergency_cash_or_card_paid_in_full_EF3ac_share"],
    }


# =============================================================================
# 5. Non-Commercial Segregation: D14 JST Macrohistory Database
# =============================================================================
def segregate_jst_non_commercial() -> Dict[str, Any]:
    """Standardize D14_JSTdatasetR6.xlsx strictly under non_commercial_research/jst/ (NEVER in market_macro_pit/)."""
    src_xlsx = RAW_EXT / "non_commercial_research" / "D14_JST" / "D14_JSTdatasetR6.xlsx"
    jst_out_dir = WAREHOUSE_ROOT / "non_commercial_research" / "jst"
    jst_out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(src_xlsx, sheet_name=0)
    df["source_id"] = "D14"
    df["source_origin"] = "JST_Macrohistory_Database_R6"
    df["license_scope"] = "CC_BY_NC_SA_4_0_NON_COMMERCIAL_ONLY_DO_NOT_TRAIN_COMMERCIAL"
    df["commercial_use_allowed"] = False
    df["frequency"] = "annual_historical_macro_do_not_interpolate_daily"

    out_pq = jst_out_dir / "jst_macrohistory_r6_noncommercial.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_pq, compression="snappy")

    license_md = """# STRICT NON-COMMERCIAL RESEARCH QUARANTINE — Jordà-Schularick-Taylor (JST) Macrohistory Database R6

> **WARNING / DO NOT MIX INTO COMMERCIAL PRODUCTION TABLES OR COMMERCIAL AI TRAINING**

- **Dataset**: Jordà-Schularick-Taylor Macrohistory Database (Release 6, `D14_JSTdatasetR6.xlsx`)
- **Official Source**: https://www.macrohistory.net/database/
- **License**: **CC BY-NC-SA 4.0** (Attribution-NonCommercial-ShareAlike 4.0 International)
- **Commercial Use Allowed**: `FALSE` — strictly quarantined under `02_financial_warehouse\\non_commercial_research\\jst\\`.
- **Methodological Guardrail**: Annual long-run macrohistory (1870–2020 across 18 advanced economies) for non-commercial tail-risk & stagflation research ONLY; NEVER reconstruct daily ETF execution bars from annual JST returns!
"""
    (jst_out_dir / "LICENSE_NON_COMMERCIAL_ONLY.md").write_text(license_md, encoding="utf-8")

    # Compute extreme historical regime diagnostics (stagflation / stock-bond co-drawdown counts)
    eq_col = "eq_tr" if "eq_tr" in df.columns else None
    bd_col = "bond_tr" if "bond_tr" in df.columns else None
    both_neg = int(((df[eq_col] < 0) & (df[bd_col] < 0)).sum()) if (eq_col and bd_col) else 0
    crisis_rows = int((df["crisisJST"] == 1).sum()) if "crisisJST" in df.columns else 0

    inv = {
        "schema_version": "jst_noncommercial_inventory.v1",
        "generated_at_utc": _utc_now(),
        "source_id": "D14",
        "source_file": str(src_xlsx),
        "source_sha256": _sha256(src_xlsx),
        "license": "CC BY-NC-SA 4.0",
        "license_scope": "NON_COMMERCIAL_ACADEMIC_ONLY",
        "commercial_use_allowed": False,
        "commercial_ai_training_allowed": False,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "countries": sorted(df["iso"].dropna().astype(str).unique().tolist()),
        "country_count": int(df["iso"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "banking_crisis_country_years": crisis_rows,
        "stock_and_bond_co_drawdown_country_years": both_neg,
        "segregated_parquet": str(out_pq),
        "segregated_parquet_sha256": _sha256(out_pq),
    }
    (jst_out_dir / "jst_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
    return inv


# =============================================================================
# 6. Full Audit of User Google Drive Archive (14 files)
# =============================================================================
def audit_user_google_drive() -> Dict[str, Any]:
    """Field/sheet/date-range/provenance audit of all 14 files in 01_raw_external/user_google_drive/."""
    drv_dir = RAW_EXT / "user_google_drive"
    files = sorted([f for f in drv_dir.iterdir() if f.is_file()])
    assert len(files) == 14, f"Expected 14 user Google Drive files, found {len(files)}"

    entries: List[Dict[str, Any]] = []
    sha_seen: Dict[str, str] = {}
    exact_duplicates: List[Dict[str, str]] = []

    for fp in files:
        digest = _sha256(fp)
        if digest in sha_seen:
            exact_duplicates.append({"file": fp.name, "duplicate_of": sha_seen[digest], "sha256": digest})
        else:
            sha_seen[digest] = fp.name

        # Classify source origin transparently
        name_l = fp.name.lower()
        if "fred_oas" in name_l:
            origin_tag = "FRED_ICE_BofA_OAS_Raw_CSV"
            vendor_note = "FRED-sourced credit spread (ICE BofA OAS) — verify FRED/ICE redistribution terms before external/commercial reuse."
        elif "wind" in name_l or fp.name.startswith("2026"):
            origin_tag = "User_Wind_Macro_Research_Workbook"
            vendor_note = "User research workbook (Wind / domestic macro & cross-border flow extract) — strictly read-only; confirm Wind contract scope before commercial production export."
        elif "期限溢价" in fp.name or "偏度" in fp.name:
            origin_tag = "User_UST_TermPremium_Skew_Research"
            vendor_note = "User US Treasury term premium / skewness research dataset (ACM / Fed / market-derived) — verify primary series origin & license."
        else:
            origin_tag = "User_Google_Drive_Research_File"
            vendor_note = "User-supplied research archive."

        item: Dict[str, Any] = {
            "filename": fp.name,
            "path": str(fp),
            "extension": fp.suffix.lower(),
            "size_bytes": fp.stat().st_size,
            "sha256": digest,
            "source_classification": origin_tag,
            "rights_and_usage_note": vendor_note,
            "sheets": [],
        }

        if fp.suffix.lower() == ".csv":
            df = pd.read_csv(fp, low_memory=False)
            first_col = df.columns[0]
            dt_parsed = pd.to_datetime(df[first_col], errors="coerce")
            dmin = dt_parsed.min().strftime("%Y-%m-%d") if dt_parsed.notna().any() else None
            dmax = dt_parsed.max().strftime("%Y-%m-%d") if dt_parsed.notna().any() else None
            item["sheets"].append({
                "sheet_name": "__csv__",
                "rows": int(len(df)),
                "cols": int(len(df.columns)),
                "columns": [str(c) for c in df.columns[:25]],
                "date_min": dmin,
                "date_max": dmax,
                "total_null_cells": int(df.isna().sum().sum()),
            })
        elif fp.suffix.lower() in (".xlsx", ".xls"):
            wb = openpyxl.load_workbook(fp, read_only=True, data_only=True)
            for sname in wb.sheetnames:
                ws = wb[sname]
                max_r = ws.max_row
                max_c = ws.max_column
                header = []
                dates_found = []
                non_empty = 0
                nulls = 0
                for ri, r in enumerate(ws.iter_rows(values_only=True)):
                    if ri == 0:
                        header = [str(x)[:40] if x is not None else "" for x in r[:15]]
                        continue
                    if ri > 10000:
                        break
                    if r and any(x is not None for x in r):
                        non_empty += 1
                        v0 = r[0]
                        d_iso = None
                        if isinstance(v0, datetime):
                            d_iso = v0.strftime("%Y-%m-%d")
                        elif v0 is not None:
                            s0 = str(v0).strip()
                            if re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", s0):
                                d_iso = s0[:10].replace("/", "-")
                            elif re.match(r"^\d{4}-\d{2}$", s0):
                                d_iso = s0
                        if d_iso and "1950" <= d_iso[:4] <= "2030":
                            dates_found.append(d_iso)
                        nulls += sum(1 for x in r[:min(len(r), 15)] if x is None)
                item["sheets"].append({
                    "sheet_name": sname,
                    "max_row_est": max_r,
                    "max_col_est": max_c,
                    "scanned_data_rows": non_empty,
                    "header_preview": header,
                    "date_min": min(dates_found) if dates_found else None,
                    "date_max": max(dates_found) if dates_found else None,
                    "scanned_nulls_first_15_cols": nulls,
                })
            wb.close()

        entries.append(item)

    audit_payload = {
        "schema_version": "user_drive_audit.v1",
        "generated_at_utc": _utc_now(),
        "directory": str(drv_dir),
        "total_files": len(entries),
        "total_bytes": sum(e["size_bytes"] for e in entries),
        "exact_sha256_duplicates": exact_duplicates,
        "classification_counts": {
            cls: sum(1 for e in entries if e["source_classification"] == cls)
            for cls in sorted({e["source_classification"] for e in entries})
        },
        "files": entries,
    }
    (WAREHOUSE_ROOT / "user_drive_audit.json").write_text(
        json.dumps(audit_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Render Markdown report
    md_lines = [
        "# 用户 Google Drive 金融研究数据审计报告 (`user_drive_audit.md`)",
        "",
        f"- **审计时间 (UTC)**: `{audit_payload['generated_at_utc']}`",
        f"- **目录**: `{drv_dir}`（严格只读审计，共 **{len(entries)}** 份文件，合计 **{audit_payload['total_bytes']:,}** 字节）",
        "- **权利隔离提示**: 明确区分 `FRED_OAS_data_raw.csv`（FRED/ICE BofA 信用利差原表）、Wind 导出宏观/跨境研究工作簿与美债期限溢价模型数据；商业生产导出前须逐项核验 Wind/ICE 授权范围。",
        "",
        "| 文件名 | 分类 | 大小(B) | 工作表数 | 首表行数 | 首表日期区间 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for e in entries:
        s0 = e["sheets"][0] if e["sheets"] else {}
        rc = s0.get("rows", s0.get("scanned_data_rows", 0))
        dr = f"`{s0.get('date_min')}` ~ `{s0.get('date_max')}`" if s0.get("date_min") else "见表头/多列结构"
        md_lines.append(f"| `{e['filename']}` | `{e['source_classification']}` | {e['size_bytes']:,} | {len(e['sheets'])} | {rc:,} | {dr} |")

    if exact_duplicates:
        md_lines += ["", "## 发现字节级完全重复文件", ""]
        for d in exact_duplicates:
            md_lines.append(f"- `{d['file']}` 与 `{d['duplicate_of']}` 的 SHA-256 完全一致（`{d['sha256']}`），归档复用时请去重。")

    (WAREHOUSE_ROOT / "user_drive_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {
        "total_files": len(entries),
        "exact_duplicates": exact_duplicates,
        "classifications": audit_payload["classification_counts"],
    }


def update_pit_manifest_and_reconciliation(new_tables: List[Dict[str, Any]], fomc_meta: Dict[str, Any], fx_recon: Dict[str, Any]) -> None:
    """Append v2.0 tables to market_macro_pit/pit_manifest.json and add Fed H.10 FX recon to cross_source_reconciliation.json."""
    pit_manifest_path = WAREHOUSE_ROOT / "market_macro_pit" / "pit_manifest.json"
    pit_manifest = json.loads(pit_manifest_path.read_text(encoding="utf-8"))

    by_name = {t["table_name"]: t for t in pit_manifest["tables"]}
    for nt in new_tables:
        by_name[nt["table_name"]] = nt
    pit_manifest["schema_version"] = "market_macro_pit_manifest.v2"
    pit_manifest["generated_at_utc"] = _utc_now()
    pit_manifest["real_vs_simulated_boundary"]["non_commercial_quarantine_paths"] = [
        str(WAREHOUSE_ROOT / "non_commercial_research" / "gmd"),
        str(WAREHOUSE_ROOT / "non_commercial_research" / "jst"),
    ]
    pit_manifest["tables"] = list(by_name.values())
    pit_manifest["event_json_tables"] = [
        {
            "table_name": "fomc_policy_events_pit",
            "path": fomc_meta["path"],
            "sha256": fomc_meta["sha256"],
            "event_count": fomc_meta["event_count"],
            "date_min": fomc_meta["date_min"],
            "date_max": fomc_meta["date_max"],
            "source_origin": "Federal_Reserve_FOMC_Statements_Official",
            "data_category": "real_observed",
            "license_scope": "us_federal_reserve_public_domain",
        }
    ]
    pit_manifest_path.write_text(json.dumps(pit_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Update cross_source_reconciliation.json with Fed H.10 vs Local CFETS USD/CNY reconciliation
    recon_path = WAREHOUSE_ROOT / "cross_source_reconciliation.json"
    recon = json.loads(recon_path.read_text(encoding="utf-8"))
    recon["schema_version"] = "cross_source_reconciliation.v2"
    recon["generated_at_utc"] = _utc_now()
    recon["usd_cny_fx_reconciliation"] = fx_recon
    recon["summary_verdict"]["usd_cny_fx_status"] = (
        "reconciled_high_agreement_with_expected_timezone_spread"
        if fx_recon.get("pearson_correlation", 0) > 0.995
        else "check_discrepancies"
    )
    recon_path.write_text(json.dumps(recon, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    cal_res = build_market_calendars()
    alfred_meta = build_alfred_macro_vintages()
    fomc_meta = build_fomc_policy_events()
    bis_metas = build_bis_tables()
    ff_metas = build_ken_french_tables()
    fx_meta, fx_recon = build_fed_h10_fx_and_reconcile()
    sec_meta = build_sec_edgar_pit()
    calib_res = build_household_calibration()
    jst_res = segregate_jst_non_commercial()
    drv_res = audit_user_google_drive()

    new_tables = [alfred_meta] + bis_metas + ff_metas + [fx_meta, sec_meta]
    update_pit_manifest_and_reconciliation(new_tables, fomc_meta, fx_recon)

    print(
        json.dumps(
            {
                "status": "ok",
                "calendars": cal_res,
                "alfred_rows": alfred_meta["row_count"],
                "alfred_series": {k: v["revised_obs_count"] for k, v in alfred_meta["series_summary"].items()},
                "fomc": {"count": fomc_meta["event_count"], "actions": fomc_meta["action_counts"]},
                "bis": {m["table_name"]: m["row_count"] for m in bis_metas},
                "ken_french": {m["table_name"]: m["row_count"] for m in ff_metas},
                "fed_h10_fx": {"rows": fx_meta["row_count"], "recon_corr": fx_recon.get("pearson_correlation"), "recon_overlap": fx_recon.get("overlap_row_count")},
                "sec_edgar": {"rows": sec_meta["row_count"], "tickers": sec_meta["tickers"], "forms": sec_meta["form_counts"]},
                "household_calibration": calib_res,
                "jst_non_commercial": {"rows": jst_res["row_count"], "countries": jst_res["country_count"], "commercial_use_allowed": jst_res["commercial_use_allowed"]},
                "user_drive_audit": drv_res,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
