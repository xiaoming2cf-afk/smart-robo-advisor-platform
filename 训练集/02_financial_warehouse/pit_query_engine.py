"""
Aurelia Wealth · 曜金智投 — Point-in-Time (Bitemporal) Financial Warehouse Query Engine v2.0.

Provides deterministic, zero-lookahead APIs over Warehouse v2.0:
  - securities_master.json (35 ETFs: 10 core + 25 alternatives)
  - fee_schedule_bitemporal.json (announced_date / effective_from / effective_to)
  - regulatory_rules_kb/rules_bitemporal.json (F01-F11 versioned regulatory rules)
  - tool_contracts/registered_tools.json & legacy_to_registered_mapping.json
  - market_calendars_2026_2028.json (Official 2026 SZSE 7 holiday blocks + 2026-2028 NYSE holidays & early closes)
  - market_macro_pit/macro_vintages_pit.parquet (D09 ALFRED real bitemporal vintages)
  - market_macro_pit/fomc_policy_events_pit.json (D11 61 FOMC statements 2020-2026)
  - market_macro_pit/bis_cbpol_pit.parquet & bis_eer_pit.parquet (D12 BIS policy rates & EER)
  - market_macro_pit/fed_h10_fx_pit.parquet (D02 Fed H.10 USD/CNY & USD/HKD)
  - market_macro_pit/ken_french_factors_{daily,monthly}_pit.parquet (D13 5F + Momentum)
  - market_macro_pit/sec_company_financials_pit.parquet (E02 SEC EDGAR 10-K/10-Q with exact filed_date & accession_number)
  - household_calibration/us_shed_scf_distributions.json (B03 SHED 2025 + B05 SCF 2025, US-only tagged)

Public APIs (v1.0 + v2.0):
  - get_fee_as_of(symbol, as_of_date)
  - get_security_as_of(symbol, as_of_date)
  - get_rules_as_of(category, jurisdiction, as_of_date)
  - get_settlement_schedule(market, security_type, trade_date, action="sell")
  - get_market_calendar_info(market, check_date)
  - check_lookahead_leak(as_of_date, data_available_date)
  - calculate_etf_annual_fee_fen(principal_fen, symbol, as_of_date)
  - check_suitability_match(investor_tier, product_risk_tier, is_lowest_risk_tolerance=False)
  - list_securities_as_of(as_of_date, role=None, market=None)
  - get_registered_tool_schemas() / get_registered_tool_names() / resolve_legacy_tool()
  - [v2.0] get_macro_as_of(series_id, observation_date, as_of_date)
  - [v2.0] get_macro_revision_history(series_id, observation_date)
  - [v2.0] get_fomc_statements_as_of(as_of_date, limit=3)
  - [v2.0] get_bis_policy_rate_as_of(country_code, as_of_date)
  - [v2.0] get_fx_rate_as_of(pair, as_of_date)
  - [v2.0] get_factor_returns_window(start_date, end_date, freq="daily")
  - [v2.0] get_company_financials_as_of(ticker, as_of_date, form=None)
  - [v2.0] get_household_calibration_benchmarks()
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

ENGINE_VERSION = "2.0.0"
DateLike = Union[str, date, datetime]
WAREHOUSE_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=2)
def _load_market_calendars(warehouse_dir: str) -> Dict[str, Any]:
    cal_path = Path(warehouse_dir) / "market_calendars_2026_2028.json"
    if cal_path.exists():
        return json.loads(cal_path.read_text(encoding="utf-8"))
    return {}


def _get_holiday_sets(warehouse_dir: Path) -> Dict[str, Any]:
    cal = _load_market_calendars(str(warehouse_dir))
    us_nyse: Set[str] = set(cal.get("US_NYSE", {}).get("historical_holidays_2020_2025", [])) | set(
        cal.get("US_NYSE", {}).get("holidays_2026_2028_flat", [])
    )
    us_bank_only: Set[str] = set(cal.get("US_NYSE", {}).get("us_bank_only_settlement_holidays_2020_2028", []))
    us_early_close: Dict[str, Dict[str, Any]] = {
        item["date"]: item for item in cal.get("US_NYSE", {}).get("early_close_dates_2026_2028", [])
    }
    us_holiday_names: Dict[str, str] = dict(cal.get("US_NYSE", {}).get("holiday_names_2026_2028", {}))

    cn_holidays: Set[str] = set(cal.get("CN_A_SHARE", {}).get("historical_weekday_holidays_2024_2025", [])) | set(
        cal.get("CN_A_SHARE", {}).get("2026_all_closed_dates", [])
    )
    cn_holiday_names: Dict[str, str] = dict(cal.get("CN_A_SHARE", {}).get("2026_holiday_names", {}))

    hk_holidays: Set[str] = set(cal.get("HK_HKEX", {}).get("holidays_2024_2026", []))

    return {
        "US": us_nyse,
        "US_BANK_ONLY": us_bank_only,
        "US_EARLY_CLOSE": us_early_close,
        "US_NAMES": us_holiday_names,
        "CN": cn_holidays,
        "CN_NAMES": cn_holiday_names,
        "HK": hk_holidays,
    }


def _to_date(val: DateLike) -> date:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = str(val).strip()
    if not s:
        raise ValueError("Date value cannot be empty.")
    if len(s) == 7 and s[4] == "-":
        return date.fromisoformat(f"{s}-01")
    if "T" in s or " " in s:
        dt = _to_datetime_utc(s)
        return dt.date()
    return date.fromisoformat(s[:10])


def _has_time_component(val: DateLike) -> bool:
    if isinstance(val, datetime):
        return True
    if isinstance(val, date):
        return False
    s = str(val).strip()
    return ("T" in s) or (len(s) > 10 and ":" in s)


def _to_datetime_utc(val: DateLike) -> datetime:
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc)
    if isinstance(val, date):
        return datetime(val.year, val.month, val.day, tzinfo=timezone.utc)
    s = str(val).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if len(s) == 10:
        d = date.fromisoformat(s)
        return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_market_business_day(
    d: date,
    market: str,
    include_bank_holidays: bool = False,
    *,
    warehouse_dir: Path = WAREHOUSE_DIR,
) -> bool:
    if d.weekday() >= 5:
        return False
    iso = d.isoformat()
    hsets = _get_holiday_sets(warehouse_dir)
    m = market.upper()
    if m == "US":
        if iso in hsets["US"]:
            return False
        if include_bank_holidays and iso in hsets["US_BANK_ONLY"]:
            return False
        return True
    if m in ("CN", "CN_SSE", "CN_SZSE", "SSE", "SZSE"):
        return iso not in hsets["CN"]
    if m in ("HK", "HKEX"):
        return iso not in hsets["HK"]
    return True


def _add_business_days(
    start: date,
    n: int,
    market: str,
    include_bank_holidays: bool = False,
    *,
    warehouse_dir: Path = WAREHOUSE_DIR,
) -> date:
    cur = start
    added = 0
    while added < n:
        cur += timedelta(days=1)
        if _is_market_business_day(cur, market, include_bank_holidays=include_bank_holidays, warehouse_dir=warehouse_dir):
            added += 1
    return cur


def _next_or_same_business_day(
    d: date,
    market: str,
    include_bank_holidays: bool = False,
    *,
    warehouse_dir: Path = WAREHOUSE_DIR,
) -> date:
    cur = d
    while not _is_market_business_day(cur, market, include_bank_holidays=include_bank_holidays, warehouse_dir=warehouse_dir):
        cur += timedelta(days=1)
    return cur


_BIS_COUNTRY_ALIASES: Dict[str, str] = {
    "USA": "US", "UNITED STATES": "US",
    "CHN": "CN", "CHINA": "CN",
    "EUR": "XM", "EA": "XM", "EURO": "XM", "EUROAREA": "XM", "EURO AREA": "XM",
    "JPN": "JP", "JAPAN": "JP",
    "GBR": "GB", "UK": "GB", "UNITED KINGDOM": "GB",
    "HKG": "HK", "HONG KONG": "HK",
    "CHE": "CH", "SWITZERLAND": "CH",
    "AUS": "AU", "AUSTRALIA": "AU",
    "CAN": "CA", "CANADA": "CA",
    "KOR": "KR", "KOREA": "KR",
    "IND": "IN", "INDIA": "IN",
    "BRA": "BR", "BRAZIL": "BR",
}

_SEC_TICKER_ALIASES: Dict[str, str] = {
    "BRK.B": "BRK-B",
    "BRKB": "BRK-B",
    "BRK_B": "BRK-B",
}


class PITQueryEngine:
    """Deterministic Point-in-Time query engine v2.0 backed by 02_financial_warehouse JSON & Parquet tables."""

    def __init__(self, warehouse_dir: Optional[Union[str, Path]] = None) -> None:
        self.warehouse_dir = Path(warehouse_dir) if warehouse_dir else WAREHOUSE_DIR
        self._securities_doc = json.loads(
            (self.warehouse_dir / "securities_master.json").read_text(encoding="utf-8")
        )
        self._fees_doc = json.loads(
            (self.warehouse_dir / "fee_schedule_bitemporal.json").read_text(encoding="utf-8")
        )
        self._rules_doc = json.loads(
            (self.warehouse_dir / "regulatory_rules_kb" / "rules_bitemporal.json").read_text(encoding="utf-8")
        )
        self._tools_doc = json.loads(
            (self.warehouse_dir / "tool_contracts" / "registered_tools.json").read_text(encoding="utf-8")
        )
        self._legacy_map_doc = json.loads(
            (self.warehouse_dir / "tool_contracts" / "legacy_to_registered_mapping.json").read_text(encoding="utf-8")
        )

        # Build symbol & alias lookup maps
        self._sec_by_symbol: Dict[str, Dict[str, Any]] = {}
        self._alias_to_symbol: Dict[str, str] = {}
        for sec in self._securities_doc["securities"]:
            sym = sec["symbol"].upper()
            self._sec_by_symbol[sym] = sec
            self._alias_to_symbol[sym] = sym
            for alias in sec.get("aliases", []):
                self._alias_to_symbol[str(alias).upper()] = sym

        self._fees_by_symbol: Dict[str, List[Dict[str, Any]]] = {}
        for row in self._fees_doc["schedules"]:
            sym = row["symbol"].upper()
            self._fees_by_symbol.setdefault(sym, []).append(row)
        for sym in self._fees_by_symbol:
            self._fees_by_symbol[sym].sort(key=lambda r: r["effective_from"])

        # Lazy caches for Warehouse v2.0 PIT datasets
        self._macro_vintages_df: Any = None
        self._fomc_doc: Optional[Dict[str, Any]] = None
        self._bis_cbpol_df: Any = None
        self._fed_h10_fx_df: Any = None
        self._ff_daily_df: Any = None
        self._ff_monthly_df: Any = None
        self._sec_fin_df: Any = None
        self._household_calib_doc: Optional[Dict[str, Any]] = None

    def _pit_dir(self) -> Path:
        return self.warehouse_dir / "market_macro_pit"

    def _load_macro_vintages(self) -> Any:
        if self._macro_vintages_df is None:
            import pandas as pd
            self._macro_vintages_df = pd.read_parquet(self._pit_dir() / "macro_vintages_pit.parquet")
        return self._macro_vintages_df

    def _load_fomc_doc(self) -> Dict[str, Any]:
        if self._fomc_doc is None:
            self._fomc_doc = json.loads(
                (self._pit_dir() / "fomc_policy_events_pit.json").read_text(encoding="utf-8")
            )
        return self._fomc_doc

    def _load_bis_cbpol(self) -> Any:
        if self._bis_cbpol_df is None:
            import pandas as pd
            self._bis_cbpol_df = pd.read_parquet(self._pit_dir() / "bis_cbpol_pit.parquet")
        return self._bis_cbpol_df

    def _load_fed_h10_fx(self) -> Any:
        if self._fed_h10_fx_df is None:
            import pandas as pd
            self._fed_h10_fx_df = pd.read_parquet(self._pit_dir() / "fed_h10_fx_pit.parquet")
        return self._fed_h10_fx_df

    def _load_ken_french(self, freq: str) -> Any:
        import pandas as pd
        f = str(freq).strip().lower()
        if f == "monthly":
            if self._ff_monthly_df is None:
                self._ff_monthly_df = pd.read_parquet(self._pit_dir() / "ken_french_factors_monthly_pit.parquet")
            return self._ff_monthly_df
        if self._ff_daily_df is None:
            self._ff_daily_df = pd.read_parquet(self._pit_dir() / "ken_french_factors_daily_pit.parquet")
        return self._ff_daily_df

    def _load_sec_financials(self) -> Any:
        if self._sec_fin_df is None:
            import pandas as pd
            self._sec_fin_df = pd.read_parquet(self._pit_dir() / "sec_company_financials_pit.parquet")
        return self._sec_fin_df

    # -------------------------------------------------------------------------
    # Core v1.0 APIs (Securities, Fees, Rules, Settlement, Lookahead, Tools)
    # -------------------------------------------------------------------------
    def normalize_symbol(self, symbol: str) -> Optional[str]:
        key = str(symbol or "").strip().upper()
        return self._alias_to_symbol.get(key)

    def get_fee_as_of(self, symbol: str, as_of_date: DateLike) -> Dict[str, Any]:
        as_of = _to_date(as_of_date)
        as_of_iso = as_of.isoformat()
        canon_sym = self.normalize_symbol(symbol)
        if canon_sym is None:
            return {
                "found": False,
                "status": "unknown_symbol",
                "symbol": symbol,
                "as_of_date": as_of_iso,
                "active_fee": None,
                "has_announced_future_change": False,
                "upcoming_announced_changes": [],
            }

        sec = self._sec_by_symbol[canon_sym]
        inception = date.fromisoformat(sec["inception_date"])
        if as_of < inception:
            return {
                "found": False,
                "status": "not_incepted",
                "symbol": canon_sym,
                "as_of_date": as_of_iso,
                "inception_date": sec["inception_date"],
                "reason": f"{canon_sym} did not exist on {as_of_iso} (incepted {sec['inception_date']}).",
                "active_fee": None,
                "has_announced_future_change": False,
                "upcoming_announced_changes": [],
            }

        schedules = self._fees_by_symbol.get(canon_sym, [])
        active_fee: Optional[Dict[str, Any]] = None
        upcoming_announced: List[Dict[str, Any]] = []

        for row in schedules:
            eff_from = date.fromisoformat(row["effective_from"])
            eff_to = date.fromisoformat(row["effective_to"]) if row.get("effective_to") else None
            ann = date.fromisoformat(row["announced_date"])

            if eff_from <= as_of and (eff_to is None or as_of <= eff_to):
                active_fee = dict(row)
            elif ann <= as_of < eff_from:
                upcoming_announced.append(dict(row))

        if active_fee is None:
            return {
                "found": False,
                "status": "no_active_schedule",
                "symbol": canon_sym,
                "as_of_date": as_of_iso,
                "active_fee": None,
                "has_announced_future_change": bool(upcoming_announced),
                "upcoming_announced_changes": upcoming_announced,
            }

        if canon_sym == "511010" and active_fee.get("comprehensive_fee_bps") is not None:
            if as_of < date(2026, 3, 19):
                active_fee["comprehensive_fee_note_as_of"] = (
                    "2026-03-19 Product Key Facts (0.21% comprehensive fee) was not yet published on as_of_date; "
                    "rely on contractual management_fee_bps (15) + custody_fee_bps (5) = 20 bps."
                )

        return {
            "found": True,
            "status": "ok",
            "symbol": canon_sym,
            "as_of_date": as_of_iso,
            "active_fee": active_fee,
            "management_fee_bps": active_fee["management_fee_bps"],
            "custody_fee_bps": active_fee["custody_fee_bps"],
            "stated_ter_bps": active_fee["stated_ter_bps"],
            "comprehensive_fee_bps": active_fee["comprehensive_fee_bps"],
            "management_fee_pct": active_fee["management_fee_pct"],
            "custody_fee_pct": active_fee["custody_fee_pct"],
            "stated_ter_pct": active_fee["stated_ter_pct"],
            "effective_from": active_fee["effective_from"],
            "effective_to": active_fee["effective_to"],
            "announced_date": active_fee["announced_date"],
            "source_url": active_fee["source_url"],
            "verification_status": active_fee["verification_status"],
            "has_announced_future_change": len(upcoming_announced) > 0,
            "upcoming_announced_changes": upcoming_announced,
        }

    def get_security_as_of(self, symbol: str, as_of_date: DateLike) -> Dict[str, Any]:
        as_of = _to_date(as_of_date)
        as_of_iso = as_of.isoformat()
        canon_sym = self.normalize_symbol(symbol)
        if canon_sym is None:
            return {
                "available": False,
                "status": "unknown_symbol",
                "symbol": symbol,
                "as_of_date": as_of_iso,
                "reason": f"Symbol '{symbol}' is not in the 35-ETF canonical security master.",
                "security": None,
            }

        sec = self._sec_by_symbol[canon_sym]
        inception = date.fromisoformat(sec["inception_date"])
        if as_of < inception:
            return {
                "available": False,
                "status": "not_incepted",
                "symbol": canon_sym,
                "as_of_date": as_of_iso,
                "inception_date": sec["inception_date"],
                "reason": (
                    f"LOOKAHEAD BLOCKED: {canon_sym} ({sec['name_en']}) was incepted on {sec['inception_date']} "
                    f"and was NOT investable on {as_of_iso}."
                ),
                "security": None,
            }

        delist_str = sec.get("delisting_date")
        if delist_str and as_of > date.fromisoformat(delist_str):
            return {
                "available": False,
                "status": "delisted",
                "symbol": canon_sym,
                "as_of_date": as_of_iso,
                "delisting_date": delist_str,
                "reason": f"{canon_sym} was delisted on {delist_str}.",
                "security": None,
            }

        active_settle = None
        for cyc in sec["settlement_cycle_history"]:
            ef = date.fromisoformat(cyc["effective_from"])
            et = date.fromisoformat(cyc["effective_to"]) if cyc.get("effective_to") else None
            if ef <= as_of and (et is None or as_of <= et):
                active_settle = dict(cyc)
                break
        if active_settle is None and sec["settlement_cycle_history"]:
            active_settle = dict(sec["settlement_cycle_history"][0])

        fee_res = self.get_fee_as_of(canon_sym, as_of)

        return {
            "available": True,
            "status": "active",
            "symbol": canon_sym,
            "as_of_date": as_of_iso,
            "security": dict(sec),
            "active_settlement_cycle": active_settle,
            "active_fee_summary": {
                "management_fee_bps": fee_res.get("management_fee_bps"),
                "custody_fee_bps": fee_res.get("custody_fee_bps"),
                "stated_ter_bps": fee_res.get("stated_ter_bps"),
                "comprehensive_fee_bps": fee_res.get("comprehensive_fee_bps"),
                "has_announced_future_change": fee_res.get("has_announced_future_change"),
                "upcoming_announced_changes": fee_res.get("upcoming_announced_changes"),
            },
        }

    def list_securities_as_of(
        self,
        as_of_date: DateLike,
        *,
        role: Optional[str] = None,
        market: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        as_of = _to_date(as_of_date)
        out: List[Dict[str, Any]] = []
        for sec in self._securities_doc["securities"]:
            if date.fromisoformat(sec["inception_date"]) > as_of:
                continue
            if sec.get("delisting_date") and as_of > date.fromisoformat(sec["delisting_date"]):
                continue
            if role and sec["role_in_platform"] != role:
                continue
            if market and sec["market"].upper() != market.upper():
                continue
            out.append(self.get_security_as_of(sec["symbol"], as_of))
        return out

    def get_rules_as_of(
        self,
        category: Optional[str],
        jurisdiction: Optional[str],
        as_of_date: DateLike,
        *,
        include_global: bool = False,
    ) -> Dict[str, Any]:
        as_of = _to_date(as_of_date)
        as_of_iso = as_of.isoformat()
        cat_norm = str(category).strip().lower() if category else None
        jur_norm = str(jurisdiction).strip().upper() if jurisdiction else None

        active_rules: List[Dict[str, Any]] = []
        upcoming_rules: List[Dict[str, Any]] = []

        for r in self._rules_doc["rules"]:
            if cat_norm:
                if r["category"].lower() != cat_norm and r["catalog_id"].lower() != cat_norm:
                    continue
            if jur_norm:
                r_jur = r["jurisdiction"].upper()
                if r_jur != jur_norm and not (include_global and r_jur == "GLOBAL"):
                    continue

            eff_from = date.fromisoformat(r["effective_from"])
            eff_to = date.fromisoformat(r["effective_to"]) if r.get("effective_to") else None
            ann = date.fromisoformat(r["announced_date"])

            if eff_from <= as_of and (eff_to is None or as_of <= eff_to):
                active_rules.append(dict(r))
            elif ann <= as_of < eff_from:
                upcoming_rules.append(dict(r))

        return {
            "as_of_date": as_of_iso,
            "category": category,
            "jurisdiction": jurisdiction,
            "active_count": len(active_rules),
            "active_rules": active_rules,
            "has_upcoming_announced_rules": len(upcoming_rules) > 0,
            "upcoming_announced_rules": upcoming_rules,
        }

    def get_market_calendar_info(self, market: str, check_date: DateLike) -> Dict[str, Any]:
        """Query official holiday / trading-day / early-close metadata from market_calendars_2026_2028.json."""
        d = _to_date(check_date)
        iso = d.isoformat()
        m_raw = str(market or "").strip().upper()
        if m_raw in ("CN", "CN_SSE", "CN_SZSE", "SSE", "SZSE", "A_SHARE", "CHINA"):
            mkt = "CN"
        elif m_raw in ("HK", "HKEX", "SEHK"):
            mkt = "HKEX"
        elif m_raw in ("US", "NYSE", "NASDAQ", "NYSE_ARCA", "CBOE"):
            mkt = "US"
        else:
            raise ValueError(f"Unsupported market '{market}'.")

        hsets = _get_holiday_sets(self.warehouse_dir)
        is_wknd = d.weekday() >= 5
        is_hol = (
            (iso in hsets["CN"]) if mkt == "CN"
            else (iso in hsets["HK"]) if mkt == "HKEX"
            else (iso in hsets["US"])
        )
        is_trading = (not is_wknd) and (not is_hol)
        hol_name = (
            hsets["CN_NAMES"].get(iso) if mkt == "CN"
            else hsets["US_NAMES"].get(iso) if mkt == "US"
            else None
        )
        early_info = hsets["US_EARLY_CLOSE"].get(iso) if mkt == "US" else None
        is_us_bank_only = bool(mkt == "US" and iso in hsets["US_BANK_ONLY"])

        return {
            "market": mkt,
            "date": iso,
            "weekday": d.strftime("%A"),
            "is_weekend": is_wknd,
            "is_exchange_holiday": is_hol,
            "holiday_name": hol_name,
            "is_trading_day": is_trading,
            "is_early_close": early_info is not None,
            "early_close_info": early_info,
            "is_us_bank_settlement_holiday_only": is_us_bank_only,
            "next_trading_day": _next_or_same_business_day(d, mkt, warehouse_dir=self.warehouse_dir).isoformat(),
        }

    def get_settlement_schedule(
        self,
        market: str,
        security_type: str,
        trade_date: DateLike,
        *,
        action: str = "sell",
    ) -> Dict[str, Any]:
        req_date = _to_date(trade_date)
        m_raw = str(market or "").strip().upper()
        if m_raw in ("CN", "CN_SSE", "CN_SZSE", "SSE", "SZSE", "A_SHARE", "CHINA"):
            mkt = "CN"
        elif m_raw in ("HK", "HKEX", "SEHK"):
            mkt = "HKEX"
        elif m_raw in ("US", "NYSE", "NASDAQ", "NYSE_ARCA", "CBOE"):
            mkt = "US"
        else:
            raise ValueError(f"Unsupported market '{market}'. Expected CN/CN_SSE/CN_SZSE, HKEX, or US.")

        sec_type_norm = str(security_type or "").strip().lower()
        maybe_sym = self.normalize_symbol(security_type)
        if maybe_sym is not None:
            sec_type_norm = self._sec_by_symbol[maybe_sym]["security_type"]

        is_td = _is_market_business_day(req_date, mkt, include_bank_holidays=False, warehouse_dir=self.warehouse_dir)
        eff_td = (
            req_date
            if is_td
            else _next_or_same_business_day(req_date, mkt, include_bank_holidays=False, warehouse_dir=self.warehouse_dir)
        )
        cal_info = self.get_market_calendar_info(mkt, eff_td)

        act = str(action or "sell").strip().lower()
        notes: List[str] = []
        if not is_td:
            req_cal = self.get_market_calendar_info(mkt, req_date)
            reason_tag = f" ({req_cal['holiday_name']})" if req_cal.get("holiday_name") else ""
            notes.append(
                f"Requested date {req_date.isoformat()}{reason_tag} is not a {mkt} trading day; rolled to next trading day {eff_td.isoformat()}."
            )
        if cal_info.get("is_early_close"):
            notes.append(
                f"Early-close trading session on {eff_td.isoformat()}: closes at {cal_info['early_close_info']['close_time_et']} ET ({cal_info['early_close_info']['reason']})."
            )

        if mkt == "US":
            us_t1_cutoff = date(2024, 5, 28)
            settle_days = 1 if eff_td >= us_t1_cutoff else 2
            cycle_label = f"T+{settle_days}"
            settle_dt = _add_business_days(eff_td, settle_days, "US", include_bank_holidays=True, warehouse_dir=self.warehouse_dir)
            withdrawable_dt = settle_dt
            shares_sellable_dt = eff_td
            cash_tradeable_dt = eff_td if act == "sell" else settle_dt
            notes.append(
                f"US SEC Rule 15c6-1 {cycle_label} settlement "
                f"({'post-2024-05-28 T+1 regime' if settle_days == 1 else 'pre-2024-05-28 T+2 regime'}). "
                "Withdrawable bank wire/ACH depends on broker cutoff & cross-border FX settlement."
            )
            if sec_type_norm == "short_treasury_etf":
                notes.append("Short Treasury ETFs (SGOV/BIL/SHV) are securities subject to settlement, NOT instant bank cash.")

        elif mkt == "HKEX":
            cycle_label = "T+2"
            settle_dt = _add_business_days(eff_td, 2, "HKEX", warehouse_dir=self.warehouse_dir)
            withdrawable_dt = settle_dt
            shares_sellable_dt = eff_td
            cash_tradeable_dt = eff_td if act == "sell" else settle_dt
            notes.append(
                "HKEX CCASS T+2 settlement (HK business days). Distinct from Mainland/Stock Connect holidays; "
                "actual cash withdrawal depends on broker cutoff and HK banking hours."
            )

        else:  # CN SSE / SZSE
            t0_types = {"bond_etf", "cross_border_qdii_etf", "commodity_gold_etf", "money_market_etf"}
            is_t0_shares = sec_type_norm in t0_types
            if sec_type_norm == "open_end_fund":
                cycle_label = "T+2_to_T+3_open_end_redemption"
                settle_dt = _add_business_days(eff_td, 2, "CN", warehouse_dir=self.warehouse_dir)
                withdrawable_dt = _add_business_days(eff_td, 3, "CN", warehouse_dir=self.warehouse_dir)
                shares_sellable_dt = _add_business_days(eff_td, 1, "CN", warehouse_dir=self.warehouse_dir)
                cash_tradeable_dt = settle_dt
                notes.append("Off-exchange open-end fund redemption requires T+1 confirmation and typically T+2 to T+3 bank arrival (longer for QDII).")
            else:
                cycle_label = "T+0_turnaround / T+1_bank_withdrawable" if is_t0_shares else "T+1_shares / T+1_bank_withdrawable"
                shares_sellable_dt = eff_td if is_t0_shares else _add_business_days(eff_td, 1, "CN", warehouse_dir=self.warehouse_dir)
                cash_tradeable_dt = eff_td
                settle_dt = _add_business_days(eff_td, 1, "CN", warehouse_dir=self.warehouse_dir)
                withdrawable_dt = settle_dt
                notes.append(
                    "CSDC/SSE/SZSE rule: ETF secondary-market sell proceeds are reusable for trading on T+0 (可用资金), "
                    "and withdrawable to bank account via bank-securities transfer (可取资金) on T+1 trading day during bank transfer hours."
                )

        return {
            "market": mkt,
            "security_type": sec_type_norm,
            "action": act,
            "requested_date": req_date.isoformat(),
            "is_requested_date_trading_day": is_td,
            "trade_date": eff_td.isoformat(),
            "is_early_close": cal_info["is_early_close"],
            "early_close_info": cal_info["early_close_info"],
            "settlement_cycle": cycle_label,
            "shares_sellable_date": shares_sellable_dt.isoformat(),
            "cash_tradeable_date": cash_tradeable_dt.isoformat(),
            "settle_date": settle_dt.isoformat(),
            "withdrawable_date": withdrawable_dt.isoformat(),
            "notes": notes,
        }

    def check_lookahead_leak(
        self,
        as_of_date: DateLike,
        data_available_date: DateLike,
    ) -> Dict[str, Any]:
        as_of_has_t = _has_time_component(as_of_date)
        avail_has_t = _has_time_component(data_available_date)

        d_as_of = _to_date(as_of_date)
        d_avail = _to_date(data_available_date)
        delta_days = (d_avail - d_as_of).days

        if as_of_has_t and avail_has_t:
            dt_as_of = _to_datetime_utc(as_of_date)
            dt_avail = _to_datetime_utc(data_available_date)
            delta_sec = (dt_avail - dt_as_of).total_seconds()
            is_leak = delta_sec > 0
            reason = (
                f"LOOKAHEAD LEAK: data available at {dt_avail.isoformat()} is {delta_sec:.0f}s AFTER as_of {dt_as_of.isoformat()}."
                if is_leak
                else f"PIT SAFE: data available at {dt_avail.isoformat()} <= as_of {dt_as_of.isoformat()}."
            )
            return {
                "is_leak": is_leak,
                "safe": not is_leak,
                "comparison_mode": "timestamp_utc",
                "as_of": dt_as_of.isoformat(),
                "data_available": dt_avail.isoformat(),
                "delta_days": delta_days,
                "delta_seconds": delta_sec,
                "reason": reason,
            }

        is_leak = d_avail > d_as_of
        reason = (
            f"LOOKAHEAD LEAK: data available date {d_avail.isoformat()} is {delta_days} day(s) AFTER as_of_date {d_as_of.isoformat()}."
            if is_leak
            else f"PIT SAFE: data available date {d_avail.isoformat()} <= as_of_date {d_as_of.isoformat()}."
        )
        return {
            "is_leak": is_leak,
            "safe": not is_leak,
            "comparison_mode": "date",
            "as_of": d_as_of.isoformat(),
            "data_available": d_avail.isoformat(),
            "delta_days": delta_days,
            "delta_seconds": None,
            "reason": reason,
        }

    def calculate_etf_annual_fee_fen(
        self,
        principal_fen: int,
        symbol: str,
        as_of_date: DateLike,
        *,
        use_comprehensive_if_available: bool = False,
    ) -> Dict[str, Any]:
        if not isinstance(principal_fen, int) or principal_fen < 0:
            raise ValueError(f"principal_fen must be a non-negative integer, got {principal_fen!r}")
        fee_info = self.get_fee_as_of(symbol, as_of_date)
        if not fee_info["found"]:
            return {"ok": False, "fee_info": fee_info}

        p = Decimal(principal_fen)
        ten_k = Decimal("10000")

        mgmt_bps = fee_info["management_fee_bps"]
        cust_bps = fee_info["custody_fee_bps"]
        ter_bps = fee_info["stated_ter_bps"]
        comp_bps = fee_info["comprehensive_fee_bps"]

        mgmt_fen = (
            int((p * Decimal(str(mgmt_bps)) / ten_k).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            if mgmt_bps is not None
            else None
        )
        cust_fen = (
            int((p * Decimal(str(cust_bps)) / ten_k).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            if cust_bps is not None
            else None
        )
        eff_bps = comp_bps if (use_comprehensive_if_available and comp_bps is not None) else ter_bps
        total_fen = int((p * Decimal(str(eff_bps)) / ten_k).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

        return {
            "ok": True,
            "symbol": fee_info["symbol"],
            "as_of_date": fee_info["as_of_date"],
            "principal_fen": principal_fen,
            "management_fee_bps": mgmt_bps,
            "custody_fee_bps": cust_bps,
            "effective_total_bps": eff_bps,
            "management_fee_fen": mgmt_fen,
            "custody_fee_fen": cust_fen,
            "annual_total_fee_fen": total_fen,
            "annual_total_fee_yuan": f"{Decimal(total_fen) / Decimal('100'):.2f}",
            "has_announced_future_change": fee_info["has_announced_future_change"],
            "upcoming_announced_changes": fee_info["upcoming_announced_changes"],
            "source_url": fee_info["source_url"],
        }

    def check_suitability_match(
        self,
        investor_tier: str,
        product_risk_tier: str,
        *,
        is_lowest_risk_tolerance: bool = False,
    ) -> Dict[str, Any]:
        inv = str(investor_tier).strip().upper()
        prod = str(product_risk_tier).strip().upper()
        inv_rank = {"C1": 1, "C2": 2, "C3": 3, "C4": 4, "C5": 5}.get(inv)
        prod_rank = {"R1": 1, "R2": 2, "R3": 3, "R4": 4, "R5": 5}.get(prod)
        if inv_rank is None or prod_rank is None:
            raise ValueError(f"Invalid suitability tiers: investor={investor_tier!r}, product={product_risk_tier!r}")

        matched = prod_rank <= inv_rank
        hard_prohibited = bool(inv == "C1" and is_lowest_risk_tolerance and prod_rank > 1)
        can_buy_unsolicited_with_warning = (not matched) and (not hard_prohibited)

        return {
            "investor_tier": inv,
            "product_risk_tier": prod,
            "is_lowest_risk_tolerance": is_lowest_risk_tolerance,
            "suitable_for_recommendation": matched,
            "hard_prohibited_even_if_client_insists": hard_prohibited,
            "allowed_only_on_unsolicited_client_initiative_with_warning": can_buy_unsolicited_with_warning,
            "rule_id": "REG-CN-F01-CSRC-SUITABILITY-2017",
        }

    def get_registered_tool_schemas(self) -> List[Dict[str, Any]]:
        return [t["ollama_tool_schema"] for t in self._tools_doc["registered_tools"]]

    def get_registered_tool_names(self) -> List[str]:
        return list(self._tools_doc["whitelisted_tool_names"])

    def resolve_legacy_tool(
        self, tool_name: str, arguments: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        args = dict(arguments or {})
        for entry in self._legacy_map_doc["legacy_mappings"]:
            if tool_name in (
                entry["legacy_v1_name"],
                entry["legacy_v2_declared_name"],
                entry["registered_canonical_name"],
            ):
                pmap = entry["parameter_mapping_v1_to_canonical"]
                mapped_args = {pmap.get(k, k): v for k, v in args.items()}
                return {
                    "found": True,
                    "input_tool_name": tool_name,
                    "canonical_tool_name": entry["registered_canonical_name"],
                    "mapped_arguments": mapped_args,
                    "gaps": entry["gaps"],
                }
        if tool_name in self._tools_doc["whitelisted_tool_names"]:
            return {
                "found": True,
                "input_tool_name": tool_name,
                "canonical_tool_name": tool_name,
                "mapped_arguments": args,
                "gaps": [],
            }
        return {
            "found": False,
            "input_tool_name": tool_name,
            "canonical_tool_name": None,
            "mapped_arguments": args,
            "gaps": [f"Tool '{tool_name}' is not a known legacy or registered canonical tool."],
        }

    # -------------------------------------------------------------------------
    # Warehouse v2.0 Bitemporal Macro, FOMC, BIS, FX, Factors & SEC EDGAR APIs
    # -------------------------------------------------------------------------
    def get_macro_as_of(
        self,
        series_id: str,
        observation_date: DateLike,
        as_of_date: DateLike,
    ) -> Dict[str, Any]:
        """
        Return ALFRED point-in-time macro value for `(series_id, observation_date)` strictly
        enforcing `vintage_date <= as_of_date` (zero lookahead leakage!).
        """
        sid = str(series_id or "").strip().upper()
        obs_iso = _to_date(observation_date).isoformat()
        as_of_iso = _to_date(as_of_date).isoformat()

        df = self._load_macro_vintages()
        sub = df[
            (df["series_id"] == sid)
            & (df["observation_date"] == obs_iso)
            & (df["vintage_date"] <= as_of_iso)
        ]
        if sub.empty:
            return {
                "found": False,
                "status": "not_available_as_of",
                "series_id": sid,
                "observation_date": obs_iso,
                "as_of_date": as_of_iso,
                "vintage_date": None,
                "value": None,
                "source_id": "D09",
            }
        row = sub.sort_values("vintage_date").iloc[-1]
        return {
            "found": True,
            "status": "ok",
            "series_id": sid,
            "observation_date": obs_iso,
            "as_of_date": as_of_iso,
            "vintage_date": str(row["vintage_date"]),
            "available_at": str(row["available_at"]),
            "value": float(row["value"]),
            "is_latest": bool(row["is_latest"]),
            "source_id": str(row["source_id"]),
            "source_file": str(row["source_file"]),
        }

    def get_macro_revision_history(
        self,
        series_id: str,
        observation_date: DateLike,
    ) -> Dict[str, Any]:
        """Return complete ALFRED vintage revision timeline (initial vs revised values and exact delta)."""
        sid = str(series_id or "").strip().upper()
        obs_iso = _to_date(observation_date).isoformat()

        df = self._load_macro_vintages()
        sub = df[(df["series_id"] == sid) & (df["observation_date"] == obs_iso)].sort_values("vintage_date")
        if sub.empty:
            return {
                "found": False,
                "series_id": sid,
                "observation_date": obs_iso,
                "vintage_count": 0,
                "vintages": [],
            }

        vintages = [
            {
                "vintage_date": str(r["vintage_date"]),
                "value": float(r["value"]),
                "is_latest": bool(r["is_latest"]),
                "source_file": str(r["source_file"]),
            }
            for _, r in sub.iterrows()
        ]
        init_v = vintages[0]["value"]
        last_v = vintages[-1]["value"]
        delta = round(last_v - init_v, 6)
        rev_pct = round((delta / init_v) * 100.0, 4) if init_v != 0 else None

        return {
            "found": True,
            "series_id": sid,
            "observation_date": obs_iso,
            "vintage_count": len(vintages),
            "initial_vintage_date": vintages[0]["vintage_date"],
            "initial_value": init_v,
            "latest_vintage_date": vintages[-1]["vintage_date"],
            "latest_value": last_v,
            "revision_delta": delta,
            "revision_pct": rev_pct,
            "was_revised": abs(delta) > 1e-9,
            "vintages": vintages,
            "source_id": "D09",
        }

    def get_fomc_statements_as_of(
        self,
        as_of_date: DateLike,
        limit: int = 3,
    ) -> Dict[str, Any]:
        """Return newest FOMC statements strictly where `release_date <= as_of_date`."""
        as_of_iso = _to_date(as_of_date).isoformat()
        lim = max(1, int(limit))
        doc = self._load_fomc_doc()
        visible = [ev for ev in doc["events"] if ev["release_date"] <= as_of_iso]
        visible.sort(key=lambda e: e["release_date"], reverse=True)
        return {
            "as_of_date": as_of_iso,
            "total_available_as_of": len(visible),
            "count": min(lim, len(visible)),
            "statements": visible[:lim],
            "source_id": "D11",
        }

    def get_bis_policy_rate_as_of(
        self,
        country_code: str,
        as_of_date: DateLike,
    ) -> Dict[str, Any]:
        """Return latest BIS central bank policy rate strictly where `observation_date <= as_of_date`."""
        raw_cc = str(country_code or "").strip().upper()
        cc = _BIS_COUNTRY_ALIASES.get(raw_cc, raw_cc)
        as_of_iso = _to_date(as_of_date).isoformat()

        df = self._load_bis_cbpol()
        sub = df[(df["country_code"] == cc) & (df["observation_date"] <= as_of_iso)]
        if sub.empty:
            return {
                "found": False,
                "country_code": cc,
                "as_of_date": as_of_iso,
                "observation_date": None,
                "policy_rate_pct": None,
                "source_id": "D12",
            }
        # Prefer Daily series if available; else Monthly
        d_sub = sub[sub["freq"] == "D"]
        chosen = d_sub if not d_sub.empty else sub
        row = chosen.sort_values("observation_date").iloc[-1]
        return {
            "found": True,
            "country_code": str(row["country_code"]),
            "country_name": str(row["country_name"]),
            "as_of_date": as_of_iso,
            "observation_date": str(row["observation_date"]),
            "available_at": str(row["available_at"]),
            "freq": str(row["freq"]),
            "policy_rate_pct": float(row["policy_rate_pct"]),
            "series_key": str(row["series_key"]),
            "source_id": "D12",
        }

    def get_fx_rate_as_of(
        self,
        pair: str,
        as_of_date: DateLike,
    ) -> Dict[str, Any]:
        """Return latest non-null Federal Reserve H.10 FX rate strictly where `observation_date <= as_of_date`."""
        p_norm = str(pair or "").strip().upper().replace("_", "/").replace("-", "/")
        if p_norm in ("USDCNY", "CNY", "RMB", "USD/RMB"):
            p_norm = "USD/CNY"
        elif p_norm in ("USDHKD", "HKD"):
            p_norm = "USD/HKD"
        as_of_iso = _to_date(as_of_date).isoformat()

        df = self._load_fed_h10_fx()
        sub = df[
            (df["pair"] == p_norm)
            & (df["observation_date"] <= as_of_iso)
            & (df["rate"].notna())
        ]
        if sub.empty:
            return {
                "found": False,
                "pair": p_norm,
                "as_of_date": as_of_iso,
                "observation_date": None,
                "rate": None,
                "source_id": "D02",
            }
        row = sub.sort_values("observation_date").iloc[-1]
        obs_iso = str(row["observation_date"])
        return {
            "found": True,
            "pair": p_norm,
            "as_of_date": as_of_iso,
            "observation_date": obs_iso,
            "exact_date_match": obs_iso == as_of_iso,
            "available_at": str(row["available_at"]),
            "rate": float(row["rate"]),
            "quote_convention": str(row["quote_convention"]),
            "source_id": "D02",
        }

    def get_factor_returns_window(
        self,
        start_date: DateLike,
        end_date: DateLike,
        *,
        freq: str = "daily",
    ) -> Dict[str, Any]:
        """Return Kenneth French 5-Factor + Momentum returns over `[start_date, end_date]` (explicit pct & dec)."""
        import numpy as np

        s_iso = _to_date(start_date).isoformat()
        e_iso = _to_date(end_date).isoformat()
        if s_iso > e_iso:
            raise ValueError(f"start_date ({s_iso}) must be <= end_date ({e_iso}).")

        df = self._load_ken_french(freq)
        sub = df[(df["observation_date"] >= s_iso) & (df["observation_date"] <= e_iso)].sort_values("observation_date")
        factor_cols = ["mkt_rf_pct", "smb_pct", "hml_pct", "rmw_pct", "cma_pct", "rf_pct", "mom_pct"]

        compounded_pct: Dict[str, Optional[float]] = {}
        mean_pct: Dict[str, Optional[float]] = {}
        for col in factor_cols:
            if col in sub.columns:
                vals = sub[col].dropna().to_numpy(dtype=float)
                if len(vals) > 0:
                    comp = (float(np.prod(1.0 + vals / 100.0)) - 1.0) * 100.0
                    compounded_pct[col] = round(comp, 4)
                    mean_pct[col] = round(float(np.mean(vals)), 4)
                else:
                    compounded_pct[col] = None
                    mean_pct[col] = None

        keep = ["observation_date", "available_at"] + [c for c in factor_cols if c in sub.columns]
        rows = sub[keep].where(sub[keep].notna(), None).to_dict(orient="records")
        return {
            "freq": "monthly" if str(freq).lower() == "monthly" else "daily",
            "start_date": s_iso,
            "end_date": e_iso,
            "row_count": len(rows),
            "unit": "percent_points (e.g. 1.25 means +1.25%)",
            "compounded_period_returns_pct": compounded_pct,
            "mean_period_returns_pct": mean_pct,
            "rows": rows,
            "source_id": "D13",
        }

    def get_company_financials_as_of(
        self,
        ticker: str,
        as_of_date: DateLike,
        *,
        form: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Return real SEC EDGAR XBRL corporate financials strictly where `filed_date <= as_of_date`
        (ZERO lookahead into unfiled periods!).
        """
        import numpy as np

        t_raw = str(ticker or "").strip().upper()
        t_norm = _SEC_TICKER_ALIASES.get(t_raw, t_raw)
        as_of_iso = _to_date(as_of_date).isoformat()

        df = self._load_sec_financials()
        sub = df[(df["ticker"] == t_norm) & (df["filed_date"] <= as_of_iso)]
        if form:
            sub = sub[sub["form"].str.upper() == str(form).strip().upper()]
        sub = sub.sort_values(["filed_date", "period_end"], ascending=[False, False])

        if sub.empty:
            return {
                "found": False,
                "status": "no_filing_as_of",
                "ticker": t_norm,
                "as_of_date": as_of_iso,
                "form_filter": form,
                "visible_filing_count": 0,
                "latest_filing": None,
                "latest_annual_10k": None,
                "latest_quarterly_10q": None,
                "filings": [],
                "source_id": "E02",
            }

        clean_recs = sub.replace({np.nan: None}).to_dict(orient="records")
        latest_10k = next((r for r in clean_recs if r["form"] == "10-K"), None)
        latest_10q = next((r for r in clean_recs if r["form"] == "10-Q"), None)
        return {
            "found": True,
            "status": "ok",
            "ticker": t_norm,
            "entity_name": clean_recs[0]["entity_name"],
            "cik": clean_recs[0]["cik"],
            "as_of_date": as_of_iso,
            "form_filter": form,
            "visible_filing_count": len(clean_recs),
            "latest_filing": clean_recs[0],
            "latest_annual_10k": latest_10k,
            "latest_quarterly_10q": latest_10q,
            "filings": clean_recs,
            "source_id": "E02",
        }

    def get_household_calibration_benchmarks(self) -> Dict[str, Any]:
        """Return US SHED 2025 + SCF 2025 calibration distributions (strictly US-tagged)."""
        if self._household_calib_doc is None:
            self._household_calib_doc = json.loads(
                (self.warehouse_dir / "household_calibration" / "us_shed_scf_distributions.json").read_text(encoding="utf-8")
            )
        return dict(self._household_calib_doc)


@lru_cache(maxsize=2)
def get_default_engine(warehouse_dir: Optional[str] = None) -> PITQueryEngine:
    return PITQueryEngine(warehouse_dir=warehouse_dir)


# --- Module-level convenience APIs (v1.0 + v2.0) ---
def get_fee_as_of(symbol: str, as_of_date: DateLike) -> Dict[str, Any]:
    return get_default_engine().get_fee_as_of(symbol, as_of_date)


def get_security_as_of(symbol: str, as_of_date: DateLike) -> Dict[str, Any]:
    return get_default_engine().get_security_as_of(symbol, as_of_date)


def get_rules_as_of(
    category: Optional[str],
    jurisdiction: Optional[str],
    as_of_date: DateLike,
    *,
    include_global: bool = False,
) -> Dict[str, Any]:
    return get_default_engine().get_rules_as_of(
        category, jurisdiction, as_of_date, include_global=include_global
    )


def get_market_calendar_info(market: str, check_date: DateLike) -> Dict[str, Any]:
    return get_default_engine().get_market_calendar_info(market, check_date)


def get_settlement_schedule(
    market: str,
    security_type: str,
    trade_date: DateLike,
    *,
    action: str = "sell",
) -> Dict[str, Any]:
    return get_default_engine().get_settlement_schedule(
        market, security_type, trade_date, action=action
    )


def check_lookahead_leak(as_of_date: DateLike, data_available_date: DateLike) -> Dict[str, Any]:
    return get_default_engine().check_lookahead_leak(as_of_date, data_available_date)


def calculate_etf_annual_fee_fen(
    principal_fen: int,
    symbol: str,
    as_of_date: DateLike,
    *,
    use_comprehensive_if_available: bool = False,
) -> Dict[str, Any]:
    return get_default_engine().calculate_etf_annual_fee_fen(
        principal_fen,
        symbol,
        as_of_date,
        use_comprehensive_if_available=use_comprehensive_if_available,
    )


def check_suitability_match(
    investor_tier: str,
    product_risk_tier: str,
    *,
    is_lowest_risk_tolerance: bool = False,
) -> Dict[str, Any]:
    return get_default_engine().check_suitability_match(
        investor_tier,
        product_risk_tier,
        is_lowest_risk_tolerance=is_lowest_risk_tolerance,
    )


def list_securities_as_of(
    as_of_date: DateLike, *, role: Optional[str] = None, market: Optional[str] = None
) -> List[Dict[str, Any]]:
    return get_default_engine().list_securities_as_of(as_of_date, role=role, market=market)


def get_registered_tool_schemas() -> List[Dict[str, Any]]:
    return get_default_engine().get_registered_tool_schemas()


def get_registered_tool_names() -> List[str]:
    return get_default_engine().get_registered_tool_names()


def resolve_legacy_tool(tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return get_default_engine().resolve_legacy_tool(tool_name, arguments)


def get_macro_as_of(series_id: str, observation_date: DateLike, as_of_date: DateLike) -> Dict[str, Any]:
    return get_default_engine().get_macro_as_of(series_id, observation_date, as_of_date)


def get_macro_revision_history(series_id: str, observation_date: DateLike) -> Dict[str, Any]:
    return get_default_engine().get_macro_revision_history(series_id, observation_date)


def get_fomc_statements_as_of(as_of_date: DateLike, limit: int = 3) -> Dict[str, Any]:
    return get_default_engine().get_fomc_statements_as_of(as_of_date, limit=limit)


def get_bis_policy_rate_as_of(country_code: str, as_of_date: DateLike) -> Dict[str, Any]:
    return get_default_engine().get_bis_policy_rate_as_of(country_code, as_of_date)


def get_fx_rate_as_of(pair: str, as_of_date: DateLike) -> Dict[str, Any]:
    return get_default_engine().get_fx_rate_as_of(pair, as_of_date)


def get_factor_returns_window(start_date: DateLike, end_date: DateLike, *, freq: str = "daily") -> Dict[str, Any]:
    return get_default_engine().get_factor_returns_window(start_date, end_date, freq=freq)


def get_company_financials_as_of(ticker: str, as_of_date: DateLike, *, form: Optional[str] = None) -> Dict[str, Any]:
    return get_default_engine().get_company_financials_as_of(ticker, as_of_date, form=form)


def get_household_calibration_benchmarks() -> Dict[str, Any]:
    return get_default_engine().get_household_calibration_benchmarks()
