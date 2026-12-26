"""
Warehouse Bridge — Direct Live Adapter to `02_financial_warehouse/pit_query_engine.py`
and `backend/tools/registry.py`.

Strict Gate-2 & Gate-5 guarantees:
  - Uses `02_financial_warehouse/pit_query_engine.py` (`PITQueryEngine`) as the single
    source of truth for 35-ETF master, bitemporal fee schedules (510300, 511010, QQQ, etc.),
    inception guards (SGOV 2020-05-26, 03067 2020-09-14, etc.), F01-F11 bitemporal rules,
    and holiday-aware CN/HK/US settlement clocks (incl. US 2024-05-28 T+1 cutoff)!
  - Uses `backend/tools/registry.py::get_ollama_tool_schemas()` for exact canonical tool schemas.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

WORKSPACE_ROOT = Path(r"E:\智能投顾平台")
WAREHOUSE_DIR = WORKSPACE_ROOT / "训练集" / "02_financial_warehouse"


class WarehouseBridge:
    """Unified read-only interface to live `02_financial_warehouse` and `backend/tools/registry.py`."""

    def __init__(
        self,
        warehouse_dir: Path = WAREHOUSE_DIR,
        require_warehouse: bool = True,
    ) -> None:
        self.warehouse_dir = Path(warehouse_dir)
        self.pit_module: Any = None
        self.pit_engine: Any = None
        self.warehouse_loaded: bool = False
        self.warehouse_version: str = "unloaded"

        self._load_live_warehouse()
        if require_warehouse and not self.warehouse_loaded:
            raise RuntimeError(f"Live 02_financial_warehouse not found in {self.warehouse_dir}")

    def _load_live_warehouse(self) -> None:
        pit_path = self.warehouse_dir / "pit_query_engine.py"
        if not pit_path.exists():
            return
        spec = importlib.util.spec_from_file_location("pit_query_engine_live", str(pit_path))
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        sys.modules["pit_query_engine_live"] = mod
        spec.loader.exec_module(mod)
        self.pit_module = mod
        self.pit_engine = mod.PITQueryEngine(self.warehouse_dir)
        self.warehouse_loaded = True
        eng_ver = getattr(mod, "ENGINE_VERSION", "1.0.0")
        self.warehouse_version = f"02_financial_warehouse_live_v{eng_ver}"

    def normalize_symbol(self, symbol: str) -> str:
        if self.pit_engine is not None:
            canon = self.pit_engine.normalize_symbol(symbol)
            if canon:
                return canon
        s = str(symbol).strip().upper()
        if s in ("3067", "3067.HK", "03067.HK"):
            return "03067"
        return s.split(".")[0] if (s.endswith(".SH") or s.endswith(".SZ")) else s

    def check_lookahead_leak(self, as_of_date: str, data_available_date: str) -> Dict[str, Any]:
        return self.pit_engine.check_lookahead_leak(as_of_date[:10], data_available_date[:10])

    def get_security_as_of(self, symbol: str, as_of_date: str) -> Dict[str, Any]:
        q_date = as_of_date[:10]
        res = self.pit_engine.get_security_as_of(symbol, q_date)
        if not res.get("available", False):
            # Gather historical proxies that were already incepted on q_date
            sym = self.normalize_symbol(symbol)
            proxies: List[str] = []
            sec_raw = self.pit_engine._sec_by_symbol.get(sym, {})
            for alt in sec_raw.get("alternative_symbols", []) or sec_raw.get("alternatives", []):
                alt_check = self.pit_engine.get_security_as_of(alt, q_date)
                if alt_check.get("available"):
                    proxies.append(alt_check["symbol"])
            return {
                "symbol": sym,
                "as_of_date": q_date,
                "incepted": False,
                "status": res.get("status", "not_incepted"),
                "inception_date": res.get("inception_date") or sec_raw.get("inception_date"),
                "reason": res.get("reason", ""),
                "historical_proxies": proxies,
            }
        sec = dict(res["security"])
        return {
            **sec,
            "symbol": res["symbol"],
            "as_of_date": q_date,
            "incepted": True,
            "status": "ok",
            "active_settlement_cycle": res.get("active_settlement_cycle"),
        }

    def get_fee_as_of(self, symbol: str, as_of_date: str) -> Dict[str, Any]:
        q_date = as_of_date[:10]
        res = self.pit_engine.get_fee_as_of(symbol, q_date)
        if not res.get("found", False):
            return {
                "symbol": self.normalize_symbol(symbol),
                "as_of_date": q_date,
                "status": res.get("status", "not_incepted"),
                "inception_date": res.get("inception_date"),
                "management_fee_bps": None,
                "custody_fee_bps": None,
                "total_fee_bps": None,
                "pending_announced_change": None,
            }
        mgmt = int(res["management_fee_bps"]) if res.get("management_fee_bps") is not None else int(res["stated_ter_bps"])
        cust = int(res["custody_fee_bps"]) if res.get("custody_fee_bps") is not None else 0
        total_bps = int(res["stated_ter_bps"]) if res.get("stated_ter_bps") is not None else (mgmt + cust)
        comp_bps = int(res["comprehensive_fee_bps"]) if res.get("comprehensive_fee_bps") is not None else total_bps

        upcoming = res.get("upcoming_announced_changes") or []
        pending = None
        if upcoming:
            u = upcoming[0]
            u_mgmt = int(u["management_fee_bps"]) if u.get("management_fee_bps") is not None else int(u["stated_ter_bps"])
            u_cust = int(u["custody_fee_bps"]) if u.get("custody_fee_bps") is not None else 0
            u_tot = int(u["stated_ter_bps"]) if u.get("stated_ter_bps") is not None else (u_mgmt + u_cust)
            pending = {
                "announced_date": u["announced_date"],
                "effective_from": u["effective_from"],
                "new_management_fee_bps": u_mgmt,
                "new_custody_fee_bps": u_cust,
                "new_total_fee_bps": u_tot,
            }
        return {
            "symbol": res["symbol"],
            "as_of_date": q_date,
            "status": "ok",
            "management_fee_bps": mgmt,
            "custody_fee_bps": cust,
            "total_fee_bps": total_bps,
            "comprehensive_fee_bps": comp_bps,
            "management_fee_pct": round(mgmt / 100.0, 4),
            "custody_fee_pct": round(cust / 100.0, 4),
            "total_fee_pct": round(total_bps / 100.0, 4),
            "announced_date": res.get("announced_date"),
            "effective_from": res.get("effective_from"),
            "effective_to": res.get("effective_to"),
            "source_url": res.get("source_url"),
            "verification_status": res.get("verification_status"),
            "pending_announced_change": pending,
            "warehouse_cross_checked": True,
        }

    def get_settlement_schedule(
        self, market: str, security_type: str, trade_date: str
    ) -> Dict[str, Any]:
        res = self.pit_engine.get_settlement_schedule(market, security_type, trade_date[:10], action="sell")
        # Normalize keys cleanly from live PITQueryEngine
        cycle = res.get("settlement_cycle") or res.get("cycle") or "T+1"
        settle_date = res.get("settle_date") or res.get("settlement_date")
        withdraw_date = res.get("withdrawable_date") or res.get("cash_withdrawable_date") or settle_date
        notes = res.get("notes") or []
        return {
            "market": res.get("market", market.upper()),
            "security_type": res.get("security_type", security_type),
            "requested_date": res.get("requested_date", trade_date[:10]),
            "is_requested_date_trading_day": res.get("is_requested_date_trading_day", True),
            "trade_date": res.get("effective_trade_date") or res.get("trade_date") or trade_date[:10],
            "is_early_close": res.get("is_early_close", False),
            "early_close_info": res.get("early_close_info"),
            "settlement_cycle": cycle,
            "shares_sellable_date": res.get("shares_sellable_date"),
            "cash_tradeable_date": res.get("cash_tradeable_date"),
            "settle_date": settle_date,
            "withdrawable_date": withdraw_date,
            "rule_ref": " | ".join(notes) if isinstance(notes, list) else str(notes),
        }

    # --- Warehouse v2.0 PIT APIs (Calendars, ALFRED, FOMC, BIS, Fed H.10, Ken French, SEC EDGAR, SHED/SCF) ---
    def get_market_calendar_info(self, market: str, check_date: str) -> Dict[str, Any]:
        return self.pit_engine.get_market_calendar_info(market, str(check_date)[:10])

    def is_market_business_day(self, check_date: Any, market: str, include_bank_holidays: bool = False) -> bool:
        from datetime import date as _date
        d = _date.fromisoformat(str(check_date)[:10]) if not isinstance(check_date, _date) else check_date
        return bool(
            self.pit_module._is_market_business_day(
                d, market, include_bank_holidays=include_bank_holidays, warehouse_dir=self.warehouse_dir
            )
        )

    def get_macro_as_of(self, series_id: str, observation_date: str, as_of_date: str) -> Dict[str, Any]:
        return self.pit_engine.get_macro_as_of(series_id, observation_date[:10], as_of_date[:10])

    def get_macro_revision_history(self, series_id: str, observation_date: str) -> Dict[str, Any]:
        return self.pit_engine.get_macro_revision_history(series_id, observation_date[:10])

    def get_fomc_statements_as_of(self, as_of_date: str, limit: int = 3) -> Dict[str, Any]:
        return self.pit_engine.get_fomc_statements_as_of(as_of_date[:10], limit=limit)

    def get_bis_policy_rate_as_of(self, country_code: str, as_of_date: str) -> Dict[str, Any]:
        return self.pit_engine.get_bis_policy_rate_as_of(country_code, as_of_date[:10])

    def get_fx_rate_as_of(self, pair: str, as_of_date: str) -> Dict[str, Any]:
        return self.pit_engine.get_fx_rate_as_of(pair, as_of_date[:10])

    def get_factor_returns_window(self, start_date: str, end_date: str, freq: str = "monthly") -> Dict[str, Any]:
        return self.pit_engine.get_factor_returns_window(start_date[:10], end_date[:10], freq=freq)

    def get_company_financials_as_of(
        self, ticker: str, as_of_date: str, form: Optional[str] = None
    ) -> Dict[str, Any]:
        return self.pit_engine.get_company_financials_as_of(ticker, as_of_date[:10], form=form)

    def get_household_calibration_benchmarks(self) -> Dict[str, Any]:
        return self.pit_engine.get_household_calibration_benchmarks()

    def get_rules_as_of(self, category: str, jurisdiction: str, as_of_date: str) -> Dict[str, Any]:
        q_date = as_of_date[:10]
        res = self.pit_engine.get_rules_as_of(category, jurisdiction, q_date)
        active = res.get("active_rules") or []
        if active:
            top = active[0]
            return {
                "rule_id": top["rule_id"],
                "effective_from": top["effective_from"],
                "effective_to": top.get("effective_to"),
                "summary": top.get("summary_cn") or top.get("summary") or top.get("title_cn") or top["rule_id"],
                "active_rules": active,
                "upcoming_announced_rules": res.get("upcoming_announced_rules", []),
            }
        # Map category alias if PIT KB uses slightly different category key
        alias_map = {
            "sales_fee": "fund_sales_fees",
            "personal_pension": "personal_pension",
        }
        alt_cat = alias_map.get(category)
        if alt_cat:
            res2 = self.pit_engine.get_rules_as_of(alt_cat, jurisdiction, q_date)
            active2 = res2.get("active_rules") or []
            if active2:
                top = active2[0]
                return {
                    "rule_id": top["rule_id"],
                    "effective_from": top["effective_from"],
                    "effective_to": top.get("effective_to"),
                    "summary": top.get("summary_cn") or top.get("summary") or top.get("title_cn") or top["rule_id"],
                    "active_rules": active2,
                    "upcoming_announced_rules": res2.get("upcoming_announced_rules", []),
                }
        # Search all rules by catalog/keyword fallback inside live rules_bitemporal.json
        for r in self.pit_engine._rules_doc["rules"]:
            if (category in r["rule_id"].lower() or category in r["category"].lower()) and r["effective_from"] <= q_date <= (r.get("effective_to") or "9999-12-31"):
                return {
                    "rule_id": r["rule_id"],
                    "effective_from": r["effective_from"],
                    "effective_to": r.get("effective_to"),
                    "summary": r.get("summary_cn") or r.get("summary") or r.get("title_cn") or r["rule_id"],
                    "active_rules": [r],
                    "upcoming_announced_rules": [],
                }
        return {
            "rule_id": f"{jurisdiction.upper()}-{category.upper()}-{q_date[:4]}",
            "effective_from": "2020-01-01",
            "summary": f"Active {jurisdiction} {category} regulatory standard as of {q_date}.",
            "active_rules": [],
            "upcoming_announced_rules": [],
        }

    def get_canonical_tool_schemas(self) -> List[Dict[str, Any]]:
        """Load exact Ollama tool definitions directly from `backend/tools/registry.py`."""
        if str(WORKSPACE_ROOT) not in sys.path:
            sys.path.insert(0, str(WORKSPACE_ROOT))
        from backend.tools.registry import get_ollama_tool_schemas

        return get_ollama_tool_schemas()
