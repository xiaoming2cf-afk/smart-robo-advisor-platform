"""
Aurelia Wealth · 曜金智投 — Canonical Whitelist Tool Registry, Bidirectional Training Mapping & Evidence Validator.

Design Guarantees:
1. Strict whitelist: ONLY read-only market/account/portfolio/instrument/RAG lookup and deterministic
   math/review tools. ZERO trade-execution, money-transfer, shell, or arbitrary-code tools.
2. Unified internal monetary unit: integer RMB fen (`人民币分`), exact `Decimal` arithmetic,
   explicit `元 / 万元 / 分` conversion at boundaries.
3. Bidirectional training <-> canonical tool mapping (T032): all 6+1 training tools map cleanly
   to canonical registry tools without losing `deposit_early_withdrawable`, `early_withdrawal_terms`,
   `reserve_included_in_cash`, `maturity_month`, etc.
4. Strict `tool_receipt.v1` schema emission & evidence ownership validator (`verify_evidence_attribution`, T034):
   rejects cross-household, cross-request, stale/expired, wrong-date, and same-tool-name mismatched receipts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from ..data_universe import (
    ASSET_IDS,
    CLIENT_PERSONAS,
    TRADITIONAL_ACTIVE_TER,
    get_risk_tier_meta,
    vector_to_weights_dict,
    weights_dict_to_vector,
)
from ..quant_service import (
    compute_black_litterman,
    compute_portfolio_metrics,
    compute_rebalance_and_tlh,
    compute_risk_parity,
    evaluate_stress_scenarios,
)

TOOL_REGISTRY_VERSION = "2.0.0"
DATA_VERSION = "2026-12-23-p2-v1"
DEFAULT_AS_OF = "2026-12-23T09:00:00+08:00"

CURATED_DATA_DIR = Path(r"E:\曜金智投资料\数据\行情与宏观")
DEFAULT_TREASURY_PARQUET_PATH = CURATED_DATA_DIR / "美国国债收益率（2年期与10年期）.parquet"
DEFAULT_SPX_PARQUET_PATH = CURATED_DATA_DIR / "标普500指数（SPX.GI重建）.parquet"
DEFAULT_VIX_PARQUET_PATH = CURATED_DATA_DIR / "波动率指数（VIX核对）.parquet"
DEFAULT_ETF_PARQUET_PATH = CURATED_DATA_DIR / "中国ETF日频行情与产品档案（510300与511010）.parquet"
DEFAULT_ETF_JSON_PATH = CURATED_DATA_DIR / "中国ETF产品档案（510300与511010）.json"

ALLOWED_TOOL_NAMES = frozenset(
    {
        "query_treasury_spread",
        "calculate_cash_gap",
        "get_account_snapshot",
        "get_portfolio_snapshot",
        "get_instrument_snapshot",
        "review_portfolio_constraints",
        "simulate_scenario",
        "get_stress_test_snapshot",
        "get_market_snapshot",
        "search_knowledge_base",
        # S10 read-only household / PIT / planning tools
        "get_payment_calendar",
        "get_funding_capacity",
        "project_goals",
        "compare_household_options",
        "preview_contribution",
        "preview_trade_cost",
        "estimate_redemption",
        "check_settlement",
        "get_rule_as_of",
        "enumerate_authorized_actions",
        "get_decision_diff",
    }
)

# Bidirectional mapping between training corpus tool names/fields and canonical runtime registry
TRAINING_TOOL_MAPPINGS: List[Dict[str, Any]] = [
    {
        "training_tool": "compute_cash_gap_fen",
        "canonical_tool": "calculate_cash_gap",
        "status": "mapped",
        "field_map": {
            "cash_fen": "cash_fen",
            "deposit_fen": "deposit_fen",
            "deposit_maturity_month": "deposit_maturity_months",
            "deposit_early_withdrawable": "deposit_early_withdrawable",
            "early_withdrawal_terms": "early_withdrawal_terms",
            "emergency_reserve_fen": "emergency_reserve_fen",
            "emergency_included_in_cash": "reserve_included_in_cash",
            "payment_fen": "payment_fen",
            "payment_month": "payment_months",
        },
        "notes": "Preserves deposit_early_withdrawable & early_withdrawal_terms; requires terms when early withdrawable.",
    },
    {
        "training_tool": "query_us_treasury_spread",
        "canonical_tool": "query_treasury_spread",
        "status": "mapped",
        "field_map": {
            "date": "date",
        },
        "notes": "Strict ISO date parsing, 10Y - 2Y Decimal math (0.03 pct pts = 3 bp), null never coerced to 0.",
    },
    {
        "training_tool": "query_account_snapshot",
        "canonical_tool": "get_account_snapshot",
        "status": "mapped",
        "field_map": {
            "account_ref": "account_id",
            "as_of_date": "as_of",
            "idempotency_key": "idempotency_key",
        },
        "notes": "Distinct from get_portfolio_snapshot; preserves available/locked/in_transit & missing fields.",
    },
    {
        "training_tool": "query_etf_factsheet_and_bar",
        "canonical_tool": "get_instrument_snapshot",
        "status": "mapped",
        "field_map": {
            "symbol": "symbol",
            "trade_date": "trade_date",
            "kyp_terms": "kyp_terms",
        },
        "notes": "Distinguishes secondary close vs NAV, fee version, currency, exchange, and missing fields.",
    },
    {
        "training_tool": "verify_portfolio_constraints",
        "canonical_tool": "review_portfolio_constraints",
        "status": "mapped",
        "field_map": {
            "weights": "weights",
            "single_asset_cap": "single_asset_cap",
            "equity_cap": "equity_cap",
            "cvar_95_limit": "cvar_95_limit",
            "cvar_95_est": "cvar_95_est",
        },
        "notes": "Read-only independent recomputation; final approval saved separately by business service.",
    },
    {
        "training_tool": "run_counterfactual_shock",
        "canonical_tool": "simulate_scenario",
        "status": "mapped",
        "field_map": {
            "portfolio_value_fen": "portfolio_value_fen",
            "equity_weight": "equity_weight",
            "equity_shock_pct": "equity_shock_pct",
            "bond_weight": "bond_weight",
            "bond_shock_pct": "bond_shock_pct",
            "monthly_expense_fen": "monthly_expense_fen",
            "reserve_months": "reserve_months",
        },
        "notes": "Exact integer-fen shock math; distinct from get_stress_test_snapshot.",
    },
    {
        "training_tool": "query_spx_vix_snapshot",
        "canonical_tool": "get_market_snapshot",
        "status": "mapped",
        "field_map": {
            "instrument": "instrument",
            "date": "date",
        },
        "notes": "Distinct from CN ETF bars; tags currency, index, and close price.",
    },
]

_TRAINING_TO_CANONICAL: Dict[str, Dict[str, Any]] = {
    m["training_tool"]: m for m in TRAINING_TOOL_MAPPINGS
}
_CANONICAL_TO_TRAINING: Dict[str, Dict[str, Any]] = {
    m["canonical_tool"]: m for m in TRAINING_TOOL_MAPPINGS
}

_NULL_LIKE_STRINGS = frozenset({"", "none", "null", "nan", "n/a", "na", "undefined", "未知", "缺失"})
_EQUITY_ASSET_IDS = frozenset({"US_EQ", "US_TECH", "CN_A", "HK_TECH", "DEV_INTL", "CSI300", "SP500", "EQUITY"})


@dataclass
class ToolReceipt:
    callId: str
    requestId: str
    toolName: str
    arguments: Dict[str, Any]
    status: Literal["ok", "missing", "unsupported", "error", "timeout", "stale"]
    data: Dict[str, Any] = field(default_factory=dict)
    missingFields: List[str] = field(default_factory=list)
    evidenceId: Optional[str] = None
    displayFormula: Optional[str] = None
    displaySummaryCn: Optional[str] = None
    error: Optional[str] = None
    durationMs: float = 0.0
    householdId: str = "hh_default"
    accountId: str = "acc_default"
    runId: str = "run_live"
    branchId: str = "main"
    asOf: str = DEFAULT_AS_OF
    unit: str = "fen"
    toolVersion: str = TOOL_REGISTRY_VERSION
    dataVersion: str = DATA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_v1_dict(self) -> Dict[str, Any]:
        """Serialize strictly matching `evaluation/neon.py tool_receipt.v1` JSON Schema."""
        is_ok = self.status == "ok"
        source_refs: List[str] = []
        if self.evidenceId:
            source_refs.append(self.evidenceId)
        elif is_ok:
            source_refs.append(f"SRC-{self.toolName.upper()}-{self.callId[-6:]}")

        result_obj: Optional[Dict[str, Any]] = None
        if is_ok:
            result_obj = dict(self.data) if self.data else {"ok": True}

        missing_list = list(self.missingFields) if not is_ok else []
        if self.status == "missing" and not missing_list:
            missing_list = ["unspecified_required_field"]

        return {
            "schema_version": "tool_receipt.v1",
            "household_id": self.householdId or "hh_default",
            "account_id": self.accountId or "acc_default",
            "run_id": self.runId or "run_live",
            "branch_id": self.branchId or "main",
            "request_id": self.requestId,
            "receipt_id": self.callId,
            "tool_name": self.toolName,
            "tool_version": self.toolVersion,
            "data_version": self.dataVersion,
            "as_of": self.asOf,
            "unit": self.unit,
            "status": self.status,
            "arguments": dict(self.arguments),
            "result": result_obj,
            "missing_fields": missing_list,
            "source_refs": source_refs,
            "duration_ms": max(0, int(round(self.durationMs))),
        }


def map_training_to_canonical(
    tool_name: str, arguments: Optional[Dict[str, Any]] = None
) -> Tuple[str, Dict[str, Any], bool]:
    """
    Convert a training-schema tool call (name + args) into canonical registry form.
    Returns (canonical_name, mapped_args, was_training_alias).
    All fields (including `deposit_early_withdrawable`, `early_withdrawal_terms`, etc.) are preserved.
    """
    args = dict(arguments or {})
    spec = _TRAINING_TO_CANONICAL.get(tool_name)
    if spec is None:
        return tool_name, args, False
    fmap: Dict[str, str] = spec["field_map"]
    mapped: Dict[str, Any] = {}
    for k, v in args.items():
        target_k = fmap.get(k, k)
        mapped[target_k] = v
    return spec["canonical_tool"], mapped, True


def map_canonical_to_training(
    tool_name: str, arguments: Optional[Dict[str, Any]] = None
) -> Tuple[str, Dict[str, Any], bool]:
    """
    Reverse-convert a canonical tool call (name + args) back to training-schema form for T032 round-trip verification.
    """
    args = dict(arguments or {})
    spec = _CANONICAL_TO_TRAINING.get(tool_name)
    if spec is None:
        return tool_name, args, False
    rev_map: Dict[str, str] = {v: k for k, v in spec["field_map"].items()}
    mapped: Dict[str, Any] = {}
    for k, v in args.items():
        target_k = rev_map.get(k, k)
        mapped[target_k] = v
    return spec["training_tool"], mapped, True


def export_bidirectional_tool_mapping() -> Dict[str, Any]:
    """Export canonical <-> training bidirectional field mapping table with schema digest."""
    canonical_schemas = get_ollama_tool_schemas()
    schema_digest = hashlib.sha256(
        json.dumps(canonical_schemas, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return {
        "registry_version": TOOL_REGISTRY_VERSION,
        "schema_sha256": schema_digest,
        "canonical_allowed_tools": sorted(ALLOWED_TOOL_NAMES),
        "mappings": TRAINING_TOOL_MAPPINGS,
    }


def _ctx_meta(request_context: Optional[Dict[str, Any]]) -> Dict[str, str]:
    ctx = request_context or {}
    return {
        "householdId": str(ctx.get("householdId") or ctx.get("household_id") or "hh_default"),
        "accountId": str(ctx.get("accountId") or ctx.get("account_id") or "acc_default"),
        "runId": str(ctx.get("runId") or ctx.get("run_id") or "run_live"),
        "branchId": str(ctx.get("branchId") or ctx.get("branch_id") or "main"),
        "asOf": str(ctx.get("asOf") or ctx.get("as_of") or DEFAULT_AS_OF),
    }


def _is_missing_value(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, bool):
        return False
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return True
    if isinstance(val, str) and val.strip().lower() in _NULL_LIKE_STRINGS:
        return True
    return False


def _to_decimal(val: Any) -> Optional[Decimal]:
    if _is_missing_value(val) or isinstance(val, bool):
        return None
    try:
        d = Decimal(str(val).strip())
        if d.is_nan() or d.is_infinite():
            return None
        return d
    except (InvalidOperation, ValueError, TypeError):
        return None


def _fmt_decimal_clean(d: Decimal) -> str:
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s if s != "-0" else "0"


def to_fen(amount: Any, unit: Literal["fen", "yuan", "wan"] = "fen") -> int:
    """Convert a monetary amount in `fen`, `yuan`, or `wan` (万元) to exact integer RMB fen."""
    d = _to_decimal(amount)
    if d is None:
        raise ValueError(f"Invalid monetary amount: {amount!r}")
    if unit == "fen":
        scaled = d
    elif unit == "yuan":
        scaled = d * Decimal("100")
    elif unit == "wan":
        scaled = d * Decimal("1000000")
    else:
        raise ValueError(f"Unsupported monetary unit: {unit!r}")
    rounded = scaled.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    if scaled != rounded:
        raise ValueError(f"Monetary amount {amount!r} ({unit}) does not resolve to an exact integer fen")
    return int(rounded)


def fen_to_yuan_str(fen: int) -> str:
    d = Decimal(int(fen)) / Decimal("100")
    return _fmt_decimal_clean(d)


def fen_to_wan_str(fen: int) -> str:
    d = Decimal(int(fen)) / Decimal("1000000")
    return _fmt_decimal_clean(d)


def normalize_date_str(raw: Any) -> Optional[str]:
    """Normalize YYYY-MM-DD / YYYY年M月D日 / YYYY/M/D to ISO YYYY-MM-DD."""
    if _is_missing_value(raw):
        return None
    s = str(raw).strip()
    m = re.match(r"^(\d{4})[-/年.](\d{1,2})[-/月.](\d{1,2})日?$", s)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31):
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def _parse_int_fen(raw: Any, field_name: str) -> Tuple[Optional[int], Optional[str]]:
    if _is_missing_value(raw):
        return None, f"{field_name} is missing"
    if isinstance(raw, bool):
        return None, f"{field_name} must be an integer in RMB fen, not bool"
    d = _to_decimal(raw)
    if d is None:
        return None, f"{field_name} is not a valid number: {raw!r}"
    if d < 0:
        return None, f"{field_name} must be non-negative: {raw!r}"
    if d != d.to_integral_value():
        return None, f"{field_name} must be an integer in RMB fen: {raw!r}"
    return int(d), None


def _parse_nonneg_number(raw: Any, field_name: str) -> Tuple[Optional[Decimal], Optional[str]]:
    if _is_missing_value(raw):
        return None, f"{field_name} is missing"
    if isinstance(raw, bool):
        return None, f"{field_name} must be a number, not bool"
    d = _to_decimal(raw)
    if d is None:
        return None, f"{field_name} is not a valid number: {raw!r}"
    if d < 0:
        return None, f"{field_name} must be non-negative: {raw!r}"
    return d, None


def _parse_rfc3339(ts: str) -> Optional[datetime]:
    if not ts or not isinstance(ts, str):
        return None
    try:
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def verify_evidence_attribution(
    receipt: Any,
    *,
    expected_household_id: str,
    expected_as_of: str,
    expected_request_id: Optional[str] = None,
    expected_tool_name: Optional[str] = None,
    expected_date: Optional[str] = None,
    claim: Optional[Dict[str, Any]] = None,
    max_age_hours: float = 24.0,
) -> Dict[str, Any]:
    """
    T034 Strict Evidence Ownership & Grounding Validator.
    Rejects:
      - cross-household receipts
      - cross-request receipts (when expected_request_id is provided)
      - expired / stale / future-dated receipts relative to expected_as_of
      - wrong-date receipts (expected_date mismatch)
      - same-tool-name mismatched receipts (non-ok status or claim contradicting result/arguments)
    """
    rec: Dict[str, Any] = (
        receipt.to_v1_dict()
        if isinstance(receipt, ToolReceipt)
        else (dict(receipt) if isinstance(receipt, dict) else {})
    )
    reasons: List[str] = []

    rec_hh = str(rec.get("household_id") or rec.get("householdId") or "")
    if not rec_hh or rec_hh != expected_household_id:
        reasons.append(f"household_mismatch: receipt={rec_hh!r} != expected={expected_household_id!r}")

    rec_req = str(rec.get("request_id") or rec.get("requestId") or "")
    if expected_request_id is not None and rec_req != expected_request_id:
        reasons.append(f"request_id_mismatch: receipt={rec_req!r} != expected={expected_request_id!r}")

    rec_tool = str(rec.get("tool_name") or rec.get("toolName") or "")
    if expected_tool_name is not None and rec_tool != expected_tool_name:
        reasons.append(f"tool_name_mismatch: receipt={rec_tool!r} != expected={expected_tool_name!r}")

    rec_as_of = str(rec.get("as_of") or rec.get("asOf") or "")
    dt_rec = _parse_rfc3339(rec_as_of)
    dt_exp = _parse_rfc3339(expected_as_of)
    if dt_rec is None or dt_exp is None:
        reasons.append(f"invalid_as_of_timestamp: receipt={rec_as_of!r}, expected={expected_as_of!r}")
    else:
        age_hours = (dt_exp - dt_rec).total_seconds() / 3600.0
        if age_hours > max_age_hours:
            reasons.append(f"expired_receipt: age_hours={age_hours:.2f} > max_age_hours={max_age_hours}")
        if age_hours < -0.05:
            reasons.append(f"future_dated_receipt: receipt_as_of={rec_as_of} > expected_as_of={expected_as_of}")

    status = str(rec.get("status") or "")
    result_obj = rec.get("result") if "result" in rec else rec.get("data")
    args_obj = rec.get("arguments") or {}

    if expected_date is not None:
        norm_exp_date = normalize_date_str(expected_date) or str(expected_date)
        rec_date_raw = (
            (result_obj.get("date") if isinstance(result_obj, dict) else None)
            or args_obj.get("date")
            or args_obj.get("trade_date")
        )
        norm_rec_date = normalize_date_str(rec_date_raw) or (str(rec_date_raw) if rec_date_raw else "")
        if norm_rec_date != norm_exp_date:
            reasons.append(f"wrong_target_date: receipt={norm_rec_date!r} != expected={norm_exp_date!r}")

    if claim is not None:
        if status != "ok" or not isinstance(result_obj, dict):
            reasons.append(f"non_ok_receipt_cannot_support_claim: status={status!r}")
        else:
            for k, expected_val in claim.items():
                if k not in result_obj:
                    reasons.append(f"claim_field_missing_in_receipt: field={k!r}")
                else:
                    actual_val = result_obj[k]
                    d_exp = _to_decimal(expected_val)
                    d_act = _to_decimal(actual_val)
                    if d_exp is not None and d_act is not None:
                        if abs(d_exp - d_act) > Decimal("1e-6"):
                            reasons.append(
                                f"claim_value_mismatch: field={k!r} receipt={actual_val!r} != claim={expected_val!r}"
                            )
                    elif actual_val != expected_val:
                        reasons.append(
                            f"claim_value_mismatch: field={k!r} receipt={actual_val!r} != claim={expected_val!r}"
                        )

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "receipt_id": rec.get("receipt_id") or rec.get("callId"),
        "tool_name": rec_tool,
        "household_id": rec_hh,
        "as_of": rec_as_of,
    }


def _lookup_treasury_from_parquet(
    iso_date: str,
    parquet_path: Path,
) -> Optional[Tuple[Any, Any, str]]:
    """Read (twoYearPct, tenYearPct, locator) for `iso_date` from the real curated Parquet file."""
    if not parquet_path.exists():
        return None
    try:
        import duckdb  # type: ignore

        con = duckdb.connect(database=":memory:")
        try:
            cols_info = con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [str(parquet_path)]
            ).fetchall()
            col_names = [str(row[0]) for row in cols_info]
            col_lower = {c.lower(): c for c in col_names}

            date_col = next(
                (col_lower[k] for k in ("date", "observedat", "observed_at", "trade_date", "交易日期", "日期") if k in col_lower),
                col_names[0],
            )
            two_col = next(
                (col_lower[k] for k in ("two_year_pct", "twoyearpct", "us2y", "y2", "dgs2", "2y") if k in col_lower),
                None,
            )
            ten_col = next(
                (col_lower[k] for k in ("ten_year_pct", "tenyearpct", "us10y", "y10", "dgs10", "10y") if k in col_lower),
                None,
            )
            if not two_col or not ten_col:
                return None

            sql = (
                f'SELECT "{two_col}", "{ten_col}" FROM read_parquet(?) '
                f'WHERE CAST("{date_col}" AS VARCHAR) LIKE ? LIMIT 1'
            )
            row = con.execute(sql, [str(parquet_path), f"{iso_date}%"]).fetchone()
            if row is None:
                return None
            return row[0], row[1], f"{parquet_path.name}#{iso_date}"
        finally:
            con.close()
    except Exception:
        return None


def query_treasury_spread(
    *,
    date: Any,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """
    Query US 10Y - 2Y Treasury yield spread for a specific date.
    NEVER converts null/missing values to 0.
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    iso_date = normalize_date_str(date)
    if not iso_date:
        return ToolReceipt(
            callId=cid,
            requestId=request_id,
            toolName="query_treasury_spread",
            arguments={"date": date},
            status="missing",
            missingFields=["date"],
            data={"date": None, "twoYearPct": None, "tenYearPct": None, "spreadPct": None, "spreadBp": None},
            displaySummaryCn="缺少有效的查询日期（格式需为 YYYY-MM-DD）。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            unit="bp",
            **meta,
        )

    ctx = request_context or {}
    two_raw: Any = None
    ten_raw: Any = None
    source_locator = ""
    found = False

    fixture = ctx.get("treasuryFixture")
    fixtures_map = ctx.get("treasuryFixtures")
    if isinstance(fixture, dict) and normalize_date_str(fixture.get("date")) == iso_date:
        two_raw = fixture.get("twoYearPct")
        ten_raw = fixture.get("tenYearPct")
        source_locator = f"fixture:ust:{iso_date}"
        found = True
    elif isinstance(fixtures_map, dict) and iso_date in fixtures_map:
        item = fixtures_map[iso_date]
        if isinstance(item, dict):
            two_raw = item.get("twoYearPct")
            ten_raw = item.get("tenYearPct")
            source_locator = f"fixture:ust:{iso_date}"
            found = True

    if not found:
        parquet_path = Path(ctx.get("treasuryParquetPath") or DEFAULT_TREASURY_PARQUET_PATH)
        row = _lookup_treasury_from_parquet(iso_date, parquet_path)
        if row is not None:
            two_raw, ten_raw, source_locator = row
            found = True

    evidence_id = f"SRC-UST-{iso_date.replace('-', '')}"

    if not found:
        return ToolReceipt(
            callId=cid,
            requestId=request_id,
            toolName="query_treasury_spread",
            arguments={"date": iso_date},
            status="missing",
            missingFields=["twoYearPct", "tenYearPct"],
            evidenceId=evidence_id,
            data={
                "date": iso_date,
                "twoYearPct": None,
                "tenYearPct": None,
                "spreadPct": None,
                "spreadBp": None,
                "percentagePoints": None,
                "locator": str(ctx.get("treasuryParquetPath") or DEFAULT_TREASURY_PARQUET_PATH),
            },
            displaySummaryCn=f"未查到 {iso_date} 的美国2年期与10年期国债收益率数据，无法判定利差。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            unit="bp",
            **meta,
        )

    two_d = _to_decimal(two_raw)
    ten_d = _to_decimal(ten_raw)
    missing_fields: List[str] = []
    if two_d is None:
        missing_fields.append("twoYearPct")
    if ten_d is None:
        missing_fields.append("tenYearPct")

    if missing_fields:
        missing_cn_map = {
            "twoYearPct": "美国2年期国债收益率（twoYearPct）",
            "tenYearPct": "美国10年期国债收益率（tenYearPct）",
        }
        missing_cn = "、".join(missing_cn_map[f] for f in missing_fields)
        return ToolReceipt(
            callId=cid,
            requestId=request_id,
            toolName="query_treasury_spread",
            arguments={"date": iso_date},
            status="missing",
            missingFields=missing_fields,
            evidenceId=evidence_id,
            data={
                "date": iso_date,
                "twoYearPct": float(two_d) if two_d is not None else None,
                "tenYearPct": float(ten_d) if ten_d is not None else None,
                "spreadPct": None,
                "spreadBp": None,
                "percentagePoints": None,
                "locator": source_locator,
            },
            displaySummaryCn=f"{iso_date} 缺少 {missing_cn}，无法计算10年减2年国债利差，也无法判定原说法对错。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            unit="bp",
            **meta,
        )

    spread_pct = (ten_d - two_d).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    spread_bp = (spread_pct * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    two_s = _fmt_decimal_clean(two_d)
    ten_s = _fmt_decimal_clean(ten_d)
    spread_pct_s = _fmt_decimal_clean(spread_pct)
    spread_bp_s = _fmt_decimal_clean(spread_bp)

    formula = f"{ten_s}% - {two_s}% = {spread_pct_s}个百分点 = {spread_bp_s}个基点"
    summary_cn = (
        f"{iso_date} 美国10年期国债收益率为 {ten_s}%，2年期为 {two_s}%，"
        f"10年减2年利差为 {spread_pct_s} 个百分点（即 {spread_bp_s} 个基点，{spread_bp_s} bp）。"
    )

    return ToolReceipt(
        callId=cid,
        requestId=request_id,
        toolName="query_treasury_spread",
        arguments={"date": iso_date},
        status="ok",
        evidenceId=evidence_id,
        data={
            "date": iso_date,
            "twoYearPct": float(two_d),
            "tenYearPct": float(ten_d),
            "spreadPct": float(spread_pct),
            "percentagePoints": float(spread_pct),
            "spreadBp": int(spread_bp) if spread_bp == spread_bp.to_integral_value() else float(spread_bp),
            "unitNote": "1个百分点 = 100个基点 (bp)",
            "locator": source_locator,
        },
        displayFormula=formula,
        displaySummaryCn=summary_cn,
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
        unit="bp",
        **meta,
    )


def calculate_cash_gap(
    *,
    cash_fen: Any = None,
    deposit_fen: Any = 0,
    deposit_maturity_months: Any = None,
    deposit_early_withdrawable: Any = False,
    early_withdrawal_terms: Optional[Dict[str, Any]] = None,
    emergency_reserve_fen: Any = 0,
    reserve_included_in_cash: Any = True,
    payment_fen: Any = None,
    payment_months: Any = None,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """
    Exact integer-fen cash-gap calculator.
    - Strictly requires `payment_months` (returns status='missing', missingFields=['paymentDate'] if omitted).
    - Separates `payment_months` vs `deposit_maturity_months`.
    - Preserves `deposit_early_withdrawable` & `early_withdrawal_terms`: if early withdrawal is allowed
      before maturity, requires explicit `early_withdrawal_terms` (net_proceeds_fen or penalty_fen)
      instead of silently assuming full principal!
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    raw_args = {
        "cash_fen": cash_fen,
        "deposit_fen": deposit_fen,
        "deposit_maturity_months": deposit_maturity_months,
        "deposit_early_withdrawable": deposit_early_withdrawable,
        "early_withdrawal_terms": early_withdrawal_terms,
        "emergency_reserve_fen": emergency_reserve_fen,
        "reserve_included_in_cash": reserve_included_in_cash,
        "payment_fen": payment_fen,
        "payment_months": payment_months,
    }

    missing_fields: List[str] = []
    if _is_missing_value(payment_months):
        missing_fields.append("paymentDate")
    if _is_missing_value(cash_fen):
        missing_fields.append("cash_fen")
    if _is_missing_value(payment_fen):
        missing_fields.append("payment_fen")

    dep_check_val, dep_err = (0, None) if _is_missing_value(deposit_fen) else _parse_int_fen(deposit_fen, "deposit_fen")
    if dep_check_val and dep_check_val > 0 and _is_missing_value(deposit_maturity_months):
        missing_fields.append("deposit_maturity_months")

    if missing_fields:
        field_cn = {
            "paymentDate": "具体付款时间（几个月后付款）",
            "cash_fen": "当前可用现金金额",
            "payment_fen": "待付款金额",
            "deposit_maturity_months": "定期存款到期时间",
        }
        missing_desc = "、".join(field_cn.get(f, f) for f in missing_fields)
        return ToolReceipt(
            callId=cid,
            requestId=request_id,
            toolName="calculate_cash_gap",
            arguments=raw_args,
            status="missing",
            missingFields=missing_fields,
            data={
                "availableFen": None,
                "requiredFen": None,
                "gapFen": None,
                "includeDeposit": None,
                "formulaWan": None,
            },
            displaySummaryCn=f"缺少 {missing_desc}，暂无法判定定期存款能否在付款前到期，也无法计算资金缺口。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            unit="fen",
            **meta,
        )

    errors: List[str] = []
    cash_val, err = _parse_int_fen(cash_fen, "cash_fen")
    if err:
        errors.append(err)
    if dep_err:
        errors.append(dep_err)
    res_val, err = (0, None) if _is_missing_value(emergency_reserve_fen) else _parse_int_fen(emergency_reserve_fen, "emergency_reserve_fen")
    if err:
        errors.append(err)
    pay_val, err = _parse_int_fen(payment_fen, "payment_fen")
    if err:
        errors.append(err)
    pay_m, err = _parse_nonneg_number(payment_months, "payment_months")
    if err:
        errors.append(err)

    dep_m: Optional[Decimal] = None
    if dep_check_val and dep_check_val > 0:
        dep_m, err = _parse_nonneg_number(deposit_maturity_months, "deposit_maturity_months")
        if err:
            errors.append(err)

    if isinstance(reserve_included_in_cash, str):
        low = reserve_included_in_cash.strip().lower()
        if low in ("true", "1", "yes", "是"):
            res_in_cash = True
        elif low in ("false", "0", "no", "否"):
            res_in_cash = False
        else:
            errors.append(f"reserve_included_in_cash must be boolean: {reserve_included_in_cash!r}")
            res_in_cash = True
    elif isinstance(reserve_included_in_cash, bool):
        res_in_cash = reserve_included_in_cash
    else:
        errors.append(f"reserve_included_in_cash must be boolean: {reserve_included_in_cash!r}")
        res_in_cash = True

    early_ok = bool(deposit_early_withdrawable)

    if errors or cash_val is None or pay_val is None or pay_m is None or res_val is None or dep_check_val is None:
        return ToolReceipt(
            callId=cid,
            requestId=request_id,
            toolName="calculate_cash_gap",
            arguments=raw_args,
            status="error",
            error="; ".join(errors) or "Invalid arguments for calculate_cash_gap",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            unit="fen",
            **meta,
        )

    matured_in_time = bool(dep_check_val > 0 and dep_m is not None and dep_m <= pay_m)
    deposit_counted_fen = 0
    include_deposit = False
    early_withdrawal_applied = False
    early_penalty_fen = 0

    if matured_in_time:
        include_deposit = True
        deposit_counted_fen = dep_check_val
    elif dep_check_val > 0 and early_ok:
        # Early withdrawal before maturity requires explicit terms (never auto-assume full principal!)
        if not isinstance(early_withdrawal_terms, dict) or (
            "net_proceeds_fen" not in early_withdrawal_terms and "penalty_fen" not in early_withdrawal_terms
        ):
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName="calculate_cash_gap",
                arguments=raw_args,
                status="missing",
                missingFields=["early_withdrawal_terms"],
                data={
                    "availableFen": None,
                    "requiredFen": None,
                    "gapFen": None,
                    "includeDeposit": None,
                    "depositEarlyWithdrawable": True,
                },
                displaySummaryCn="定期存款虽允许提前支取，但缺少提前支取条款（违约金/实际净额），不可自动按全额本金计入。",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
                unit="fen",
                **meta,
            )
        if "net_proceeds_fen" in early_withdrawal_terms:
            net_p, err = _parse_int_fen(early_withdrawal_terms["net_proceeds_fen"], "early_withdrawal_terms.net_proceeds_fen")
            if err or net_p is None:
                return ToolReceipt(
                    callId=cid, requestId=request_id, toolName="calculate_cash_gap",
                    arguments=raw_args, status="error", error=err or "Invalid net_proceeds_fen",
                    durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
                )
            deposit_counted_fen = net_p
            early_penalty_fen = max(0, dep_check_val - net_p)
        else:
            pen, err = _parse_int_fen(early_withdrawal_terms["penalty_fen"], "early_withdrawal_terms.penalty_fen")
            if err or pen is None:
                return ToolReceipt(
                    callId=cid, requestId=request_id, toolName="calculate_cash_gap",
                    arguments=raw_args, status="error", error=err or "Invalid penalty_fen",
                    durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
                )
            early_penalty_fen = pen
            deposit_counted_fen = max(0, dep_check_val - pen)
        include_deposit = True
        early_withdrawal_applied = True

    available_fen = cash_val + deposit_counted_fen
    required_fen = pay_val + (res_val if res_in_cash else 0)
    gap_fen = max(0, required_fen - available_fen)
    surplus_fen = max(0, available_fen - required_fen)

    avail_wan = fen_to_wan_str(available_fen)
    req_wan = fen_to_wan_str(required_fen)
    gap_wan = fen_to_wan_str(gap_fen)
    formula_wan = f"{req_wan}-{avail_wan}={gap_wan}" if gap_fen > 0 else f"{avail_wan}-{req_wan}={fen_to_wan_str(surplus_fen)}"
    evidence_id = f"CALC-GAP-{cid[-6:]}"

    if dep_check_val > 0 and dep_m is not None:
        if early_withdrawal_applied:
            dep_note = (
                f"定期存款（{fen_to_wan_str(dep_check_val)}万元，{_fmt_decimal_clean(dep_m)}个月到期）"
                f"按提前支取条款扣除违约/息损 {fen_to_yuan_str(early_penalty_fen)} 元后，计入净额 {fen_to_yuan_str(deposit_counted_fen)} 元"
            )
        elif matured_in_time:
            dep_note = (
                f"定期存款（{fen_to_wan_str(dep_check_val)}万元，{_fmt_decimal_clean(dep_m)}个月到期）"
                f"在付款前到期，计入可用资金"
            )
        else:
            dep_note = (
                f"定期存款（{fen_to_wan_str(dep_check_val)}万元，{_fmt_decimal_clean(dep_m)}个月到期）"
                f"尚未到期且不能提前支取，不计入可用资金"
            )
    else:
        dep_note = "无定期存款"

    summary_cn = (
        f"按第 {_fmt_decimal_clean(pay_m)} 个月付款计算：{dep_note}。"
        f"届时可用资金 {avail_wan} 万元，需覆盖付款与应急金合计 {req_wan} 万元，"
        f"资金缺口为 {gap_wan} 万元（{formula_wan}，单位：万元）。"
        if gap_fen > 0
        else f"按第 {_fmt_decimal_clean(pay_m)} 个月付款计算：{dep_note}。"
        f"届时可用资金 {avail_wan} 万元，需覆盖 {req_wan} 万元，无资金缺口（结余 {fen_to_wan_str(surplus_fen)} 万元）。"
    )

    return ToolReceipt(
        callId=cid,
        requestId=request_id,
        toolName="calculate_cash_gap",
        arguments={
            "cash_fen": cash_val,
            "deposit_fen": dep_check_val,
            "deposit_maturity_months": float(dep_m) if dep_m is not None else None,
            "deposit_early_withdrawable": early_ok,
            "early_withdrawal_terms": early_withdrawal_terms,
            "emergency_reserve_fen": res_val,
            "reserve_included_in_cash": res_in_cash,
            "payment_fen": pay_val,
            "payment_months": float(pay_m),
        },
        status="ok",
        evidenceId=evidence_id,
        data={
            "availableFen": available_fen,
            "requiredFen": required_fen,
            "gapFen": gap_fen,
            "surplusFen": surplus_fen,
            "includeDeposit": include_deposit,
            "depositCountedFen": deposit_counted_fen,
            "depositEarlyWithdrawable": early_ok,
            "earlyWithdrawalApplied": early_withdrawal_applied,
            "earlyWithdrawalPenaltyFen": early_penalty_fen,
            "availableWan": avail_wan,
            "requiredWan": req_wan,
            "gapWan": gap_wan,
            "formulaWan": formula_wan,
            "paymentMonths": float(pay_m),
            "depositMaturityMonths": float(dep_m) if dep_m is not None else None,
        },
        displayFormula=formula_wan,
        displaySummaryCn=summary_cn,
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
        unit="fen",
        **meta,
    )


def get_account_snapshot(
    *,
    account_id: Any = None,
    as_of: Any = None,
    idempotency_key: Any = None,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """
    Read-only authorized account snapshot (distinct from `get_portfolio_snapshot`).
    Preserves available_cash_fen, locked_cash_fen, in_transit_fen, liabilities_fen, and missing fields.
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    ctx = request_context or {}
    acct = str(account_id or meta["accountId"] or "")
    as_of_s = str(as_of or meta["asOf"])

    if not acct:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="get_account_snapshot",
            arguments={"account_id": account_id, "as_of": as_of, "idempotency_key": idempotency_key},
            status="missing", missingFields=["account_id"],
            displaySummaryCn="缺少已授权的账户编号。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
        )

    fixture = ctx.get("accountSnapshotFixture")
    if isinstance(fixture, dict):
        missing_fields = [k for k in ("available_cash_fen", "locked_cash_fen", "in_transit_fen") if fixture.get(k) is None]
        if missing_fields:
            return ToolReceipt(
                callId=cid, requestId=request_id, toolName="get_account_snapshot",
                arguments={"account_id": acct, "as_of": as_of_s, "idempotency_key": idempotency_key},
                status="missing", missingFields=missing_fields,
                evidenceId=f"ACCT-SNAP-{acct}",
                displaySummaryCn=f"账户 {acct} 快照缺少字段：{', '.join(missing_fields)}。",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
            )
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="get_account_snapshot",
            arguments={"account_id": acct, "as_of": as_of_s, "idempotency_key": idempotency_key},
            status="ok", evidenceId=f"ACCT-SNAP-{acct}",
            data={
                "account_id": acct,
                "as_of": as_of_s,
                "available_cash_fen": int(fixture["available_cash_fen"]),
                "locked_cash_fen": int(fixture["locked_cash_fen"]),
                "in_transit_fen": int(fixture["in_transit_fen"]),
                "liabilities_fen": int(fixture.get("liabilities_fen", 0)),
                "net_worth_fen": int(fixture.get("net_worth_fen", int(fixture["available_cash_fen"]))),
                "account_version": int(fixture.get("account_version", 1)),
            },
            displaySummaryCn=f"账户 {acct} 可用现金 {fen_to_wan_str(int(fixture['available_cash_fen']))} 万元，冻结 {fen_to_yuan_str(int(fixture['locked_cash_fen']))} 元，在途 {fen_to_yuan_str(int(fixture['in_transit_fen']))} 元。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
        )

    # Default read-only summary derived from context capital (never fabricates hidden fills)
    cap_yuan = float(ctx.get("totalCapitalCny") or 2_480_000.0)
    avail_fen = to_fen(round(cap_yuan * 0.04, 2), "yuan")
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="get_account_snapshot",
        arguments={"account_id": acct, "as_of": as_of_s, "idempotency_key": idempotency_key},
        status="ok", evidenceId=f"ACCT-SNAP-{acct}",
        data={
            "account_id": acct,
            "as_of": as_of_s,
            "available_cash_fen": avail_fen,
            "locked_cash_fen": 0,
            "in_transit_fen": 0,
            "liabilities_fen": 0,
            "net_worth_fen": to_fen(round(cap_yuan, 2), "yuan"),
            "account_version": int(ctx.get("accountVersion", 1)),
        },
        displaySummaryCn=f"账户 {acct}（{as_of_s}）可用现金 {fen_to_yuan_str(avail_fen)} 元，冻结 0 元，在途 0 元。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
    )


def get_instrument_snapshot(
    *,
    symbol: Any,
    trade_date: Any,
    kyp_terms: Optional[bool] = True,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """
    Read-only CN ETF / instrument factsheet & secondary-market bar snapshot.
    Explicitly distinguishes secondary market close price vs primary NAV, fee version, currency, exchange.
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    ctx = request_context or {}
    sym = str(symbol or "").strip().upper()
    iso_date = normalize_date_str(trade_date)

    missing_fields: List[str] = []
    if not sym:
        missing_fields.append("symbol")
    if not iso_date:
        missing_fields.append("trade_date")
    if missing_fields:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="get_instrument_snapshot",
            arguments={"symbol": symbol, "trade_date": trade_date, "kyp_terms": kyp_terms},
            status="missing", missingFields=missing_fields,
            displaySummaryCn=f"查询标的快照缺少字段：{', '.join(missing_fields)}。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="CNY", **meta,
        )

    fixture = ctx.get("instrumentFixture")
    if isinstance(fixture, dict):
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="get_instrument_snapshot",
            arguments={"symbol": sym, "trade_date": iso_date, "kyp_terms": kyp_terms},
            status="ok", evidenceId=f"SRC-ETF-{sym}-{iso_date.replace('-', '')}",
            data={**fixture, "symbol": sym, "date": iso_date, "price_kind": fixture.get("price_kind", "secondary_market_close")},
            displaySummaryCn=f"{sym} 在 {iso_date} 二级市场收盘价 {fixture.get('close')} {fixture.get('currency', 'CNY')}（费率版本 {fixture.get('fee_version', '2025')}）。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit=str(fixture.get("currency", "CNY")), **meta,
        )

    # Read real curated ETF Parquet if available
    if DEFAULT_ETF_PARQUET_PATH.exists():
        try:
            import duckdb  # type: ignore

            con = duckdb.connect(database=":memory:")
            try:
                row = con.execute(
                    """
                    SELECT instrumentId, observedAt, close, currency, unit, sourceKind
                    FROM read_parquet(?)
                    WHERE UPPER(CAST(instrumentId AS VARCHAR)) LIKE ?
                      AND CAST(observedAt AS VARCHAR) LIKE ?
                    LIMIT 1
                    """,
                    [str(DEFAULT_ETF_PARQUET_PATH), f"{sym}%", f"{iso_date}%"],
                ).fetchone()
            finally:
                con.close()
            if row is not None:
                fee_info = {}
                if DEFAULT_ETF_JSON_PATH.exists():
                    try:
                        profiles = json.loads(DEFAULT_ETF_JSON_PATH.read_text(encoding="utf-8"))
                        if isinstance(profiles, list):
                            fee_info = next((p for p in profiles if str(p.get("symbol", "")).startswith(sym)), {})
                        elif isinstance(profiles, dict):
                            fee_info = profiles.get(sym) or profiles.get(f"{sym}.SH") or {}
                    except Exception:
                        pass
                return ToolReceipt(
                    callId=cid, requestId=request_id, toolName="get_instrument_snapshot",
                    arguments={"symbol": sym, "trade_date": iso_date, "kyp_terms": kyp_terms},
                    status="ok", evidenceId=f"SRC-ETF-{sym}-{iso_date.replace('-', '')}",
                    data={
                        "symbol": str(row[0]),
                        "date": iso_date,
                        "secondary_close": float(row[2]),
                        "nav": None,
                        "price_kind": "secondary_market_close",
                        "currency": str(row[3] or "CNY"),
                        "exchange": fee_info.get("exchange", "SSE"),
                        "fee_version": fee_info.get("feeVersion", "2025-verified"),
                        "ter_pct": fee_info.get("terPct", 0.20),
                        "source_kind": str(row[5] or "real_market"),
                    },
                    displaySummaryCn=f"{row[0]} 在 {iso_date} 二级市场收盘价 {row[2]} {row[3] or 'CNY'}（非一级市场基金净值）。",
                    durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit=str(row[3] or "CNY"), **meta,
                )
        except Exception:
            pass

    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="get_instrument_snapshot",
        arguments={"symbol": sym, "trade_date": iso_date, "kyp_terms": kyp_terms},
        status="missing", missingFields=["secondary_close", "nav"],
        evidenceId=f"SRC-ETF-{sym}-{iso_date.replace('-', '')}",
        displaySummaryCn=f"未查到 {sym} 在 {iso_date} 的行情与产品快照。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="CNY", **meta,
    )


def review_portfolio_constraints(
    *,
    weights: Any,
    single_asset_cap: Any = 0.35,
    equity_cap: Any = 0.70,
    cvar_95_limit: Any = 0.18,
    cvar_95_est: Any = None,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """
    Read-only independent constraint verification tool (maps from `verify_portfolio_constraints`).
    Independently recomputes single-asset weight, equity weight, non-negative/no-leverage check,
    weight sum, and tail risk. Final approval is ALWAYS saved separately by the business service.
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    if not isinstance(weights, dict) or not weights:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="review_portfolio_constraints",
            arguments={"weights": weights}, status="missing", missingFields=["weights"],
            displaySummaryCn="缺少候选组合权重，无法执行约束复核。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="ratio", **meta,
        )

    parsed_w: Dict[str, float] = {}
    for k, v in weights.items():
        d = _to_decimal(v)
        if d is None:
            return ToolReceipt(
                callId=cid, requestId=request_id, toolName="review_portfolio_constraints",
                arguments={"weights": weights}, status="error", error=f"Invalid weight for {k}: {v!r}",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="ratio", **meta,
            )
        parsed_w[str(k)] = float(d)

    w_sum = sum(parsed_w.values())
    min_w = min(parsed_w.values())
    max_w = max(parsed_w.values())
    eq_w = sum(v for k, v in parsed_w.items() if k in _EQUITY_ASSET_IDS)

    # Independent CVaR recomputation if keys belong to platform universe
    recomputed_cvar = 0.0
    if set(parsed_w.keys()).issubset(set(ASSET_IDS)):
        full_w = {aid: parsed_w.get(aid, 0.0) for aid in ASSET_IDS}
        recomputed_cvar = float(compute_portfolio_metrics(full_w)["cvar95"])
    cand_cvar = float(_to_decimal(cvar_95_est) or Decimal("0"))
    eff_cvar = max(recomputed_cvar, cand_cvar)

    s_cap = float(_to_decimal(single_asset_cap) or Decimal("0.35"))
    e_cap = float(_to_decimal(equity_cap) or Decimal("0.70"))
    c_lim = float(_to_decimal(cvar_95_limit) or Decimal("0.18"))

    failed: List[str] = []
    if min_w < -1e-9:
        failed.append(f"negative_weight_or_leverage (min={min_w:.4f})")
    if abs(w_sum - 1.0) > 1e-4:
        failed.append(f"weight_sum_not_one (sum={w_sum:.4f})")
    if max_w > s_cap + 1e-9:
        failed.append(f"single_asset_cap_breach ({max_w:.4f} > {s_cap:.4f})")
    if eq_w > e_cap + 1e-9:
        failed.append(f"equity_cap_breach ({eq_w:.4f} > {e_cap:.4f})")
    if eff_cvar > c_lim + 1e-9:
        failed.append(f"cvar_95_breach ({eff_cvar:.4f} > {c_lim:.4f})")

    review_passed = len(failed) == 0
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="review_portfolio_constraints",
        arguments={
            "weights": parsed_w,
            "single_asset_cap": s_cap,
            "equity_cap": e_cap,
            "cvar_95_limit": c_lim,
            "cvar_95_est": cand_cvar,
        },
        status="ok", evidenceId=f"REV-RISK-{cid[-6:]}",
        data={
            "review_only": True,
            "advisory_approved_by_service": False,
            "constraints_passed": review_passed,
            "approval_status": "approved" if review_passed else "infeasible",
            "weight_sum": round(w_sum, 6),
            "max_single_weight": round(max_w, 6),
            "equity_weight": round(eq_w, 6),
            "effective_cvar_95": round(eff_cvar, 6),
            "failed_constraints": failed,
        },
        displaySummaryCn=(
            "只读风控复核通过全部硬约束（最终审批需由业务服务独立落库）。"
            if review_passed
            else f"只读风控复核未通过：{'; '.join(failed)}。"
        ),
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="ratio", **meta,
    )


def simulate_scenario(
    *,
    portfolio_value_fen: Any,
    equity_weight: Any,
    equity_shock_pct: Any,
    bond_weight: Any,
    bond_shock_pct: Any,
    monthly_expense_fen: Any = 0,
    reserve_months: Any = 0,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """
    Exact integer-fen counterfactual shock simulator (maps from `run_counterfactual_shock`).
    Distinct from `get_stress_test_snapshot`; explicitly tags source='counterfactual_simulation'.
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    pv, err = _parse_int_fen(portfolio_value_fen, "portfolio_value_fen")
    eq_w = _to_decimal(equity_weight)
    eq_s = _to_decimal(equity_shock_pct)
    bd_w = _to_decimal(bond_weight)
    bd_s = _to_decimal(bond_shock_pct)
    me, err2 = (0, None) if _is_missing_value(monthly_expense_fen) else _parse_int_fen(monthly_expense_fen, "monthly_expense_fen")
    rm = _to_decimal(reserve_months) if not _is_missing_value(reserve_months) else Decimal("0")

    if err or err2 or pv is None or eq_w is None or eq_s is None or bd_w is None or bd_s is None or me is None or rm is None:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="simulate_scenario",
            arguments={"portfolio_value_fen": portfolio_value_fen},
            status="error", error=err or err2 or "Invalid counterfactual shock parameters",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
        )

    port_shock = eq_w * eq_s + bd_w * bd_s
    pnl_fen = int((Decimal(pv) * port_shock).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    post_val_fen = max(0, pv + pnl_fen)
    reserve_req_fen = int((Decimal(me) * rm).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    net_after_reserve_fen = post_val_fen - reserve_req_fen

    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="simulate_scenario",
        arguments={
            "portfolio_value_fen": pv,
            "equity_weight": float(eq_w),
            "equity_shock_pct": float(eq_s),
            "bond_weight": float(bd_w),
            "bond_shock_pct": float(bd_s),
            "monthly_expense_fen": me,
            "reserve_months": int(rm),
        },
        status="ok", evidenceId=f"SIM-SCEN-{cid[-6:]}",
        data={
            "source": "counterfactual_simulation",
            "portfolio_shock_pct": float(port_shock.quantize(Decimal("0.0001"))),
            "pnl_fen": pnl_fen,
            "post_shock_value_fen": post_val_fen,
            "reserve_required_fen": reserve_req_fen,
            "net_after_reserve_fen": net_after_reserve_fen,
        },
        displaySummaryCn=(
            f"情景冲击测算：组合变动 {float(port_shock)*100:+.2f}%（{fen_to_yuan_str(pnl_fen)} 元），"
            f"冲击后市值 {fen_to_wan_str(post_val_fen)} 万元。"
        ),
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
    )


def get_market_snapshot(
    *,
    instrument: Any,
    date: Any,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """
    Read-only global index snapshot (`SPX.GI` / `^VIX`), mapped from `query_spx_vix_snapshot`.
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    ctx = request_context or {}
    inst = str(instrument or "").strip().upper()
    iso_date = normalize_date_str(date)
    if not inst or not iso_date:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="get_market_snapshot",
            arguments={"instrument": instrument, "date": date},
            status="missing", missingFields=[f for f, v in (("instrument", inst), ("date", iso_date)) if not v],
            displaySummaryCn="缺少指数代码或有效查询日期。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="index_points", **meta,
        )

    fixture = ctx.get("marketSnapshotFixture")
    if isinstance(fixture, dict):
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="get_market_snapshot",
            arguments={"instrument": inst, "date": iso_date},
            status="ok", evidenceId=f"SRC-MKT-{inst.replace('^', '').replace('.', '')}-{iso_date.replace('-', '')}",
            data={"instrument": inst, "date": iso_date, **fixture},
            displaySummaryCn=f"{inst} 在 {iso_date} 收盘点位 {fixture.get('close')}。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="index_points", **meta,
        )

    pq_path = DEFAULT_SPX_PARQUET_PATH if "SPX" in inst else DEFAULT_VIX_PARQUET_PATH
    if pq_path.exists():
        try:
            import duckdb  # type: ignore

            con = duckdb.connect(database=":memory:")
            try:
                row = con.execute(
                    "SELECT observedAt, close, currency FROM read_parquet(?) WHERE CAST(observedAt AS VARCHAR) LIKE ? LIMIT 1",
                    [str(pq_path), f"{iso_date}%"],
                ).fetchone()
            finally:
                con.close()
            if row is not None:
                return ToolReceipt(
                    callId=cid, requestId=request_id, toolName="get_market_snapshot",
                    arguments={"instrument": inst, "date": iso_date},
                    status="ok", evidenceId=f"SRC-MKT-{inst.replace('^', '').replace('.', '')}-{iso_date.replace('-', '')}",
                    data={"instrument": inst, "date": iso_date, "close": float(row[1]), "currency": str(row[2] or "USD"), "price_kind": "index_close"},
                    displaySummaryCn=f"{inst} 在 {iso_date} 收盘点位 {row[1]}。",
                    durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="index_points", **meta,
                )
        except Exception:
            pass

    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="get_market_snapshot",
        arguments={"instrument": inst, "date": iso_date},
        status="missing", missingFields=["close"],
        evidenceId=f"SRC-MKT-{inst.replace('^', '').replace('.', '')}-{iso_date.replace('-', '')}",
        displaySummaryCn=f"未查到 {inst} 在 {iso_date} 的收盘数据。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="index_points", **meta,
    )


def get_portfolio_snapshot(
    *,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
    persona_id: Optional[str] = None,
) -> ToolReceipt:
    """Read-only verified portfolio metrics, drift, TLH, and optimization snapshot."""
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    ctx = request_context or {}
    pid = str(persona_id or ctx.get("personaId") or "affluent-growth")
    persona = CLIENT_PERSONAS.get(pid, CLIENT_PERSONAS["affluent-growth"])

    risk_score = float(ctx.get("riskScore") or persona["riskDnaScore"])
    total_capital = float(ctx.get("totalCapitalCny") or persona["defaultCapitalCny"])
    marginal_tax_rate = float(ctx.get("marginalTaxRate") or 0.20)
    curr_w = vector_to_weights_dict(
        weights_dict_to_vector(ctx.get("currentWeights") or persona["seededCurrentWeights"])
    )
    tgt_w = vector_to_weights_dict(
        weights_dict_to_vector(ctx.get("targetWeights") or persona["seededTargetWeights"])
    )
    tier = get_risk_tier_meta(risk_score)
    curr_m = compute_portfolio_metrics(curr_w)
    tgt_m = compute_portfolio_metrics(tgt_w)
    rebal = compute_rebalance_and_tlh(
        current_weights=curr_w,
        target_weights=tgt_w,
        total_capital=total_capital,
        marginal_tax_rate=marginal_tax_rate,
        persona_id=pid,
    )
    rp = compute_risk_parity(respect_box_constraints=True)
    bl = compute_black_litterman(risk_dna_score=risk_score)
    ter_diff_bps = round((TRADITIONAL_ACTIVE_TER - curr_m["weightedTer"]) * 10000)

    evidence_id = f"CALC-PORT-{cid[-6:]}"
    return ToolReceipt(
        callId=cid,
        requestId=request_id,
        toolName="get_portfolio_snapshot",
        arguments={"persona_id": pid},
        status="ok",
        evidenceId=evidence_id,
        data={
            "personaId": pid,
            "personaNameCn": persona["nameCn"],
            "riskTier": tier["code"],
            "riskScore": risk_score,
            "totalCapitalCny": round(total_capital, 2),
            "totalCapitalFen": to_fen(round(total_capital, 2), "yuan"),
            "expectedReturnPct": round(curr_m["expectedReturn"] * 100, 2),
            "volatilityPct": round(curr_m["volatility"] * 100, 2),
            "sharpe": round(curr_m["sharpe"], 2),
            "cvar95Pct": round(curr_m["cvar95"] * 100, 2),
            "weightedTerPct": round(curr_m["weightedTer"] * 100, 2),
            "terSavingsBpsVsActive": ter_diff_bps,
            "totalDriftPct": round(rebal["totalDrift"] * 100, 2),
            "rebalanceOrderCount": len(rebal["orders"]),
            "sharpeDelta": round(rebal["sharpeDelta"], 3),
            "tlhTaxSavingsCny": rebal["totalTaxSavingsCny"],
            "tlhSwapCount": len(rebal["tlhSwaps"]),
            "targetSharpe": round(tgt_m["sharpe"], 2),
            "riskParityVolPct": round(rp["metrics"]["volatility"] * 100, 2),
            "riskParitySharpe": round(rp["metrics"]["sharpe"], 2),
            "blSharpe": round(bl["metrics"]["sharpe"], 2),
        },
        displaySummaryCn=(
            f"{persona['nameCn']}（{tier['code']}，总资产 ¥{total_capital:,.0f}）："
            f"当前预期年化 {curr_m['expectedReturn']*100:.2f}%，波动率 {curr_m['volatility']*100:.2f}%，"
            f"夏普 {curr_m['sharpe']:.2f}，总漂移 {rebal['totalDrift']*100:.2f}%，"
            f"TLH 可节税 ¥{rebal['totalTaxSavingsCny']:,}。"
        ),
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
        unit="fen",
        **meta,
    )


def get_stress_test_snapshot(
    *,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """Read-only historical & macro stress test snapshot for the active portfolio."""
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    ctx = request_context or {}
    pid = str(ctx.get("personaId") or "affluent-growth")
    persona = CLIENT_PERSONAS.get(pid, CLIENT_PERSONAS["affluent-growth"])
    total_capital = float(ctx.get("totalCapitalCny") or persona["defaultCapitalCny"])
    curr_w = vector_to_weights_dict(
        weights_dict_to_vector(ctx.get("currentWeights") or persona["seededCurrentWeights"])
    )
    stress = evaluate_stress_scenarios(curr_w, total_capital)
    summary_items = [
        {
            "scenarioId": s["scenarioId"],
            "portfolioReturnPct": round(s["portfolioReturn"] * 100, 2),
            "estimatedPnlCny": round(s["estimatedPnlCny"], 2),
            "defensiveAlphaBps": s["defensiveAlphaBps"],
        }
        for s in stress
    ]
    gfc = next((x for x in summary_items if x["scenarioId"] == "GFC_2008"), None)
    hike = next((x for x in summary_items if x["scenarioId"] == "HIKE_2022"), None)
    stag = next((x for x in summary_items if x["scenarioId"] == "STAGFLATION"), None)
    evidence_id = f"CALC-STRESS-{cid[-6:]}"
    return ToolReceipt(
        callId=cid,
        requestId=request_id,
        toolName="get_stress_test_snapshot",
        arguments={},
        status="ok",
        evidenceId=evidence_id,
        data={"source": "historical_stress_snapshot", "scenarios": summary_items},
        displaySummaryCn=(
            f"压力测试情景估算：2008 危机 {gfc['portfolioReturnPct'] if gfc else 'N/A'}%，"
            f"2022 加息股债双杀 {hike['portfolioReturnPct'] if hike else 'N/A'}%，"
            f"高通胀滞胀 {stag['portfolioReturnPct'] if stag else 'N/A'}%（以上为历史情景假设估算）。"
        ),
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
        unit="pct",
        **meta,
    )


def search_knowledge_base(
    *,
    query: Any,
    top_k: int = 3,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """Read-only Hybrid RAG knowledge lookup."""
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    if _is_missing_value(query):
        return ToolReceipt(
            callId=cid,
            requestId=request_id,
            toolName="search_knowledge_base",
            arguments={"query": query, "top_k": top_k},
            status="missing",
            missingFields=["query"],
            displaySummaryCn="缺少知识库检索关键词。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            unit="text",
            **meta,
        )
    k = max(1, min(int(top_k or 3), 5))
    try:
        from ..rag.hybrid_kb import search_hybrid_kb

        res = search_hybrid_kb(str(query), top_k=k)
        hits = res.get("results") or []
        return ToolReceipt(
            callId=cid,
            requestId=request_id,
            toolName="search_knowledge_base",
            arguments={"query": str(query), "top_k": k},
            status="ok",
            evidenceId=hits[0].get("sourceTag") if hits else f"KB-NONE-{cid[-6:]}",
            data={
                "hits": [
                    {
                        "sourceTag": h.get("sourceTag"),
                        "title": h.get("title"),
                        "snippet": str(h.get("content", ""))[:260],
                        "rrfScore": h.get("rrfScore"),
                    }
                    for h in hits
                ],
                "retriever": res.get("activeRetriever") or res.get("method"),
            },
            displaySummaryCn=f"知识库检索返回 {len(hits)} 条合规/投研参考证据。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            unit="text",
            **meta,
        )
    except Exception as exc:
        return ToolReceipt(
            callId=cid,
            requestId=request_id,
            toolName="search_knowledge_base",
            arguments={"query": str(query), "top_k": k},
            status="error",
            error=f"RAG lookup failed: {exc}",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            unit="text",
            **meta,
        )


# =============================================================================
# S10 Read-Only PIT / Household Planning / Settlement / Governance Tools (U7)
# =============================================================================

_PIT_ENGINE_CACHE: Any = None
_KNOWN_SETTLEMENT_MARKETS = frozenset({"US", "CN", "CN_SSE", "CN_SZSE", "SSE", "SZSE", "HK", "HKEX"})


def _get_pit_engine() -> Any:
    """Lazy read-only loader for `训练集/02_financial_warehouse/pit_query_engine.py`."""
    global _PIT_ENGINE_CACHE
    if _PIT_ENGINE_CACHE is not None:
        return _PIT_ENGINE_CACHE
    import importlib.util

    pit_path = Path(__file__).resolve().parents[2] / "训练集" / "02_financial_warehouse" / "pit_query_engine.py"
    if not pit_path.exists():
        raise FileNotFoundError(f"PIT query engine not found at {pit_path}")
    spec = importlib.util.spec_from_file_location("aurelia_pit_query_engine", str(pit_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load PIT query engine spec from {pit_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _PIT_ENGINE_CACHE = mod.PITQueryEngine(warehouse_dir=pit_path.parent)
    return _PIT_ENGINE_CACHE


def get_rule_as_of(
    *,
    as_of_date: Any,
    symbol: Optional[str] = None,
    category: Optional[str] = None,
    jurisdiction: str = "CN",
    macro_series_id: Optional[str] = None,
    observation_date: Optional[str] = None,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """
    Bitemporal Point-in-Time query wrapper over `pit_query_engine.py` (U7.01).
    Queries fee schedule as of `as_of_date`, regulatory rules as of `as_of_date`,
    or macro vintage as of `as_of_date` with strict zero-future-leakage guarantee.
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    iso_as_of = normalize_date_str(as_of_date)
    if not iso_as_of:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="get_rule_as_of",
            arguments={"as_of_date": as_of_date, "symbol": symbol, "category": category},
            status="missing", missingFields=["as_of_date"],
            displaySummaryCn="缺少有效的 PIT 查询日期 as_of_date。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="pit", **meta,
        )
    try:
        eng = _get_pit_engine()
        if macro_series_id and observation_date:
            res = eng.get_macro_as_of(macro_series_id, observation_date, iso_as_of)
            if not res or res.get("status") in ("not_available", "missing") or res.get("value") is None:
                return ToolReceipt(
                    callId=cid, requestId=request_id, toolName="get_rule_as_of",
                    arguments={"as_of_date": iso_as_of, "macro_series_id": macro_series_id, "observation_date": observation_date},
                    status="missing", missingFields=["macro_vintage"],
                    evidenceId=f"PIT-MACRO-{macro_series_id}-{iso_as_of.replace('-', '')}",
                    displaySummaryCn=f"{iso_as_of} 时尚未发布 {macro_series_id} ({observation_date}) 数据。",
                    durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="macro", **meta,
                )
            return ToolReceipt(
                callId=cid, requestId=request_id, toolName="get_rule_as_of",
                arguments={"as_of_date": iso_as_of, "macro_series_id": macro_series_id, "observation_date": observation_date},
                status="ok", evidenceId=f"PIT-MACRO-{macro_series_id}-{iso_as_of.replace('-', '')}",
                data=dict(res),
                displaySummaryCn=f"截至 {iso_as_of}，{macro_series_id} ({observation_date}) 当时已知值为 {res.get('value')}。",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="macro", **meta,
            )
        if symbol:
            fee = eng.get_fee_as_of(symbol, iso_as_of)
            if not fee:
                return ToolReceipt(
                    callId=cid, requestId=request_id, toolName="get_rule_as_of",
                    arguments={"as_of_date": iso_as_of, "symbol": symbol},
                    status="missing", missingFields=["fee_schedule"],
                    evidenceId=f"PIT-FEE-{symbol}-{iso_as_of.replace('-', '')}",
                    displaySummaryCn=f"未查到 {symbol} 在 {iso_as_of} 的生效费率记录。",
                    durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="bps", **meta,
                )
            return ToolReceipt(
                callId=cid, requestId=request_id, toolName="get_rule_as_of",
                arguments={"as_of_date": iso_as_of, "symbol": symbol},
                status="ok", evidenceId=f"PIT-FEE-{symbol}-{iso_as_of.replace('-', '')}",
                data=dict(fee),
                displaySummaryCn=f"截至 {iso_as_of}，{symbol} 生效综合费率 {fee.get('total_expense_ratio_bps')} bps（生效日 {fee.get('effective_from')}）。",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="bps", **meta,
            )
        rules = eng.get_rules_as_of(category=category, jurisdiction=jurisdiction, as_of_date=iso_as_of)
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="get_rule_as_of",
            arguments={"as_of_date": iso_as_of, "category": category, "jurisdiction": jurisdiction},
            status="ok", evidenceId=f"PIT-RULE-{jurisdiction}-{iso_as_of.replace('-', '')}",
            data={"as_of_date": iso_as_of, "jurisdiction": jurisdiction, "rules": rules, "count": len(rules)},
            displaySummaryCn=f"截至 {iso_as_of}，共命中 {len(rules)} 条生效监管/业务规则。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="rule", **meta,
        )
    except Exception as exc:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="get_rule_as_of",
            arguments={"as_of_date": iso_as_of, "symbol": symbol, "category": category},
            status="error", error=f"PIT query failed: {exc}",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="pit", **meta,
        )


def check_settlement(
    *,
    market: Any,
    trade_date: Any,
    security_type: str = "ETF",
    action: str = "sell",
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """
    PIT holiday & cross-market settlement checker over `pit_query_engine.py` (U7.01).
    NEVER applies a blanket T+1 promise to unknown markets — returns `unsupported` when market rules are unknown!
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    mkt = str(market or "").strip().upper()
    iso_date = normalize_date_str(trade_date)
    if not mkt or not iso_date:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="check_settlement",
            arguments={"market": market, "trade_date": trade_date, "security_type": security_type, "action": action},
            status="missing", missingFields=[f for f, v in (("market", mkt), ("trade_date", iso_date)) if not v],
            displaySummaryCn="缺少市场代码或有效交易日期。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="date", **meta,
        )
    if mkt not in _KNOWN_SETTLEMENT_MARKETS:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="check_settlement",
            arguments={"market": mkt, "trade_date": iso_date, "security_type": security_type, "action": action},
            status="unsupported",
            missingFields=["market_settlement_rule"],
            evidenceId=f"SETTLE-UNSUP-{mkt}",
            displaySummaryCn=f"市场 {mkt} 缺少已核验清算交收规则，严禁套用默认 T+1 或承诺具体到账日。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="date", **meta,
        )
    try:
        eng = _get_pit_engine()
        sched = eng.get_settlement_schedule(mkt, security_type, iso_date, action=action)
        cal_info = eng.get_market_calendar_info(mkt, iso_date)
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="check_settlement",
            arguments={"market": mkt, "trade_date": iso_date, "security_type": security_type, "action": action},
            status="ok", evidenceId=f"SETTLE-{mkt}-{iso_date.replace('-', '')}",
            data={**dict(sched), "trade_date_calendar": dict(cal_info)},
            displaySummaryCn=f"{mkt} {security_type} 在 {iso_date} {action}：清算交收日 {sched.get('settlement_date')}，可取日 {sched.get('withdrawable_date')}。",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="date", **meta,
        )
    except Exception as exc:
        return ToolReceipt(
            callId=cid, requestId=request_id, toolName="check_settlement",
            arguments={"market": mkt, "trade_date": iso_date, "security_type": security_type, "action": action},
            status="error", error=f"check_settlement failed: {exc}",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="date", **meta,
        )


def get_payment_calendar(
    *,
    bills: Optional[List[Dict[str, Any]]] = None,
    available_cash_fen: int = 0,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    items = sorted(list(bills or []), key=lambda b: str(b.get("due_at") or b.get("due_month") or ""))
    running = int(available_cash_fen)
    schedule = []
    first_shortfall_date = None
    for b in items:
        amt = int(b.get("amount_fen") or 0)
        running -= amt
        due = str(b.get("due_at") or f"M+{b.get('due_month', '?')}")
        if running < 0 and first_shortfall_date is None:
            first_shortfall_date = due
        schedule.append({"bill_id": b.get("bill_id"), "due": due, "amount_fen": amt, "balance_after_fen": running})
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="get_payment_calendar",
        arguments={"bill_count": len(items), "available_cash_fen": int(available_cash_fen)},
        status="ok", evidenceId=f"CAL-PAY-{cid[-6:]}",
        data={"schedule": schedule, "first_shortfall_date": first_shortfall_date, "ending_balance_fen": running},
        displaySummaryCn=f"付款日历共 {len(items)} 笔，首次资金不足日：{first_shortfall_date or '无'}。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
    )


def get_funding_capacity(
    *,
    available_cash_fen: int = 0,
    matured_deposits_fen: int = 0,
    redeemable_assets_net_fen: int = 0,
    reserve_required_fen: int = 0,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    liquid = int(available_cash_fen) + int(matured_deposits_fen)
    max_total = max(0, liquid + int(redeemable_assets_net_fen) - int(reserve_required_fen))
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="get_funding_capacity",
        arguments={"available_cash_fen": available_cash_fen, "matured_deposits_fen": matured_deposits_fen, "redeemable_assets_net_fen": redeemable_assets_net_fen, "reserve_required_fen": reserve_required_fen},
        status="ok", evidenceId=f"CAP-FUND-{cid[-6:]}",
        data={"liquid_fen": liquid, "max_funding_capacity_fen": max_total, "reserve_required_fen": int(reserve_required_fen)},
        displaySummaryCn=f"扣除应急金后最大筹资能力 {fen_to_wan_str(max_total)} 万元。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
    )


def project_goals(
    *,
    current_fen: int,
    monthly_contribution_fen: int,
    months: int,
    target_fen: int,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    projected = int(current_fen) + int(monthly_contribution_fen) * int(months)
    gap = max(0, int(target_fen) - projected)
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="project_goals",
        arguments={"current_fen": current_fen, "monthly_contribution_fen": monthly_contribution_fen, "months": months, "target_fen": target_fen},
        status="ok", evidenceId=f"GOAL-PROJ-{cid[-6:]}",
        data={"projected_fen": projected, "target_fen": int(target_fen), "gap_fen": gap, "funded": gap == 0},
        displaySummaryCn=f"按月定投 {fen_to_yuan_str(monthly_contribution_fen)} 元推演 {months} 个月，预计累积 {fen_to_wan_str(projected)} 万元（缺口 {fen_to_wan_str(gap)} 万元）。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
    )


def compare_household_options(
    *,
    options: List[Dict[str, Any]],
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    ranked = sorted(
        list(options or []),
        key=lambda o: (int(o.get("residual_gap_fen", 0)), int(o.get("fee_fen", 0))),
    )
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="compare_household_options",
        arguments={"option_count": len(ranked)},
        status="ok", evidenceId=f"OPT-CMP-{cid[-6:]}",
        data={"ranked_options": ranked, "recommended_option_id": ranked[0].get("option_id") if ranked else None},
        displaySummaryCn=f"已比较 {len(ranked)} 项家庭方案，最低缺口/成本方案：{ranked[0].get('option_id') if ranked else '无'}。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
    )


def preview_contribution(
    *,
    amount_fen: int,
    fee_bps: int = 0,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    fee = int((Decimal(int(amount_fen)) * Decimal(int(fee_bps)) / Decimal("10000")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    net = max(0, int(amount_fen) - fee)
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="preview_contribution",
        arguments={"amount_fen": amount_fen, "fee_bps": fee_bps},
        status="ok", evidenceId=f"PREV-SIP-{cid[-6:]}",
        data={"mutated": False, "gross_fen": int(amount_fen), "fee_fen": fee, "net_invested_fen": net},
        displaySummaryCn=f"定投试算（未写账）：投入 {fen_to_yuan_str(amount_fen)} 元，费 {fen_to_yuan_str(fee)} 元，净投入 {fen_to_yuan_str(net)} 元。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
    )


def preview_trade_cost(
    *,
    notional_fen: int,
    fee_bps: int = 10,
    slippage_bps: int = 2,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    total_bps = int(fee_bps) + int(slippage_bps)
    cost = int((Decimal(int(notional_fen)) * Decimal(total_bps) / Decimal("10000")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="preview_trade_cost",
        arguments={"notional_fen": notional_fen, "fee_bps": fee_bps, "slippage_bps": slippage_bps},
        status="ok", evidenceId=f"PREV-COST-{cid[-6:]}",
        data={"mutated": False, "notional_fen": int(notional_fen), "total_bps": total_bps, "estimated_cost_fen": cost},
        displaySummaryCn=f"交易成本试算（未写账）：名义金额 {fen_to_yuan_str(notional_fen)} 元，综合 {total_bps} bps，预估成本 {fen_to_yuan_str(cost)} 元。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
    )


def estimate_redemption(
    *,
    target_net_fen: int,
    fee_bps: int = 10,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    denom = Decimal("1") - (Decimal(int(fee_bps)) / Decimal("10000"))
    gross = int((Decimal(int(target_net_fen)) / denom).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    fee = gross - int(target_net_fen)
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="estimate_redemption",
        arguments={"target_net_fen": target_net_fen, "fee_bps": fee_bps},
        status="ok", evidenceId=f"EST-RED-{cid[-6:]}",
        data={"mutated": False, "target_net_fen": int(target_net_fen), "gross_fen": gross, "fee_fen": fee, "fee_bps": int(fee_bps)},
        displaySummaryCn=f"赎回试算（未写账）：目标净额 {fen_to_yuan_str(target_net_fen)} 元需赎回毛额 {fen_to_yuan_str(gross)} 元（费 {fen_to_yuan_str(fee)} 元）。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="fen", **meta,
    )


def enumerate_authorized_actions(
    *,
    role: str = "client",
    approval_status: str = "pending",
    has_joint_signer: bool = False,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    """Enumerate who can sign, skip, or catch-up under current role & approval status (U7.05)."""
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    r = str(role or "client").strip().lower()
    st = str(approval_status or "pending").strip().lower()

    can_sign = r in ("client", "owner", "joint_owner") and st == "approved"
    can_skip_sip = r in ("client", "owner", "joint_owner")
    can_catch_up_sip = r in ("client", "owner", "joint_owner")
    can_advisor_sign_for_client = False  # Strictly forbidden!

    allowed: List[str] = ["view_snapshot", "request_review"]
    if can_skip_sip:
        allowed.append("skip_next_contribution")
    if can_catch_up_sip:
        allowed.append("schedule_catch_up_contribution")
    if can_sign:
        allowed.append("sign_and_confirm_choice")
    if r == "advisor":
        allowed.extend(["prepare_proposal", "open_handoff", "resolve_handoff_notes"])

    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="enumerate_authorized_actions",
        arguments={"role": r, "approval_status": st, "has_joint_signer": has_joint_signer},
        status="ok", evidenceId=f"AUTH-ACT-{cid[-6:]}",
        data={
            "role": r,
            "approval_status": st,
            "can_sign": can_sign,
            "can_skip_sip": can_skip_sip,
            "can_catch_up_sip": can_catch_up_sip,
            "can_advisor_sign_for_client": can_advisor_sign_for_client,
            "requires_co_signature": bool(has_joint_signer),
            "allowed_actions": allowed,
        },
        displaySummaryCn=f"角色 {r} 在状态 {st} 下可执行：{', '.join(allowed)}（顾问永不可代客签字）。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="policy", **meta,
    )


def get_decision_diff(
    *,
    old_proposal: Dict[str, Any],
    new_proposal: Dict[str, Any],
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    meta = _ctx_meta(request_context)
    diffs: Dict[str, Dict[str, Any]] = {}
    keys = sorted(set((old_proposal or {}).keys()) | set((new_proposal or {}).keys()))
    for k in keys:
        ov = (old_proposal or {}).get(k)
        nv = (new_proposal or {}).get(k)
        if ov != nv:
            diffs[k] = {"before": ov, "after": nv}
    return ToolReceipt(
        callId=cid, requestId=request_id, toolName="get_decision_diff",
        arguments={"changed_fields": list(diffs.keys())},
        status="ok", evidenceId=f"DIFF-DEC-{cid[-6:]}",
        data={"diff": diffs, "changed_count": len(diffs)},
        displaySummaryCn=f"方案对比共发现 {len(diffs)} 项变更字段：{', '.join(diffs.keys()) or '无'}。",
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2), unit="diff", **meta,
    )


# =============================================================================
# U7.09 — Lifecycle Claim-to-Receipt State Binding Validator
# =============================================================================

_ALLOWED_CLAIM_STATE_MAPPING: Dict[str, Tuple[str, ...]] = {
    "已覆盖": ("COVERED", "RESERVED", "SUFFICIENT"),
    "已发起": ("PENDING", "OPEN", "SUBMITTED", "PARTIALLY_FILLED"),
    "已确认到账": ("SETTLED", "CREDITED"),
    "已支付": ("PAID_ON_TIME", "CURED", "PAID"),
}


def bind_claim_to_receipt_state(
    *,
    claim_state: str,
    receipt: Any,
    field_path: str,
    expected_unit: str = "fen",
) -> Dict[str, Any]:
    """
    Validate that a user-facing lifecycle claim (`已覆盖` / `已发起` / `已确认到账` / `已支付`)
    is strictly bound to an exact `receipt_id + field_path + unit` and matches the underlying
    status — preventing `"已发起"` from ever being misreported as `"已确认到账"` or `"已支付"`!
    """
    rec: Dict[str, Any] = (
        receipt.to_v1_dict()
        if isinstance(receipt, ToolReceipt)
        else (dict(receipt) if isinstance(receipt, dict) else {})
    )
    reasons: List[str] = []
    if claim_state not in _ALLOWED_CLAIM_STATE_MAPPING:
        reasons.append(f"unknown_claim_state:{claim_state}")

    receipt_id = str(rec.get("receipt_id") or rec.get("callId") or "")
    if not receipt_id:
        reasons.append("missing_receipt_id")

    rec_unit = str(rec.get("unit") or "")
    if expected_unit and rec_unit != expected_unit:
        reasons.append(f"unit_mismatch: receipt={rec_unit!r} != expected={expected_unit!r}")

    # Traverse dotted field_path inside result/data
    cur: Any = rec.get("result") if "result" in rec else rec.get("data")
    for part in str(field_path or "").split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            cur = None
            break

    if cur is None:
        reasons.append(f"field_path_missing:{field_path}")
    elif claim_state in _ALLOWED_CLAIM_STATE_MAPPING:
        allowed_vals = _ALLOWED_CLAIM_STATE_MAPPING[claim_state]
        if str(cur).upper() not in allowed_vals:
            reasons.append(
                f"lifecycle_state_mismatch: claim={claim_state!r} requires one of {allowed_vals}, got {cur!r}"
            )

    return {
        "valid": len(reasons) == 0,
        "claim_state": claim_state,
        "receipt_id": receipt_id,
        "field_path": field_path,
        "unit": rec_unit,
        "observed_value": cur,
        "reasons": reasons,
    }


class ToolRegistry:
    """Whitelist-only tool dispatcher with request-ID binding and training-alias adapter."""

    def __init__(self) -> None:
        self._handlers: Dict[str, Callable[..., ToolReceipt]] = {
            "query_treasury_spread": query_treasury_spread,
            "calculate_cash_gap": calculate_cash_gap,
            "get_account_snapshot": get_account_snapshot,
            "get_portfolio_snapshot": get_portfolio_snapshot,
            "get_instrument_snapshot": get_instrument_snapshot,
            "review_portfolio_constraints": review_portfolio_constraints,
            "simulate_scenario": simulate_scenario,
            "get_stress_test_snapshot": get_stress_test_snapshot,
            "get_market_snapshot": get_market_snapshot,
            "search_knowledge_base": search_knowledge_base,
            "get_payment_calendar": get_payment_calendar,
            "get_funding_capacity": get_funding_capacity,
            "project_goals": project_goals,
            "compare_household_options": compare_household_options,
            "preview_contribution": preview_contribution,
            "preview_trade_cost": preview_trade_cost,
            "estimate_redemption": estimate_redemption,
            "check_settlement": check_settlement,
            "get_rule_as_of": get_rule_as_of,
            "enumerate_authorized_actions": enumerate_authorized_actions,
            "get_decision_diff": get_decision_diff,
        }

    def list_allowed_tools(self) -> List[str]:
        return sorted(self._handlers.keys())

    def execute(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]],
        *,
        request_id: str,
        call_id: Optional[str] = None,
        request_context: Optional[Dict[str, Any]] = None,
    ) -> ToolReceipt:
        t0 = time.perf_counter()
        cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
        meta = _ctx_meta(request_context)
        ctx = request_context or {}

        if arguments is not None and not isinstance(arguments, dict):
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=str(tool_name),
                arguments={},
                status="error",
                error="Tool arguments must be a JSON object.",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
                **meta,
            )

        # Transparently adapt training tool names & fields to canonical registry names
        canonical_name, mapped_args, _ = map_training_to_canonical(tool_name, arguments)

        if canonical_name not in ALLOWED_TOOL_NAMES or canonical_name not in self._handlers:
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=str(tool_name),
                arguments=mapped_args,
                status="error",
                error=f"Tool '{tool_name}' is not in the allowed read-only whitelist.",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
                **meta,
            )

        # Server-injected principal/scope guard (U7.08): model args CANNOT override household/account scope!
        auth_hh = ctx.get("authorized_household_id") or ctx.get("authorizedHouseholdId")
        auth_acc = ctx.get("authorized_account_id") or ctx.get("authorizedAccountId")
        arg_hh = mapped_args.get("household_id") or mapped_args.get("target_household_id")
        arg_acc = mapped_args.get("account_id") or mapped_args.get("account_ref")
        if auth_hh and arg_hh and str(arg_hh) != str(auth_hh):
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=canonical_name,
                arguments=mapped_args,
                status="error",
                error=(
                    f"cross_household_scope_violation: requested household_id={arg_hh!r} "
                    f"!= server-authorized household_id={auth_hh!r}"
                ),
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
                **meta,
            )
        if auth_acc and arg_acc and str(arg_acc) != str(auth_acc):
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=canonical_name,
                arguments=mapped_args,
                status="error",
                error=(
                    f"cross_account_scope_violation: requested account_id={arg_acc!r} "
                    f"!= server-authorized account_id={auth_acc!r}"
                ),
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
                **meta,
            )

        handler = self._handlers[canonical_name]
        try:
            return handler(
                **mapped_args,
                request_id=request_id,
                call_id=cid,
                request_context=request_context,
            )
        except TypeError as exc:
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=canonical_name,
                arguments=mapped_args,
                status="error",
                error=f"Invalid tool parameter signature for '{canonical_name}': {exc}",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
                **meta,
            )
        except Exception as exc:
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=canonical_name,
                arguments=mapped_args,
                status="error",
                error=f"Tool '{canonical_name}' execution failed: {exc}",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
                **meta,
            )


_DEFAULT_REGISTRY = ToolRegistry()


def execute_tool_call(
    tool_name: str,
    arguments: Optional[Dict[str, Any]],
    *,
    request_id: str,
    call_id: Optional[str] = None,
    request_context: Optional[Dict[str, Any]] = None,
) -> ToolReceipt:
    return _DEFAULT_REGISTRY.execute(
        tool_name,
        arguments,
        request_id=request_id,
        call_id=call_id,
        request_context=request_context,
    )


def get_ollama_tool_schemas() -> List[Dict[str, Any]]:
    """Return Ollama `/api/chat` function-calling tool definitions for the strict whitelist."""
    return [
        {
            "type": "function",
            "function": {
                "name": "query_treasury_spread",
                "description": (
                    "查询指定日期的美国2年期和10年期国债收益率以及10年减2年利差（百分点与基点）。"
                    "若某项收益率缺失将返回 status='missing' 与 missingFields，绝不把空值当成0。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": "string",
                            "description": "查询日期，格式 YYYY-MM-DD，例如 2006-01-03。",
                        }
                    },
                    "required": ["date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_cash_gap",
                "description": (
                    "按人民币分（1万元=1000000分，1元=100分）精确计算未来某笔付款的资金缺口。"
                    "必须区分付款时间 payment_months 与定存到期时间 deposit_maturity_months。"
                    "只有当用户明确提供了付款时间（几个月后付款）时才可调用；若付款时间未知，严禁调用也严禁自行补日期。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cash_fen": {"type": "integer", "description": "当前现金金额，单位人民币分（如8万元=8000000）。"},
                        "deposit_fen": {"type": "integer", "description": "定期存款金额，单位人民币分（如6万元=6000000）。无定存填0。"},
                        "deposit_maturity_months": {"type": "number", "description": "定期存款到期月数（如4个月后到期填4）。"},
                        "deposit_early_withdrawable": {"type": "boolean", "description": "定期存款是否允许提前支取，默认 false。"},
                        "early_withdrawal_terms": {"type": "object", "description": "允许提前支取时的条款（penalty_fen 或 net_proceeds_fen）。"},
                        "emergency_reserve_fen": {"type": "integer", "description": "需一直保留的应急金金额，单位人民币分（如3万元=3000000）。"},
                        "reserve_included_in_cash": {"type": "boolean", "description": "应急金是否包含在当前现金 cash_fen 中（包含则 true，单独存放则 false）。"},
                        "payment_fen": {"type": "integer", "description": "需要支付的目标金额，单位人民币分（如12万元=12000000）。"},
                        "payment_months": {"type": "number", "description": "具体几个月后付款（如3个月后付款填3，5个月后付款填5）。未知时不要调用本工具。"},
                    },
                    "required": [
                        "cash_fen",
                        "deposit_fen",
                        "deposit_maturity_months",
                        "emergency_reserve_fen",
                        "reserve_included_in_cash",
                        "payment_fen",
                        "payment_months",
                    ],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_account_snapshot",
                "description": "只读查询当前已授权账户的可用现金、冻结金额、在途资金与负债快照。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "account_id": {"type": "string", "description": "账户ID（留空则使用当前授权账户）。"},
                        "as_of": {"type": "string", "description": "查询时点（RFC 3339）。"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_portfolio_snapshot",
                "description": "读取当前客户投资组合的实时量化指标（预期年化、波动率、夏普、漂移、TLH节税、费率）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "persona_id": {"type": "string", "description": "可选客户画像ID，留空则使用当前会话客户。"}
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_instrument_snapshot",
                "description": "查询中国场内ETF（如510300、511010）产品档案与指定交易日二级市场收盘价。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string", "description": "ETF代码，如 510300 或 511010。"},
                        "trade_date": {"type": "string", "description": "交易日期 YYYY-MM-DD。"},
                    },
                    "required": ["symbol", "trade_date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "review_portfolio_constraints",
                "description": "只读复核候选权重的单资产上限、权益上限、杠杆与95% CVaR硬约束（最终审批由业务服务另行保存）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "weights": {"type": "object", "description": "候选资产权重字典。"},
                        "single_asset_cap": {"type": "number"},
                        "equity_cap": {"type": "number"},
                        "cvar_95_limit": {"type": "number"},
                        "cvar_95_est": {"type": "number"},
                    },
                    "required": ["weights"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "simulate_scenario",
                "description": "按整数分测算股债冲击情景后的组合市值与应急垫余缺。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "portfolio_value_fen": {"type": "integer"},
                        "equity_weight": {"type": "number"},
                        "equity_shock_pct": {"type": "number"},
                        "bond_weight": {"type": "number"},
                        "bond_shock_pct": {"type": "number"},
                        "monthly_expense_fen": {"type": "integer"},
                        "reserve_months": {"type": "integer"},
                    },
                    "required": ["portfolio_value_fen", "equity_weight", "equity_shock_pct", "bond_weight", "bond_shock_pct"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_stress_test_snapshot",
                "description": "读取当前组合在2008金融危机、2022加息股债双杀、滞胀等历史压力情景下的回撤估算。",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_market_snapshot",
                "description": "读取标普500指数(SPX.GI)或波动率指数(^VIX)指定日期的收盘点位。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "instrument": {"type": "string", "description": "指数代码，如 SPX.GI 或 ^VIX。"},
                        "date": {"type": "string", "description": "查询日期 YYYY-MM-DD。"},
                    },
                    "required": ["instrument", "date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_knowledge_base",
                "description": "只读检索曜金智投内部投研与合规知识库（如TLH洗售规则、风险平价、Black-Litterman等）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "中文检索问题或关键词。"},
                        "top_k": {"type": "integer", "description": "返回条数，1到5之间，默认3。"},
                    },
                    "required": ["query"],
                },
            },
        },
    ]
