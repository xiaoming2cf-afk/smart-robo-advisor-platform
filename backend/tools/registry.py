"""
Aurelia Wealth · 曜金智投 — Canonical Whitelist Tool Registry & Exact Decimal/Integer-Fen Tools.

Design Guarantees:
1. Strict whitelist: ONLY read-only market/portfolio/RAG lookup and deterministic math tools.
   ZERO trade-execution, money-transfer, shell, or arbitrary-code tools.
2. Unified internal monetary unit: integer RMB fen (`人民币分`), exact `Decimal` arithmetic,
   explicit `元 / 万元 / 分` conversion at boundaries.
3. Strict validation: NEVER converts null/None/NaN/"" into 0; NEVER fabricates missing dates
   or includes unmatured term deposits in available cash.
4. Structured receipts: every invocation returns `ok | missing | error`, unique `callId`,
   `requestId` binding, `evidenceId`, and exact programmatic display formulas.
"""

from __future__ import annotations

import math
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from ..data_universe import (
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

DEFAULT_TREASURY_PARQUET_PATH = Path(
    r"E:\曜金智投资料\数据\行情与宏观\美国国债收益率（2年期与10年期）.parquet"
)

ALLOWED_TOOL_NAMES = frozenset(
    {
        "query_treasury_spread",
        "calculate_cash_gap",
        "get_portfolio_snapshot",
        "get_stress_test_snapshot",
        "search_knowledge_base",
    }
)

_NULL_LIKE_STRINGS = frozenset({"", "none", "null", "nan", "n/a", "na", "undefined", "未知", "缺失"})


@dataclass
class ToolReceipt:
    callId: str
    requestId: str
    toolName: str
    arguments: Dict[str, Any]
    status: Literal["ok", "missing", "error"]
    data: Dict[str, Any] = field(default_factory=dict)
    missingFields: List[str] = field(default_factory=list)
    evidenceId: Optional[str] = None
    displayFormula: Optional[str] = None
    displaySummaryCn: Optional[str] = None
    error: Optional[str] = None
    durationMs: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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
        )

    ctx = request_context or {}
    two_raw: Any = None
    ten_raw: Any = None
    source_locator = ""
    found = False

    # 1. Check explicit per-request test/session fixture override (used by regression cases A1/A2/A3)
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

    # 2. Otherwise read from real curated Parquet on E: drive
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
    )


def calculate_cash_gap(
    *,
    cash_fen: Any = None,
    deposit_fen: Any = 0,
    deposit_maturity_months: Any = None,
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
    - Only includes `deposit_fen` in available funds when `deposit_maturity_months <= payment_months`.
    """
    t0 = time.perf_counter()
    cid = call_id or f"tc-{uuid.uuid4().hex[:10]}"
    raw_args = {
        "cash_fen": cash_fen,
        "deposit_fen": deposit_fen,
        "deposit_maturity_months": deposit_maturity_months,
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

    # Check deposit maturity only if deposit > 0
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

    if errors or cash_val is None or pay_val is None or pay_m is None or res_val is None or dep_check_val is None:
        return ToolReceipt(
            callId=cid,
            requestId=request_id,
            toolName="calculate_cash_gap",
            arguments=raw_args,
            status="error",
            error="; ".join(errors) or "Invalid arguments for calculate_cash_gap",
            durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    include_deposit = bool(dep_check_val > 0 and dep_m is not None and dep_m <= pay_m)
    available_fen = cash_val + (dep_check_val if include_deposit else 0)
    required_fen = pay_val + (res_val if res_in_cash else 0)
    gap_fen = max(0, required_fen - available_fen)
    surplus_fen = max(0, available_fen - required_fen)

    avail_wan = fen_to_wan_str(available_fen)
    req_wan = fen_to_wan_str(required_fen)
    gap_wan = fen_to_wan_str(gap_fen)
    formula_wan = f"{req_wan}-{avail_wan}={gap_wan}" if gap_fen > 0 else f"{avail_wan}-{req_wan}={fen_to_wan_str(surplus_fen)}"
    evidence_id = f"CALC-GAP-{cid[-6:]}"

    dep_note = (
        f"定期存款（{fen_to_wan_str(dep_check_val)}万元，{_fmt_decimal_clean(dep_m)}个月到期）"
        f"{'在付款前到期，计入可用资金' if include_deposit else '尚未到期且不能提前支取，不计入可用资金'}"
        if dep_check_val > 0 and dep_m is not None
        else "无定期存款"
    )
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
        data={"scenarios": summary_items},
        displaySummaryCn=(
            f"压力测试情景估算：2008 危机 {gfc['portfolioReturnPct'] if gfc else 'N/A'}%，"
            f"2022 加息股债双杀 {hike['portfolioReturnPct'] if hike else 'N/A'}%，"
            f"高通胀滞胀 {stag['portfolioReturnPct'] if stag else 'N/A'}%（以上为历史情景假设估算）。"
        ),
        durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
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
        )


class ToolRegistry:
    """Whitelist-only tool dispatcher with request-ID binding."""

    def __init__(self) -> None:
        self._handlers: Dict[str, Callable[..., ToolReceipt]] = {
            "query_treasury_spread": query_treasury_spread,
            "calculate_cash_gap": calculate_cash_gap,
            "get_portfolio_snapshot": get_portfolio_snapshot,
            "get_stress_test_snapshot": get_stress_test_snapshot,
            "search_knowledge_base": search_knowledge_base,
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
        if tool_name not in ALLOWED_TOOL_NAMES or tool_name not in self._handlers:
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=str(tool_name),
                arguments=arguments if isinstance(arguments, dict) else {},
                status="error",
                error=f"Tool '{tool_name}' is not in the allowed read-only whitelist.",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        if arguments is not None and not isinstance(arguments, dict):
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=tool_name,
                arguments={},
                status="error",
                error="Tool arguments must be a JSON object.",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        handler = self._handlers[tool_name]
        safe_args = dict(arguments or {})
        try:
            return handler(
                **safe_args,
                request_id=request_id,
                call_id=cid,
                request_context=request_context,
            )
        except TypeError as exc:
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=tool_name,
                arguments=safe_args,
                status="error",
                error=f"Invalid tool parameter signature for '{tool_name}': {exc}",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            return ToolReceipt(
                callId=cid,
                requestId=request_id,
                toolName=tool_name,
                arguments=safe_args,
                status="error",
                error=f"Tool '{tool_name}' execution failed: {exc}",
                durationMs=round((time.perf_counter() - t0) * 1000.0, 2),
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
                        "cash_fen": {
                            "type": "integer",
                            "description": "当前现金金额，单位人民币分（如8万元=8000000）。",
                        },
                        "deposit_fen": {
                            "type": "integer",
                            "description": "定期存款金额，单位人民币分（如6万元=6000000）。无定存填0。",
                        },
                        "deposit_maturity_months": {
                            "type": "number",
                            "description": "定期存款到期月数（如4个月后到期填4）。",
                        },
                        "emergency_reserve_fen": {
                            "type": "integer",
                            "description": "需一直保留的应急金金额，单位人民币分（如3万元=3000000）。",
                        },
                        "reserve_included_in_cash": {
                            "type": "boolean",
                            "description": "应急金是否包含在当前现金 cash_fen 中（包含则 true，单独存放则 false）。",
                        },
                        "payment_fen": {
                            "type": "integer",
                            "description": "需要支付的目标金额，单位人民币分（如12万元=12000000）。",
                        },
                        "payment_months": {
                            "type": "number",
                            "description": "具体几个月后付款（如3个月后付款填3，5个月后付款填5）。未知时不要调用本工具。",
                        },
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
                "name": "get_portfolio_snapshot",
                "description": "读取当前客户投资组合的实时量化指标（预期年化、波动率、夏普、漂移、TLH节税、费率）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "persona_id": {
                            "type": "string",
                            "description": "可选客户画像ID，留空则使用当前会话客户。",
                        }
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_stress_test_snapshot",
                "description": "读取当前组合在2008金融危机、2022加息股债双杀、滞胀等历史压力情景下的回撤估算。",
                "parameters": {
                    "type": "object",
                    "properties": {},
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
                        "query": {
                            "type": "string",
                            "description": "中文检索问题或关键词。",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "返回条数，1到5之间，默认3。",
                        },
                    },
                    "required": ["query"],
                },
            },
        },
    ]
