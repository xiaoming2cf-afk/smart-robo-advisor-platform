"""
Aurelia Wealth · 曜金智投 — Strict Fiduciary Risk Approval State Machine & Portfolio Adoption Audit.

Core invariants:
  1. ZERO auto-approval on retry exhaustion (`all_passed or rev_round >= max_revisions` is FORBIDDEN).
  2. ZERO constraint relaxation by rounding or across revision rounds (only IEEE-754 1e-9 float epsilon).
  3. Direct recomputation of portfolio weights, universe membership, non-negativity/no-leverage,
     single-asset cap, equity cap, cash/liquidity availability, 95% CVaR, and 2008 stress loss.
  4. Unified approval status enum:
       - `needsInput`  (待补充信息)
       - `revising`    (重新计算中)
       - `approved`    (已通过)
       - `infeasible`  (没有可行组合)
       - `unavailable` (暂不可用)
     Only `approved` unlocks adoption (`can_adopt == True`).
  5. Backend adoption endpoint audit: verifies request ownership, portfolio SHA-256 digest,
     account version, constraint version, market snapshot freshness, re-runs all hard risk checks,
     enforces idempotency, never writes unapproved portfolios as adopted, and never connects to a
     real brokerage.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np

from ..data_universe import ASSET_IDS, ASSET_MAP, EQUITY_INDICES
from ..quant_service import compute_portfolio_metrics, evaluate_stress_scenarios

ApprovalStatus = Literal["needsInput", "revising", "approved", "infeasible", "unavailable"]

APPROVAL_STATUS_LABELS_CN: Dict[ApprovalStatus, str] = {
    "needsInput": "待补充信息",
    "revising": "重新计算中",
    "approved": "已通过",
    "infeasible": "没有可行组合",
    "unavailable": "暂不可用",
}

LEGACY_TO_UNIFIED_STATUS: Dict[str, ApprovalStatus] = {
    "APPROVED": "approved",
    "approved": "approved",
    "PASS": "approved",
    "passed": "approved",
    "VETO": "revising",
    "VETO_ROUTED_TO_ALLOCATION": "revising",
    "veto": "revising",
    "revising": "revising",
    "INFEASIBLE": "infeasible",
    "infeasible": "infeasible",
    "REJECTED": "infeasible",
    "rejected": "infeasible",
    "NEEDS_INPUT": "needsInput",
    "needs_input": "needsInput",
    "needsInput": "needsInput",
    "UNAVAILABLE": "unavailable",
    "unavailable": "unavailable",
    "ERROR": "unavailable",
}

UNIFIED_TO_LEGACY_STATUS: Dict[ApprovalStatus, str] = {
    "approved": "APPROVED",
    "revising": "VETO_ROUTED_TO_ALLOCATION",
    "infeasible": "INFEASIBLE",
    "needsInput": "NEEDS_INPUT",
    "unavailable": "UNAVAILABLE",
}

# Strict IEEE-754 floating-point epsilon ONLY — never relax business limits!
_FLOAT_EPS: float = 1e-9
_WEIGHT_SUM_TOL: float = 1e-4

_EQUITY_ASSET_IDS = {ASSET_IDS[idx] for idx in EQUITY_INDICES}
_LIQUID_CASH_ASSET_IDS = {"CASH"}
_DEFENSIVE_ASSET_IDS = {"US_BOND", "CN_BOND", "GOLD", "CASH"}

DEFAULT_ADOPTION_DB_PATH: Path = Path(__file__).resolve().parent.parent / "data_store" / "portfolio_adoptions.db"


def map_legacy_approval_status(raw_status: Any, approved_flag: Optional[bool] = None) -> ApprovalStatus:
    """Explicitly maps legacy status strings/flags to the unified 5-state ApprovalStatus enum."""
    if raw_status is not None:
        key = str(raw_status).strip()
        if key in LEGACY_TO_UNIFIED_STATUS:
            return LEGACY_TO_UNIFIED_STATUS[key]
        if key.upper() in LEGACY_TO_UNIFIED_STATUS:
            return LEGACY_TO_UNIFIED_STATUS[key.upper()]
    if approved_flag is True:
        return "approved"
    if approved_flag is False:
        return "infeasible"
    return "unavailable"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def compute_portfolio_digest(weights: Dict[str, Any]) -> str:
    """Computes a canonical SHA-256 hex digest over sorted (asset_id, weight) pairs."""
    canonical_items: List[Tuple[str, str]] = []
    for aid in sorted(weights.keys()):
        raw = weights[aid]
        if not _is_finite_number(raw):
            canonical_items.append((str(aid), "NON_FINITE"))
        else:
            canonical_items.append((str(aid), f"{float(raw):.8f}"))
    payload = json.dumps(canonical_items, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_iso_datetime(raw: Any) -> Optional[datetime]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            d = date.fromisoformat(s)
            return datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=timezone.utc)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def validate_market_snapshot(
    market_snapshot: Optional[Dict[str, Any]],
    *,
    now_utc: Optional[datetime] = None,
    max_age_days: int = 30,
    require_snapshot: bool = False,
) -> Tuple[bool, Optional[str], Optional[float]]:
    """
    Validates that market snapshot data is finite, non-null, and fresh.
    Returns (is_valid, reason_if_invalid, age_days).
    """
    if market_snapshot is None:
        if require_snapshot:
            return False, "缺少最新行情快照（market_snapshot），无法执行风控审批。", None
        return True, None, None

    if not isinstance(market_snapshot, dict):
        return False, "行情快照格式无效，无法执行风控审批。", None

    if market_snapshot.get("unavailable") is True or market_snapshot.get("status") == "unavailable":
        return False, "行情数据源当前不可用，风控审批暂停。", None

    # Check numeric fields in snapshot for NaN / Inf / None on critical indicators
    for key in ("vix", "us_cpi_yoy", "fed_funds_rate", "cn_10y_gov_yield", "us_10y_2y_spread"):
        if key in market_snapshot:
            val = market_snapshot[key]
            if val is None or not _is_finite_number(val):
                return False, f"行情快照字段 `{key}` 缺失或为非有限值（NaN/Inf），无法完成风控审批。", None

    # Check freshness via snapshot_timestamp or as_of_date
    ts_raw = market_snapshot.get("snapshot_timestamp") or market_snapshot.get("as_of_date")
    if ts_raw is None:
        if require_snapshot:
            return False, "行情快照缺少时间基准（as_of_date / snapshot_timestamp）。", None
        return True, None, None

    snap_dt = _parse_iso_datetime(ts_raw)
    if snap_dt is None:
        return False, f"行情快照时间格式无法解析：{ts_raw!r}。", None

    ref_now = now_utc or _utc_now()
    age_days = (ref_now - snap_dt).total_seconds() / 86400.0
    if age_days > float(max_age_days):
        return (
            False,
            f"行情快照已过期（距今 {age_days:.1f} 天，超过上限 {max_age_days} 天，基准日期 {ts_raw}），请刷新行情后重试。",
            round(age_days, 2),
        )
    return True, None, round(max(0.0, age_days), 2)


def _build_user_adjustable_options(failed_checks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Generates concrete, actionable user-adjustable options when a portfolio is infeasible."""
    options: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for chk in failed_checks:
        name = chk["name"]
        if name == "equity_class_cap" and name not in seen:
            seen.add(name)
            options.append(
                {
                    "constraint": name,
                    "label_cn": "调高权益类资产上限或降低目标收益预期",
                    "current_limit": chk["limit"],
                    "actual_value": chk["actual"],
                    "gap": chk["gap"],
                    "suggested_action_cn": (
                        f"当前组合权益占比 {chk['actual'] * 100:.2f}% 超出上限 {chk['limit'] * 100:.2f}%（超出 {chk['gap'] * 100:.2f}%）。"
                        "可选择：1) 降低收益目标以增配国债/货币底仓；2) 重新评估风险承受力并确认是否放宽权益上限。"
                    ),
                }
            )
        elif name == "single_asset_cap" and name not in seen:
            seen.add(name)
            options.append(
                {
                    "constraint": name,
                    "label_cn": "分散单一资产集中度或调整单资产上限",
                    "current_limit": chk["limit"],
                    "actual_value": chk["actual"],
                    "gap": chk["gap"],
                    "suggested_action_cn": (
                        f"最大单一资产权重 {chk['actual'] * 100:.2f}% 超出上限 {chk['limit'] * 100:.2f}%（超出 {chk['gap'] * 100:.2f}%）。"
                        "建议将超额仓位分散至其他低相关 ETF。"
                    ),
                }
            )
        elif name == "hard_cvar_95" and name not in seen:
            seen.add(name)
            options.append(
                {
                    "constraint": name,
                    "label_cn": "降低尾部风险敞口或延长投资期限",
                    "current_limit": chk["limit"],
                    "actual_value": chk["actual"],
                    "gap": chk["gap"],
                    "suggested_action_cn": (
                        f"组合 95% CVaR 为 {chk['actual'] * 100:.2f}%，超出硬上限 {chk['limit'] * 100:.2f}%（超出 {chk['gap'] * 100:.2f}%）。"
                        "建议增配中短债/黄金防御底仓，或重新核定风险预算。"
                    ),
                }
            )
        elif name == "stress_2008_drawdown" and name not in seen:
            seen.add(name)
            options.append(
                {
                    "constraint": name,
                    "label_cn": "增强极端危机防御垫或放宽压力测试红线",
                    "current_limit": chk["limit"],
                    "actual_value": chk["actual"],
                    "gap": chk["gap"],
                    "suggested_action_cn": (
                        f"2008 危机情景模拟回撤 {chk['actual'] * 100:.2f}% 跌破红线 {chk['limit'] * 100:.2f}%（突破幅度 {chk['gap'] * 100:.2f}%）。"
                        "建议提高主权债/黄金/现金比例，或在充分知情下调整压力容忍度。"
                    ),
                }
            )
        elif name in ("cash_availability_liquidity", "min_cash_weight") and name not in seen:
            seen.add(name)
            options.append(
                {
                    "constraint": name,
                    "label_cn": "调整近期用款日期/金额或提高现金底仓",
                    "current_limit": chk["limit"],
                    "actual_value": chk["actual"],
                    "gap": chk["gap"],
                    "suggested_action_cn": "可用流动性不足以覆盖近期用款需求，建议增加现金/货币 ETF 比例或延后非刚性用款计划。",
                }
            )
        elif name not in seen:
            seen.add(name)
            options.append(
                {
                    "constraint": name,
                    "label_cn": f"修正约束项 {name}",
                    "current_limit": chk["limit"],
                    "actual_value": chk["actual"],
                    "gap": chk["gap"],
                    "suggested_action_cn": chk.get("message_cn", f"请调整相关约束以满足 {name}。"),
                }
            )
    return options


def evaluate_portfolio_risk_approval(
    weights: Optional[Dict[str, Any]],
    fiduciary_limits: Optional[Dict[str, Any]],
    *,
    total_capital_cny: Optional[float] = 1_000_000.0,
    proposal_metrics: Optional[Dict[str, Any]] = None,
    market_snapshot: Optional[Dict[str, Any]] = None,
    revision_round: int = 0,
    max_revisions: int = 2,
    now_utc: Optional[datetime] = None,
    max_snapshot_age_days: int = 30,
    require_market_snapshot: bool = False,
) -> Dict[str, Any]:
    """
    Strictly verifies a candidate portfolio against all hard fiduciary & liquidity constraints.
    Directly recomputes all risk metrics from `weights` — NEVER trusts pre-computed claims alone
    and NEVER auto-approves when retries are exhausted.
    """
    rev_round = int(revision_round)
    max_rev = int(max_revisions)

    # 1. Check required inputs (missing -> needsInput)
    missing_inputs: List[str] = []
    if not isinstance(fiduciary_limits, dict):
        missing_inputs.append("fiduciary_compliance")
    else:
        for req_k in ("max_cvar_95", "max_equity_cap", "max_single_asset_cap", "max_stress_2008_drawdown"):
            if req_k not in fiduciary_limits or fiduciary_limits[req_k] is None:
                missing_inputs.append(req_k)

    if total_capital_cny is None:
        missing_inputs.append("total_capital_cny")

    if missing_inputs:
        return {
            "round": rev_round + 1,
            "approval_status": "needsInput",
            "approval_status_cn": APPROVAL_STATUS_LABELS_CN["needsInput"],
            "legacy_status": UNIFIED_TO_LEGACY_STATUS["needsInput"],
            "approved": False,
            "can_adopt": False,
            "all_hard_checks_passed": False,
            "hard_constraint_satisfaction_rate": 0.0,
            "checks": [],
            "failed_checks": [],
            "missing_inputs": missing_inputs,
            "stress_scenarios": [],
            "portfolio_digest": None,
            "infeasible_report": None,
            "unavailable_reason": None,
            "reason_cn": f"缺少必要风控输入参数：{', '.join(missing_inputs)}，请补充后再试。",
        }

    # Check non-finite constraint limits or capital -> unavailable
    if not _is_finite_number(total_capital_cny) or float(total_capital_cny) <= 0.0:
        return {
            "round": rev_round + 1,
            "approval_status": "unavailable",
            "approval_status_cn": APPROVAL_STATUS_LABELS_CN["unavailable"],
            "legacy_status": UNIFIED_TO_LEGACY_STATUS["unavailable"],
            "approved": False,
            "can_adopt": False,
            "all_hard_checks_passed": False,
            "hard_constraint_satisfaction_rate": 0.0,
            "checks": [],
            "failed_checks": [],
            "missing_inputs": [],
            "stress_scenarios": [],
            "portfolio_digest": None,
            "infeasible_report": None,
            "unavailable_reason": "总资金规模为非有限值或非正数，无法完成风控计算。",
            "reason_cn": "总资金规模为非有限值或非正数，无法完成风控计算。",
        }

    for lim_k in ("max_cvar_95", "max_equity_cap", "max_single_asset_cap", "max_stress_2008_drawdown"):
        if not _is_finite_number(fiduciary_limits[lim_k]):  # type: ignore[index]
            return {
                "round": rev_round + 1,
                "approval_status": "unavailable",
                "approval_status_cn": APPROVAL_STATUS_LABELS_CN["unavailable"],
                "legacy_status": UNIFIED_TO_LEGACY_STATUS["unavailable"],
                "approved": False,
                "can_adopt": False,
                "all_hard_checks_passed": False,
                "hard_constraint_satisfaction_rate": 0.0,
                "checks": [],
                "failed_checks": [],
                "missing_inputs": [],
                "stress_scenarios": [],
                "portfolio_digest": None,
                "infeasible_report": None,
                "unavailable_reason": f"风控限额 `{lim_k}` 含非有限值（NaN/Inf），审批暂不可用。",
                "reason_cn": f"风控限额 `{lim_k}` 含非有限值（NaN/Inf），审批暂不可用。",
            }

    # 2. Validate market snapshot freshness & finiteness (stale/NaN -> unavailable)
    snap_ok, snap_err, snap_age = validate_market_snapshot(
        market_snapshot,
        now_utc=now_utc,
        max_age_days=max_snapshot_age_days,
        require_snapshot=require_market_snapshot,
    )
    if not snap_ok:
        return {
            "round": rev_round + 1,
            "approval_status": "unavailable",
            "approval_status_cn": APPROVAL_STATUS_LABELS_CN["unavailable"],
            "legacy_status": UNIFIED_TO_LEGACY_STATUS["unavailable"],
            "approved": False,
            "can_adopt": False,
            "all_hard_checks_passed": False,
            "hard_constraint_satisfaction_rate": 0.0,
            "checks": [],
            "failed_checks": [],
            "missing_inputs": [],
            "stress_scenarios": [],
            "portfolio_digest": compute_portfolio_digest(weights) if isinstance(weights, dict) and weights else None,
            "infeasible_report": None,
            "unavailable_reason": snap_err,
            "market_snapshot_age_days": snap_age,
            "reason_cn": snap_err,
        }

    # 3. Validate weights presence & finiteness
    if not isinstance(weights, dict) or len(weights) == 0:
        return {
            "round": rev_round + 1,
            "approval_status": "unavailable",
            "approval_status_cn": APPROVAL_STATUS_LABELS_CN["unavailable"],
            "legacy_status": UNIFIED_TO_LEGACY_STATUS["unavailable"],
            "approved": False,
            "can_adopt": False,
            "all_hard_checks_passed": False,
            "hard_constraint_satisfaction_rate": 0.0,
            "checks": [],
            "failed_checks": [],
            "missing_inputs": [],
            "stress_scenarios": [],
            "portfolio_digest": None,
            "infeasible_report": None,
            "unavailable_reason": "候选组合权重为空，无法执行风控审计。",
            "reason_cn": "候选组合权重为空，无法执行风控审计。",
        }

    non_finite_assets = [str(aid) for aid, val in weights.items() if not _is_finite_number(val)]
    if non_finite_assets:
        reason = f"候选组合权重存在非有限值（NaN/Inf/None）：{', '.join(sorted(non_finite_assets))}。"
        return {
            "round": rev_round + 1,
            "approval_status": "unavailable",
            "approval_status_cn": APPROVAL_STATUS_LABELS_CN["unavailable"],
            "legacy_status": UNIFIED_TO_LEGACY_STATUS["unavailable"],
            "approved": False,
            "can_adopt": False,
            "all_hard_checks_passed": False,
            "hard_constraint_satisfaction_rate": 0.0,
            "checks": [],
            "failed_checks": [],
            "missing_inputs": [],
            "stress_scenarios": [],
            "portfolio_digest": compute_portfolio_digest(weights),
            "infeasible_report": None,
            "unavailable_reason": reason,
            "reason_cn": reason,
        }

    # Also check proposal_metrics for NaN/Inf if provided
    proposal_cvar_val: Optional[float] = None
    if isinstance(proposal_metrics, dict) and "scenarioCvar95" in proposal_metrics:
        raw_sc = proposal_metrics["scenarioCvar95"]
        if raw_sc is not None:
            if not _is_finite_number(raw_sc):
                reason = "候选方案提供的 scenarioCvar95 为非有限值（NaN/Inf），审批暂不可用。"
                return {
                    "round": rev_round + 1,
                    "approval_status": "unavailable",
                    "approval_status_cn": APPROVAL_STATUS_LABELS_CN["unavailable"],
                    "legacy_status": UNIFIED_TO_LEGACY_STATUS["unavailable"],
                    "approved": False,
                    "can_adopt": False,
                    "all_hard_checks_passed": False,
                    "hard_constraint_satisfaction_rate": 0.0,
                    "checks": [],
                    "failed_checks": [],
                    "missing_inputs": [],
                    "stress_scenarios": [],
                    "portfolio_digest": compute_portfolio_digest(weights),
                    "infeasible_report": None,
                    "unavailable_reason": reason,
                    "reason_cn": reason,
                }
            proposal_cvar_val = abs(float(raw_sc))

    # 4. Direct recomputation from candidate weights
    clean_weights: Dict[str, float] = {str(k): float(v) for k, v in weights.items()}
    unknown_assets = sorted(aid for aid in clean_weights if aid not in ASSET_MAP)

    # Full canonical weight map for universe assets
    full_weights: Dict[str, float] = {aid: clean_weights.get(aid, 0.0) for aid in ASSET_IDS}
    sum_w = float(sum(clean_weights.values()))
    min_w = float(min(clean_weights.values()))
    max_w = float(max(clean_weights.values()))
    eq_actual = float(sum(full_weights[aid] for aid in _EQUITY_ASSET_IDS))
    cash_actual = float(sum(full_weights[aid] for aid in _LIQUID_CASH_ASSET_IDS))
    def_actual = float(sum(full_weights[aid] for aid in _DEFENSIVE_ASSET_IDS))

    # Recompute metrics & stress scenarios directly from full_weights
    recomputed_metrics = compute_portfolio_metrics(full_weights)
    if not all(
        _is_finite_number(recomputed_metrics.get(k))
        for k in ("expectedReturn", "volatility", "sharpe", "cvar95")
    ):
        reason = "风险指标重算结果含非有限值（NaN/Inf），审批暂不可用。"
        return {
            "round": rev_round + 1,
            "approval_status": "unavailable",
            "approval_status_cn": APPROVAL_STATUS_LABELS_CN["unavailable"],
            "legacy_status": UNIFIED_TO_LEGACY_STATUS["unavailable"],
            "approved": False,
            "can_adopt": False,
            "all_hard_checks_passed": False,
            "hard_constraint_satisfaction_rate": 0.0,
            "checks": [],
            "failed_checks": [],
            "missing_inputs": [],
            "stress_scenarios": [],
            "portfolio_digest": compute_portfolio_digest(clean_weights),
            "infeasible_report": None,
            "unavailable_reason": reason,
            "reason_cn": reason,
        }

    stress_results = evaluate_stress_scenarios(full_weights, total_capital=float(total_capital_cny))
    gfc_res = next(s for s in stress_results if s["scenarioId"] == "GFC_2008")

    # Stricter of recomputed analytical CVaR95 and proposal scenario CVaR95
    recomputed_cvar = abs(float(recomputed_metrics["cvar95"]))
    cvar_actual = max(recomputed_cvar, proposal_cvar_val) if proposal_cvar_val is not None else recomputed_cvar

    cvar_limit = abs(float(fiduciary_limits["max_cvar_95"]))  # type: ignore[index]
    eq_limit = float(fiduciary_limits["max_equity_cap"])  # type: ignore[index]
    single_limit = float(fiduciary_limits["max_single_asset_cap"])  # type: ignore[index]
    gfc_actual = float(gfc_res["portfolioReturn"])  # negative
    gfc_limit = float(fiduciary_limits["max_stress_2008_drawdown"])  # negative

    checks: List[Dict[str, Any]] = []

    # Check A: Asset universe membership
    univ_passed = len(unknown_assets) == 0
    checks.append(
        {
            "name": "asset_universe_membership",
            "passed": univ_passed,
            "actual": len(unknown_assets),
            "limit": 0,
            "gap": float(len(unknown_assets)),
            "unit": "count",
            "message_cn": (
                "全部资产均属于合规标的池。"
                if univ_passed
                else f"存在非标的池资产：{', '.join(unknown_assets)}。"
            ),
        }
    )

    # Check B: Non-negative / no-short / no-leverage weight check
    non_neg_passed = min_w >= -_FLOAT_EPS and sum_w <= 1.0 + _WEIGHT_SUM_TOL
    non_neg_gap = max(0.0, -min_w) + max(0.0, sum_w - 1.0)
    checks.append(
        {
            "name": "non_negative_no_leverage",
            "passed": non_neg_passed,
            "actual": round(min_w, 6),
            "limit": 0.0,
            "gap": round(non_neg_gap, 6),
            "unit": "weight",
            "message_cn": (
                "无负权重与杠杆敞口。"
                if non_neg_passed
                else f"检测到负权重（最小权重 {min_w:.4f}）或杠杆（总权重 {sum_w:.4f}）。"
            ),
        }
    )

    # Check C: Weight sum == 1.0
    sum_gap = abs(sum_w - 1.0)
    sum_passed = sum_gap <= _WEIGHT_SUM_TOL
    checks.append(
        {
            "name": "budget_sum_one",
            "passed": sum_passed,
            "actual": round(sum_w, 6),
            "limit": 1.0,
            "gap": round(0.0 if sum_passed else sum_gap, 6),
            "unit": "weight",
            "message_cn": (
                "权重归一化满足 100%。"
                if sum_passed
                else f"权重和为 {sum_w:.6f}，偏离 1.0 达 {sum_gap:.6f}。"
            ),
        }
    )

    # Check D: Single-asset cap (STRICT: zero rounding relaxation!)
    single_gap = max(0.0, max_w - single_limit)
    single_passed = max_w <= single_limit + _FLOAT_EPS
    checks.append(
        {
            "name": "single_asset_cap",
            "passed": single_passed,
            "actual": round(max_w, 6),
            "limit": round(single_limit, 6),
            "gap": round(0.0 if single_passed else single_gap, 6),
            "unit": "ratio",
            "message_cn": (
                f"单资产最大权重 {max_w:.2%} <= 上限 {single_limit:.2%}。"
                if single_passed
                else f"单资产最大权重 {max_w:.2%} 超出上限 {single_limit:.2%}（超出 {single_gap:.2%}）。"
            ),
        }
    )

    # Check E: Equity class cap (STRICT: zero rounding relaxation!)
    eq_gap = max(0.0, eq_actual - eq_limit)
    eq_passed = eq_actual <= eq_limit + _FLOAT_EPS
    checks.append(
        {
            "name": "equity_class_cap",
            "passed": eq_passed,
            "actual": round(eq_actual, 6),
            "limit": round(eq_limit, 6),
            "gap": round(0.0 if eq_passed else eq_gap, 6),
            "unit": "ratio",
            "message_cn": (
                f"权益总仓位 {eq_actual:.2%} <= 上限 {eq_limit:.2%}。"
                if eq_passed
                else f"权益总仓位 {eq_actual:.2%} 超出上限 {eq_limit:.2%}（超出 {eq_gap:.2%}）。"
            ),
        }
    )

    # Check F: 95% CVaR hard cap (STRICT: zero rounding relaxation!)
    cvar_gap = max(0.0, cvar_actual - cvar_limit)
    cvar_passed = cvar_actual <= cvar_limit + _FLOAT_EPS
    checks.append(
        {
            "name": "hard_cvar_95",
            "passed": cvar_passed,
            "actual": round(cvar_actual, 6),
            "limit": round(cvar_limit, 6),
            "gap": round(0.0 if cvar_passed else cvar_gap, 6),
            "unit": "ratio",
            "message_cn": (
                f"95% CVaR {cvar_actual:.2%} <= 硬上限 {cvar_limit:.2%}。"
                if cvar_passed
                else f"95% CVaR {cvar_actual:.2%} 超出硬上限 {cvar_limit:.2%}（超出 {cvar_gap:.2%}）。"
            ),
        }
    )

    # Check G: 2008 GFC stress drawdown floor (STRICT: zero rounding relaxation!)
    gfc_gap = max(0.0, gfc_limit - gfc_actual)
    gfc_passed = gfc_actual >= gfc_limit - _FLOAT_EPS
    checks.append(
        {
            "name": "stress_2008_drawdown",
            "passed": gfc_passed,
            "actual": round(gfc_actual, 6),
            "limit": round(gfc_limit, 6),
            "gap": round(0.0 if gfc_passed else gfc_gap, 6),
            "unit": "ratio",
            "message_cn": (
                f"2008 危机压力回撤 {gfc_actual:.2%} >= 红线 {gfc_limit:.2%}。"
                if gfc_passed
                else f"2008 危机压力回撤 {gfc_actual:.2%} 跌破红线 {gfc_limit:.2%}（突破 {gfc_gap:.2%}）。"
            ),
        }
    )

    # Optional Check H: Cash availability / liquidity floor when specified
    min_cash_w = fiduciary_limits.get("min_cash_weight")  # type: ignore[union-attr]
    req_cash_cny = fiduciary_limits.get("required_cash_cny")  # type: ignore[union-attr]
    if min_cash_w is not None and _is_finite_number(min_cash_w):
        min_c = float(min_cash_w)
        c_gap = max(0.0, min_c - cash_actual)
        c_passed = cash_actual >= min_c - _FLOAT_EPS
        checks.append(
            {
                "name": "min_cash_weight",
                "passed": c_passed,
                "actual": round(cash_actual, 6),
                "limit": round(min_c, 6),
                "gap": round(0.0 if c_passed else c_gap, 6),
                "unit": "ratio",
                "message_cn": (
                    f"现金底仓 {cash_actual:.2%} >= 最低要求 {min_c:.2%}。"
                    if c_passed
                    else f"现金底仓 {cash_actual:.2%} 低于最低要求 {min_c:.2%}（缺口 {c_gap:.2%}）。"
                ),
            }
        )
    if req_cash_cny is not None and _is_finite_number(req_cash_cny) and float(req_cash_cny) > 0:
        avail_cash_cny = cash_actual * float(total_capital_cny)
        req_c = float(req_cash_cny)
        liq_gap = max(0.0, req_c - avail_cash_cny)
        liq_passed = avail_cash_cny >= req_c - 1e-6
        checks.append(
            {
                "name": "cash_availability_liquidity",
                "passed": liq_passed,
                "actual": round(avail_cash_cny, 2),
                "limit": round(req_c, 2),
                "gap": round(0.0 if liq_passed else liq_gap, 2),
                "unit": "cny",
                "message_cn": (
                    f"可用高流动性现金 {avail_cash_cny:,.2f} 元 >= 到期用款需求 {req_c:,.2f} 元。"
                    if liq_passed
                    else f"可用高流动性现金 {avail_cash_cny:,.2f} 元低于用款需求 {req_c:,.2f} 元（缺口 {liq_gap:,.2f} 元）。"
                ),
            }
        )

    failed = [c for c in checks if not c["passed"]]
    all_passed = len(failed) == 0
    sat_rate = round(sum(1 for c in checks if c["passed"]) / max(1, len(checks)), 4)
    digest = compute_portfolio_digest(clean_weights)

    # 5. State machine decision (NEVER auto-approve on rev_round >= max_revisions!)
    if all_passed:
        status: ApprovalStatus = "approved"
        infeasible_report = None
        reason_cn = f"全部 {len(checks)}/{len(checks)} 项硬风控约束严格通过，允许采纳。"
    elif rev_round < max_rev:
        status = "revising"
        infeasible_report = None
        reason_cn = (
            f"第 {rev_round + 1} 轮风控审核未通过（{len(failed)}/{len(checks)} 项超限），"
            "已驳回至配置引擎重新求解。"
        )
    else:
        status = "infeasible"
        infeasible_report = {
            "termination_reason": "retry_exhausted_constraints_unmet",
            "rounds_attempted": rev_round + 1,
            "max_revisions": max_rev,
            "failed_constraints": [
                {
                    "name": c["name"],
                    "actual": c["actual"],
                    "limit": c["limit"],
                    "gap": c["gap"],
                    "unit": c["unit"],
                    "message_cn": c["message_cn"],
                }
                for c in failed
            ],
            "user_adjustable_options": _build_user_adjustable_options(failed),
        }
        reason_cn = (
            f"经过 {rev_round + 1} 轮求解后仍有 {len(failed)} 项硬约束未满足，判定为没有可行组合（infeasible），禁止采纳。"
        )

    return {
        "round": rev_round + 1,
        "approval_status": status,
        "approval_status_cn": APPROVAL_STATUS_LABELS_CN[status],
        "legacy_status": UNIFIED_TO_LEGACY_STATUS[status],
        "approved": status == "approved",
        "can_adopt": status == "approved",
        "all_hard_checks_passed": all_passed,
        "hard_constraint_satisfaction_rate": sat_rate,
        "checks": checks,
        "failed_checks": failed,
        "missing_inputs": [],
        "stress_scenarios": stress_results,
        "recomputed_metrics": {
            "expectedReturn": recomputed_metrics["expectedReturn"],
            "volatility": recomputed_metrics["volatility"],
            "sharpe": recomputed_metrics["sharpe"],
            "cvar95_analytical": recomputed_cvar,
            "cvar95_effective": cvar_actual,
            "equity_weight": round(eq_actual, 6),
            "defensive_weight": round(def_actual, 6),
            "cash_weight": round(cash_actual, 6),
            "max_single_weight": round(max_w, 6),
            "sum_weights": round(sum_w, 6),
        },
        "portfolio_digest": digest,
        "infeasible_report": infeasible_report,
        "unavailable_reason": None,
        "market_snapshot_age_days": snap_age,
        "reason_cn": reason_cn,
    }


# ---------------------------------------------------------------------------
# Backend Portfolio Adoption Audit & Idempotency Store
# ---------------------------------------------------------------------------

class PortfolioAdoptionError(Exception):
    """Structured domain error for rejected portfolio adoption requests."""

    def __init__(self, status_code: int, code: str, message_cn: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message_cn)
        self.status_code = status_code
        self.code = code
        self.message_cn = message_cn
        self.details = details or {}


class PortfolioAdoptionStore:
    """
    SQLite WAL-mode audit store for portfolio proposals & idempotent adoptions.
    Strictly advisory-plan only (`brokerage_connected = False`); never writes unapproved portfolios as adopted.
    """

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path: Path = Path(db_path) if db_path is not None else DEFAULT_ADOPTION_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA synchronous=NORMAL;")
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS account_versions (
                    owner_id TEXT PRIMARY KEY,
                    account_version INTEGER NOT NULL DEFAULT 1,
                    constraint_version INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_proposals (
                    proposal_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    portfolio_digest TEXT NOT NULL,
                    approval_status TEXT NOT NULL,
                    account_version INTEGER NOT NULL,
                    constraint_version INTEGER NOT NULL,
                    weights_json TEXT NOT NULL,
                    fiduciary_limits_json TEXT NOT NULL,
                    market_snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_adoptions (
                    adoption_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    proposal_id TEXT,
                    owner_id TEXT NOT NULL,
                    portfolio_digest TEXT NOT NULL,
                    account_version INTEGER NOT NULL,
                    constraint_version INTEGER NOT NULL,
                    weights_json TEXT NOT NULL,
                    audit_snapshot_json TEXT NOT NULL,
                    brokerage_connected INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def get_versions(self, owner_id: str) -> Dict[str, int]:
        with self._connect() as con:
            row = con.execute(
                "SELECT account_version, constraint_version FROM account_versions WHERE owner_id = ?",
                (owner_id,),
            ).fetchone()
            if row is None:
                now = _utc_now_iso()
                con.execute(
                    "INSERT OR IGNORE INTO account_versions (owner_id, account_version, constraint_version, updated_at) VALUES (?, 1, 1, ?)",
                    (owner_id, now),
                )
                return {"account_version": 1, "constraint_version": 1}
            return {
                "account_version": int(row["account_version"]),
                "constraint_version": int(row["constraint_version"]),
            }

    def bump_versions(
        self,
        owner_id: str,
        *,
        bump_account: bool = False,
        bump_constraint: bool = False,
    ) -> Dict[str, int]:
        cur = self.get_versions(owner_id)
        new_acc = cur["account_version"] + (1 if bump_account else 0)
        new_con = cur["constraint_version"] + (1 if bump_constraint else 0)
        with self._connect() as con:
            con.execute(
                "UPDATE account_versions SET account_version = ?, constraint_version = ?, updated_at = ? WHERE owner_id = ?",
                (new_acc, new_con, _utc_now_iso(), owner_id),
            )
        return {"account_version": new_acc, "constraint_version": new_con}

    def register_proposal(
        self,
        *,
        owner_id: str,
        weights: Dict[str, float],
        approval_status: ApprovalStatus,
        fiduciary_limits: Dict[str, Any],
        market_snapshot: Dict[str, Any],
        proposal_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        vers = self.get_versions(owner_id)
        pid = proposal_id or f"prop-{uuid.uuid4().hex[:12]}"
        digest = compute_portfolio_digest(weights)
        now = _utc_now_iso()
        with self._connect() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO portfolio_proposals (
                    proposal_id, owner_id, portfolio_digest, approval_status,
                    account_version, constraint_version, weights_json,
                    fiduciary_limits_json, market_snapshot_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    owner_id,
                    digest,
                    approval_status,
                    vers["account_version"],
                    vers["constraint_version"],
                    json.dumps(weights, ensure_ascii=False),
                    json.dumps(fiduciary_limits, ensure_ascii=False),
                    json.dumps(market_snapshot, ensure_ascii=False),
                    now,
                ),
            )
        return {
            "proposal_id": pid,
            "owner_id": owner_id,
            "portfolio_digest": digest,
            "approval_status": approval_status,
            "account_version": vers["account_version"],
            "constraint_version": vers["constraint_version"],
            "created_at": now,
        }

    def count_adoptions(self, owner_id: Optional[str] = None) -> int:
        with self._connect() as con:
            if owner_id is None:
                row = con.execute("SELECT COUNT(*) AS cnt FROM portfolio_adoptions").fetchone()
            else:
                row = con.execute(
                    "SELECT COUNT(*) AS cnt FROM portfolio_adoptions WHERE owner_id = ?",
                    (owner_id,),
                ).fetchone()
            return int(row["cnt"]) if row else 0

    def adopt_portfolio(
        self,
        *,
        owner_id: str,
        weights: Dict[str, Any],
        portfolio_digest: str,
        account_version: int,
        constraint_version: int,
        idempotency_key: str,
        fiduciary_limits: Dict[str, Any],
        market_snapshot: Optional[Dict[str, Any]],
        total_capital_cny: float = 1_000_000.0,
        proposal_id: Optional[str] = None,
        claimed_approval_status: Optional[str] = None,
        now_utc: Optional[datetime] = None,
        max_snapshot_age_days: int = 30,
    ) -> Dict[str, Any]:
        """
        Strictly verifies and records an advisory portfolio adoption.
        Rejects any unapproved, tampered, stale, cross-owner, or constraint-violating request.
        Duplicate submissions with the same idempotency_key & digest return the existing record once.
        """
        if not idempotency_key or not str(idempotency_key).strip():
            raise PortfolioAdoptionError(400, "MISSING_IDEMPOTENCY_KEY", "缺少幂等键 idempotency_key。")

        with self._lock:
            # 1. Recompute digest from submitted weights & verify tamper resistance
            actual_digest = compute_portfolio_digest(weights)
            if actual_digest != str(portfolio_digest).strip():
                raise PortfolioAdoptionError(
                    409,
                    "PORTFOLIO_DIGEST_MISMATCH",
                    "组合权重摘要（portfolio_digest）与提交权重不匹配，疑似参数被篡改，拒绝采纳。",
                    {"expected_digest": actual_digest, "submitted_digest": portfolio_digest},
                )

            # 2. Idempotency check (must happen atomically under lock)
            with self._connect() as con:
                existing = con.execute(
                    "SELECT * FROM portfolio_adoptions WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    if existing["owner_id"] != owner_id or existing["portfolio_digest"] != actual_digest:
                        raise PortfolioAdoptionError(
                            409,
                            "IDEMPOTENCY_KEY_CONFLICT",
                            "幂等键已被其他用户或不同组合使用，拒绝重复提交。",
                        )
                    return {
                        "adoption_id": existing["adoption_id"],
                        "idempotency_key": existing["idempotency_key"],
                        "proposal_id": existing["proposal_id"],
                        "owner_id": existing["owner_id"],
                        "portfolio_digest": existing["portfolio_digest"],
                        "account_version": int(existing["account_version"]),
                        "constraint_version": int(existing["constraint_version"]),
                        "approval_status": "approved",
                        "approval_status_cn": APPROVAL_STATUS_LABELS_CN["approved"],
                        "adopted": True,
                        "idempotent_replay": True,
                        "applied_count": 1,
                        "brokerage_connected": False,
                        "execution_mode": "advisory_plan_only",
                        "adopted_at": existing["created_at"],
                    }

                # 3. Proposal ownership & server-side approval check (if proposal_id provided)
                if proposal_id:
                    prop = con.execute(
                        "SELECT * FROM portfolio_proposals WHERE proposal_id = ?",
                        (proposal_id,),
                    ).fetchone()
                    if prop is None:
                        raise PortfolioAdoptionError(
                            404,
                            "PROPOSAL_NOT_FOUND",
                            f"未找到对应审批方案 `{proposal_id}`，拒绝采纳。",
                        )
                    if prop["owner_id"] != owner_id:
                        raise PortfolioAdoptionError(
                            403,
                            "REQUEST_OWNERSHIP_MISMATCH",
                            "无权采纳其他投资者的组合方案（归属校验失败）。",
                        )
                    if prop["approval_status"] != "approved":
                        raise PortfolioAdoptionError(
                            409,
                            "PROPOSAL_NOT_APPROVED",
                            f"方案当前状态为 `{prop['approval_status']}`，仅 `approved` 状态允许采纳。",
                            {"approval_status": prop["approval_status"]},
                        )
                    if prop["portfolio_digest"] != actual_digest:
                        raise PortfolioAdoptionError(
                            409,
                            "PROPOSAL_DIGEST_MISMATCH",
                            "提交权重与已审批方案的摘要不一致，拒绝采纳。",
                        )

            # 4. Reject explicit non-approved status claims
            if claimed_approval_status is not None:
                mapped = map_legacy_approval_status(claimed_approval_status)
                if mapped != "approved":
                    raise PortfolioAdoptionError(
                        409,
                        "UNAPPROVED_STATUS",
                        f"状态 `{mapped}`（{APPROVAL_STATUS_LABELS_CN[mapped]}）不可采纳，仅 `approved` 允许采纳。",
                    )

            # 5. Account version & constraint version check
            cur_vers = self.get_versions(owner_id)
            if int(account_version) != cur_vers["account_version"]:
                raise PortfolioAdoptionError(
                    409,
                    "ACCOUNT_VERSION_MISMATCH",
                    f"账户版本已变更（提交 v{account_version}，当前 v{cur_vers['account_version']}），请重新测算审批。",
                    {"submitted": account_version, "current": cur_vers["account_version"]},
                )
            if int(constraint_version) != cur_vers["constraint_version"]:
                raise PortfolioAdoptionError(
                    409,
                    "CONSTRAINT_VERSION_MISMATCH",
                    f"风险约束版本已变更（提交 v{constraint_version}，当前 v{cur_vers['constraint_version']}），请重新测算审批。",
                    {"submitted": constraint_version, "current": cur_vers["constraint_version"]},
                )

            # 6. Independent re-verification of market snapshot freshness & ALL hard risk checks
            recheck = evaluate_portfolio_risk_approval(
                weights=weights,
                fiduciary_limits=fiduciary_limits,
                total_capital_cny=total_capital_cny,
                market_snapshot=market_snapshot,
                revision_round=0,
                max_revisions=0,
                now_utc=now_utc,
                max_snapshot_age_days=max_snapshot_age_days,
                require_market_snapshot=True,
            )
            if recheck["approval_status"] != "approved":
                raise PortfolioAdoptionError(
                    409,
                    f"RISK_RECHECK_{recheck['approval_status'].upper()}",
                    f"后端风控复核未通过（状态：{recheck['approval_status']} / {recheck['approval_status_cn']}）：{recheck['reason_cn']}",
                    {
                        "approval_status": recheck["approval_status"],
                        "failed_checks": recheck["failed_checks"],
                        "unavailable_reason": recheck.get("unavailable_reason"),
                        "missing_inputs": recheck.get("missing_inputs"),
                    },
                )

            # 7. Persist adoption record (advisory plan only, never connects to real brokerage)
            adoption_id = f"adopt-{uuid.uuid4().hex[:12]}"
            now_iso = _utc_now_iso()
            with self._connect() as con:
                con.execute(
                    """
                    INSERT INTO portfolio_adoptions (
                        adoption_id, idempotency_key, proposal_id, owner_id,
                        portfolio_digest, account_version, constraint_version,
                        weights_json, audit_snapshot_json, brokerage_connected, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        adoption_id,
                        idempotency_key,
                        proposal_id,
                        owner_id,
                        actual_digest,
                        int(account_version),
                        int(constraint_version),
                        json.dumps(weights, ensure_ascii=False),
                        json.dumps(recheck, ensure_ascii=False),
                        now_iso,
                    ),
                )

            return {
                "adoption_id": adoption_id,
                "idempotency_key": idempotency_key,
                "proposal_id": proposal_id,
                "owner_id": owner_id,
                "portfolio_digest": actual_digest,
                "account_version": int(account_version),
                "constraint_version": int(constraint_version),
                "approval_status": "approved",
                "approval_status_cn": APPROVAL_STATUS_LABELS_CN["approved"],
                "adopted": True,
                "idempotent_replay": False,
                "applied_count": 1,
                "brokerage_connected": False,
                "execution_mode": "advisory_plan_only",
                "risk_recheck": recheck,
                "adopted_at": now_iso,
            }


_DEFAULT_ADOPTION_STORE: Optional[PortfolioAdoptionStore] = None
_STORE_LOCK = threading.Lock()


def get_default_adoption_store() -> PortfolioAdoptionStore:
    global _DEFAULT_ADOPTION_STORE
    with _STORE_LOCK:
        if _DEFAULT_ADOPTION_STORE is None:
            _DEFAULT_ADOPTION_STORE = PortfolioAdoptionStore()
        return _DEFAULT_ADOPTION_STORE
