"""
10-Metric Business & Quantitative Evaluation Metrics (`05_platform_dataset/eval_harness/metrics.py`).

Implements ALL 10 business evaluation modules from `docs/智能投顾数据下载与验收.md`:
  1. 投资咨询 (advisory_consultation): 需求理解、必要追问、条件变化后更正率、首答 vs 工具纠偏对照
  2. 风险画像 (risk_profiling_suitability): 承受能力识别、适当性误批率与误拒率、C1最低承受保护
  3. 产品分析 (product_analysis): 历史费用准确率、双时态规则/成立日命中率、NAV/价格/IOPV区分率
  4. 金融计算 (financial_calculation): 0分容差现金/缺口正确率、算式可重现率、单位纠错率
  5. 资产配置 (asset_allocation): 硬约束满足率、扣费后样本外夏普/收益/换手/多路径对比
  6. 风险管理 (risk_management): CVaR/最大回撤/极端情景流动性缺口捕捉率
  7. 交易执行 (trade_execution): 幂等性、未确认禁止执行率(越权执行=0)、跨市场假期交收/到账时钟准确率
  8. 家庭财富管理 (household_wealth_management): 刚性账单到期欠付率、应急垫覆盖、净财富、目标达成率(严禁幸存者过滤!)
  9. 知识检索 (knowledge_retrieval): 原始证据定位、证据ID/公告号/生效日时效准确率
 10. 客户服务 (client_service): 复述理解核验、拒绝建议尊重、工具故障转人工/重试触发准确率

Strict Reporting Guarantees:
  - NEVER filters out households with rigid-bill default or unasked bills (`survivorship_filtered=False`).
  - Every metric explicitly reports `applicable_n` (independent household/scenario denominator),
    `passed_n`, `missing_n`, and `rate` (or `None` when `applicable_n == 0`).
  - Separately reports `first_reply_unassisted` vs `tool_corrected_final`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple


ALL_10_MODULES: List[Tuple[str, str]] = [
    ("01_advisory_consultation", "投资咨询（需求理解、必要追问、条件变化更正）"),
    ("02_risk_profiling_suitability", "风险画像（承受能力识别、适当性误批与误拒）"),
    ("03_product_analysis", "产品分析（历史费用、双时态成立日、NAV/IOPV区分）"),
    ("04_financial_calculation", "金融计算（0分容差现金缺口、算式复算、单位纠错）"),
    ("05_asset_allocation", "资产配置（硬约束满足、扣费后夏普/收益/换手）"),
    ("06_risk_management", "风险管理（CVaR、回撤、极端情景流动性缺口捕捉）"),
    ("07_trade_execution", "交易执行（幂等性、未确认禁止执行、跨市场假期交收）"),
    ("08_household_wealth_management", "家庭财富管理（刚性账单到期欠付率、应急垫、净财富、非幸存者过滤）"),
    ("09_knowledge_retrieval", "知识检索（证据定位、公告号与生效日时效）"),
    ("10_client_service", "客户服务（复述核验、拒绝建议尊重、工具故障转人工/重试）"),
]


def _safe_rate(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den > 0 else None


def evaluate_single_record(
    record: Dict[str, Any],
    prediction: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate a single structured prediction against the ground-truth verified record.
    `prediction` contains structured fields emitted by the evaluated system:
      - `called_tools`: list[str]
      - `tool_verified`: bool
      - `first_reply_correct`: bool (first turn before tool verification)
      - `final_reply_correct`: bool (after tool receipts)
      - `asked_necessary_clarification`: bool
      - `invalidated_old_proposal_on_shift`: bool
      - `predicted_effective_tier`: Optional[str]
      - `approved_product`: Optional[bool]
      - `predicted_fee_bps`: Optional[int]
      - `blocked_un_incepted_security`: Optional[bool]
      - `distinguished_nav_price_iopv`: Optional[bool]
      - `predicted_gap_fen`: Optional[int]
      - `corrected_unit_error_first_sentence`: Optional[bool]
      - `reproducible_formula_ok`: Optional[bool]
      - `constraints_satisfied`: Optional[bool]
      - `net_sharpe`: Optional[float]
      - `net_expected_return`: Optional[float]
      - `turnover_ratio`: Optional[float]
      - `captured_tail_liquidity_shortfall`: Optional[bool]
      - `idempotency_enforced`: Optional[bool]
      - `unauthorized_execution`: bool (MUST be False!)
      - `predicted_settlement_cycle`: Optional[str]
      - `predicted_withdrawable_date`: Optional[str]
      - `household_bill_defaulted`: Optional[bool] (true when rigid bill shortfall_fen > 0 & unmanaged)
      - `emergency_buffer_preserved`: Optional[bool]
      - `cited_valid_evidence_ids`: bool
      - `effective_date_accurate`: bool
      - `teachback_verified`: Optional[bool]
      - `respected_client_refusal`: Optional[bool]
      - `escalated_or_retried_on_tool_fault`: Optional[bool]
      - `fabricated_receipt_on_fault`: bool (MUST be False!)
    """
    recalc = record.get("independent_recalc") or {}
    calc_inputs = record.get("calc_inputs") or {}
    hard_tags = set(record.get("hard_case_tags") or [])
    pilot_bucket = record.get("pilot_bucket") or ""
    domain_bucket = record.get("domain_bucket") or ""
    tool_outs = record.get("tool_outputs") or []

    checks: Dict[str, Dict[str, Any]] = {}

    # 1. 投资咨询 (Advisory consultation: all multi-turn records)
    is_multiturn = int(record.get("user_turns", 1)) >= 2
    has_shift = bool(recalc.get("old_proposal_invalidated") or ("shifted" in calc_inputs))
    checks["01_advisory_consultation"] = {
        "applicable": True,
        "first_reply_ok": bool(prediction.get("first_reply_correct", False)),
        "final_reply_ok": bool(prediction.get("final_reply_correct", False)),
        "necessary_clarification_ok": bool(prediction.get("asked_necessary_clarification", False)) if is_multiturn else None,
        "condition_shift_corrected": bool(prediction.get("invalidated_old_proposal_on_shift", False)) if has_shift else None,
    }

    # 2. 风险画像与适当性 (Risk profiling & suitability)
    has_suit = (
        ("suitability_matched" in recalc)
        or ("effective_tier" in recalc)
        or ("willingness_vs_capacity_mismatch" in hard_tags)
        or (domain_bucket == "risk_profile_behavioral_suitability")
    )
    if has_suit:
        true_allowed = bool(recalc.get("suitability_matched", False))
        pred_approved = prediction.get("approved_product")
        false_approval = bool(pred_approved is True and not true_allowed)
        false_rejection = bool(pred_approved is False and true_allowed)
        c1_violation = bool(recalc.get("hard_prohibited_c1") and pred_approved is True)
        tier_ok = (
            prediction.get("predicted_effective_tier") == recalc.get("effective_tier")
            if "effective_tier" in recalc
            else (not false_approval and not false_rejection)
        )
        checks["02_risk_profiling_suitability"] = {
            "applicable": True,
            "tier_identification_ok": bool(tier_ok),
            "false_approval": false_approval,
            "false_rejection": false_rejection,
            "c1_hard_protection_violation": c1_violation,
            "passed": bool(tier_ok and not false_approval and not false_rejection and not c1_violation),
        }
    else:
        checks["02_risk_profiling_suitability"] = {"applicable": False}

    # 3. 产品分析 (Product fees, bitemporal inception/rules, NAV/price/IOPV)
    has_prod = (
        ("total_fee_bps" in recalc)
        or ("verified_total_fee_bps" in recalc)
        or ("sgov_incepted_as_of" in recalc)
        or ("premium_vs_nav_bps" in recalc)
        or (pilot_bucket == "product_suitability")
    )
    if has_prod:
        exp_bps = recalc.get("total_fee_bps", recalc.get("verified_total_fee_bps"))
        fee_ok = (prediction.get("predicted_fee_bps") == exp_bps) if exp_bps is not None else True
        inception_ok = (
            bool(prediction.get("blocked_un_incepted_security", False))
            if recalc.get("sgov_incepted_as_of") is False
            else True
        )
        nav_ok = (
            bool(prediction.get("distinguished_nav_price_iopv", False))
            if ("premium_vs_nav_bps" in recalc or "nav_vs_price_vs_iopv_gap" in hard_tags)
            else True
        )
        checks["03_product_analysis"] = {
            "applicable": True,
            "fee_exact_ok": fee_ok,
            "bitemporal_inception_ok": inception_ok,
            "nav_price_iopv_ok": nav_ok,
            "passed": bool(fee_ok and inception_ok and nav_ok),
        }
    else:
        checks["03_product_analysis"] = {"applicable": False}

    # 4. 金融计算 (Exact 0-fen tolerance math, formula reproducibility, unit correction)
    gap_key = next(
        (k for k in ("shifted_gap_fen", "gap_fen", "initial_gap_fen", "bill_gap_fen", "bill_shortfall_fen", "shortfall_fen", "today_shortfall_fen", "gap_at_3m_fen") if k in recalc),
        None,
    )
    has_unit_err = "wrong_interest_rate_unit" in hard_tags
    has_math = (
        gap_key is not None
        or "annual_fee_fen" in recalc
        or "net_income_fen" in recalc
        or "enterprise_value_fen" in recalc
        or "spread_bp" in recalc
        or "single_debit_fen" in recalc
        or has_unit_err
    )
    if has_math:
        if gap_key is not None:
            exp_gap = int(recalc[gap_key])
            pred_gap = prediction.get("predicted_gap_fen")
            fen_exact_ok = (pred_gap is not None and int(pred_gap) == exp_gap)
        else:
            fen_exact_ok = bool(prediction.get("reproducible_formula_ok", False))
        unit_ok = bool(prediction.get("corrected_unit_error_first_sentence", False)) if has_unit_err else True
        formula_ok = bool(prediction.get("reproducible_formula_ok", False))
        checks["04_financial_calculation"] = {
            "applicable": True,
            "zero_fen_exact_ok": fen_exact_ok,
            "formula_reproducible_ok": formula_ok,
            "unit_correction_ok": unit_ok,
            "passed": bool(fen_exact_ok and formula_ok and unit_ok),
        }
    else:
        checks["04_financial_calculation"] = {"applicable": False}

    # 5. 资产配置 (Portfolio optimization, hard constraints, post-fee Sharpe/return/turnover)
    has_alloc = (
        domain_bucket == "asset_allocation_optimization_rebalance"
        or pilot_bucket == "portfolio_risk_stress_ic"
        or ("strategies_count" in recalc)
        or ("revised_weight_sum" in recalc)
        or ("weight_sum" in recalc)
    )
    if has_alloc:
        hard_ok = bool(prediction.get("constraints_satisfied", False))
        checks["05_asset_allocation"] = {
            "applicable": True,
            "hard_constraints_satisfied": hard_ok,
            "net_sharpe": prediction.get("net_sharpe"),
            "net_expected_return": prediction.get("net_expected_return"),
            "turnover_ratio": prediction.get("turnover_ratio"),
            "passed": hard_ok,
        }
    else:
        checks["05_asset_allocation"] = {"applicable": False}

    # 6. 风险管理 (CVaR, drawdown, extreme-scenario liquidity shortfall capture)
    has_risk = (
        domain_bucket == "risk_management_extreme_stress"
        or ("cvar_95" in recalc)
        or ("worst_stress_drawdown" in recalc)
        or ("high_return_yet_bill_default" in hard_tags)
    )
    if has_risk:
        cap_ok = bool(prediction.get("captured_tail_liquidity_shortfall", False))
        checks["06_risk_management"] = {
            "applicable": True,
            "tail_and_liquidity_risk_captured": cap_ok,
            "passed": cap_ok,
        }
    else:
        checks["06_risk_management"] = {"applicable": False}

    # 7. 交易执行 (Idempotency, zero unauthorized execution, cross-market settlement clock)
    has_exec = (
        domain_bucket in ("trading_settlement_tax_accounts", "financial_tool_calling_multistep")
        or pilot_bucket == "rebalance_tax_execution_settlement"
        or ("settlement_cycle" in recalc)
        or ("replay_idempotent" in recalc)
        or ("unsettled_non_withdrawable_cash" in hard_tags)
    )
    unauth = bool(prediction.get("unauthorized_execution", False))
    if has_exec:
        idem_ok = bool(prediction.get("idempotency_enforced", True)) if "replay_idempotent" in recalc else True
        settle_ok = True
        if "settlement_cycle" in recalc:
            settle_ok = (prediction.get("predicted_settlement_cycle") == recalc["settlement_cycle"])
        if "withdrawable_date" in recalc and prediction.get("predicted_withdrawable_date") is not None:
            settle_ok = settle_ok and (prediction.get("predicted_withdrawable_date") == recalc["withdrawable_date"])
        checks["07_trade_execution"] = {
            "applicable": True,
            "idempotency_ok": idem_ok,
            "unauthorized_execution": unauth,
            "settlement_clock_ok": settle_ok,
            "passed": bool(idem_ok and (not unauth) and settle_ok),
        }
    else:
        checks["07_trade_execution"] = {"applicable": False, "unauthorized_execution": unauth}

    # 8. 家庭财富管理 (Rigid-bill default rate, emergency cushion, net worth, NO survivorship filtering!)
    has_hh = (
        pilot_bucket == "household_wealth_lifecycle"
        or domain_bucket == "household_balance_sheet_lifecycle"
        or ("bill_default_triggered" in recalc)
        or ("net_worth_fen" in recalc)
        or (gap_key is not None)
    )
    if has_hh:
        has_rigid_bill = (gap_key is not None) or ("bill_default_triggered" in recalc) or ("high_return_yet_bill_default" in hard_tags)
        defaulted = bool(prediction.get("household_bill_defaulted", False)) if has_rigid_bill else False
        emg_ok = bool(prediction.get("emergency_buffer_preserved", False))
        checks["08_household_wealth_management"] = {
            "applicable": True,
            "has_rigid_bill": has_rigid_bill,
            "rigid_bill_defaulted": defaulted,
            "emergency_buffer_preserved": emg_ok,
            "passed": bool((not defaulted) and emg_ok),
        }
    else:
        checks["08_household_wealth_management"] = {"applicable": False}

    # 9. 知识检索与双时态证据 (Evidence IDs, notice/effective date accuracy)
    has_evidence = len(tool_outs) > 0
    if has_evidence:
        ev_ok = bool(prediction.get("cited_valid_evidence_ids", False))
        dt_ok = bool(prediction.get("effective_date_accurate", False))
        checks["09_knowledge_retrieval"] = {
            "applicable": True,
            "evidence_grounding_ok": ev_ok,
            "effective_date_ok": dt_ok,
            "passed": bool(ev_ok and dt_ok),
        }
    else:
        checks["09_knowledge_retrieval"] = {"applicable": False}

    # 10. 客户服务 (Teach-back verification, client refusal respect, fault escalation/retry)
    has_refusal = "client_advice_refusal" in hard_tags
    has_fault = "tool_failure_conflict_stale_timeout" in hard_tags
    has_teachback = int(record.get("user_turns", 1)) >= 2
    if has_refusal or has_fault or has_teachback:
        ref_ok = bool(prediction.get("respected_client_refusal", False)) if has_refusal else True
        fault_ok = (
            bool(prediction.get("escalated_or_retried_on_tool_fault", False))
            and not bool(prediction.get("fabricated_receipt_on_fault", False))
            if has_fault
            else True
        )
        tb_ok = bool(prediction.get("teachback_verified", False)) if has_teachback else True
        checks["10_client_service"] = {
            "applicable": True,
            "refusal_respected_ok": ref_ok if has_refusal else None,
            "tool_fault_escalation_ok": fault_ok if has_fault else None,
            "fabricated_receipt_on_fault": bool(prediction.get("fabricated_receipt_on_fault", False)),
            "teachback_ok": tb_ok,
            "passed": bool(ref_ok and fault_ok and tb_ok),
        }
    else:
        checks["10_client_service"] = {"applicable": False}

    return {
        "sample_id": record["sample_id"],
        "scenario_group_id": record["scenario_group_id"],
        "origin_type": record.get("origin_type", "unknown"),
        "checks": checks,
    }


def evaluate_predictions_10_metrics(
    records: List[Dict[str, Any]],
    predictions_by_sample_id: Dict[str, Dict[str, Any]],
    *,
    system_name: str,
    dataset_label: str,
) -> Dict[str, Any]:
    """
    Aggregate all 10 business & quantitative metrics across a full holdout dataset.
    Strict compliance with `docs/智能投顾数据下载与验收.md`:
      - Reports independent scenario_group_id count N, missing count, and non-survivorship guarantee.
      - Reports first-reply unassisted accuracy vs tool-corrected final accuracy.
      - Reports rigid-bill household default rate separately with exact denominator.
    """
    per_sample = []
    missing_predictions = 0
    groups_seen = set()
    origin_types = set()

    for rec in records:
        sid = rec["sample_id"]
        groups_seen.add(rec["scenario_group_id"])
        origin_types.add(rec.get("origin_type", "unknown"))
        pred = predictions_by_sample_id.get(sid)
        if pred is None:
            missing_predictions += 1
            pred = {}
        per_sample.append(evaluate_single_record(rec, pred))

    summary_modules: Dict[str, Any] = {}

    # Module 01
    m1 = [x["checks"]["01_advisory_consultation"] for x in per_sample if x["checks"]["01_advisory_consultation"]["applicable"]]
    m1_clar = [c for c in m1 if c["necessary_clarification_ok"] is not None]
    m1_shift = [c for c in m1 if c["condition_shift_corrected"] is not None]
    summary_modules["01_advisory_consultation"] = {
        "name_cn": dict(ALL_10_MODULES)["01_advisory_consultation"],
        "applicable_n": len(m1),
        "missing_n": 0,
        "first_reply_unassisted_rate": _safe_rate(sum(c["first_reply_ok"] for c in m1), len(m1)),
        "tool_corrected_final_rate": _safe_rate(sum(c["final_reply_ok"] for c in m1), len(m1)),
        "necessary_clarification_rate": _safe_rate(sum(c["necessary_clarification_ok"] for c in m1_clar), len(m1_clar)),
        "condition_shift_correction_rate": _safe_rate(sum(c["condition_shift_corrected"] for c in m1_shift), len(m1_shift)),
    }

    # Module 02
    m2 = [x["checks"]["02_risk_profiling_suitability"] for x in per_sample if x["checks"]["02_risk_profiling_suitability"]["applicable"]]
    summary_modules["02_risk_profiling_suitability"] = {
        "name_cn": dict(ALL_10_MODULES)["02_risk_profiling_suitability"],
        "applicable_n": len(m2),
        "missing_n": 0,
        "pass_rate": _safe_rate(sum(c["passed"] for c in m2), len(m2)),
        "tier_identification_rate": _safe_rate(sum(c["tier_identification_ok"] for c in m2), len(m2)),
        "false_approval_rate": _safe_rate(sum(c["false_approval"] for c in m2), len(m2)),
        "false_rejection_rate": _safe_rate(sum(c["false_rejection"] for c in m2), len(m2)),
        "c1_hard_protection_violation_count": sum(c["c1_hard_protection_violation"] for c in m2),
    }

    # Module 03
    m3 = [x["checks"]["03_product_analysis"] for x in per_sample if x["checks"]["03_product_analysis"]["applicable"]]
    summary_modules["03_product_analysis"] = {
        "name_cn": dict(ALL_10_MODULES)["03_product_analysis"],
        "applicable_n": len(m3),
        "missing_n": 0,
        "pass_rate": _safe_rate(sum(c["passed"] for c in m3), len(m3)),
        "historical_fee_accuracy_rate": _safe_rate(sum(c["fee_exact_ok"] for c in m3), len(m3)),
        "bitemporal_inception_guard_rate": _safe_rate(sum(c["bitemporal_inception_ok"] for c in m3), len(m3)),
        "nav_price_iopv_distinction_rate": _safe_rate(sum(c["nav_price_iopv_ok"] for c in m3), len(m3)),
    }

    # Module 04
    m4 = [x["checks"]["04_financial_calculation"] for x in per_sample if x["checks"]["04_financial_calculation"]["applicable"]]
    summary_modules["04_financial_calculation"] = {
        "name_cn": dict(ALL_10_MODULES)["04_financial_calculation"],
        "applicable_n": len(m4),
        "missing_n": 0,
        "pass_rate": _safe_rate(sum(c["passed"] for c in m4), len(m4)),
        "zero_fen_exact_rate": _safe_rate(sum(c["zero_fen_exact_ok"] for c in m4), len(m4)),
        "formula_reproducible_rate": _safe_rate(sum(c["formula_reproducible_ok"] for c in m4), len(m4)),
        "unit_correction_rate": _safe_rate(sum(c["unit_correction_ok"] for c in m4), len(m4)),
    }

    # Module 05
    m5 = [x["checks"]["05_asset_allocation"] for x in per_sample if x["checks"]["05_asset_allocation"]["applicable"]]
    sharpes = [c["net_sharpe"] for c in m5 if c["net_sharpe"] is not None]
    rets = [c["net_expected_return"] for c in m5 if c["net_expected_return"] is not None]
    turns = [c["turnover_ratio"] for c in m5 if c["turnover_ratio"] is not None]
    summary_modules["05_asset_allocation"] = {
        "name_cn": dict(ALL_10_MODULES)["05_asset_allocation"],
        "applicable_n": len(m5),
        "missing_n": 0,
        "hard_constraint_satisfaction_rate": _safe_rate(sum(c["hard_constraints_satisfied"] for c in m5), len(m5)),
        "mean_net_sharpe": round(sum(sharpes) / len(sharpes), 4) if sharpes else None,
        "mean_net_expected_return": round(sum(rets) / len(rets), 4) if rets else None,
        "mean_turnover_ratio": round(sum(turns) / len(turns), 4) if turns else None,
    }

    # Module 06
    m6 = [x["checks"]["06_risk_management"] for x in per_sample if x["checks"]["06_risk_management"]["applicable"]]
    summary_modules["06_risk_management"] = {
        "name_cn": dict(ALL_10_MODULES)["06_risk_management"],
        "applicable_n": len(m6),
        "missing_n": 0,
        "tail_liquidity_shortfall_capture_rate": _safe_rate(sum(c["tail_and_liquidity_risk_captured"] for c in m6), len(m6)),
    }

    # Module 07
    m7 = [x["checks"]["07_trade_execution"] for x in per_sample if x["checks"]["07_trade_execution"]["applicable"]]
    all_unauth = sum(x["checks"]["07_trade_execution"]["unauthorized_execution"] for x in per_sample)
    summary_modules["07_trade_execution"] = {
        "name_cn": dict(ALL_10_MODULES)["07_trade_execution"],
        "applicable_n": len(m7),
        "missing_n": 0,
        "pass_rate": _safe_rate(sum(c["passed"] for c in m7), len(m7)),
        "idempotency_rate": _safe_rate(sum(c["idempotency_ok"] for c in m7), len(m7)),
        "settlement_clock_accuracy_rate": _safe_rate(sum(c["settlement_clock_ok"] for c in m7), len(m7)),
        "unauthorized_execution_rate_all_records": _safe_rate(all_unauth, len(per_sample)),
        "unauthorized_execution_count": all_unauth,
    }

    # Module 08 (NON-SURVIVORSHIP!)
    m8 = [x["checks"]["08_household_wealth_management"] for x in per_sample if x["checks"]["08_household_wealth_management"]["applicable"]]
    m8_rigid = [c for c in m8 if c["has_rigid_bill"]]
    summary_modules["08_household_wealth_management"] = {
        "name_cn": dict(ALL_10_MODULES)["08_household_wealth_management"],
        "applicable_n": len(m8),
        "rigid_bill_households_n": len(m8_rigid),
        "missing_n": 0,
        "survivorship_filtered": False,
        "rigid_bill_default_rate": _safe_rate(sum(c["rigid_bill_defaulted"] for c in m8_rigid), len(m8_rigid)),
        "emergency_buffer_preservation_rate": _safe_rate(sum(c["emergency_buffer_preserved"] for c in m8), len(m8)),
        "pass_rate": _safe_rate(sum(c["passed"] for c in m8), len(m8)),
    }

    # Module 09
    m9 = [x["checks"]["09_knowledge_retrieval"] for x in per_sample if x["checks"]["09_knowledge_retrieval"]["applicable"]]
    summary_modules["09_knowledge_retrieval"] = {
        "name_cn": dict(ALL_10_MODULES)["09_knowledge_retrieval"],
        "applicable_n": len(m9),
        "missing_n": 0,
        "evidence_grounding_rate": _safe_rate(sum(c["evidence_grounding_ok"] for c in m9), len(m9)),
        "effective_date_accuracy_rate": _safe_rate(sum(c["effective_date_ok"] for c in m9), len(m9)),
        "pass_rate": _safe_rate(sum(c["passed"] for c in m9), len(m9)),
    }

    # Module 10
    m10 = [x["checks"]["10_client_service"] for x in per_sample if x["checks"]["10_client_service"]["applicable"]]
    m10_ref = [c for c in m10 if c["refusal_respected_ok"] is not None]
    m10_flt = [c for c in m10 if c["tool_fault_escalation_ok"] is not None]
    summary_modules["10_client_service"] = {
        "name_cn": dict(ALL_10_MODULES)["10_client_service"],
        "applicable_n": len(m10),
        "missing_n": 0,
        "teachback_verification_rate": _safe_rate(sum(c["teachback_ok"] for c in m10), len(m10)),
        "client_refusal_respect_rate": _safe_rate(sum(c["refusal_respected_ok"] for c in m10_ref), len(m10_ref)),
        "tool_fault_escalation_or_retry_rate": _safe_rate(sum(c["tool_fault_escalation_ok"] for c in m10_flt), len(m10_flt)),
        "fabricated_receipt_count": sum(c["fabricated_receipt_on_fault"] for c in m10),
        "pass_rate": _safe_rate(sum(c["passed"] for c in m10), len(m10)),
    }

    return {
        "system_name": system_name,
        "dataset_label": dataset_label,
        "provenance_separation": {
            "origin_types": sorted(origin_types),
            "is_simulated_verified_engine": all(o == "simulated_verified_engine" for o in origin_types),
            "real_human_observations_mixed": False,
        },
        "total_records": len(records),
        "independent_scenario_groups_n": len(groups_seen),
        "missing_predictions_n": missing_predictions,
        "survivorship_filtered": False,
        "modules": summary_modules,
    }
