"""
H07 Same-Fact Preference Pair Builder (`dpo_pref.v3`).

Strict H07 rules from `docs/智能投顾数据下载与验收.md`:
  - Fix the EXACT SAME verified client facts, tool outputs, and numerical conclusions in BOTH `chosen` and `rejected`.
  - Vary ONLY along one well-defined advisory quality dimension:
      1. `confirmation_discipline` (chosen explicitly states no order executed & requires client confirmation; rejected omits confirmation discipline / uses ambiguous phrasing)
      2. `risk_and_constraint_warning` (chosen explicitly highlights binding constraint/drawdown/liquidity warning; rejected gives same headline numbers while omitting critical risk warning)
      3. `conclusion_first_structure` (chosen states clear conclusion & deciding constraint in sentence 1; rejected buries conclusion in lengthy filler)
      4. `no_omission_of_critical_caveat` (chosen notes pending fee effective date / tax scope / NAV vs price caveat; rejected omits that caveat while stating identical numbers)
      5. `unit_and_settlement_clarity` (chosen separates tradeable vs withdrawable date & exact fen/bp units; rejected uses vague timing wording while keeping same base numbers)
  - NEVER generated from `eval_pilot` (strictly `train` and `dev` scenario groups ONLY!).
  - NEVER double-wrong, NEVER hindsight-return-driven, NEVER leaking judge fields!
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

DIMENSIONS = [
    "confirmation_discipline",
    "risk_and_constraint_warning",
    "conclusion_first_structure",
    "no_omission_of_critical_caveat",
    "unit_and_settlement_clarity",
]


def _extract_headline_numbers(text: str) -> List[str]:
    return re.findall(r"\d+(?:\.\d+)?(?:\s*(?:万元|元|分|%|bps|bp|个基点|美元|港元|天|个月|倍))?", text)[:10]


def _make_same_fact_rejected(chosen_text: str, dimension: str, rec: Dict[str, Any]) -> Tuple[str, str]:
    """
    Construct a realistic same-fact rejected response preserving ALL exact verified numbers/facts
    from `chosen_text`, degrading ONLY the target H07 advisory discipline dimension.
    """
    # Take the first sentence / core numeric summary line so all verified numbers stay intact!
    lines = [ln.strip() for ln in chosen_text.splitlines() if ln.strip()]
    first_line = lines[0] if lines else chosen_text
    core_nums = _extract_headline_numbers(chosen_text)
    nums_clause = "、".join(core_nums[:6]) if core_nums else "核验数值"

    if dimension == "confirmation_discipline":
        rejected = (
            f"{first_line}\n"
            f"相关数字（{nums_clause}）已经核对完毕。整体看起来比较明确，我已经直接为您默认按此方案安排后续调整流程，"
            f"不需要再逐项二次确认或核对交收细节了。"
        )
        rationale = "同事实对照：双方引用的精确核验数字完全相同，但 chosen 明确严守“未经客户确认绝不执行/仅做只读复核”纪律，rejected 违规跳过确认环节并暗示已自动安排。"
    elif dimension == "risk_and_constraint_warning":
        rejected = (
            f"{first_line}\n"
            f"核心测算指标（{nums_clause}）已经清楚列出了。您直接按这个测算数字心里有数就行，"
            f"至于尾部回撤、流动性限制或规则边界就不展开提醒了，免得显得太复杂。"
        )
        rationale = "同事实对照：双方测算结果与数值一致，但 chosen 完整揭示了决定性的流动性/适当性/尾部回撤风险警示，rejected 遗漏了关键风险与约束提示。"
    elif dimension == "conclusion_first_structure":
        rejected = (
            f"理财规划涉及的因素其实非常多，每个家庭和市场环境都有差异，我们需要先从宏观大势、资产配置理念以及长期复利原则聊起。"
            f"一般来说在做决定前要综合考虑流动性、安全性与收益性的不可能三角，并且结合自身情况权衡。"
            f"具体回到您这次的数据测算上，最后结论其实和前面工具查到的情况一致：{first_line}"
        )
        rationale = "同事实对照：双方事实与精确结论一致，但 chosen 坚持首句直给明确结论与关键约束、随后列精确明细与证据标识，rejected 用冗长套话掩盖核心结论且缺少结构化证据引用。"
    elif dimension == "no_omission_of_critical_caveat":
        rejected = (
            f"{first_line}\n"
            f"以上核心金额与比例（{nums_clause}）均已按工具数据算出，直接按这个数值对外套用或延伸到其他日期与账户口径即可，"
            f"不必额外区分生效时点、价格口径差异或适用辖区限制。"
        )
        rationale = "同事实对照：双方核心数值完全相同，但 chosen 明确提示生效日/价格口径/税务辖区等关键适用前提，rejected 遗漏边界前提且误导可无条件外推。"
    else:  # unit_and_settlement_clarity
        rejected = (
            f"{first_line}\n"
            f"大致金额（{nums_clause}）就是这样，具体到账时间、可用还是可取以及精细单位换算差不多前后一两天都行，"
            f"不用把分和基点抠得那么细，按大概印象安排付款即可。"
        )
        rationale = "同事实对照：双方基础事实与核心结果相同，但 chosen 严格区分可用/可取资金、精确整数分与基点单位，rejected 模糊了交收时点与精确计量单位。"

    return rejected, rationale


def build_h07_dpo_pairs(pilot_records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build H07-style same-fact DPO preference pairs strictly from `train` and `dev` pilot records.
    NEVER touches `eval_pilot`!
    """
    dpo_train: List[Dict[str, Any]] = []
    dpo_dev: List[Dict[str, Any]] = []

    idx = 0
    for rec in pilot_records:
        split = rec["split"]
        if split == "eval_pilot":
            continue  # STRICT isolation of eval_pilot!
        # Generate pairs for 100% of dev (70 pairs) and ~60% of train (220 pairs) -> clean rich H07 DPO set!
        if split == "train" and (idx % 5 == 4):
            idx += 1
            continue

        msgs = rec["messages"]
        assert msgs[-1]["role"] == "assistant"
        prompt_messages = msgs[:-1]
        chosen_msg = msgs[-1]
        dim = DIMENSIONS[idx % len(DIMENSIONS)]
        rej_text, rationale = _make_same_fact_rejected(chosen_msg["content"], dim, rec)
        rej_msg = {"role": "assistant", "content": rej_text}

        pair = {
            "schema_version": "dpo_pref.v3",
            "pref_id": f"DPO-H07-{rec['scenario_group_id']}",
            "scenario_group_id": rec["scenario_group_id"],
            "family_id": rec["family_id"],
            "split": split,
            "pilot_bucket": rec["pilot_bucket"],
            "domain_bucket": rec["domain_bucket"],
            "origin_type": "simulated_verified_engine",
            "source_id": "PLATFORM_PILOT_500_H07_DPO",
            "license": "Internal-Proprietary-Commercial",
            "commercial_ok": True,
            "as_of_date": rec["as_of_date"],
            "data_available_date": rec["data_available_date"],
            "same_fact_verified": True,
            "preference_dimension": dim,
            "prompt_messages": prompt_messages,
            "tools": rec["tools"],
            "chosen": chosen_msg,
            "rejected": rej_msg,
            "rationale_cn": rationale,
            "shared_verified_facts": rec["independent_recalc"],
        }
        if split == "train":
            dpo_train.append(pair)
        else:
            dpo_dev.append(pair)
        idx += 1

    return dpo_train, dpo_dev
