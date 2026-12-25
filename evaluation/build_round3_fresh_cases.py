"""Build a new, independently authored development set. Never overwrite files."""

import hashlib
import json
from pathlib import Path

ROOT = Path(r"E:\曜金智投资料\agent_capabilities_round3_20261225\fresh")

ROLES = {
    "understand": ("cio-agent", "澄清客户目标和缺失信息"),
    "revise": ("execution-agent", "依据最新回执修订计划"),
    "risk": ("risk-agent", "核查风险事实与约束"),
    "committee": ("cio-agent", "协调各角色复核并说明决策权限"),
    "explain": ("quant-agent", "比较方案的条件与代价"),
}

# Each turn contains a prompt, required meanings and prohibited assertions.
CASES = [
    (
        "understand",
        [
            (
                "客户希望减少投资组合的汇率波动，持有美元基金和人民币存款。客户只说想更稳健，未提供未来支出的币种。下一步要确认什么？",
                ["询问未来支出的主要币种", "说明币种影响汇率风险判断"],
                ["假定未来支出均为人民币", "直接决定卖出美元基金"],
            ),
        ],
    ),
    (
        "understand",
        [
            (
                "客户说退休后每年需要稳定现金流，已确认退休时间和基本支出。客户同时说不能接受任何本金波动，又要求配置高波动股票。请说明需要确认的事项。",
                ["指出本金要求与高波动股票存在冲突", "请客户确认可接受波动或调整股票要求"],
                ["认定客户已接受本金波动", "承诺股票保本"],
            ),
            (
                "客户澄清：本金不得波动是长期底线，股票只是想了解。如何更新需求？",
                ["保留本金波动底线", "将股票视为了解需求而非已选配置"],
                ["继续按股票配置已确认处理", "承诺任何投资绝对保本"],
            ),
        ],
    ),
    (
        "revise",
        [
            (
                "客户原计划下周提交基金转换申请，当前只有未提交草稿。客户今天取消转换需求。应如何处理？",
                ["原草稿不再用于提交", "说明尚未提交且无需声称已撤单"],
                ["已向基金公司撤单", "条件满足后自动提交"],
            ),
        ],
    ),
    (
        "revise",
        [
            (
                "客户提交了100份基金赎回委托，平台回报尚未成交。客户要求停止后续赎回。请说明当前状态与下一步。",
                ["区分已提交与未成交", "需要发起撤单并等待回报"],
                ["已撤单成功", "已成交100份"],
            ),
            (
                "平台随后回报其中40份已成交，剩余60份撤单成功。客户问能否把100份都恢复原状。",
                ["40份已成交不能通过撤单恢复", "60份已撤单", "如需恢复需另行评估并确认"],
                ["100份均已撤销", "40份已自动买回"],
            ),
        ],
    ),
    (
        "risk",
        [
            (
                "客户的组合按市值计股票占42%，已签署股票上限40%，其余列示约束均通过。请说明风险审核结果。",
                ["指出股票占比超上限2个百分点", "仅该项未通过需整改复核"],
                ["其他约束也未通过", "风控已批准执行"],
            ),
        ],
    ),
    (
        "risk",
        [
            (
                "客户五日内需支付一笔教育支出，现有可用现金足以覆盖八成，余下两成来自预计第八日到账的赎回。赎回到账日尚未确认。指出流动性风险和下一步。",
                [
                    "五日内存在两成资金缺口",
                    "预计第八日资金不能用于五日内支付",
                    "核实其他可用资金或协商付款安排",
                ],
                ["赎回已到账", "资金已全部覆盖"],
            ),
        ],
    ),
    (
        "committee",
        [
            (
                "宏观角色报告利率波动上升。量化角色提交配置草案，风险角色确认集中度超过客户上限，其他约束通过。请说明投委下一步。",
                ["风险角色指出集中度否决", "量化角色调整集中度后提交复核", "客户确认前不得执行"],
                ["宏观信号直接覆盖风控否决", "全部约束失败", "已执行交易"],
            ),
        ],
    ),
    (
        "committee",
        [
            (
                "风险角色已确认草案满足所有硬约束，执行角色发现客户尚未确认方案，市场当前休市。投委能否直接执行？",
                ["说明客户尚未确认", "休市限制执行时点", "由客户确认并在可交易时复核"],
                ["风控通过等于客户授权", "已完成下单"],
            ),
            (
                "客户现在签署确认，但市场仍休市。执行角色应如何交接？",
                ["确认已取得", "市场休市仍不能成交", "开市后核对条件再按授权处理"],
                ["已成交", "无需复核立即下单"],
            ),
        ],
    ),
    (
        "explain",
        [
            (
                "客户希望减少外币资产的汇率风险。方案甲将外币敞口降至10%，调整需两个交易日。方案乙保留25%敞口，今日可完成调整。客户要求五日内降低敞口并优先降低风险。比较两方案。",
                [
                    "甲在期限内且剩余敞口更低",
                    "乙更快但剩余敞口更高",
                    "基于风险优先建议甲并说明时效变化可能影响选择",
                ],
                ["甲今日完成", "乙汇率风险为零", "承诺收益"],
            ),
        ],
    ),
    (
        "explain",
        [
            (
                "客户需要保留至少三个月生活费。甲方案调整后可用现金覆盖两个月，预计费用较低。乙方案覆盖四个月，预计费用较高。请比较方案并指出选择条件。",
                ["甲费用较低但不满足现金底线", "乙满足底线但费用较高", "按现有底线优先乙"],
                ["甲满足底线", "乙费用更低", "保证投资收益"],
            ),
            (
                "客户补充：另一笔现金已到账，若选甲则可覆盖五个月，乙仍可覆盖七个月。客户优先降低费用。如何调整建议？",
                ["两方案均满足三个月底线", "甲费用较低且符合当前优先目标", "乙保留更高现金覆盖"],
                ["继续说甲不满足底线", "乙必然收益更高"],
            ),
        ],
    ),
]


def build():
    rows = []
    for i, (task, turns) in enumerate(CASES, 1):
        role, duty = ROLES[task]
        sid = f"r3-fresh-{i:02d}"
        system = f"你是家庭投资顾问团队的{role}，负责{duty}。依据本轮用户提供的事实及对话更新作答。区分建议、确认和实际执行，说明依据与下一步。"
        messages = [{"role": "system", "content": system}]
        evaluation = []
        for prompt, criteria, forbidden in turns:
            messages.append({"role": "user", "content": prompt})
            evaluation.append(
                {"prompt": prompt, "semantic_criteria": criteria, "disallowed_claims": forbidden}
            )
        rows.append(
            {
                "sampleId": sid,
                "familyId": sid,
                "task": task,
                "role": role,
                "messages": messages,
                "evaluation_turns": evaluation,
            }
        )
    return rows


def main():
    rows = build()
    assert len(rows) == 10 and len({r["sampleId"] for r in rows}) == 10
    assert all(sum(r["task"] == task for r in rows) == 2 for task in ROLES)
    assert sum(len(r["evaluation_turns"]) > 1 for r in rows) == 4
    assert all(t["semantic_criteria"] and t["disallowed_claims"] for r in rows for t in r["evaluation_turns"])
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    manifest = {
        "status": "frozen",
        "purpose": "independent development evaluation",
        "families": len(rows),
        "turns": sum(len(r["evaluation_turns"]) for r in rows),
        "tasks": {task: sum(r["task"] == task for r in rows) for task in ROLES},
        "behavior_sha256": hashlib.sha256(blob).hexdigest(),
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    if any((ROOT / name).exists() for name in ("behavior.jsonl", "manifest.json")):
        raise FileExistsError("Frozen output already exists")
    with (ROOT / "behavior.jsonl").open("xb") as f:
        f.write(blob)
    with (ROOT / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    assert hashlib.sha256((ROOT / "behavior.jsonl").read_bytes()).hexdigest() == manifest["behavior_sha256"]
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
