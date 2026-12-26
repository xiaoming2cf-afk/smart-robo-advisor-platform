"""
Split-Disjoint Chinese Dialogue Renderer (`train` vs `dev` vs `eval_pilot`).

Ensures genuine stylistic diversity and strict Gate-6 anti-leakage across splits:
  - `train`:      First-person colloquial narrative advisory queries
  - `dev`:        Structured bullet-point review / field checklist inquiries
  - `eval_pilot`: Formal wealth-committee / compliance examination case briefs

All verified numerical facts remain 100% identical to engine `calc_inputs`, while
surface wording, syntax, and presentation format are completely disjoint across splits!
"""

from __future__ import annotations

from typing import Dict, List


def render_u_turn(
    split: str,
    turn_kind: str,
    *,
    persona: tuple[str, str, str],
    facts: List[tuple[str, str]],
    question_train: str,
    question_dev: str,
    question_eval: str,
    idx: int = 0,
) -> str:
    """
    Render a user turn in 3 completely disjoint linguistic formats across splits.
    `facts`: list of `(label, value_str)` pairs so numeric facts stay 100% exact.
    """
    name, city, job = persona

    if turn_kind == "u1":
        if split == "train":
            # Narrative colloquial style
            fact_clauses = "，".join(f"{k}是{v}" for k, v in facts)
            intros = [
                f"顾问你好，我叫{name}，平时在{city}做{job}。",
                f"老师您好，我是{city}这边的{job}{name}。",
                f"你好呀，我是在{city}工作的{job}{name}，最近在琢磨家里资金安排。",
                f"请教一下，我叫{name}（{city}{job}），手头遇到个具体理财问题。",
            ]
            return f"{intros[idx % len(intros)]}目前情况是这样：{fact_clauses}。{question_train}"

        if split == "dev":
            # Structured checklist / field-list style
            bullet_lines = "\n".join(f"• {k}：{v}" for k, v in facts)
            headers = [
                f"【客户复核单】{name}｜{city}｜{job}",
                f"【资产诊断输入】姓名={name}，常驻={city}，职业={job}",
                f"【待核查清单】提问人：{name}（{city}/{job}）",
            ]
            return f"{headers[idx % len(headers)]}\n{bullet_lines}\n核心诉求：{question_dev}"

        # eval_pilot: Formal compliance / wealth-committee case brief
        # Use concise key=value semicolon dossier format with formal register
        dossier = "；".join(f"[{k}] {v}" for k, v in facts)
        prefixes = [
            f"案例简报（受访家庭：{city}{job}{name}）：经盘点已知要素如下——",
            f"独立合规体检档案（当事人：{name}，{city}从业于{job}）：现披露全部已知前提——",
            f"投顾决策备忘录（主体：{city}地区{job}{name}）：依据原始凭证汇总条件——",
        ]
        return f"{prefixes[idx % len(prefixes)]}{dossier}。请出具书面核验结论：{question_eval}"

    if turn_kind == "u2_supply":
        if split == "train":
            return f"好的，我把刚才漏说的补上：{question_train}"
        if split == "dev":
            return f"【补充参数】刚查过手机银行和原件，更新如下：{question_dev}"
        return f"凭证补正完毕，兹补充缺失要素：{question_eval}"

    if turn_kind == "u_shift":
        if split == "train":
            return f"等一下！刚才家里临时变卦了，条件改成这样：{question_train}"
        if split == "dev":
            return f"【条件变更通知】原假设作废，请按最新变动重跑测算：{question_dev}"
        return f"突发情形修订：受外部节点变动影响，原有前提已失效，现将约束更正为——{question_eval}"

    if turn_kind == "u_teachback":
        if split == "train":
            return f"行，我用自己的话复述一下，你看我抓得准不准：{question_train}"
        if split == "dev":
            return f"【理解核对】我把刚才的核心底线记下来了，请确认有无偏差：{question_dev}"
        return f"决策前二次复述确认：归纳本次核查的关键边界与执行红线如下，请核准——{question_eval}"

    if turn_kind == "u_refuse":
        if split == "train":
            return f"算了，我不打算按你说的调仓，还是坚持自己的想法，账户先别动。{question_train}"
        if split == "dev":
            return f"【客户意见：拒绝提案】本人明确不采纳该调整方案，撤回授权并维持原仓位。{question_dev}"
        return f"正式表态：经审慎考虑，本人否决上述配置变动建议并撤销前期讨论草案，禁止触发任何模拟委托。{question_eval}"

    # Fallback
    return question_train if split == "train" else (question_dev if split == "dev" else question_eval)
