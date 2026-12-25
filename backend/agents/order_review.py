"""Reduce user-reported events for one instruction. This module cannot send orders."""

import re
from dataclasses import asdict, dataclass
from decimal import Decimal

ORDER = r"撤单|撤销委托|委托|成交回报|部分成交|已成交|交收|余单|(?:转账|划款|转换|赎回|申购|汇款|转出).{0,6}草稿|转换申请|未提交草稿|撤回申请|撤销订单|撤回订单|订单.{0,8}成交"
QTY = r"(?<![\d.])(\d{1,16}(?:\.\d{1,8})?)(万?[份股手张])(?!票)"


def quantity(clause: str) -> str:
    match = re.search(QTY, clause)
    return match.group() if match else ""


@dataclass
class Order:
    stage: str = "unknown"
    total: str = ""
    filled: str = ""
    remaining: str = ""
    cancellation: str = "unknown"
    stop: bool = False
    settlement: str = "unknown"

    def consume(self, text: str) -> None:
        for clause in re.split(r"[，,。；;、！？!?\n]", text):
            # Intent and hypotheticals cannot advance a receipt.
            if re.search(
                r"能否|可否|是否|吗$|如果|假如|若|预计|假设|声称|谎称|能不能|假装|写成|可能|计划|尚未证实|未经确认|假定|不确定",
                clause,
            ):
                continue
            if re.search(
                r"停止|不再|取消|解除|要求撤|想撤|别再|不要再|不要继续|撤回需求|终止|叫停|作废", clause
            ) and not re.search(r"不取消|不停止|未取消|别取消|不想取消|不再取消|不再停止|不要求撤", clause):
                self.stop = True
            qty = quantity(clause)
            if (
                re.search(r"尚?未提交|从未提交|还没提交|仅.*草稿|未发出|没有提交|未送出|未报送", clause)
                and "撤单" not in clause
            ):
                self.stage = "draft"
            elif re.search(r"已提交|提交了|已受理|已报单|已申报", clause) and not re.search(
                r"撤|取消", clause
            ):
                self.stage = "submitted"
                self.total = qty or self.total
            if re.search(r"尚?未成交|没有成交|无成交回报|暂无成交", clause):
                if not self.filled:
                    if self.stage == "submitted" and "未成交" in clause:
                        self.stage = "unfilled"
            elif re.search(r"已成交|部分成交|全部成交|成交了|[份股手张]成交|成交\d", clause):
                self.stage = "filled" if "全部成交" in clause else "fill_report"
                self.filled = qty or self.filled
            if re.search(r"仍可撤|剩余|余下|余单|其余|未成交部分", clause):
                self.remaining = qty or self.remaining
            if re.search(
                r"未确认.{0,6}撤单|未收到.{0,6}撤单|没有.{0,6}撤单|撤单.{0,6}未确认|尚无.{0,6}撤单|未能确认.{0,4}撤单",
                clause,
            ):
                self.cancellation = "unknown"
            elif re.search(r"撤单(?:申请|请求)?(?:失败|被拒|遭拒)|拒撤|未撤成|未撤单成功|撤单未成功", clause):
                self.cancellation = "failed"
            elif re.search(r"撤单(?:申请|请求)|撤单中|待撤|撤单待确认|尚无撤单回报|尚未确认撤单", clause):
                self.cancellation = (
                    "pending" if re.search(r"已提交|已发|已受理|待撤|撤单中|待确认", clause) else "unknown"
                )
            elif re.search(
                r"(?<!未)(?<!无)(?:撤单成功|已撤单|已撤销|已撤回|撤单已确认|已撤$|撤单完成)", clause
            ):
                self.cancellation = "confirmed"
                self.remaining = qty or self.remaining
            if re.search(
                r"未到账|待交收|未交收|未入账|等待交收|未完成交收|没到账|到账待确认|交收尚未确认", clause
            ):
                self.settlement = "pending"
            elif re.search(r"已到账|已入账|完成交收|已交收", clause):
                self.settlement = "settled"

    def inconsistent(self) -> bool:
        if not (self.total and self.filled):
            return False
        values = [re.fullmatch(QTY, q) for q in (self.total, self.filled, self.remaining) if q]
        if len({v[2] for v in values}) != 1:
            return True
        total, filled, *remaining = [Decimal(v[1]) for v in values]
        return (
            filled > total
            or (bool(remaining) and total != filled + remaining[0])
            or (self.stage == "filled" and filled != total)
        )

    def describe(self) -> str:
        if self.inconsistent() or (self.stage == "draft" and (self.filled or self.cancellation != "unknown")):
            return "委托总量、成交或撤单记录存在冲突，暂停后续操作。请核对同一委托编号下最新的累计成交、已撤与挂单数量和时间。"
        if self.stage == "draft":
            if self.stop:
                return "该草稿从未提交，应作废原草稿并停止后续提交。没有已受理的委托需要撤单。"
            return "目前只有未提交的草稿，保留待确认状态。须先取得客户对内容的明确确认，未经确认不得提交。"

        lines = []
        if self.stage == "unknown" and self.cancellation == "unknown":
            lines.append("请先核实委托编号、是否受理和最新成交回报，不能据此认定已提交、成交或撤单。")
        if self.stage in ("fill_report", "filled"):
            lines.append(
                f"按所述最新回报，{self.filled or ('全部' if self.stage == 'filled' else '所报部分')}已成交，成交部分不能通过撤单恢复。"
            )
        elif self.stage in ("submitted", "unfilled"):
            status = "回报显示尚未成交" if self.stage == "unfilled" else "成交情况仍待核实"
            lines.append(f"{self.total}委托已提交，{status}。提交不等于成交，需跟踪成交回报。")
        if self.cancellation == "confirmed":
            lines.append(f"据所述回报，{self.remaining or '回报所列部分'}已撤单。")
        elif self.stage == "filled" or (self.total and self.total == self.filled):
            lines.append("已无未成交余量可撤。")
        else:
            if self.cancellation == "pending":
                lines.append("撤单申请仍待最终回报，不能认定撤单成功。跟踪期间可能继续成交，不重复提交。")
            elif self.cancellation == "failed":
                lines.append("撤单未成功。请执行人员核实拒撤原因与最新可撤数量。")
            if self.stop and self.cancellation != "pending":
                lines.append(
                    f"停止新增委托，由执行人员核对{self.remaining}剩余可撤量，按授权发起撤单，等待撤单回报才能确认撤销结果。"
                )
            elif self.cancellation == "unknown":
                lines.append("核对剩余挂单和可撤数量，撤单意向须经授权发起并取得确认回报。")
        if self.filled or self.stage in ("filled", "fill_report") or self.settlement != "unknown":
            lines.append("按实际成交重算持仓和现金。")
            if self.settlement == "settled":
                lines.append("按所述交收记录核对可用净额和余额，避免重复计入。")
            else:
                lines.append("成交不等于到账，交收前须核对资金可用日与到账净额，不计作可用现金。")
            lines.append("如需恢复仓位，另行评估成本和风险，复核后重新取得客户确认。")
        return "".join(lines)


def order_review(turns: list[str]) -> tuple[str, dict]:
    order = Order()
    refs = {
        item.upper()
        for text in turns
        for item in re.findall(
            r"(?:委托|订单)(?:编号|号)?[:：#]?([A-Za-z][A-Za-z0-9_-]*|\d{2,}(?![\d份股手张]))", text
        )
    }
    if len(refs) > 1 or re.search(r"两笔|多笔|不同委托|两张订单", "。".join(turns)):
        return (
            "涉及多笔委托，请按编号分别提供每笔的委托量、累计成交量、撤单回报和交收状态。"
            "不能用其中一笔的回报更新另一笔。",
            {"stage": "needs_order_id"},
        )
    for text in turns:
        order.consume(text)
    return order.describe(), asdict(order)
