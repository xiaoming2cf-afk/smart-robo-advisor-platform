"""Read-only cash coverage and constrained comparisons, using user-supplied facts.

Only explicit, non-overlapping input amounts are used. An incomplete interpretation
must either request the missing fact or leave the existing model/tool route intact.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, InvalidOperation

from ..tools.registry import to_fen

_AMOUNT = r"(?<![\d.+负万-])(\d+(?:\.\d+)?)(万元|万|元|块钱|块)(?![美元份])"
_CN = "零一二三四五六七八九十"
_NUMBER = r"\d+(?:\.\d+)?|[一二三四五六七八九十两]+"
_DUE = re.compile(
    r"应付|需(?:要)?付|需(?:要)?支付|待付|要付|必须支付|必要付款|刚性支出|必须支出|到期付款|需交|应缴|待缴|须缴|要交|应支付"
)
_EXPENSE = re.compile(
    r"租金|房租|学费|保费|医疗费|物业费|水电费|车贷|房贷|按揭|贷款本息|保险费|工资支出|生活费"
)
_PENDING = re.compile(
    r"未入账|未到账|待到账|还没到账|未实际入账|预计|预期|尚未收到|尚未确认|才到账|尚未入账|待确认"
)
_LOCKED = re.compile(r"锁定|冻结|不能提前|不可提前|无法提前|不可用|不能动用|质押")
# Defer deposits with maturity and penalty clauses to the specialist funding tool.
_SPECIALIST = re.compile(r"定期存款|定存|到期月数|提前支取|提前取出|应急金包含|提前支取费")
_LABEL = re.compile(r"(?:方案|选项|选择|计划|路径)?([甲乙丙丁ABCD])(?!类|股|级|方(?!案)|[A-Za-z])")


def _normalize(text: str) -> str:
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    return re.sub(r"(?<=\d),(?=\d{3}(?:,|\.\d+|万元|元|万|块))", "", text)


def _num(raw: str) -> Decimal:
    if raw[:1].isdigit():
        return Decimal(raw)
    raw = raw.replace("两", "二")
    if "十" in raw:
        a, b = raw.split("十")
        return Decimal((_CN.index(a) if a else 1) * 10 + (_CN.index(b) if b else 0))
    if len(raw) != 1:
        raise ValueError("ambiguous number")
    return Decimal(_CN.index(raw))


def _fen(match: re.Match) -> int:
    value, unit = match.groups()[-2:]
    if len(value) > 17:
        raise ValueError("unbounded amount")
    return to_fen(value, "wan" if unit.startswith("万") else "yuan")


def _amount(text: str, prefix: str) -> int | None:
    matches = list(re.finditer("(?:" + prefix + ")" + _AMOUNT, text))
    return _fen(matches[0]) if len(matches) == 1 else None


def _money(fen: int) -> str:
    return f"{Decimal(fen) / 100:f}元"


def _review(policy, summary, body, sources, **state):
    return dict(
        summaryCn=summary,
        contentCn=body,
        state={**state, "mutated": False},
        sourceTurns=sources,
        policy=policy,
    )


def _share(text):
    m = re.search(rf"(?:覆盖|可付|足够支付)(?:其中的?|约)?({_NUMBER})(%|成)", text)
    if m:
        return _num(m[1]) * (10 if m[2] == "成" else 1)
    return None


def _ratio_review(text, turn):
    fraction = _share(text)
    if fraction is None or not 0 <= fraction < 100 or not _PENDING.search(text):
        return None
    due = re.search(rf"({_NUMBER})(日|天)内(?:需要?|要|应|必须)?支付", text)
    arrival = re.search(rf"(?:预计|预期|最快)(?:第)?({_NUMBER})(?:天|日)(?:后)?(?:到账|入账)", text)
    if not due or not arrival:
        return None
    deadline, incoming = _num(due[1]), _num(arrival[1])
    gap = 100 - fraction
    later = incoming > deadline
    reason = "晚于付款期限" if later else "到账日未获确认"
    return _review(
        "cash.coverage_ratio",
        f"按已落实的资金，{due[1]}日内还差{gap:f}%。",
        f"现有现金覆盖{fraction:f}%，预计第{arrival[1]}日到账的资金{reason}，"
        f"暂不计入期限内可用现金，缺口为{gap:f}%。核实到账回执，另找按期可用的资金或与收款方协商付款时间。",
        [turn],
        coveragePct=float(fraction),
        gapPct=float(gap),
        dueDays=int(deadline),
        incomingDays=int(incoming),
    )


def _goal_review(text, turn):
    if not re.search(r"零收益|不计收益|收益率(?:为)?0%", text):
        return None
    short = _amount(text, r"(?:缺口|还差|仍差|尚差|差额|不足)(?:是|为|有)?")
    contribution = _amount(text, r"每月(?:稳定|可|能|计划|净|固定)*(?:投入|存入|结余|储蓄)")
    if short is None or contribution is None or not re.search(r"期限|年|个月", text):
        return None
    result = f"还差{_money(short)}，当前安排未达标。" if short else "目前没有资金缺口。"
    advice = (
        "可降低目标金额、延长期限或在有结余时增加投入，再按新条件测算。"
        if short
        else "投入金额或期限变化后再测算。"
    )
    return _review(
        "cash.goal_gap",
        "按给出的零收益测算，" + result,
        f"已知每月可投入{_money(contribution)}，判断本次缺口无需重问收入。" + advice,
        [turn],
        suppliedGapFen=short,
        monthlyFen=contribution,
    )


def _cash_review(text, turn):
    if _SPECIALIST.search(text) or not _DUE.search(text):
        return None
    if not re.search(r"现金|账户可用|账户现可用|活期余额", text):
        return None

    def clarify(question):
        return _review("cash.clarify", "需要先核对现金口径", question, [turn], canCalculate=False)

    if re.search(r"应急金|备用金|必须保留|最低余额", text):
        return clarify("请确认可用现金是否已扣除须保留的金额，以及这笔钱能否用于本次付款。")
    if re.search(
        r"其中|包含|包括|总计|合计|或(?:者)?\d|另一个账户|大约|左右|区间|[~至到]\d+(?:万)?元之间", text
    ):
        return clarify("请确认这笔金额是合计数还是分项，并列出本次确实需要支付的各笔金额，避免重复计算。")
    # Conditional alternatives, blocked balances and uncredited funds are not new bills.
    parts = [p for p in re.split(r"[,;。!?]", text) if p]
    balances, bills = [], []
    have_locked = have_pending = arrangement = listing = False
    investment = re.search(
        r"(?:投资资产|投资市值|投资账户)(?:从|由)"
        + _AMOUNT
        + r"(?:降到|降至|跌到|跌至|变为|升至|涨至)"
        + _AMOUNT,
        text,
    )
    for part in parts:
        amounts = [_fen(m) for m in re.finditer(_AMOUNT, part)]
        if re.search(r"分期|分批|尾款|补款|延期|可接受|协商|改付", part):
            arrangement = True
            if _DUE.search(part) or re.search(r"已经同意|双方已确认|已改为", part):
                return clarify("请按最新确认的支付安排，分别列出每期的截止日和应付金额。")
            continue
        if _LOCKED.search(part) and not re.search(r"不受|未被|已解锁", part):
            if _DUE.search(part) or "可用现金" in part:
                return clarify("请分开列出锁定款、可支取现金和到期支出。")
            have_locked = True
            continue
        if (
            _PENDING.search(part)
            and re.search(r"工资|收入|到账|入账|奖金|赎回", part)
            and not _DUE.search(part)
        ):
            have_pending = True
            continue
        if investment and investment[0] in part:
            if len(amounts) != 2:
                return clarify("请将压力情景的资产变化和现金储备分别列出。")
            continue
        cash = _amount(
            part,
            r"(?:可用现金|现金储备|现有现金|手头现金|现金余额|现金可用|账户现可用|账户可用|活期余额)(?:共|为|有|仅剩|余额是|是)?",
        )
        if _DUE.search(part) or (listing and _EXPENSE.search(part)):
            if re.search(
                r"已付清|不再|原定|已取消|无需|不用|免付|取消付款|不必|已支付|已结清|或者|到账|已付|预留",
                part,
            ):
                return clarify("请确认哪些支出仍未支付，哪些已经结清或取消。")
            if cash is not None or not amounts or re.search(r"到|至|[-~]|或|约", part) and len(amounts) > 1:
                return clarify("请把可用余额和各笔确定的应付金额分开列出。")
            listing = True
            bills.extend(amounts)
        elif cash is not None and len(amounts) == 1:
            balances.append(cash)
        elif amounts:
            return clarify("请确认额外款项属于待付款、独立资金，还是已经计入当前余额，避免漏算或重复计入。")
    if len(balances) > 1:
        return clarify("请确认多笔现金是否彼此独立，并给出可用于本次付款的合计余额。")
    if not balances or not bills:
        return None
    if not (
        have_locked
        or have_pending
        or investment
        or len(bills) > 1
        or re.search(r"缺口|余额|够不够|足够|结余", text)
    ):
        return None
    if investment and not re.search(r"独立|单独|另有", text):
        return None
    available, due = balances[0], sum(bills)
    net = available - due
    gap = max(0, -net)
    state = dict(
        availableFen=available, paymentsFen=bills, totalDueFen=due, gapFen=gap, surplusFen=max(0, net)
    )
    lines = [f"按所述可用现金{_money(available)}，需支付{_money(due)}。"]
    if investment:
        old, new = investment.groups()[:2], investment.groups()[2:]
        delta = to_fen(new[0], "wan" if new[1].startswith("万") else "yuan") - to_fen(
            old[0], "wan" if old[1].startswith("万") else "yuan"
        )
        state["scenarioChangeFen"] = delta
        lines.append(
            f"压力情景中投资资产{'损失' if delta < 0 else '增加'}{_money(abs(delta))}，"
            "属于模拟变动，不能当成实际盈亏或从独立现金再扣一次。请核实现金可用余额与支出日。"
        )
    if have_locked:
        lines.append("锁定或冻结的款项不能计入可用现金。")
    if have_pending:
        lines.append(("工资" if "工资" in text else "预计收入") + "尚未确认入账，到账前不计入可用现金。")
    if gap:
        lines.append(f"需在付款前另行落实{_money(gap)}可用资金，或与收款方协商付款安排。")
        if arrangement:
            lines.append("分期须双方确认，尾款的资金来源和到账时间也要落实。")
    result = f"现金缺口{_money(gap)}。" if gap else f"没有现金缺口，支付后结余{_money(net)}。"
    return _review("cash.confirmed_coverage", result, "".join(lines), [turn], **state)


@dataclass
class Option:
    label: str
    cashFen: int | None = None
    months: Decimal | None = None
    costFen: int | None = None
    costRank: str | None = None
    savingsFen: int | None = None
    access: str | None = None
    hedge: bool | None = None
    exposure: Decimal | None = None
    days: Decimal | None = None

    def public(self):
        return {
            k: float(v) if isinstance(v, Decimal) else v for k, v in asdict(self).items() if v is not None
        }


def _match_number(text, before, unit):
    hits = re.findall("(?:" + before + ")(" + _NUMBER + ")" + unit, text)
    return _num(hits[0]) if len(hits) == 1 else None


def _option(label, details):
    """Take quantities within one alternative only. Do not infer an absent fee is zero."""
    item = Option(label)
    item.cashFen = _amount(
        details,
        r"(?:自由现金|可用现金|现金余额|剩余现金|还剩现金|保留现金|剩余资金)(?:仅剩|只剩|剩|有|是|为|仅)?",
    )
    item.months = _match_number(
        details, r"(?:覆盖|维持|支撑)(?:约|达|改为|变为|改成|增加到|升至|降至)?", r"个?月"
    )
    item.costFen = _amount(details, r"(?:成本|费用|手续费|费率成本|代价)(?:约为|为|是|约|共|需)?")
    item.savingsFen = _amount(details, r"(?:节约|节省|省下|少付|少支付)(?:利息|利息支出|利息成本)")
    rank = re.search(r"(?:成本|费用|手续费)(?:较|更|偏|最)?(低|高)", details)
    if rank:
        item.costRank = rank[1]
    if re.search(r"不锁汇|不做锁汇|不锁定汇率|未锁汇|汇率浮动", details):
        item.hedge = False
    elif re.search(r"锁定(?:全额|全部)?汇率|全额锁汇|全额套保", details):
        item.hedge = True
    locked = re.search(r"(?:锁定(?:期|资金)?|封闭期|锁定期为)(" + _NUMBER + r"(?:年|个?月|天))", details)
    if locked:
        item.access = locked[1]
    elif re.search(r"(?:随时可取|随时支取|随取随用|无锁定期)", details):
        item.access = "随时可取"
    exposure = re.search(r"(?:敞口(?:降至|为|降到|剩余)?|保留)(\d+(?:\.\d+)?)%", details)
    if exposure:
        item.exposure = Decimal(exposure[1])
        item.days = _match_number(details, r"(?:需要|耗时|需|用时|等待)", r"个?(?:交易|工作)?[日天]")
        if re.search(r"当日|当天|今日|今天|立即", details):
            item.days = Decimal(0)
    return item


def _offers(text):
    marks = list(_LABEL.finditer(text))
    offers = {}
    for i, mark in enumerate(marks):
        details = text[mark.end() : marks[i + 1].start() if i + 1 < len(marks) else len(text)]
        option = _option(mark[1], details)
        if len(option.public()) == 1:
            continue
        if option.label in offers:
            return {}
        offers[option.label] = option
    return offers


def _cost_order(a, b):
    if a.costFen is not None and b.costFen is not None and a.costFen != b.costFen:
        return (a, b) if a.costFen < b.costFen else (b, a)
    if {a.costRank, b.costRank} == {"低", "高"}:
        return (a, b) if a.costRank == "低" else (b, a)
    return None


def _month_floor(text):
    return _match_number(
        text, r"至少(?:要|需|留出|保留)?|底线(?:为|是|改为|改成|提高到|调至|降至)|不得少于|不低于", r"个?月"
    )


def _month_context(text, prior, turn):
    """Carry over unchanged terms only across adjacent updates to a two-option comparison."""
    active, floor, sources, preference = {}, None, [], None
    for i, prompt in enumerate(prior[-7:] + [text], start=turn - min(len(prior), 7)):
        options = _offers(prompt)
        minimum = _month_floor(prompt)
        change = re.search(
            r"补充|改为|变为|改成|仍可|更新|提高到|降至|调整建议|重新比较|现在优先|改选", prompt
        )
        reset = re.search(
            r"另一位|新客户|换个问题|换个家庭|新方案|新的方案|换成其他方案|另一个|撤销底线|费用未定", prompt
        )
        if len(options) == 2 and minimum is not None and all(v.months is not None for v in options.values()):
            active, floor, sources, preference = options, minimum, [i], None
        elif (
            active
            and change
            and not reset
            and (minimum is not None or options or "优先" in prompt)
            and options.keys() <= active.keys()
            and all(v.months is not None or v.costRank or v.costFen is not None for v in options.values())
        ):
            if re.search(r"(?:撤回|取消|放弃)方案|(?:底线|至少|不低于|不得少于)", prompt) and minimum is None:
                return None
            if minimum is not None:
                floor = minimum
            if re.search(r"(?:成本|费用|费率)(?:改变|调整|变为|上调|下调|变了)", prompt):
                active = {key: replace(v, costRank=None, costFen=None) for key, v in active.items()}
            for key, update in options.items():
                old = active[key]
                if update.months is not None:
                    old = replace(old, months=update.months)
                if update.costRank is not None or update.costFen is not None:
                    old = replace(old, costRank=update.costRank, costFen=update.costFen)
                active[key] = old
            sources.append(i)
        else:
            active = {}
            continue
        if re.search(r"优先(?:降低费用|低费|省钱|节省费用|降低成本)|费用优先|成本优先", prompt):
            preference = "cost"
        elif re.search(r"优先(?:保障|保留更多现金|流动性)|流动性优先", prompt):
            preference = "liquidity"
    return (active, floor, sources, preference) if active else None


def _choose(text, prior, turn):
    context = _month_context(text, prior, turn)
    offers, floor, sources, preference = context or (_offers(text), None, [turn], None)
    if len(offers) != 2:
        return None
    cash_floor = _amount(
        text, r"(?:至少保留|最低保留|现金底线为|现金不得低于|应急金底线为|至少留出|不得低于)"
    )
    a, b = offers.values()

    def answer(kind, summary, detail, chosen=None, **facts):
        return _review(
            "compare." + kind,
            summary,
            detail,
            sources,
            options=[a.public(), b.public()],
            preferred=chosen,
            **facts,
        )

    if floor is not None and a.months is not None and b.months is not None:
        enough = [o for o in (a, b) if o.months >= floor]
        prices = _cost_order(a, b)
        explanation = (
            "；".join(
                f"{o.label}可覆盖{o.months:f}个月" + ("，满足底线" if o in enough else "，不满足底线")
                for o in (a, b)
            )
            + "。"
        )
        if prices:
            explanation += f"{prices[0].label}费用较低，{prices[1].label}费用较高。"
        choice = None
        if len(enough) == 1:
            choice = enough[0]
        elif len(enough) == 2 and prices and preference == "cost":
            choice = prices[0]
        elif len(enough) == 2 and preference == "liquidity" and a.months != b.months:
            choice = max(enough, key=lambda o: o.months)
        if len(enough) == 2:
            explanation += "两项均满足现金底线。"
            if a.months != b.months:
                explanation += f"{max(enough, key=lambda o: o.months).label}保留的现金覆盖期更长。"
        if choice:
            detail = ("按最新补充重新比较，" if len(sources) > 1 else "") + f"优先考虑{choice.label}。"
        else:
            detail = "还需确认费用和流动性的优先顺序。" if enough else "两项均不足，先增加现金缓冲。"
        return answer(
            "reserve_months",
            f"按{floor:f}个月的现金底线比较",
            explanation + detail,
            choice.label if choice else None,
            minimumMonths=float(floor),
        )

    if cash_floor is not None and a.cashFen is not None and b.cashFen is not None:
        eligible = [o for o in (a, b) if o.cashFen >= cash_floor]
        gap = {o.label: max(0, cash_floor - o.cashFen) for o in (a, b)}
        lines = [f"现金底线为{_money(cash_floor)}。"]
        for o in (a, b):
            lines.append(
                f"{o.label}保留{_money(o.cashFen)}"
                + (f"，还差{_money(gap[o.label])}。" if gap[o.label] else "，满足底线。")
            )
        candidate = eligible[0] if len(eligible) == 1 else None
        if candidate:
            other = a if candidate is b else b
            lines.append(f"当前优先{candidate.label}。")
            if other.savingsFen:
                lines.append(f"代价是放弃{other.label}可节约的{_money(other.savingsFen)}利息。")
            lines.append("额外可用现金补足缺口，或经客户明确调整现金底线后，再重评。")
        elif eligible:
            lines.append("两项均满足底线，下一步比较净利息成本与可用现金。")
        else:
            lines.append("两项都不满足底线，先补足备用金。")
        return answer(
            "reserve_amount",
            "按现金底线核对备选方案",
            "".join(lines),
            candidate.label if candidate else None,
            minimumFen=cash_floor,
            gapsFen=gap,
        )

    if a.exposure is not None and b.exposure is not None and "敞口" in text:
        deadline = _match_number(text, r"(?:要求|需要|须|必须|在)", r"(?:个交易)?[日天]内")
        if deadline is None or any(o.days is None or o.exposure > 100 for o in (a, b)):
            return None
        ready = [o for o in (a, b) if o.days <= deadline]
        priority = re.search(r"优先(?:降低风险|降低敞口|减小敞口)|风险优先", text)
        fastest = re.search(r"速度优先|优先(?:速度|尽快|当日|时效)", text)
        preferred = None
        if len(ready) == 1:
            preferred = ready[0]
        elif ready and bool(priority) != bool(fastest):
            rank = "exposure" if priority else "days"
            if getattr(a, rank) != getattr(b, rank):
                preferred = min(ready, key=lambda o: getattr(o, rank))
        facts = "；".join(
            f"{o.label}剩余敞口{o.exposure:f}%，"
            + ("当日可完成" if o.days == 0 else f"需{o.days:f}日")
            + ("，在期限内" if o in ready else "，超期")
            for o in (a, b)
        )
        if a.exposure != b.exposure and a.days != b.days:
            facts += f"。{min((a,b),key=lambda o:o.days).label}更快，{min((a,b),key=lambda o:o.exposure).label}剩余汇率风险敞口更低"
        if preferred:
            advice = f"按当前优先顺序选{preferred.label}。"
        else:
            advice = "两项都超期。" if not ready else "还需确认优先降低敞口还是优先提速。"
        return answer(
            "fx_timing",
            f"按{deadline:f}日的期限比较",
            facts + "。" + advice + "请核对交易日历。如果时限改变，应重评选择。",
            preferred.label if preferred else None,
            deadlineDays=float(deadline),
        )

    if a.costFen is None or b.costFen is None:
        return None
    diff = abs(a.costFen - b.costFen)
    comparison = f"{a.label}成本{_money(a.costFen)}，{b.label}成本{_money(b.costFen)}。"
    prices = _cost_order(a, b)
    comparison += f"{prices[1].label}多付{_money(diff)}。" if prices else "两者费用相同。"
    if {a.hedge, b.hedge} == {True, False} and re.search(
        r"不能承受|不可承受|不接受汇率|预算上限|不能超支|需锁定", text
    ):
        fixed, floating = (a, b) if a.hedge else (b, a)
        return answer(
            "fx_budget",
            "比较锁汇费用和预算风险",
            comparison
            + f"{floating.label}不锁汇，人民币支出随汇率变化。现有预算承受不了汇率上涨，优先选锁汇的{fixed.label}。"
            "若预算或承受能力改变，再按新的报价和费用重评。",
            fixed.label,
            costDifferenceFen=diff,
        )
    if a.access and b.access and (a.access == "随时可取") != (b.access == "随时可取"):
        flexible, locked = (a, b) if a.access == "随时可取" else (b, a)
        if not re.search(r"硬条件|必须随时|需要随时|不能锁定|流动性优先", text) or re.search(
            r"不是硬条件|不再要求", text
        ):
            return None
        return answer(
            "access",
            "按取用要求比较",
            comparison
            + f"{locked.label}锁定{locked.access}，不满足随时取用要求，应选随时可取的{flexible.label}。"
            f"若客户放宽取用限制且期限覆盖锁定期，再考虑{locked.label}。",
            flexible.label,
            costDifferenceFen=diff,
        )
    return None


def review_liquidity(message: str, history: list[dict]) -> dict | None:
    prior = [
        _normalize(m["content"])
        for m in history
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    text = _normalize(message)
    if not text or re.search(
        r"美元|欧元|港元|英镑|日元|港币|USD|HKD|EUR|负数|人民币以外|[+-]\d|假设.{0,8}或者", text, re.I
    ):
        return None
    turn = len(prior) + 1
    try:
        if _LABEL.search(text) or (prior and re.search(r"底线|优先|覆盖期", text)):
            return _choose(text, prior, turn)
        return _goal_review(text, turn) or _ratio_review(text, turn) or _cash_review(text, turn)
    except (InvalidOperation, ValueError, OverflowError):
        return None
