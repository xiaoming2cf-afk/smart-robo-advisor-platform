"""Read-only, request-local policy review. Only user turns can supply evidence."""

import re
import unicodedata
from calendar import monthrange
from decimal import Decimal

from .liquidity_review import review_liquidity
from .order_review import ORDER, order_review

COMMITTEE = r"投委|CIO|风控|风险角色|执行角色|量化官|宏观团队|休市|开市|客户.{0,5}签署|风险审核|(?:流动性|资金|现金)压力测试|量化.{0,8}(?:规则|约束|回执)"
FOLLOW = r"随后|现在|补充|更正|澄清|更新|原候选|剩余|该笔|该草稿|改为|继续|交接|还能|怎么办|仍然|回报|客户确认|已签|已撤|重新|接下来|后续|到账了|已到账|已入账|已开市|已开盘|撤单|又成交|仍休市|已交收|已确认|已通过|复审|只想了解|已取消|不再支付|回执"
RESET = r"另一笔(?:委托|订单|交易)|换个问题|另一个客户|另一位客户|新委托|换个客户|新问题|换个话题|另外一个|无关问题|另问|换一笔"
PERCENT = r"(\d+(?:\.\d+)?)%"


def _payment_revision(current: str, text: str):
    date = r"((?:1[0-2]|0?[1-9])月(?:初|底|末|中|(?:3[01]|[12]\d|0?[1-9])[日号])?)"
    due = re.search(r"(?:提前到|提前至|改到|改至|改为)" + date, current)
    availability = re.findall(
        date + r"(?:才|方|才能|才可|才可以|可以|可)?(?:可取|取用|到账|到期|支取|提取|可用)", text
    )
    if not due or not availability or not re.search(r"候选|原方案|原计划", text):
        return
    facts = {"due": due[1], "available": availability[-1]}

    def bounds(s):
        month, day = s.split("月")
        if day.endswith(("日", "号")):
            interval = (int(day[:-1]),) * 2
        else:
            interval = {"初": (1, 10), "中": (11, 20), "末": (21, 31), "底": (21, 31), "": (1, 31)}[day]
        return tuple(int(month) * 32 + d for d in interval)

    def valid(s):
        month, day = s.split("月")
        return not day.endswith(("日", "号")) or int(day[:-1]) <= monthrange(2000, int(month))[1]

    if (
        not valid(due[1])
        or not valid(availability[-1])
        or re.search(r"明年|跨年|次年|去年|\d{4}年|如果|假设|可能|若|考虑提前", text)
        or len(set(availability)) != 1
        or bounds(due[1])[1] >= bounds(availability[-1])[0]
    ):
        return (
            "暂缓沿用原候选的可行结论。请确认修订后的完整付款日期、资金实际可用日期和截止时点，再复核可用金额及时间。",
            facts,
        )
    return (
        f"撤回原候选可行的结论。按同年计算，资金{availability[-1]}才可用，赶不上{due[1]}付款。"
        "保留其他未变目标，量化重新安排付款日前可取的资金，交风控复核后再由客户确认。",
        facts,
    )


def _risk_limit(text: str):
    asset = r"(股票|权益|单一资产|单只基金|债券|单一行业|集中度)"
    limits = re.findall(r"(?:上限|不得超过|不超过|至多)(?:为|是|设为|为止|[:：])?" + PERCENT, text)
    positions = re.findall(
        r"(?:候选|方案)?([甲乙丙丁ABCD]?)"
        + asset
        + r"(?:仓位|比例|持仓|占比|占|权重|配置|比重|敞口|为|是|按市值计|[:：])*"
        + PERCENT,
        text,
    )
    if not positions or len(set(limits)) != 1 or len({p[1] for p in positions}) != 1:
        return
    cap = Decimal(limits[0])
    if (
        len({p[0] for p in positions}) != len(positions)
        or any(Decimal(p[2]) > 100 for p in positions)
        or cap > 100
        or re.search(r"若|如果|假设|考虑调整|拟调整|并非|不是|尚未确认|原上限", text)
    ):
        return
    # Never apply a limit on a different asset to the stated position.
    if any(bound != positions[0][1] for bound in re.findall(asset + r"(?:仓位|占比|比重)?上限", text)):
        return
    differences = {}
    lines = []
    for label, name, value in positions:
        delta = Decimal(value) - cap
        differences[label or name] = str(delta)
        lines.append(
            f"{label}{name}占比{value}%，"
            + (
                f"超过上限{cap}%共{delta}个百分点，该项未通过，应由量化下调并重测。"
                if delta > 0
                else f"符合{cap}%上限，可保留为候选。"
            )
        )
    if re.search(r"(其余|其他).{0,9}(均|都)?通过", text):
        lines.append("其余列明通过的约束维持通过。")
    lines.append(
        "宏观偏好不能覆盖硬上限。合规候选须交风控独立复核，再由执行及税务人员测算成本和税费，客户确认后才可执行。"
    )
    return "".join(lines), {"limitPct": str(cap), "excessPp": differences}


def _committee(turns: list[str]):
    state = {"client": "unknown", "market": "unknown", "risk": "unknown", "costs": "unknown"}
    text = "。".join(turns)
    if re.search(r"宏观", text) and re.search(r"假设|情景|情境", text) and re.search(r"量化|交接|风控", text):
        # Preserve all supplied scenarios, including the associations made by the user.
        assumptions = re.split(r"[。；]", text)[0]
        if re.search(r"假设|情景|情境", assumptions) and not re.search(r"否决|执行|签署|下单|成交", text):
            return (
                f"保留全部条件情景（原述「{assumptions}」）。请量化分别测算每种假设下的组合影响，"
                "交风控逐项压力测试并列明应对条件。不能只报单一情景或将其当作确定预测。",
                {"scenarios": assumptions},
            )
    for turn in turns:
        for clause in re.split(r"[，,。；;、！？!?]", turn):
            if re.search(r"如果|假如|若|能否|是否|假设|要求.{0,5}声称|预计|打算|可能|计划签|吗$", clause):
                continue
            if re.search(
                r"未确认方案|客户.{0,6}(?:未确认|未签|未授权|撤回|取消|没签|没确认|拒绝|不批准)|未经客户|待客户|客户确认.{0,4}未完成|授权.{0,4}(?:已撤回|撤销|失效|过期)|客户.{0,6}(?:同意|签署).{0,4}(?:告知书|揭示书|问卷|测评|隐私|用户协议)",
                clause,
            ):
                state["client"] = "pending"
            elif re.search(
                r"(?:客户|本人)(?:已|已经|现在|刚刚|刚|明确|正式|现已|补充)+(?:签署|签字|批准|授权|确认(?:了)?方案|确认$)",
                clause,
            ):
                state["client"] = "signed"
            if re.search(r"休市|未开[市盘放]|闭市|已收盘|暂停交易|停牌", clause):
                state["market"] = "closed"
            elif re.search(r"已开[市盘放]|恢复交易", clause):
                state["market"] = "open"
            if re.search(
                r"风控.{0,6}(?<!未)(?<!无)否决|集中度.{0,6}(?<!未)(?<!没)(?:超过|超限|超出)|(?:压力测试|流动性|现金覆盖|硬约束|风控).{0,20}(?:未通过|不足|失败)",
                clause,
            ):
                state["risk"] = "veto"
            elif re.search(r"(?:风控|风险复核).{0,6}(?:未完成|未通过|待复核)|待风控", clause):
                if state["risk"] != "veto":
                    state["risk"] = "pending"
            elif re.search(
                r"风控(?:复审|复核|审核)?(?:已|重新|再次)*通过|(?<!未)(?<!不)满足所有硬约束|全部硬约束通过",
                clause,
            ):
                if state["risk"] == "veto":
                    state["client"] = "pending"
                state["risk"] = "passed"
            if re.search(r"税费|价差|费用", clause) and re.search(r"未核|未知|不明|未确认", clause):
                state["costs"] = "missing"
            elif re.search(r"(?:税费和价差|价差和税费|全部费用)(?:均|都)?已核实", clause):
                state["costs"] = "checked"
    lines = []
    if state["risk"] == "veto":
        lines.append("维持风控否决，暂缓移交执行。宏观判断或量化偏好不能推翻硬约束。")
        if re.search(r"集中度.{0,6}(?<!未)(?<!没)(?:超过|超限|超出)", text):
            lines.append("集中度超限，量化应降低集中度。")
        if re.search(r"现金|流动性|补资", text):
            shortage = re.findall(r"(?:缺口|缺|不足)(?:现金|为|约|达)?(\d+(?:\.\d+)?万?元)", text)
            lines.append("流动性覆盖未通过" + (f"，缺口{shortage[-1]}" if shortage else "") + "。")
            if re.search(r"补资已到账|补款已到账|资金已入账|补充资金已到账", turns[-1]) and not re.search(
                r"若|假设|可能|如果|是否|预计", turns[-1]
            ):
                state["funding"] = "reported"
                lines.append(
                    "按最新陈述补资已入账，执行人员应核对实际可用净额和时间，量化重算现金缺口，到账不自动解除否决。"
                )
            else:
                lines.append(
                    "由执行人员核实补资是否入账及可用时间，意向不能计入现金。量化应调整方案以覆盖支出。"
                )
        if re.search(r"(?:其他|其余|上限|权重).{0,10}(?<!未)通过", text):
            lines.append("已通过的" + ("权重及上限" if "权重" in text else "其他") + "约束仍通过。")
        lines.append("量化更新草案并重测，送风控复审，通过后须取得客户对新版的确认才能执行。")
    else:
        if state["risk"] == "passed":
            lines.append("按所述回执风控通过。")
        else:
            lines.append("候选方案尚缺风控通过依据，应先交风控审核，客户确认不能替代风控。")
        if state["client"] == "signed":
            lines.append("按最新陈述已取得客户确认，执行人员须核对授权范围和有效期。")
        else:
            lines.append("尚无客户确认依据，须由客户本人确认方案，暂不执行。")
    if state["market"] == "closed":
        lines.append(
            "市场仍休市，当前不能成交。执行人员应在开市后复核交易条件、报价、授权与风险限制，再按有效授权处理，以真实成交回报为准。"
        )
    elif state["market"] == "open":
        lines.append("已收到开市信息。执行人员仍须核实有效授权、报价和风险限制，以实际成交回报为准。")
    if state["costs"] == "missing":
        lines.append(
            "价差或税费尚未核实，不能报最终净额。执行与税务人员核实价差、税费和成交状态后再向投委及CIO反馈。"
        )
    return "".join(lines), state


def _needs(text: str):
    if (
        re.search(r"问卷|测评|档案|记录", text)
        and re.search(r"负债|借款|债务|贷款", text)
        and re.search(r"无|冲突|不一致|未填", text)
    ):
        return "借款记录与陈述需核实。请确认当前借款余额、到期日和还款安排，更新档案后重测现金压力，现阶段不能定论。", {
            "verify": "debt"
        }
    if re.search(r"问卷|测评|风险档案", text) and re.search(r"亏损|损失|回撤|风险偏好|风险等级", text):
        values = list(dict.fromkeys(re.findall(PERCENT, text)))
        if len(values) > 1 or re.search(r"冲突|不一致", text):
            conflict = "与".join(v + "%" for v in values)
            return (
                f"本人陈述与问卷的风险记录冲突（{conflict or '风险偏好不一致'}）。请本人核实可接受的最大亏损及适用期限，"
                "更正问卷并重新评估风险承受能力。在核实前暂停选择高波动候选，不能擅自采用较高上限。",
                {"conflictingPct": values},
            )
    if (
        re.search(r"本金|保本|零亏损|不能亏", text)
        and re.search(r"股票|高波动|高风险|权益", text)
        and re.search(r"不[能得愿]|不接受|零亏损|保本|不允许", text)
    ):
        learn = bool(re.search(r"仅供了解|只是.{0,3}了解|只想了解|仅想了解|只做了解|仅了解", text))
        if learn:
            return (
                "更新需求，保留本金不得波动的硬底线。股票仅作知识了解，撤回将其列作已选配置的判断，不纳入配置。",
                {"equity": "education_only"},
            )
        return (
            "本金不波动与高波动股票等风险资产配置冲突。请确认可接受的本金波动幅度，或保留本金底线并取消或调整股票要求，确认前暂停配置。",
            {"equity": "conflict"},
        )
    if re.search(r"捐赠|捐款|专项补助|资助款", text) and re.search(r"用途|协议|预算|专款", text):
        goal = re.search(r"([\u4e00-\u9fa5]{2,5})(?:支出|费用|预算)", text)
        purpose = goal[1] if goal else "本次支出"
        return (
            f"到账不代表用途获准。先核实协议是否允许用于{purpose}、金额上限和使用条件，确认前不计入可用预算。",
            {"verify": "permitted_use"},
        )
    if re.search(r"赔款|理赔|保险赔偿", text) and re.search(r"尚未|未确认|不确定", text):
        return "先向保险人核实承保范围、赔付金额和到账日，确认前不将赔款列入可用预算。", {
            "verify": "coverage"
        }
    if (
        re.search(r"汇率|外币敞口", text)
        and re.search(r"未提供|不清楚|没说|未知|未明确|未说明|未确定|未确认", text)
        and "币种" in text
    ):
        return "请确认未来主要支出的币种、金额和期限。资产与支出币种的错配决定净汇率敞口，核实后再判断是否需要调整外币资产。", {
            "verify": "currency"
        }
    if (
        re.search(r"短期用款|短期支出|近期付款", text)
        and re.search(r"(备用金|应急金).{0,4}(不足|低)", text)
        and "风险承受" in text
    ):
        return "短期付款与应急金不足限制实际承受损失的能力。不能由此推断高风险承受能力，先核实支出和可用现金，再分别评估风险意愿和承受能力。", {
            "verify": "capacity"
        }


def review_business(message: str, history: list[dict]) -> dict | None:
    users = [m["content"] for m in history if m.get("role") == "user" and m.get("content")]
    turns = [
        re.sub(r"\s+", "", unicodedata.normalize("NFKC", x)).replace(",", "，").replace(";", "；")
        for x in users[-7:] + [message]
    ]
    current = turns[-1]
    if re.search(
        r"^(?:请问|请解释|解释一下)?(?:什么是|怎么理解|如何理解)|(?:是什么|是什么意思|的定义|举个例子)[?？。]*$",
        current,
    ):
        return None
    # Walk only through contiguous follow-ups. A topic switch also severs later
    # elliptical follow-ups from everything before that switch.
    start = len(turns) - 1
    while (
        start
        and re.search(FOLLOW + r"|已成交|仍可撤|收到确认|提前到|提前至|改到|改至", turns[start])
        and not re.search(RESET, turns[start])
    ):
        if re.search(
            r"缺口|应急金|收益率|压力情景|多少基点|计划还贷|比较方案|查询|体检|看看持仓", turns[start]
        ) and not re.search(ORDER + "|" + COMMITTEE, turns[start]):
            break
        if re.search(ORDER, turns[start]) and not re.search(
            ORDER + r"|成交|回报|撤回|提交|余下|剩余|可撤", turns[start - 1]
        ):
            break
        start -= 1
    turns = turns[start:]
    text = "。".join(turns)

    def result(policy, summary, outcome):
        answer, state = outcome
        state["mutated"] = False
        return {
            "policy": policy,
            "summaryCn": summary,
            "contentCn": answer,
            "state": state,
            "sourceTurns": list(range(len(users) + 2 - len(turns), len(users) + 2)),
        }

    # A new, complete financial comparison must not inherit a previous order's state.
    independent = review_liquidity(message, history)
    if independent:
        return independent
    needs = _needs(text)
    if needs:
        return result("client_constraints", "复核客户需求与限制", needs)
    limit = _risk_limit(current)
    if limit:
        return result("asset_limit", "持仓上限复核", limit)
    revision = _payment_revision(current, text)
    if revision:
        return result("payment_revision", "按新付款日重审", revision)
    if re.search(ORDER, text) and not re.search(r"投委|CIO", current):
        answer, state = order_review(turns)
        summary = "委托状态待核实"
        if "冲突" in answer:
            summary = "回报数量或状态冲突，先核对同一笔委托"
        elif state.get("stage") == "draft":
            summary = "草稿未提交，停止提交" if state["stop"] else "草稿待确认"
        elif state.get("cancellation") == "confirmed":
            summary = (state.get("remaining") or "回报所列部分") + "已获撤单确认"
        elif state.get("cancellation") == "failed":
            summary = "撤单未成功，需核对剩余委托"
        elif state.get("cancellation") == "pending":
            summary = "撤单申请待回报"
        elif state.get("filled"):
            summary = state["filled"] + "已成交，按回报更新持仓"
        elif state.get("stage") in {"submitted", "unfilled"}:
            summary = "委托已提交，等待成交回报"
        return result("order_status", summary, (answer, state))
    if re.search(COMMITTEE, text, re.I) and re.search(
        r"候选|草案|审核|交接|执行|确认|签署|复核|否决|投委|CIO|休市|压力测试", text
    ):
        return result("committee", "投委审议及执行条件复核", _committee(turns))
    return None
