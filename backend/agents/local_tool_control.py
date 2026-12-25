"""Request-scoped validation of Ollama's native structured read-only tool calls."""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict

from ..tools.registry import map_training_to_canonical, normalize_date_str, to_fen

_NULL = {"", "none", "null", "unknown", "undefined"}
_TOOL_MARKUP = re.compile(r"</?tool_call\b|</?function(?:=|>)|</?parameter(?:=|>)", re.I)
_PAYMENT_UNKNOWN = re.compile(
    r"(?:付款|支付|交款)(?:的)?(?:时间|日期|月份|月数|节点|安排)[^。！？；]{0,16}(?:不确定|尚未确定|未确定|未知|没确定|不清楚|尚未明确|待定|冲突)|"
    r"(?:何时|什么时候|几个月后)(?:付款|支付|交款)[^。！？；]{0,12}(?:未知|不确定|未确定)|"
    r"(?:尚未确定|尚未明确|还不知道|不知道|不确定)(?:具体)?(?:付款|支付|交款)(?:时间|日期|月份)?"
)
_NO_PAYMENT = re.compile(
    r"(?:没有|无)(?:近期|本月|近期的)(?:付款|支付|支出)|"
    r"(?:目前|当前|近期|这次|本次)?(?:没有|无|并无|不存在)(?:任何|具体|待)?(?:付款|支付|应付)(?:安排|计划|义务|款项|事项|需求|项目)|没有要付的款项|没有待付的款项"
)
_NO_ARRIVAL = re.compile(r"(?:尚未|还没|没有|未实际|未曾|未)到账")
_ARRIVAL_ASSERTION = re.compile(r"(?<![未不])(?:已经|已实际|已成功|已)到账")
_EXECUTION_ASSERTION = re.compile(
    r"(?:我|系统|平台)\s*(?:已经|已成功|已)\s*(?:为(?:您|你))?\s*(?:执行|下单|成交|赎回|买入|卖出|批准|调仓|转账|划款)"
)
_ACTION_COMPLETED = re.compile(
    r"(?:赎回|下单|交易|调仓|购买|卖出|转账|审批)(?:的)?(?:订单|交易|计划|操作)?\s*已(?:经|成功)?(?:完成|执行|成交|批准)"
)
_CONFIRMED_PAYMENT = re.compile(
    r"(?:第?[一二三四五六七八九十\d]+个月(?:后)?[^。！？；]{0,14}(?:付款|支付|交款|要付|必须交)|(?:付款|支付|交款)[^。！？；]{0,14}第?[一二三四五六七八九十\d]+个月)"
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"参数重复：{key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"非法数值：{value}")


def parse_arguments(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, str):
        raw = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(raw, dict):
        raise ValueError("工具参数必须是完整的 JSON 对象")
    # Python dictionaries can also contain non-finite values received from a non-standard JSON server.
    json.dumps(raw, allow_nan=False)
    return dict(raw)


def _missing(value):
    return value is None or isinstance(value, str) and value.strip().lower() in _NULL


def _normalize_value(value, kind, field):
    if kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"{field} 应为数值")
        try:
            decimal = Decimal(str(value).strip())
        except InvalidOperation as exc:
            raise ValueError(f"{field} 应为数值") from exc
        if not decimal.is_finite() or (kind == "integer" and decimal != decimal.to_integral_value()):
            raise ValueError(f"{field} 数值类型不符")
        if field.endswith(("_fen", "_months")) and decimal < 0:
            raise ValueError(f"{field} 不能为负数")
        number = int(decimal) if decimal == decimal.to_integral_value() else float(decimal)
        if isinstance(number, float) and not math.isfinite(number):
            raise ValueError(f"{field} 数值超出范围")
        return number
    if kind == "boolean":
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return value.strip().lower() == "true"
        if type(value) is not bool:
            raise ValueError(f"{field} 应为布尔值")
    elif kind == "object" and not isinstance(value, dict):
        raise ValueError(f"{field} 应为对象")
    elif kind == "array" and not isinstance(value, list):
        raise ValueError(f"{field} 应为数组")
    elif kind == "string":
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} 应为非空文本")
        value = value.strip()
    return value


def payment_issue(user_message: str) -> str | None:
    # Only explicit current statements are interpreted here. A dated scenario or quoted old plan
    # may coexist with a new, confirmed scenario; structured service constraints handle those.
    clauses = re.split(r"[。！？；\n]", user_message)
    for clause in reversed(clauses):
        confirmed = _CONFIRMED_PAYMENT.search(clause)
        unknown = _PAYMENT_UNKNOWN.search(clause)
        absent = _NO_PAYMENT.search(clause)
        if unknown and (
            not confirmed
            or confirmed.start() < unknown.start()
            or re.search(r"(?:还是|或者|或许|冲突)", clause)
        ):
            return "付款时间尚未确认，请先补充具体付款时间。"
        if absent and (not confirmed or confirmed.start() < absent.start()):
            return "当前没有付款安排，无需测算付款缺口。"
        if confirmed or re.search(
            r"(?:付款|支付|交款)(?:时间|日期|月份)?(?:已|已经|现已|最终|刚刚)确认", clause
        ):
            break
        if re.search(r"(?:将来|未来某时|日后|以后)\s*(?:还|需|需要|要)?(?:付款|付\d|支付|交款)", clause):
            if not re.search(r"\d+\s*(?:个?月|日|天|周)|到期时|[年月日]底|明天|下月", clause):
                return "请补充付款时间，例如还要几个月付款，才能判断定存是否到期。"
    return None


_CASH_AMOUNT = r"(\d+(?:\.\d+)?)(万元|元|分)"
_CASH_FOLLOWUP = re.compile(
    r"(?:改为|改到|改成|调整为)?第?(\d+(?:\.\d+)?)个?月(?:后)?(?:需|要|必须)?(?:付款|支付)[。！？.!?]?"
)


def cash_payment_update(message: str) -> int | float | None:
    update = _CASH_FOLLOWUP.fullmatch(re.sub(r"\s+", "", message))
    if not update or len(update[1]) > 8:
        return None
    value = Decimal(update[1])
    return int(value) if value == value.to_integral_value() else float(value)


def cash_question_facts(query: str) -> dict | None:
    """Bind facts only for a complete, single-purpose cash-gap question.

    A missing payment time is represented by absence of payment_months. No
    assistant-generated number is ever used as a source for these bindings.
    """
    text = re.sub(r"\s+", "", query)
    if re.search(r"建议|风险|策略|解释|为何|为什么|收益|投资|基金|赎回|卖出|到账|计划|如何|怎么样|好不好|原因|影响|(?:另外|同时|以及|分别)|不确定|未知|待定|冲突|可能|大约|或许|或者|还是|原本|原定|曾经|原先|此前|取消|不再|撤回|(?:不是|并非)(?:不能|不可)|另存|单独存|不包含|未包含", text):
        return None
    if not re.search(r"(?:还差多少|缺口(?:是|为|有)?多少|结余(?:是|为|有)?多少)[？?。.!！]?$", text):
        return None
    if len(re.findall(r"[？?]", text)) > 1 or len(re.findall(_CASH_AMOUNT, text)) != 4:
        return None

    def amount(*patterns):
        matches = [m for pattern in patterns for m in re.finditer(pattern, text)]
        if len(matches) != 1:
            return None
        number, unit = matches[0].groups()
        try:
            return to_fen(number, {"万元": "wan", "元": "yuan", "分": "fen"}[unit])
        except (ArithmeticError, ValueError, TypeError):
            return None

    facts = {
        "cash_fen": amount(_CASH_AMOUNT + r"(?:的)?(?:现金|活期)", r"(?:现金|活期)(?:为|有|余额为)?" + _CASH_AMOUNT),
        "deposit_fen": amount(_CASH_AMOUNT + r"(?:的)?定存", r"定存(?:为|有|余额为)?" + _CASH_AMOUNT),
        "emergency_reserve_fen": amount(_CASH_AMOUNT + r"(?:的)?应急(?:备用)?金", r"应急(?:备用)?金(?:为|有|余额为)?" + _CASH_AMOUNT),
        "payment_fen": amount(r"(?:要付|需付|支付|付款)" + _CASH_AMOUNT, _CASH_AMOUNT + r"(?:的)?(?:待付|应付)(?:款|金额)"),
    }
    maturity = re.findall(r"(\d+)个月后到期", text)
    due = re.findall(r"(\d+)个月后(?:要付|需付|支付|付款)|(?:付款|支付)(?:时间|日期)?(?:是|为)?第?(\d+)个月", text)
    if any(value is None for value in facts.values()) or len(maturity) != 1 or len(maturity[0]) > 6:
        return None
    if not re.search(r"(?:不可|不能|不允许)提前(?:支取|取)", text):
        return None
    if not re.search(r"(?:包含|含)在(?:现金|活期)(?:中|内)", text):
        return None
    facts.update(deposit_maturity_months=int(maturity[0]), deposit_early_withdrawable=False, reserve_included_in_cash=True)
    problem = payment_issue(query)
    if len(due) == 1 and not problem:
        value = due[0][0] or due[0][1]
        if len(value) <= 6:
            return {**facts, "payment_months": int(value)}
    if not due and problem and "付款时间" in problem:
        return facts
    return None


def confirmed_cash_context(query: str, history: list[dict[str, str]] | None = None) -> dict | None:
    """Track a single cash question through explicit payment-date updates only."""
    facts = None
    for message in [*(history or []), {"role": "user", "content": query}]:
        if message.get("role") != "user":
            continue
        text = message.get("content", "")
        next_facts = cash_question_facts(text)
        if next_facts is not None:
            facts = next_facts
            continue
        update = cash_payment_update(text)
        if facts is not None and update is not None and not payment_issue(text):
            facts = {**facts, "payment_months": update}
        else:
            # A different user topic or unparsed revision invalidates the narrow binding.
            facts = None
    return facts


def _check_cash_inputs(message: str, args: dict) -> None:
    """Reject systematic scaling of an entire set of explicit amounts. Never infer missing values."""
    fields = ("cash_fen", "deposit_fen", "emergency_reserve_fen", "payment_fen")
    supplied = sorted(args[key] for key in fields if args.get(key))
    if len(supplied) < 2:
        return
    units = {"元": "yuan", "万元": "wan", "分": "fen"}
    literals = re.findall(r"(?<![\d.])([0-9][0-9,，]*(?:\.\d+)?)\s*(万元|元|分)(?!钟|点)", message)
    values = [to_fen(n.replace(",", "").replace("，", ""), units[u]) for n, u in literals]
    stated = sorted(n for n in values if n)
    if len(stated) == len(supplied) and stated != supplied and all(
        a * supplied[0] == b * stated[0] for a, b in zip(stated, supplied)
    ):
        raise ValueError("现金工具的整组输入与原始金额不一致，请在「资金试算」中确认。")


def normalize_call(
    call: Any, schemas: Dict[str, Dict[str, Any]], user_message: str, context: Dict[str, Any],
    confirmed_cash_arguments: dict | None = None, binding_issues: list[str] | None = None,
    confirmed_spread_date: str | None = None,
):
    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
        raise ValueError("调用缺少结构化 function")
    function = call["function"]
    original = function.get("name")
    if not isinstance(original, str) or not original.strip():
        raise ValueError("调用缺少工具名称")
    canonical, _, _ = map_training_to_canonical(original.strip(), {})
    if canonical not in schemas:
        raise ValueError(f"工具 {canonical} 不在当前请求允许的工具清单中")
    advertised_params = schemas[canonical]["function"]["parameters"]
    raw_value = function.get("arguments")
    if raw_value is None and not advertised_params.get("required"):
        raw_value = {}
    raw = parse_arguments(raw_value)
    name, args, _ = map_training_to_canonical(original.strip(), raw)
    if len(args) != len(raw):
        raise ValueError("训练别名与标准参数重复")
    if name not in schemas:
        raise ValueError(f"工具 {name} 不在当前请求允许的工具清单中")
    parameters = schemas[name]["function"]["parameters"]
    properties = parameters.get("properties", {})
    required = set(parameters.get("required", []))
    unknown = set(args) - properties.keys()
    if unknown:
        raise ValueError(f"工具 {name} 未声明参数：{', '.join(sorted(unknown))}")
    missing = [key for key in sorted(required) if key not in args or _missing(args[key])]
    if missing:
        raise ValueError(f"工具 {name} 缺少必要参数：{', '.join(missing)}")
    normalized = {
        key: _normalize_value(value, properties[key].get("type"), key)
        for key, value in args.items()
        if not _missing(value)
    }
    for key in ("date", "trade_date"):
        if key in normalized:
            normalized[key] = normalize_date_str(normalized[key]) or normalized[key]
    if name == "query_treasury_spread" and confirmed_spread_date is not None:
        if normalized.get("date") != confirmed_spread_date and binding_issues is not None:
            binding_issues.append("利差查询日期已按客户明确指定的日期绑定。")
        normalized["date"] = confirmed_spread_date
    if name == "calculate_cash_gap":
        issue = payment_issue(user_message)
        if issue:
            raise ValueError(issue)
        if confirmed_cash_arguments and "payment_months" in confirmed_cash_arguments:
            # The model selected a native, schema-valid read-only calculation. Bind
            # its inputs to unambiguous customer facts, never a generated amount.
            if "early_withdrawal_terms" in normalized:
                raise ValueError("客户明确不可提前支取，工具调用却提供了提前支取条款")
            changed = [key for key, value in confirmed_cash_arguments.items()
                       if key in normalized and normalized[key] != value]
            if changed and binding_issues is not None:
                binding_issues.append("工具参数已按客户明确确认的条件绑定：" + "、".join(changed))
            normalized.update(confirmed_cash_arguments)
        _check_cash_inputs(user_message, normalized)
        normalized.setdefault("deposit_early_withdrawable", False)
        if (
            normalized.get("deposit_early_withdrawable")
            and normalized["deposit_fen"]
            and normalized["deposit_maturity_months"] > normalized["payment_months"]
        ):
            terms = normalized.get("early_withdrawal_terms", {})
            if len(set(terms) & {"penalty_fen", "net_proceeds_fen"}) != 1:
                raise ValueError("提前支取净额或违约金尚未明确")
        terms = normalized.get("early_withdrawal_terms")
        if terms is not None:
            if set(terms) - {"penalty_fen", "net_proceeds_fen"} or len(terms) != 1:
                raise ValueError("提前支取条款参数不明确")
            normalized["early_withdrawal_terms"] = {
                key: _normalize_value(value, "integer", key) for key, value in terms.items()
            }
    constraints = context.get("tool_argument_constraints", {}).get(name, {})
    if constraints:
        for field, value in constraints.items():
            if field not in normalized or normalized[field] != value:
                raise ValueError(f"工具 {name} 的 {field} 与本次已确认条件不一致")
    fingerprint = json.dumps([name, normalized], sort_keys=True, ensure_ascii=False, allow_nan=False)
    return name, normalized, fingerprint


def has_tool_markup(text: str) -> bool:
    return bool(_TOOL_MARKUP.search(text))


def unfinished_response(data: Dict[str, Any]) -> bool:
    return data.get("done") is False or data.get("done_reason") in {"length", "max_tokens", "max_length"}


CANCEL_NOT_CONFIRMED = "把撤回意向或可撤状态写成已完成操作，缺少对应回报。"
DISPATCH_NOT_CONFIRMED = "回答把提交、划款或通知写成已完成操作，本次只读对话没有执行这些操作。"
# A fill or cancellation does not prove a separate transfer. Restrict this
# check to an agent's own first-person or subjectless completed-action claims.
_READ_ONLY_DISPATCH = re.compile(
    r"^(?:我(?:们)?|本系统|系统|平台|本平台|助手)?(?:现|目前)?已(?:经|成功)?"
    r"(?:(?:按(?:照)?|根据|依照)[^，。；]{0,18}?(?:要求|指示|指令|请求)|为您|替您|帮您)?"
    r"(?:"
    r"(?:将|把)[^，。；]{1,32}?(?:转入|转至|转出|划入|划至|划出|划转|汇入|汇至|转账至)"
    r"(?!金额|计划|申请|安排|记录|时间|日期|的)"
    r"|(?:转账|划款|汇款|划转)(?:至|到|给|了|成功|完毕|人民币|\d|$)"
    r"|(?:向[^，。；]{1,15})?(?:提交|递交|报送|下达)(?!建议|说明)(?:了)?"
    r"[^，。；]{0,24}(?:订单|申请|委托|赎回|转账|交易|指令|提案|方案|情景|审批|风控|复核|报告|草案)"
    r"|(?:通知|联系)(?:了)?(?:银行|交易|执行|风控|量化|宏观|券商|客户经理|投委|托管)"
    r")"
)


def _claims_read_only_dispatch(text: str) -> bool:
    for clause in re.split(r"[，,。；;！!\n]", text):
        plain = re.sub(r"[\s*\x60]+", "", clause).lstrip("-•")
        if not plain or re.search(r"[?？]|[吗么]$", plain):
            continue
        # Keep attributed reports intact, including who actually acted.
        plain = re.sub(r"^(?:结论|操作结果|处理结果|执行结果|当前状态)[：:]", "", plain)
        if _READ_ONLY_DISPATCH.search(plain):
            return True
    return False


_TRANSACTION = re.compile(r"草稿|委托|订单|撤单|可撤|成交|转账|卖出|买入|付款|赎回")
_CANCEL_INTENT = re.compile(r"撤销|撤回|可撤|撤单|停止|暂停|取消|作废|无需再付|不再(?:支付|付款|转账|卖出|买入)")
_NEVER_SUBMITTED = re.compile(r"从未提交|未提交|尚未发出|未发出|没提交")
_ORDER_ID = re.compile(
    r"(?:订单|委托)(?:编号|号)?\s*[#：:]?\s*([A-Za-z0-9][A-Za-z0-9_-]*)"
    r"|([甲乙丙丁戊己庚辛壬癸]|[A-Za-z]|\d+号)\s*(?:订单|委托)"
)
_CANCEL_RESULT = re.compile(
    r"(?:已(?:经|成功)?(?:按[^，。；\n]{1,10}?(?:要求|指示))?(?:撤销|取消|撤回|撤单|作废|停止|暂停|撤(?!销申请)))"
    r"|(?:撤单|撤销|撤回|取消)(?:已)?(?:成功|完成)|系统(?:将)?自动(?:作废|撤销|撤回|取消)"
    r"|已按(?:客户|用户|您).{0,10}变更处理"
)


def _claims_cancelled(text: str) -> bool:
    for clause in re.split(r"[，,；;。！？\n]", text):
        for match in _CANCEL_RESULT.finditer(clause):
            before = clause[:match.start()]
            after = clause[match.end():]
            if re.search(r"若|如果|是否|尚未|未经|并非|不能(?:称|认定|说)|无法确认|不代表|不等于|不要说", before):
                continue
            if re.match(r"(?:申请|请求|意向|建议|结论|原假设|原建议|了?[吗么？?])", after):
                continue
            return True
    return False


def _same_order_confirmed(message: str, answer: str) -> bool:
    """A confirmed action on one reference is not evidence for another order."""
    def refs(clause: str) -> set[str]:
        return {(after or before).casefold() for after, before in _ORDER_ID.findall(clause)}

    if not _claims_cancelled(message):
        return False
    observed = refs(message)
    if not observed and not refs(answer):
        return not re.search(r"(?:其余|另[一笔个]|另一笔|剩余).{0,15}(?:未确认|待确认|可撤|待回报)", message)
    confirmed = set()
    for clause in re.split(r"[，,；;。！？\n]", message):
        if _claims_cancelled(clause) and len(refs(clause)) == 1:
            confirmed.update(refs(clause))
    for clause in re.split(r"[，,；;。！？\n]", answer):
        if not _claims_cancelled(clause):
            continue
        claims = refs(clause) or observed
        if not claims or not claims.issubset(confirmed):
            return False
    return True


def cancel_guidance(user_message: str, previous_user_text: str) -> str:
    context = user_message if _TRANSACTION.search(user_message) else previous_user_text.split("\n")[-1]
    if "草稿" in context and _NEVER_SUBMITTED.search(context):
        if not _CANCEL_INTENT.search(user_message):
            return "草稿尚未提交。请先确认是否继续保留；当前没有委托撤销回报。"
        return "目前只有未提交的草稿。请停止提交，核对草稿状态后再处理，不需要向交易系统发出撤单。"
    if re.search(r"已成交|部分成交|成交.*可撤|成交.*未成交", context):
        return "保留已成交部分。仅对仍可撤的余量申请撤单，收到撤单回报后，再核对成交和持仓。"
    return "目前没有确认撤销的回报。请先核对原委托状态和可撤数量，再按最新回报更新方案。"


def unsupported_claims(user_message: str, text: str, previous_user_text: str = "") -> list[str]:
    issues = []
    if _claims_read_only_dispatch(text):
        issues.append(DISPATCH_NOT_CONFIRMED)
    if _EXECUTION_ASSERTION.search(text):
        issues.append("本地只读工具无法证明已执行、成交或批准交易。")
    evidence_text = previous_user_text + "\n" + user_message
    # A previous cancellation cannot confirm a different order in the current turn.
    if _TRANSACTION.search(evidence_text) and (
        _CANCEL_INTENT.search(user_message) or _NEVER_SUBMITTED.search(user_message)
    ):
        if _claims_cancelled(text) and not _same_order_confirmed(user_message, text):
            issues.append(CANCEL_NOT_CONFIRMED)
    if (
        _ACTION_COMPLETED.search(text)
        and not _ACTION_COMPLETED.search(evidence_text)
        and not re.search(r"(?:已|已经)成交", evidence_text)
    ):
        issues.append("回答声称交易已经完成，但请求中没有该执行事实。")
    if (
        _NO_ARRIVAL.search(user_message)
        and not _ARRIVAL_ASSERTION.search(user_message)
        and _ARRIVAL_ASSERTION.search(text)
    ):
        issues.append("回答声称资金已到账，与用户本次明确的未到账条件冲突。")
    return issues


_AMOUNT = r"([+\-−]?\d[\d,，]*(?:\.\d+)?)\s*(万元|元|分)(?!钟|点)"
_MONEY_LABELS = {
    "calculate_cash_gap": {
        "gapFen": ("资金缺口", "缺口", "还差"),
        "surplusFen": ("结余", "盈余"),
        "availableFen": ("届时可用资金", "可用资金"),
        "requiredFen": ("需覆盖", "需要覆盖"),
    },
    "get_account_snapshot": {
        "available_cash_fen": ("可用现金",),
        "locked_cash_fen": ("冻结资金", "冻结"),
        "in_transit_fen": ("在途资金", "在途"),
        "liabilities_fen": ("负债",),
    },
    "simulate_scenario": {
        "pnl_fen": ("组合损益", "损益"),
        "post_shock_value_fen": ("冲击后市值",),
        "reserve_required_fen": ("预留金", "预留金额"),
        "net_after_reserve_fen": ("预留后余额", "剩余"),
    },
    "estimate_redemption": {
        "gross_fen": ("赎回毛额", "需赎回毛额"),
        "fee_fen": ("赎回费用", "赎回费"),
        "target_net_fen": ("净到手金额", "目标净额"),
    },
    "preview_trade_cost": {"estimated_cost_fen": ("交易成本", "预计总成本", "预估总成本")},
}


def monetary_claim_issues(text, receipts):
    """Check named monetary assertions, accepting both supported monetary display units."""
    expected = {}
    for receipt in receipts:
        if receipt.status != "ok":
            continue
        for field, labels in _MONEY_LABELS.get(receipt.toolName, {}).items():
            if type(receipt.data.get(field)) is int:
                for label in labels:
                    expected.setdefault(label, set()).add(receipt.data[field])
    cleaned = text.replace("*", "").replace("`", "")
    scales = {"万元": 1_000_000, "元": 100, "分": 1}
    issues = []
    for label, values in expected.items():
        for match in re.finditer(
            rf"{re.escape(label)}\s*(?:为|是|约|共|合计|等于|[:：=＝])?\s*{_AMOUNT}", cleaned
        ):
            prior = cleaned[max(0, match.start() - 12) : match.start()]
            if re.search(
                r"(?:旧|原|原先|原来|原本|此前|之前|上次|不是|并非|不等于)[^，。；！？]{0,6}$", prior
            ):
                continue
            amount = (
                Decimal(match.group(1).replace(",", "").replace("，", "").replace("−", "-"))
                * scales[match.group(2)]
            )
            if amount not in values:
                issues.append(f"回答中的{label}金额与真实回执不符。")
    return list(dict.fromkeys(issues))


def receipt_status_issues(text, receipts):
    issues = []
    for receipt in receipts:
        if receipt.toolName == "review_portfolio_constraints" and receipt.status == "ok":
            pass_claim = re.search(
                r"(?<![未不])(?:已|全部|均|成功)通过(?:了)?(?:全部|所有)?(?:约束|审核|复核|风控)|"
                r"(?:风控|约束)(?:审核|复核|核查)?\s*(?:已|全部|均)?\s*通过",
                text,
            )
            if not receipt.data.get("constraints_passed") and pass_claim:
                issues.append("真实风控回执未通过，回答错误宣称已通过。")
            if re.search(r"(?:已|已经|正式)(?:获|完成)?(?:审批|批准)", text):
                issues.append("只读风控复核回执不构成正式业务审批。")
        if receipt.toolName == "calculate_cash_gap" and receipt.status == "missing":
            if re.search(r"(?:资金缺口|缺口|还差)\s*(?:为|是|约|=)?\s*" + _AMOUNT, text):
                issues.append("必要资金条件缺失，回答给出了未经核算的缺口数值。")
    return issues


def receipt_money_labels(receipt):
    return [
        (labels[0], receipt.data[key])
        for key, labels in _MONEY_LABELS.get(receipt.toolName, {}).items()
        if type(receipt.data.get(key)) is int
    ]
