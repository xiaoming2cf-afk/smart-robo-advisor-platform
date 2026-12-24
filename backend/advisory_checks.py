"""Small, dependency-free consistency checks shared by online chat and transcript grading."""
import re
from decimal import Decimal

_BPS = r"(?:个?\s*基点|bps?)"
_FEE = re.compile(
    r"(?:手续费率?|佣金率?|赎回费率?)\s*(?:为|是|有|按|选|[:：])?\s*"
    r"(\d+(?:\.\d+)?(?:\s*(?:、|和|还是|或|与|或是|,|，)\s*\d+(?:\.\d+)?)*)\s*" + _BPS,
    re.I,
)
_SLIPPAGE = re.compile(r"滑点\s*(?:为|是|按|[:：])?\s*(\d+(?:\.\d+)?)\s*" + _BPS, re.I)
_RESERVE = re.compile(
    r"(?:应急金|备用金|预留|保留|扣除|扣减|储备)(?:期|预算|开支|开销|生活费)?"
    r"\s*(?:为|按|覆盖|[:：])?\s*(\d+)\s*个?月"
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_RISK_CONTRADICTION = "回答将明确的短期用款与备用金不足直接判为高风险承受能力，需重新核对。"


def risk_capacity_issues(answer: str) -> list[str]:
    """Detect explicit, local contradictions without inferring a client's risk profile."""
    text = answer.replace("*", "").replace("`", "")
    clauses = re.split(r"[。！？；\n]", text)
    for clause in clauses:
        urgent = re.search(r"短期限|期限(?:较|很|过)?短|短期(?:用款|支出|付款)|用款(?:紧迫|临近)|近期(?:用款|付款)", clause)
        low_buffer = re.search(r"低备用金|备用金(?:较|很|严重)?(?:低|不足|缺乏|匮乏)|应急金(?:较|很|严重)?(?:低|不足|缺乏)|流动性(?:缓冲)?不足|缺少(?:应急金|备用金)", clause)
        high_risk = re.search(r"高风险承受(?:能力|力)|风险承受(?:能力|力)(?:较|很|非常)?高", clause)
        if urgent and low_buffer and high_risk:
            prefix = clause[max(0, high_risk.start()-8):high_risk.start()]
            explicit_rejection = re.search(r"(?:不能|不应|不得|不可以).{0,24}(?:认定|推断|视为|认为|判定)", clause[:high_risk.start()])
            if not explicit_rejection and not re.search(r"(?:并非|不是|不能|不应|不等于|不代表|不意味着|并不|非)\s*$", prefix):
                return [_RISK_CONTRADICTION]
        if urgent and low_buffer:
            overclaim = re.search(r"(?:因此|所以|意味着).{0,12}(?:一定适合|保证最优|绝对最优|必然最优)", clause)
            if overclaim and not re.search(r"(?:不是|并非|不代表|不意味着|不能)", overclaim.group()):
                return [_RISK_CONTRADICTION]
    return []


def condition_issues(prompt: str, answer: str, calls: list[tuple[str, dict]]) -> list[str]:
    """Check explicit labelled statements only, never infer a rate from a combined cost."""
    issues = []
    text = answer.replace("*", "").replace("`", "")
    issues.extend(risk_capacity_issues(text))
    periods = {
        args["reserve_months"] for name, args in calls
        if name == "simulate_scenario" and "reserve_months" in args
    }
    if periods and any(int(n) not in periods for n in _RESERVE.findall(text)):
        issues.append("回答所述预留月数与压力测试回执不一致。")

    fees = {
        Decimal(str(args["fee_bps"])) for name, args in calls
        if name in ("preview_trade_cost", "estimate_redemption") and "fee_bps" in args
    }
    slippage = {Decimal(s) for s in _SLIPPAGE.findall(prompt)}
    stated_fees = {Decimal(n) for group in _FEE.findall(prompt) for n in _NUMBER.findall(group)}
    for group in _FEE.findall(text):
        candidates = {Decimal(n) for n in _NUMBER.findall(group)}
        if fees and not candidates <= fees:
            issues.append("手续费率与本次计费回执不一致。")
        elif len(candidates) > 1 and (candidates & slippage) - stated_fees:
            issues.append("滑点被列入手续费候选值，请单独确认适用的手续费率。")
    return list(dict.fromkeys(issues))
