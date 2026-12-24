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


def condition_issues(prompt: str, answer: str, calls: list[tuple[str, dict]]) -> list[str]:
    """Check explicit labelled statements only, never infer a rate from a combined cost."""
    issues = []
    text = answer.replace("*", "").replace("`", "")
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
