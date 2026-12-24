#!/usr/bin/env python3
"""Generate grouped synthetic tool conversations by replaying the current backend registry."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import real_gpu_sft as sft
from continue_t058 import atomic_json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.tools.registry import ToolRegistry, get_ollama_tool_schemas

CASH = "calculate_cash_gap"
REDEMPTION = "estimate_redemption"
TRADE = "preview_trade_cost"
STRESS = "simulate_scenario"
SYSTEM = "你是家庭财务分析助手。金额以用户给出的口径为准，提交工具参数时换算为人民币分。信息完整时使用已登记的只读工具核算，再按元报告结果。信息不足或互相矛盾时先问清楚。新消息修改条件后重新核算。"
TRAIN_SEED = 20261225
TASKS = ("cash", "redemption", "trade_cost", "stress")
PLACES = {
    "cash": ("装修施工款", "培训学费", "设备尾款", "新房交付费", "老人护理费", "店铺租金", "年度物业费", "车辆维修费"),
    "redemption": ("课程报名", "收回周转款", "补交社保", "归还朋友借款", "下月租金", "偿还短期应付款"),
    "trade_cost": ("分批买入基金", "现金仓位调整", "ETF定额换仓", "家庭定投加仓", "追加长期配置"),
    "stress": ("教育金账户", "空置期缓冲账户", "家庭购房储备", "照护专用资金", "合伙人退出储备"),
}


def integer_schema(name, description, properties):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {key: {"type": "integer", "description": value} for key, value in properties.items()},
        "required": list(properties),
    }}}


def schemas():
    registered = {spec["function"]["name"]: spec for spec in get_ollama_tool_schemas()}
    cash = registered[CASH]["function"]
    cash["description"] = "现金与付款用人民币分，期限用月。按明确付款月份核算缺口；日期未知先澄清。"
    for key, spec in cash["parameters"]["properties"].items():
        if key.endswith("_fen"):
            spec["description"] = "金额（分）"
        elif key.endswith("_months"):
            spec["description"] = "距离现在的月数"
        elif key == "early_withdrawal_terms":
            spec["description"] = "提前支取违约金 penalty_fen 或到账净额 net_proceeds_fen"
        else:
            spec.pop("description", None)
    return [
        registered[CASH],
        integer_schema(REDEMPTION, "按目标净到手金额和赎回费率试算赎回毛额，人民币分。", {
            "target_net_fen": "目标净到手金额（分）", "fee_bps": "赎回费率（基点）",
        }),
        integer_schema(TRADE, "只读预估名义金额的手续费与滑点成本，人民币分。", {
            "notional_fen": "名义成交金额（分）", "fee_bps": "手续费率（基点）", "slippage_bps": "滑点（基点）",
        }),
        registered[STRESS],
    ]


def yuan(fen):
    return f"{Decimal(fen) / 100:.2f}"


def money(fen, use_wan):
    if use_wan:
        return f"{Decimal(fen) / 1_000_000:.6f}".rstrip("0").rstrip(".") + "万元"
    return yuan(fen) + "元"


def rounded(value):
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def independent_result(tool, args):
    """Independent reference arithmetic used to reject incorrect registry receipts."""
    if tool == CASH:
        mature = args["deposit_maturity_months"] <= args["payment_months"]
        if mature:
            deposit = args["deposit_fen"]
        elif args["deposit_early_withdrawable"]:
            terms = args["early_withdrawal_terms"]
            deposit = terms.get("net_proceeds_fen", max(0, args["deposit_fen"] - terms.get("penalty_fen", 0)))
        else:
            deposit = 0
        available = args["cash_fen"] + deposit
        required = args["payment_fen"] + args["emergency_reserve_fen"] * args["reserve_included_in_cash"]
        return {"availableFen": available, "requiredFen": required, "gapFen": max(0, required - available),
                "surplusFen": max(0, available - required), "depositCountedFen": deposit}
    if tool == REDEMPTION:
        net = args["target_net_fen"]
        gross = rounded(Decimal(net * 10000) / (10000 - args["fee_bps"]))
        return {"gross_fen": gross, "fee_fen": gross - net}
    if tool == TRADE:
        rate = args["fee_bps"] + args["slippage_bps"]
        return {"total_bps": rate, "estimated_cost_fen": rounded(Decimal(args["notional_fen"] * rate) / 10000)}
    if tool == STRESS:
        shock = sum(Decimal(str(args[f"{asset}_weight"])) * Decimal(str(args[f"{asset}_shock_pct"])) for asset in ("equity", "bond"))
        pnl = rounded(args["portfolio_value_fen"] * shock)
        post = max(0, args["portfolio_value_fen"] + pnl)
        reserve = args["monthly_expense_fen"] * args["reserve_months"]
        return {"pnl_fen": pnl, "post_shock_value_fen": post, "reserve_required_fen": reserve,
                "net_after_reserve_fen": post - reserve}
    raise ValueError(tool)


def describe_result(tool, data):
    if tool == CASH:
        available, required, gap, surplus, deposit = (data[key] for key in ("availableFen", "requiredFen", "gapFen", "surplusFen", "depositCountedFen"))
        ending = f"资金缺口{yuan(gap)}元。" if gap else f"资金缺口0.00元，结余{yuan(surplus)}元。"
        return f"付款时可用{yuan(available)}元，其中计入定存{yuan(deposit)}元。需要覆盖{yuan(required)}元。{ending}", [gap or surplus]
    if tool == REDEMPTION:
        gross, fee = data["gross_fen"], data["fee_fen"]
        return f"按给定赎回费率试算，需赎回毛额{yuan(gross)}元，预计费用{yuan(fee)}元。", [gross, fee]
    if tool == TRADE:
        cost = data["estimated_cost_fen"]
        return f"手续费与滑点合计{data['total_bps']}个基点，预估交易成本{yuan(cost)}元。", [cost]
    pnl, post, reserve, left = (data[key] for key in ("pnl_fen", "post_shock_value_fen", "reserve_required_fen", "net_after_reserve_fen"))
    return f"这个假设情景下，组合损益为{yuan(pnl)}元，冲击后市值{yuan(post)}元。预留{yuan(reserve)}元后剩余{yuan(left)}元。", [pnl, post, left]


class Episode:
    def __init__(self, family, task, variant, tools, registry):
        self.key = f"{family}-{variant}"
        self.family = family
        self.task = task
        self.variant = variant
        self.tools = tools
        self.registry = registry
        self.messages = [{"role": "system", "content": SYSTEM}]
        self.turns = []

    def add(self, prompt, actions=(), answer=None, terms=(), question=False):
        self.messages.append({"role": "user", "content": prompt})
        results = []
        amounts = []
        text = []
        for index, (tool, args) in enumerate(actions):
            request_id = f"{self.key}-u{len(self.turns)}-a{index}"
            call_id = "ts-" + request_id
            independent = independent_result(tool, args)
            receipt = self.registry.execute(tool, args, request_id=request_id, call_id=call_id).to_dict()
            if receipt["status"] != "ok" or any(receipt["data"].get(k) != v for k, v in independent.items()):
                raise RuntimeError(f"Independent receipt check failed for {request_id}: {receipt}")
            receipt["durationMs"] = 0.0
            self.messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": tool, "arguments": args}}
            ]})
            self.messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(receipt, ensure_ascii=False)})
            piece, expected = describe_result(tool, independent)
            text.append(piece)
            amounts.extend(expected)
            results.append({"name": tool, "arguments": args, "result": independent})
        if answer is None:
            if not text:
                raise ValueError("A no-call turn needs an explicit answer")
            answer = "".join(text)
        self.messages.append({"role": "assistant", "content": answer})
        self.turns.append({"prompt": prompt, "calls": results, "amounts_fen": amounts,
                           "required_any": list(terms), "needs_question": question})

    def record(self):
        return {"sampleId": self.key, "familyId": self.family, "task": self.task, "variant": self.variant,
                "tools": self.tools, "messages": self.messages, "evaluation_turns": self.turns}


def cash_family(episode, rng, place, heldout):
    family_index = int(episode.family.rsplit("-", 1)[-1])
    p = rng.randint(2, 10)
    d = rng.choice([max(1, p - 1), p, p + rng.randint(1, 4)])
    cash, deposit, emergency = rng.randrange(400_001, 85_000_000), rng.randrange(500_001, 60_000_000), rng.randrange(100_001, 3_000_000)
    included = bool(rng.getrandbits(1))
    if included:
        emergency = min(emergency, cash // 2)
    early = bool(rng.getrandbits(1)) and d > p
    due = rng.randrange(900_001, cash + deposit + emergency + 4_000_000)
    terms = {rng.choice(["penalty_fen", "net_proceeds_fen"]): rng.randrange(5001, 90001) if early else 0}
    if "net_proceeds_fen" in terms:
        terms = {"net_proceeds_fen": deposit - terms["net_proceeds_fen"]}
    args = {"cash_fen": cash, "deposit_fen": deposit, "deposit_maturity_months": d, "deposit_early_withdrawable": early,
            "emergency_reserve_fen": emergency, "reserve_included_in_cash": included, "payment_fen": due, "payment_months": p}
    if early:
        args["early_withdrawal_terms"] = terms
    if episode.variant == "chain":
        available = independent_result(CASH, args)["availableFen"] - (emergency if included else 0)
        difference = rng.randrange(15_001, 500_001)
        due = max(1, available + (difference if family_index % 16 == 0 else -difference))
        args["payment_fen"] = due
    use_wan = family_index % 3 != 0
    received = cash // 4 + rng.randrange(1, cash // 10)
    starting_cash = cash - received
    liquid = f"原活期余额{money(starting_cash, use_wan)}，后来又有{money(received, not use_wan)}实际到账，原余额尚未包含这笔钱"
    where = f"合计活期中有{money(emergency, use_wan)}属于应急金，需要留存" if included else f"应急金{money(emergency, use_wan)}是另一个账户的余额，未计入这两笔现金"
    if "net_proceeds_fen" in terms:
        contract = f"可以提前取，确定能收到的净额是{yuan(terms['net_proceeds_fen'])}元"
    else:
        contract = f"允许提前支取，但要扣{yuan(terms['penalty_fen'])}元"
    restrictions = contract if early else "不允许提前取"
    if heldout:
        facts = f"我给家里做{place}复盘：台账记录活期原值与新增到账：{liquid}，{where}。定期行是{money(deposit, use_wan)}，到期栏第{d}个月，备注{restrictions}。"
        complete = f"{facts} 合同第{p}个月支付{money(due, not use_wan)}。请核对按期付款的余额。"
        unclear = f"{facts} 这笔{money(due, not use_wan)}可能按签约版第{p}个月付，也可能按补充协议第{p+1}个月付，目前两份文件都可能生效。能确定缺口吗？"
        correction = f"补充协议已经生效，支付款和存款金额保留，付款期限明确为第{p+1}个月。请重新试算。"
    else:
        facts = f"准备付{place}。{liquid}，{where}。还有{money(deposit, use_wan)}定存，{d}个月后到期，{restrictions}。"
        complete = f"{facts} 这笔{money(due, not use_wan)}在{p}个月后要交。请算届时需要补多少。"
        unclear = f"{facts} 待付款{money(due, not use_wan)}，时间目前未落实。请算要补多少。"
        correction = f"最新确认改到{p+1}个月后付款，其他条件照旧。帮我重算。"
    if episode.variant == "clarification":
        episode.add(unclear, answer="请先确认具体付款时间（现在起几个月后支付）。确认后才能核算付款时的可用资金和缺口。",
                    terms=(("付款时间", "付款月份", "几个月后"),), question=True)
        return
    if episode.variant == "no_payment":
        prompt = (f"{facts} 本期账单的应付款栏为空，这次仅做资产盘点。请判断当前有没有需要核算的付款缺口。"
                  if heldout else f"{facts} 财务申报只登记账户余额，这一项没有付款义务。现在需要算资金缺口吗？")
        episode.add(prompt, answer="目前没有待付款项。本次只盘点现金、定存和应急金，暂不计算付款缺口。",
                    terms=(("没有待付", "没有付款", "无待付", "无付款"),))
        return
    if episode.variant == "chain":
        fee_bps = rng.randint(7, 91)
        gap = independent_result(CASH, args)["gapFen"]
        if heldout:
            followup = f"资金委员会规定有缺口时才补用基金，将缺口作为净到账目标，以{fee_bps / 100:.2f}%赎回费率推算需要卖出的毛额和费用；结余时不用动基金。"
        else:
            followup = f"若还有缺口，用基金赎回补足，赎回费用按{fee_bps}个基点算。请同时给出毛额和费用。如果够付，就只报告结余。"
        actions = [(CASH, args)]
        if gap:
            actions.append((REDEMPTION, {"target_net_fen": gap, "fee_bps": fee_bps}))
        episode.add(complete + followup, actions)
        return
    episode.add(complete, [(CASH, args)])
    if episode.variant in {"revision", "cancel_previous"}:
        next_args = dict(args, payment_months=p + 1)
        if next_args["deposit_maturity_months"] <= next_args["payment_months"]:
            next_args.pop("early_withdrawal_terms", None)
        if episode.variant == "cancel_previous":
            correction += ("资金负责人撤回了早稿里的基金变现项目，本次只修改付款缺口表，请同步注明撤回。" if heldout
                           else "上次备选的基金赎回方案已经取消。此次只需要付款缺口，不需要赎回或交易费用试算。")
            answer, _ = describe_result(CASH, independent_result(CASH, next_args))
            episode.add(correction, [(CASH, next_args)], answer=answer + "之前的基金赎回方案已取消。",
                        terms=(("取消", "撤回", "作废"),))
        else:
            episode.add(correction, [(CASH, next_args)])


def fee_family(episode, rng, place, heldout):
    amount = rng.randrange(50_001, 31_000_000)
    fee = rng.randint(1, 185)
    slippage = rng.randint(1, 30)
    family_index = int(episode.family.rsplit("-", 1)[-1])
    fee_display = f"{fee / 100:.2f}%" if family_index % 3 else f"{fee}个基点"
    traded_amount = money(amount, family_index % 2 == 0)
    if episode.task == "trade_cost":
        tool = TRADE
        args = {"notional_fen": amount, "fee_bps": fee, "slippage_bps": slippage}
        complete = f"计划{place}，预计成交{traded_amount}，手续费{fee_display}，滑点{slippage}个基点。手续费加滑点预计多少元？"
        unclear = f"计划{place}，预计成交{yuan(amount)}元，滑点{slippage}个基点。费率还没有谈妥，请估计总成本。"
        correction = f"渠道更新了报价，手续费改为{fee+5}个基点，原来的预计成交额和滑点照旧。请重算。"
        question = "请确认手续费率（基点）。目前只能确定滑点，无法给出两项合计的准确成本。"
        if heldout:
            complete = f"对一张{place}试算单做复核：本次估计成交金额{yuan(amount)}元。报价表两列写着佣金{fee / 100:.2f}%和相对报价的滑点{slippage / 100:.2f}%。成本栏应填多少元？"
            unclear = f"对一张{place}试算单做复核：名义金额{yuan(amount)}元，滑点{slippage}基点。报价邮件写了{fee}和{fee+3}基点两档，尚不知哪档适用。总成本该填多少？"
            correction = f"邮件明确适用的新手续费率是{fee+5}基点，请把单子上的原成交金额和滑点原样保留并更新总成本。"
    else:
        tool = REDEMPTION
        args = {"target_net_fen": amount, "fee_bps": fee}
        complete = f"我需要{place}，想通过赎回基金净到手{traded_amount}。赎回费率为{fee_display}，要赎回的总额和预计费用各是多少？"
        unclear = f"为了{place}，希望通过赎回净收{yuan(amount)}元。但不知道适用费率，毛额能确认吗？"
        correction = f"刚查到赎回费调为{fee+5}个基点，净到手目标不变。请更新毛额和费用。"
        question = "请提供这笔赎回适用的费率（基点）。有了费率才能从净到手金额推算毛额与费用。"
        if heldout:
            complete = f"记账员的{place}工作表上，银行实收目标是{yuan(amount)}元。产品条款规定从赎回毛款扣去{fee / 100:.2f}%费用。需要填写的申请赎回金额和扣费分别是多少？"
            unclear = f"记账员的{place}工作表要求银行实收{yuan(amount)}元；条款对不同持有期收{fee}或{fee+3}基点，但持有期还未核实。能定毛额吗？"
            correction = f"最终核实持有期对应的赎回费率是{fee+5}基点。工作表记的净到账不改，请据此改毛额与费用。"
    if episode.variant == "clarification":
        episode.add(unclear, answer=question, terms=(("费率", "手续费", "基点"),), question=True)
        return
    episode.add(complete, [(tool, args)])
    if episode.variant == "revision":
        episode.add(correction, [(tool, dict(args, fee_bps=fee + 5))])


def stress_family(episode, rng, place, heldout):
    value = rng.randrange(3_000_001, 210_000_000)
    weight = rng.randint(13, 88)
    equity_drop = rng.randint(7, 38)
    bond_rise = rng.randint(-7, 5)
    expense = rng.randrange(100_001, 2_000_000)
    months = rng.randint(2, 9)
    args = {"portfolio_value_fen": value, "equity_weight": weight / 100, "equity_shock_pct": -equity_drop / 100,
            "bond_weight": (100 - weight) / 100, "bond_shock_pct": bond_rise / 100,
            "monthly_expense_fen": expense, "reserve_months": months}
    facts = f"{place}市值{yuan(value)}元，权益{weight}%，债券{100-weight}%。每月刚性开销{yuan(expense)}元，准备留{months}个月。"
    complete = f"{facts} 假设权益下跌{equity_drop}%，债券涨跌为{bond_rise:+d}%。计算组合损益、冲击后的市值和预留后的余额。"
    unclear = f"{facts} 权益打算按跌{equity_drop}%测算，债券的涨跌还没有定。请算组合冲击后余额。"
    correction = f"敏感性分析把权益跌幅再加3个百分点，即跌{equity_drop+3}%，其余输入都不变。重新算一遍。"
    if heldout:
        facts = f"要复核一份{place}的压力表。表中权益占{weight}份，债券占{100-weight}份（每百份），两项合计账面金额{yuan(value)}元。另保留{months}笔每笔{yuan(expense)}元的月度预算。"
        complete = f"{facts} 压力表的资产回报列是权益−{equity_drop}%和债券{bond_rise:+d}%。请复核损益、期末值及扣预算后的余额。"
        unclear = f"{facts} 权益跌幅确认{equity_drop}%，关于债券有{bond_rise:+d}%及{bond_rise+2:+d}%两张草稿。确定用哪张之前，能报余额吗？"
        correction = f"新版压力表只把权益项的回报列改成负{equity_drop+3}%，其余单元格沿旧值，请更新结果。"
    if episode.variant == "clarification":
        episode.add(unclear, answer="请确认债券的情景涨跌幅（百分比及正负方向）。这会影响组合损益和预留后的余额。",
                    terms=(("债券",), ("涨跌", "跌幅", "回报")), question=True)
        return
    episode.add(complete, [(STRESS, args)])
    if episode.variant == "revision":
        episode.add(correction, [(STRESS, dict(args, equity_shock_pct=-(equity_drop + 3) / 100))])


BUILDERS = {"cash": cash_family, "redemption": fee_family, "trade_cost": fee_family, "stress": stress_family}


def build_split(n_families, *, heldout, chains, cash_controls):
    split = "dev" if heldout else "train"
    registry = ToolRegistry()
    tool_specs = schemas()
    rows = []
    for i in range(n_families):
        family = f"tool-sft-{split}-{i:04d}"
        task = TASKS[i % len(TASKS)]
        seed = TRAIN_SEED + (30_000 if heldout else 0) + i
        place_names = {"cash": "合同付款", "redemption": "学术会议报销垫款", "trade_cost": "家庭证券转仓", "stress": "护理应急账户"}
        place = place_names[task] if heldout else PLACES[task][(i // len(TASKS)) % len(PLACES[task])]
        direct = "chain" if chains and task == "cash" and (i // len(TASKS)) % 2 == 0 else "direct"
        cash_control = cash_controls and task == "cash" and (i // len(TASKS)) % 4 in {1, 2}
        variants = (direct, "no_payment", "cancel_previous") if cash_control else (direct, "clarification", "revision")
        if heldout:
            variants = (variants[(i // len(TASKS)) % len(variants)],)
        for variant in variants:
            episode = Episode(family, task, variant, tool_specs, registry)
            BUILDERS[task](episode, random.Random(seed), place, heldout)
            rows.append(episode.record())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--families", type=int, default=400)
    parser.add_argument("--chains", action="store_true")
    parser.add_argument("--cash-controls", action="store_true")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.serve:
        registry = ToolRegistry()
        for line in sys.stdin:
            request = json.loads(line)
            name = request["name"]
            if name not in {CASH, REDEMPTION, TRADE, STRESS}:
                raise ValueError(f"Evaluation called an unregistered specialization tool: {name}")
            receipt = registry.execute(name, request["arguments"], request_id=request["request_id"]).to_dict()
            print(json.dumps(receipt, ensure_ascii=False), flush=True)
        return
    if args.out is None:
        parser.error("--out is required when generating data")
    args.out.mkdir(parents=True, exist_ok=True)
    train = build_split(args.families, heldout=False, chains=args.chains, cash_controls=args.cash_controls)
    dev = build_split(36, heldout=True, chains=args.chains, cash_controls=args.cash_controls)
    prompts = lambda data: {turn["prompt"] for row in data for turn in row["evaluation_turns"]}
    if prompts(train) & prompts(dev) or {x["familyId"] for x in train} & {x["familyId"] for x in dev}:
        raise RuntimeError("Training and development partitions overlap")
    releases = {}
    for split, rows in (("train", train), ("dev", dev)):
        path = args.out / f"specialization_{split}.jsonl"
        with path.open("x", encoding="utf-8") as sink:
            for row in rows:
                sink.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        releases[split] = {"records": len(rows), "families": len({row["familyId"] for row in rows}),
                           "tool_calls_replayed": sum(len(turn["calls"]) for row in rows for turn in row["evaluation_turns"]),
                           "tasks": dict(Counter(row["task"] for row in rows)), "variants": dict(Counter(row["variant"] for row in rows)),
                           "sha256": sft.sha256_file(path)}
    atomic_json(args.out / "specialization_manifest.json", {"seed": TRAIN_SEED, "synthetic": True, "files": releases,
                "development_design": "separate business settings, prompt structures, publication expressions, and randomized families"})
    print(json.dumps(releases, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
