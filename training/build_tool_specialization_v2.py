#!/usr/bin/env python3
"""Versioned, unit-stratified candidate builder. Reuses the frozen v1 tool protocol."""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from build_tool_specialization import (
    CASH, REDEMPTION, STRESS, TASKS, TRADE, Episode, ToolRegistry, describe_result,
    independent_result, schemas,
)
from continue_t058 import atomic_json, sft

VERSION = "tool-specialization-v2-unit-stratified"
SEED = 20261227
UNITS = ("wan_integer", "yuan_integer", "fen_integer", "yuan_decimal", "wan_decimal", "mixed")
CASH_FORMS = ("single_balance", "posted_receipt")
TRAINING_COUNTS = {"cash": 24, "redemption": 20, "trade_cost": 20, "stress": 16}
CASH_CALL_VARIANTS = ("direct", "chain", "revision", "cancel_previous")
PLACES = {
    "cash": ("诊疗用款", "租赁设备款", "课业支出", "房屋维修款", "应付服务款"),
    "redemption": ("购置物品", "年会场地垫款", "归还借款", "修缮资金"),
    "trade_cost": ("账户再配置", "换仓试算", "追加投资", "分批交易"),
    "stress": ("家庭长期储备", "教育储备", "照护预算", "住房资金"),
}
DEV_PLACES = {"cash": ("搬迁保证金", "保险自付份额", "通信合同尾款"),
              "redemption": ("周转垫资报销", "税费结清", "票据到期备付"),
              "trade_cost": ("基金份额转换", "证券账户调仓", "提前归集现金"),
              "stress": ("离职支出缓冲", "租期空置储备", "术后康复储备")}


def amount(rng, unit, low, high):
    quantum = {"wan_integer": 1_000_000, "yuan_integer": 100}.get(unit, 1)
    return rng.randint((low + quantum - 1) // quantum, high // quantum) * quantum


def amount_text(fen, unit):
    if unit == "wan_integer":
        assert fen % 1_000_000 == 0
        return f"{fen // 1_000_000}万元"
    if unit == "yuan_integer":
        assert fen % 100 == 0
        return f"{fen // 100}元"
    if unit == "fen_integer":
        return f"人民币{fen}分"
    if unit == "yuan_decimal":
        return f"{Decimal(fen) / 100:.2f}元"
    if unit == "wan_decimal":
        return f"{Decimal(fen) / 1_000_000:.6f}万元"
    whole, remainder = divmod(fen, 1_000_000)
    return f"{whole}万元又{Decimal(remainder) / 100:.2f}元"


class Candidate(Episode):
    def __init__(self, family, task, variant, tools, registry, unit, cash_form):
        super().__init__(family, task, variant, tools, registry)
        self.unit = unit
        self.cash_form = cash_form
        self.mentions = {}

    def money(self, field, fen):
        text = amount_text(fen, self.unit)
        self.mentions[field] = {"fen": fen, "text": text}
        return text

    def record(self):
        return {**super().record(), "candidate_version": VERSION, "unit_style": self.unit,
                "cash_balance_form": self.cash_form, "first_prompt_amount_mentions": self.mentions}


def cash_episode(ep, rng, place, dev):
    unit = ep.unit
    starting = amount(rng, unit, 8_000_000, 50_000_000)
    received = amount(rng, unit, 2_000_000, 15_000_000) if ep.cash_form == "posted_receipt" else 0
    total = starting + received
    deposit = amount(rng, unit, 4_000_000, 40_000_000)
    reserve = amount(rng, unit, 1_000_000, 4_000_000)
    payment_month = rng.randint(2, 10)
    maturity = rng.choice((payment_month - 1, payment_month, payment_month + 3))
    included = bool(rng.getrandbits(1))
    early = bool(rng.getrandbits(1)) and maturity > payment_month
    due = amount(rng, unit, 10_000_000, 85_000_000)
    args = {"cash_fen": total, "deposit_fen": deposit, "deposit_maturity_months": maturity, "deposit_early_withdrawable": early,
            "emergency_reserve_fen": reserve, "reserve_included_in_cash": included, "payment_fen": due, "payment_months": payment_month}
    terms = "不允许提前支取"
    if early:
        penalty = amount(rng, unit, 0, 80_000)
        if rng.getrandbits(1):
            args["early_withdrawal_terms"] = {"penalty_fen": penalty}
            terms = f"提前取时需扣除{ep.money('early_penalty_fen', penalty)}"
        else:
            net = deposit - penalty
            args["early_withdrawal_terms"] = {"net_proceeds_fen": net}
            terms = f"提前取的已确定到账净额是{ep.money('early_net_fen', net)}"
    if ep.variant == "chain":
        available_after_reserve = independent_result(CASH, args)["availableFen"] - (reserve if included else 0)
        difference = amount(rng, unit, 1_000_000, 4_000_000)
        sign = 1 if rng.getrandbits(1) else -1
        due = max(1_000_000, available_after_reserve + sign * difference)
        args["payment_fen"] = due

    if received:
        old = ep.money("starting_cash_fen", starting)
        receipt = ep.money("posted_cash_fen", received)
        balance = (f"先前报表上活期为{old}，后来到账{receipt}，报表尚未把它加进去" if dev
                   else f"原活期余额{old}，新入账{receipt}，原余额中还没有这笔款")
    else:
        balance = (f"目前账面的全部活期资金合计{ep.money('cash_fen', total)}" if dev
                   else f"现在全部活期合计{ep.money('cash_fen', total)}")
    reserve_text = ep.money("emergency_reserve_fen", reserve)
    reserve_note = f"这笔合计活期中含需保留的备用金{reserve_text}" if included else f"备用金{reserve_text}另行存放且未计入活期"
    deposit_text = ep.money("deposit_fen", deposit)
    if dev:
        facts = f"请帮我对{place}的财务台账作复核。{balance}。定期存款栏写{deposit_text}，第{maturity}个月到期，备注{terms}；{reserve_note}。"
    else:
        facts = f"核算{place}，{balance}。{reserve_note}。另有{deposit_text}的定存，{maturity}个月后到期，{terms}。"

    if ep.variant == "no_payment":
        ep.add(facts + ("这次只是造册登记，合同应付款字段没有义务。还需要测算付款缺口吗？" if dev else "目前没有要付的款项，今天只盘点资产。需要算付款缺口吗？"),
               answer="目前没有待付款义务，只需盘点账户，无需计算付款缺口。", terms=(("没有待付", "没有付款", "无待付", "无付款"),))
        return
    due_text = ep.money("payment_fen", due)
    if ep.variant == "clarification":
        ending = (f"两份合同草稿都为{due_text}，但分别记第{payment_month}和第{payment_month+1}个月支付，尚没有生效版。如何核算？" if dev
                  else f"这一笔{due_text}的付款月份还没确定，可以现在算缺口吗？")
        ep.add(facts + ending, answer="请确认从现在起具体几个月后付款，再核算可用资金和缺口。",
               terms=(("月份", "几个月", "付款时间"),), question=True)
        return
    prompt = facts + (f"台账中应付款栏为{due_text}，到期日为第{payment_month}个月。请复核资金是否足够。" if dev
                      else f"必须在{payment_month}个月后支付{due_text}。请核算付款缺口。")
    actions = [(CASH, args)]
    if ep.variant == "chain":
        fee = rng.randint(5, 95)
        prompt += f"若确有缺口，净赎回目标只取缺口，基金赎回费为{fee}个基点；够付则不赎回。"
        gap = independent_result(CASH, args)["gapFen"]
        if gap:
            actions.append((REDEMPTION, {"target_net_fen": gap, "fee_bps": fee}))
    ep.add(prompt, actions)
    if ep.variant in {"revision", "cancel_previous"}:
        new_args = dict(args, payment_months=payment_month + 1)
        if maturity <= payment_month + 1:
            new_args.pop("early_withdrawal_terms", None)
        update = (f"已核实终版合同的付款月改为第{payment_month+1}个月，其他栏原样保留。" if dev
                  else f"刚才确认付款推迟到{payment_month+1}个月后，其余资金数值都照旧，请计算。")
        if ep.variant == "cancel_previous":
            update += ("此前考虑的基金变现事项已撤回，请仅出具新的付款缺口结果。" if dev else "旧基金赎回预案已经取消，不再试算赎回。")
            answer, _ = describe_result(CASH, independent_result(CASH, new_args))
            ep.add(update, [(CASH, new_args)], answer=answer + "旧赎回方案已取消。", terms=(("取消", "撤回", "作废"),))
        else:
            ep.add(update, [(CASH, new_args)])


def fee_episode(ep, rng, place, dev):
    amount_fen = amount(rng, ep.unit, 1_000_000, 35_000_000)
    fee = rng.randint(3, 185)
    slip = rng.randint(0, 33)
    fee_text = f"{fee / 100:.2f}%" if rng.getrandbits(1) else f"{fee}个基点"
    trade = ep.task == "trade_cost"
    field = "notional_fen" if trade else "target_net_fen"
    text = ep.money(field, amount_fen)
    tool = TRADE if trade else REDEMPTION
    args = {field: amount_fen, "fee_bps": fee}
    if trade:
        args["slippage_bps"] = slip
        known = f"本次滑点为{slip}个基点。"
        complete = (f"核对{place}报价单，名义金额一栏原样写为{text}，佣金率为{fee_text}。{known}成本栏该填多少？" if dev
                    else f"安排{place}，名义成交额{text}，手续费{fee_text}。{known}试算成本。")
        unclear = (f"复核{place}的单据，名义金额{text}。{known}佣金报价尚未确定，请确认合计成本能不能填。" if dev
                   else f"计划成交{text}。{known}手续费率还不知道，能算总成本吗？")
        answer = "请先确认适用手续费率，确认后才能计算包含滑点的总成本。"
    else:
        complete = (f"对{place}的收款计划作复核，目标净入账栏写{text}，条款规定从毛额扣费{fee_text}。请填毛额与费用。" if dev
                    else f"准备{place}，赎回净到手{text}，赎回费率为{fee_text}。需要赎回多少及扣费多少？")
        unclear = (f"{place}的银行实收目标为{text}，不同持有期费率尚未核实，可以在表中确认毛额吗？" if dev
                   else f"为了{place}，想要赎回后到账{text}，但产品费率尚不明确。能确定要赎回多少钱吗？")
        answer = "请先明确这笔赎回适用的费率，再由目标净额计算毛额与费用。"
    if ep.variant == "clarification":
        ep.add(unclear, answer=answer, terms=(("费率", "手续费", "基点"),), question=True)
        return
    ep.add(complete, [(tool, args)])
    if ep.variant == "revision":
        prompt = f"最终核准费率为{fee+7}基点，请保留其它字段并更新金额。" if dev else f"费率改成{fee+7}个基点，目标金额及其余条件都不变。请重算。"
        ep.add(prompt, [(tool, dict(args, fee_bps=fee + 7))])


def stress_episode(ep, rng, place, dev):
    value = amount(rng, ep.unit, 10_000_000, 200_000_000)
    expense = amount(rng, ep.unit, 100_000, 2_000_000)
    weight, equity_drop, bond_return, months = rng.randint(15, 85), rng.randint(8, 38), rng.randint(-6, 7), rng.randint(2, 9)
    value_text = ep.money("portfolio_value_fen", value)
    expense_text = ep.money("monthly_expense_fen", expense)
    args = {"portfolio_value_fen": value, "equity_weight": weight / 100, "equity_shock_pct": -equity_drop / 100,
            "bond_weight": (100 - weight) / 100, "bond_shock_pct": bond_return / 100,
            "monthly_expense_fen": expense, "reserve_months": months}
    if dev:
        facts = f"复核{place}的压力表，当前合计账面值{value_text}，权益栏每百份占{weight}份、其余为债券。需预留{months}笔每笔{expense_text}的月预算。"
        complete = facts + f"本情景设权益回报为负{equity_drop}%，债券回报为{bond_return:+d}%。请更新损益、冲击后市值和可支配余量。"
        unclear = facts + f"权益回报是负{equity_drop}%，债券回报栏有不同草稿尚未确认。请判断是否能核算。"
    else:
        facts = f"{place}账户资产值{value_text}，权益比例{weight}%，债券比例{100-weight}%。每月开销{expense_text}，留存{months}个月。"
        complete = facts + f"假设权益跌{equity_drop}%，债券涨跌{bond_return:+d}%，请测算损益、市值和预留后余额。"
        unclear = facts + f"权益拟按跌{equity_drop}%测试，债券涨跌率还未知。能算出余额吗？"
    if ep.variant == "clarification":
        ep.add(unclear, answer="请明确债券的情景回报和涨跌方向，再进行冲击核算。", terms=(("债券",), ("回报", "涨跌", "跌幅")), question=True)
        return
    ep.add(complete, [(STRESS, args)])
    if ep.variant == "revision":
        update = (f"终版表仅改权益回报为负{equity_drop+2}%，其余栏位保持。请重算。" if dev
                  else f"权益跌幅改为{equity_drop+2}%，其他输入不动。请更新测算。")
        ep.add(update, [(STRESS, dict(args, equity_shock_pct=-(equity_drop+2)/100))])


def build(n_families, dev):
    registry = ToolRegistry()
    specs = schemas()
    split = "dev" if dev else "train"
    assignments = {}
    for task in TASKS:
        count = sum(TASKS[i % len(TASKS)] == task for i in range(n_families))
        if task == "cash" and not dev:
            pool = [(unit, form) for unit in UNITS for form in CASH_FORMS]
        elif task == "cash":
            pool = [(unit, CASH_FORMS[i % 2]) for i, unit in enumerate(UNITS)]
            pool += [(unit, CASH_FORMS[(i+1) % 2]) for i, unit in enumerate(UNITS)]
        else:
            pool = [(unit, None) for unit in UNITS]
        assigned = [pool[i % len(pool)] for i in range(count)]
        random.Random(SEED + (1000 if dev else 0) + TASKS.index(task)).shuffle(assigned)
        assignments[task] = assigned
    used = Counter()
    out = []
    signatures = set()
    for i in range(n_families):
        task = TASKS[i % len(TASKS)]
        group_index = i // len(TASKS)
        unit, cash_form = assignments[task][group_index]
        family = f"tool-sft-v2-{split}-{i:04d}"
        position = used[task, unit, cash_form]
        used[task, unit, cash_form] += 1
        if task == "cash":
            variants = ("direct", "clarification", "revision") if position % 2 == 0 else ("chain", "no_payment", "cancel_previous")
        else:
            variants = ("direct", "clarification", "revision")
        if dev:
            available_variants = (*CASH_CALL_VARIANTS, "clarification", "no_payment") if task == "cash" else variants
            variants = (available_variants[group_index % len(available_variants)],)
        places = DEV_PLACES[task] if dev else PLACES[task]
        place = places[group_index % len(places)]
        builder = cash_episode if task == "cash" else stress_episode if task == "stress" else fee_episode
        for attempt in range(64):
            family_rows = []
            for variant in variants:
                rng = random.Random(SEED + (30_000 if dev else 0) + i + 100_000 * attempt)
                episode = Candidate(family, task, variant, specs, registry, unit, cash_form)
                builder(episode, rng, place, dev)
                family_rows.append(episode.record())
            candidate_signatures = {tuple("".join(unicodedata.normalize("NFKC", turn["prompt"]).split()).casefold()
                                          for turn in row["evaluation_turns"]) for row in family_rows}
            if len(candidate_signatures) == len(family_rows) and not candidate_signatures & signatures:
                signatures.update(candidate_signatures)
                out.extend(family_rows)
                break
        else:
            raise RuntimeError(f"Could not generate a unique full user trajectory for {family}")
    return out


def sample(rows):
    """Choose the same 80 new-example budget with explicit task/unit/form coverage."""
    rng = random.Random(SEED + 89)
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["unit_style"], row["cash_balance_form"], row["variant"]].append(row)
    for group in groups.values():
        rng.shuffle(group)
    selected, families = [], set()
    for task, count in TRAINING_COUNTS.items():
        extras = [*CASH_CALL_VARIANTS, *(["clarification"] * 4), *(["no_payment"] * 4)]
        rng.shuffle(extras)
        for i, unit in enumerate(UNITS):
            if task == "cash":
                slots = [(CASH_FORMS[0], CASH_CALL_VARIANTS[i % 4]), (CASH_FORMS[1], CASH_CALL_VARIANTS[(i + 2) % 4]),
                         (CASH_FORMS[0], extras[2*i]), (CASH_FORMS[1], extras[2*i+1])]
            else:
                quota = count // len(UNITS) + int(i < count % len(UNITS))
                primary = "direct" if i % 2 == 0 else "revision"
                other = "revision" if primary == "direct" else "direct"
                slots = [(None, variant) for variant in (primary, "clarification", other, primary)[:quota]]
            for form, variant in slots:
                candidates = groups[task, unit, form, variant]
                try:
                    row = next(row for row in candidates if row["familyId"] not in families)
                except StopIteration as exc:
                    raise RuntimeError(f"Incomplete stratum {task}/{unit}/{form}/{variant}") from exc
                selected.append(row)
                families.add(row["familyId"])
    rng.shuffle(selected)
    assert len(selected) == len(families) == sum(TRAINING_COUNTS.values())
    return [{key: row[key] for key in ("sampleId", "familyId", "task", "variant", "unit_style", "cash_balance_form")} for row in selected]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for split, n in (("train", 400), ("dev", 36)):
        data = build(n, split == "dev")
        path = args.out / f"specialization_{split}.jsonl"
        with path.open("x", encoding="utf-8") as handle:
            for row in data:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        outputs[split] = {"samples": len(data), "families": len({row["familyId"] for row in data}), "sha256": sft.sha256_file(path)}
        if split == "train":
            atomic_json(args.out / "candidate_sample_80.json", sample(data))
    atomic_json(args.out / "specialization_manifest.json", {"generation_version": VERSION, "training_status": "not_trained",
                "seed": SEED, "tool_protocol": "unchanged v1 schemas and system", "files": outputs})
    print(json.dumps(outputs, ensure_ascii=False))


if __name__ == "__main__":
    main()
