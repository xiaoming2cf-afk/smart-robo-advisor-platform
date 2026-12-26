"""Household investing experiment. Run python -B evaluation/payday_lab.py [--write].

Read the project ledger only through an isolated in-memory test household.
Model figures in the experiment are integral CNY. Ledger values are in fen.
No feed, network, user account, trading endpoint or model is required.
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.memory.household_ledger import HouseholdLedger, calc_fee_fen, solve_gross_for_net_fen

PAGE = ROOT / "docs" / "家庭定投实验.html"
OUT = ROOT / "evaluation" / "定投情景明细.csv"
POLICIES = ("全月暂停", "按原计划", "按预计日期", "到账复核", "复核并多留一万", "月末复核")


@dataclass(frozen=True)
class Case:
    # free = settled cash minus a protected 30,000 reserve
    free: int = 50000
    tuition: int = 90000
    due: int = 20
    rent: int = 10000
    incoming: int = 60000
    eta: int = 19
    arrival: int = 19  # 0 if not received by day 30
    shock: int = 0     # unanticipated expense on day 23
    plan: int = 20000


def paths():
    # A balanced stress grid, not estimated frequencies. Noon expense precedes evening receipt.
    for cash, tuition, eta, arrival, shock in itertools.product(
            [30000, 50000, 90000], [20000, 60000, 90000, 120000], [19, 21],
            [19, 20, 21, 27, 0], [0, 5000, 15000, 30000]):
        yield Case(free=cash, tuition=tuition, eta=eta, arrival=arrival, shock=shock)


def replay(c: Case, arm: int) -> dict:
    """Independent daily oracle. No access to actual cash arrival or shock at time zero."""
    if not (0 <= arm < len(POLICIES) and 2 <= c.due <= 30 and 2 <= c.eta <= 30
            and (c.arrival == 0 or 2 <= c.arrival <= 30)
            and all(type(n) is int and n >= 0 for n in asdict(c).values())):
        raise ValueError("金额须为非负整数，事件日期须在模拟期内。")
    bills = [0] * 31
    bills[c.due] += c.tuition
    bills[26] += c.rent
    cushion = 10000 if arm == 4 else 0
    if arm in (0, 5):
        now = 0
    elif arm == 1:
        now = min(c.free, c.plan)
    elif arm == 2:
        projected = low = c.free
        for day in range(2, 31):
            projected -= bills[day]
            low = min(low, projected)
            if day == c.eta:
                projected += c.incoming
        now = max(0, min(c.plan, low))
    else:
        now = max(0, min(c.plan, c.free - sum(bills) - cushion))
    balance = c.free - now
    later = first = gap = 0
    for day in range(2, 31):
        balance -= bills[day] + (c.shock if day == 23 else 0)
        if balance < 0:
            first = first or day
            gap = max(gap, -balance)
        if day == c.arrival and c.incoming > 0:
            balance += c.incoming
            if arm in (3, 4) and first == 0:
                later = max(0, min(c.plan - now, balance - sum(bills[day+1:]) - cushion))
                balance -= later
    if arm == 5 and not first:
        later = min(c.plan, balance)
        balance -= later
    assert balance == c.free - now - later - sum(bills) - c.shock + (c.incoming if c.arrival else 0)
    assert 0 <= now <= now + later <= c.plan
    exposure = now * 29 + (later * (30-c.arrival) if arm in (3, 4) else 0)
    return dict(now=now, later=later, gap=gap, first=first, end=balance, exposure=exposure)


def check_ledger():
    ledger = HouseholdLedger(":memory:")
    try:
        t = ledger.issue_session("read_case", "researcher")["token"]
        rows = []
        for month, expected in [(3, 70000), (5, 10000)]:
            acct = ledger.create_household_from_template(t, "H_BASE")["account_id"]
            added = ledger.add_bill(t, acct, "学费", 12000000, due_month=month)
            cash_gap = added["allocation_summary"]["bills"][0]["remaining_gap_fen"]
            snap = ledger.get_snapshot(t, acct)
            bill = snap["bills"][0]
            earmarked = sum(r["amount_fen"] for r in snap["reservations"]
                             if r["purpose"] == "BILL_ALLOCATION" and r["bill_id"] == bill["bill_id"])
            inferred = max(0, bill["outstanding_fen"] - earmarked)
            cal = ledger.get_cash_calendar(t, acct)
            due = next(e for e in cal["timeline"] if e["event"].startswith("BILL_DUE:"))
            assert inferred == cash_gap == -due["confirmed_available_fen"] == expected*100
            gross = solve_gross_for_net_fen(cash_gap, snap["fund_market_value_fen"], 10)
            assert gross - calc_fee_fen(gross) == cash_gap
            assert gross - 1 - calc_fee_fen(gross - 1) < cash_gap
            rows.append(dict(month=month, gap_yuan=inferred//100, snapshot_gap_fen=bill.get("gap_fen"),
                             min_gross_fen=gross, fee_fen=calc_fee_fen(gross)))
        print("H_BASE", json.dumps(rows, ensure_ascii=False))
        cockpit = (ROOT / "src/pages/CockpitPage.tsx").read_text(encoding="utf-8")
        if rows[0]["snapshot_gap_fen"] is None and "bill.gap_fen ?? 0" in cockpit:
            print("发现快照缺少 gap_fen，当前总览代码把缺失值按 0 显示。")
    finally:
        ledger.close()


def check_browser_math(cases: list[Case]):
    page = PAGE.read_text(encoding="utf-8")
    source = re.search(r'<script id="engine">(.*?)</script>', page, re.S).group(1)
    runner = source + """
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(cases.map(c => simulate(c))));
"""
    proc = subprocess.run(["node", "-e", runner], input=json.dumps([asdict(c) for c in cases]),
                          capture_output=True, text=True, encoding="utf-8", check=True, timeout=30)
    observed = json.loads(proc.stdout)
    assert len(observed) == len(cases)
    for i, (c, items) in enumerate(zip(cases, observed), 1):
        assert len(items) == len(POLICIES)
        for arm, item in enumerate(items):
            ref = replay(c, arm)
            assert {k: item[k] for k in ref} == ref, (i, c, arm, item, ref)
    print("逐日 Python 与实验页事件计算一致", len(cases), "×", len(POLICIES))


def matched_controls(cases):
    """Attribution controls only. Never pass realized values back to the decision rules."""
    data = {}
    for arm in (3, 4):
        adaptive = [replay(c, arm) for c in cases]
        placed = [a["now"] + a["later"] for a in adaptive]
        fixed, remainder = divmod(sum(placed), len(cases))
        assert not remainder and fixed <= min(c.free for c in cases)
        for mode, amounts in [("统一月初金额", [fixed] * len(cases)), ("逐情景同额提前", placed)]:
            avoided = introduced = both = increased = 0
            for i, (c, amount, a) in enumerate(zip(cases, amounts, adaptive), 1):
                other = replay(replace(c, plan=amount), 1)
                assert other["now"] == amount
                base = replay(c, 0)["gap"]
                increased += other["gap"] - base
                if not base:
                    avoided += int(other["gap"] > 0 and not a["gap"])
                    introduced += int(a["gap"] > 0 and not other["gap"])
                    both += int(a["gap"] > 0 and other["gap"] > 0)
                data.setdefault((i, arm), []).extend([amount, other["gap"]])
            print(POLICIES[arm], mode, "平均投入", fixed, "参照新增", avoided+both,
                  "仅参照短缺", avoided, "仅复核短缺", introduced, "两者都短缺", both,
                  "参照平均增加缺口", round(increased/len(cases), 2))
    return data


def matrix(cases):
    controls = matched_controls(cases)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["情景号", "活期元", "其中备用金元", "学费元", "学费日", "26日房租元", "待入账元",
                     "预计日", "实际日_0为月内未到", "23日突发支出元", "月计划元", "规则", "1日投入元",
                     "复核投入元", "合计投入元", "未投计划元", "首次短缺日_0为无", "最大缺口元",
                     "暂停时最大缺口元", "定投增量缺口元", "月末余量元_负为欠付", "定投新增短缺事件",
                     "投入金额乘提前天数_元天", "等均值月初投入元", "等均值最大缺口元", "同额提前至1日投入元", "同额提前最大缺口元"])
    for i, c in enumerate(cases, 1):
        base = replay(c, 0)["gap"]
        for arm, name in enumerate(POLICIES):
            rec = replay(c, arm)
            invested = rec["now"] + rec["later"]
            assert rec["gap"] >= base
            if arm == 5 or (arm >= 3 and c.shock <= (10000 if arm == 4 else 0)):
                assert rec["gap"] == base
            writer.writerow([i, c.free+30000, 30000, c.tuition, c.due, c.rent, c.incoming,
                             c.eta, c.arrival, c.shock, c.plan, name, rec["now"], rec["later"],
                             invested, c.plan - invested, rec["first"], rec["gap"], base,
                             rec["gap"]-base, rec["end"], int(base == 0 and rec["gap"] > 0),
                             rec["exposure"], *controls.get((i, arm), [""] * 4)])
    return stream.getvalue().encode("utf-8-sig")


def describe(cases):
    base = [replay(c, 0)["gap"] for c in cases]
    print("情景", len(cases), "暂停时按期付清", sum(v == 0 for v in base))
    print("方案 / 有缺口 / 原本付清但引入短缺 / 扩大或引入缺口 / 平均增加缺口 / 平均投入 / 其中复核投入 / 每元平均提前天数")
    for i, name in enumerate(POLICIES):
        res = [replay(c, i) for c in cases]
        n = len(cases)
        principal = sum(r["now"]+r["later"] for r in res)
        print(name, sum(r["gap"] > 0 for r in res),
              sum(r["gap"] > 0 and b == 0 for r, b in zip(res, base)),
              sum(r["gap"] > b for r, b in zip(res, base)),
              round(sum(r["gap"]-b for r, b in zip(res, base))/n, 2),
              round(principal/n, 2), round(sum(r["later"] for r in res)/n, 2),
              round(sum(r["exposure"] for r in res)/principal, 2) if principal else "—")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="更新 evaluation/定投情景明细.csv")
    args = parser.parse_args()
    checks = [
        Case(), Case(arrival=21), Case(arrival=20), Case(arrival=0), Case(shock=15000),
        Case(due=26, arrival=26), Case(due=23, arrival=23, shock=20000),
        Case(due=27, arrival=26, shock=5000), Case(free=0), Case(plan=0),
        Case(incoming=0), Case(tuition=0, rent=0), Case(due=30, eta=30, arrival=30),
        Case(due=2, eta=2, arrival=2, free=200000, plan=100000),
        Case(due=10, eta=9, arrival=23, tuition=12000, shock=5000),
    ]
    assert replay(checks[0], 3) == dict(now=0, later=10000, gap=0, first=0, end=0, exposure=110000)
    assert replay(checks[1], 3) == dict(now=0, later=0, gap=40000, first=20, end=10000, exposure=0)
    assert replay(checks[0], 5) == dict(now=0, later=10000, gap=0, first=0, end=0, exposure=0)
    assert replay(checks[1], 5)["later"] == 0
    assert replay(checks[1], 1)["gap"] == 60000
    assert replay(checks[2], 2)["gap"] == 50000
    assert replay(checks[4], 3)["gap"] == 15000
    assert replay(checks[4], 4)["gap"] == 5000
    check_ledger()
    cases = list(paths())
    assert len(cases) == len(set(cases)) == 480
    check_browser_math(cases + checks)
    data = matrix(cases)
    if args.write:
        OUT.write_bytes(data)
    assert OUT.read_bytes().replace(b"\r\n", b"\n") == data, "复算文件不一致"
    for subset in (cases, [c for c in cases if c.shock == 0], [c for c in cases if c.shock > 0]):
        describe(subset)
    print(OUT, len(cases)*len(POLICIES), "条，已复核")


if __name__ == "__main__":
    main()
