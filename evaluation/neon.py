"""Read one task or contract, or compare a candidate CSV with the fixed public grid.
Usage: python -B evaluation/neon.py [prompt|list|P0..P6|T001..T072|key|selftest|check FILE]
Standard library only. No filesystem writes or model calls.
"""
import csv
import hashlib
import json
import sys
from decimal import Decimal
from itertools import product
from pathlib import Path

SPEC = json.loads((Path(__file__).resolve().parents[1] / "docs" / "NEON.json").read_text(encoding="utf-8"))
KEY = ("情形", "价格变动百分比", "假设末笔赎回延迟一天", "策略")
TEXT = (*KEY, "到期月", "按期结果")
WAN = 1_000_000  # fen

def must(ok, msg):
    if not ok:
        raise ValueError(msg)

def fee(g):
    return (g * 10 + 5_000) // 10_000

def sell(gap, cap):
    lo, hi = 0, cap
    while lo < hi:
        x = (lo + hi) // 2
        if x - fee(x) < gap:
            lo = x + 1
        else:
            hi = x
    return lo

def reference():
    """Independent public fixture, not input to the model or platform."""
    grid = SPEC["grid"]
    result = {}
    for (case, month, bill_wan), move, delay, policy in product(
        grid["cases"], grid["returns_pct"], (0, 1), grid["policies"]
    ):
        bill = bill_wan * WAN
        matured = 6 * WAN if month >= 4 else 0
        gap = max(0, bill - 5 * WAN - matured)
        g0 = {"现在补缺口": sell(gap, 10*WAN), "最晚日赎回": 0, "现在全赎回": 10*WAN}[policy]
        remaining = 10*WAN - g0
        fund = (remaining * (100 + move) + 50) // 100
        g1 = sell(max(0, gap - g0 + fee(g0)), fund)
        pending = (g1 - fee(g1)) * delay
        cost = fee(g0) + fee(g1)
        spendable = 5*WAN + matured + g0 + g1 - cost - pending
        paid = min(bill, spendable)
        owed = bill - paid
        cure = min(owed, pending)
        cash = 3*WAN + spendable - paid
        wealth = cash + 6*WAN - matured + pending + fund - g1 - owed
        must(wealth == 24*WAN + fund - remaining - cost - bill, "净资产不平")
        key = (case, str(move), str(delay), policy)
        values = (bill, gap, g0, g1, cost, fund-remaining, paid, owed, cure, owed-cure,
                  cash, 6*WAN-matured, pending, fund-g1, wealth)
        row = dict(zip(grid["amount_columns"], values, strict=True))
        row["到期月"] = str(month) if bill else "无付款"
        row["按期结果"] = ("欠付" if owed else "付清") if bill else "无应付"
        result[key] = row
    return result

def read_rows(stream):
    reader = csv.DictReader(stream)
    cols = reader.fieldnames or []
    must(len(cols) == len(set(cols)), "表头重复")
    must(set(TEXT).union(SPEC["grid"]["amount_columns"]) <= set(cols), "缺少必需列")
    result = {}
    for r in reader:
        must(None not in r and None not in r.values(), "CSV 列数不一致")
        k = tuple(r[q] for q in KEY)
        must(k not in result, f"重复键 {k}")
        row = {q: r[q] for q in TEXT[-2:]}
        for q in SPEC["grid"]["amount_columns"]:
            v = Decimal(r[q])
            must(v.is_finite() and abs(v) < 10**12 and v == v.quantize(Decimal("0.01")), f"{k} {q} 金额无效")
            row[q] = int(v*100)
        result[k] = row
    return result

def check(actual):
    expected = reference()
    must(len(expected) == 120 and actual.keys() == expected.keys(), "应有 120 个不同且完整的情景")
    for k, row in expected.items():
        for field, value in row.items():
            got = actual[k][field]
            unit = "分" if field not in TEXT else ""
            must(got == value, f"{k} {field} 预期 {value}{unit}，实际 {got}{unit}")
    pairs = [(r, actual[(h,m,"1",p)]) for (h,m,d,p),r in actual.items() if d=="0"]
    must(len(pairs)==60 and all(x["到期净资产已扣欠款"]==y["到期净资产已扣欠款"] for x,y in pairs), "配对净资产差异")
    must(sum(x["到期欠付"]!=y["到期欠付"] for x,y in pairs)==15, "到期欠付差异对数不符")
    canonical = json.dumps([[*k,actual[k]] for k in sorted(actual)], ensure_ascii=False,
                           sort_keys=True, separators=(",",":")).encode()
    must(hashlib.sha256(canonical).hexdigest() == SPEC["grid"]["reference_sha256"], "不匹配已冻结的参考账本")
    return {"rows":120, "pairs":60, "different_arrears":15}

def select(args):
    key = args[0] if args else "prompt"
    if key == "list":
        return {"phase":list(SPEC["phases"]), "test":"T001..T072", "topics":list(SPEC),
                "schema":list(SPEC["schemas"]),"commands":["selftest","check FILE","check -"]}
    if key in SPEC["phases"]:
        return {**SPEC["phases"][key], "tests":{k:v for k,v in SPEC["tests"].items() if v["phase"]==key}}
    if key in SPEC["tests"]:
        return SPEC["tests"][key]
    if key in SPEC["schemas"]:
        return SPEC["schemas"][key]
    if key == "check":
        must(len(args)==2, "check 需要待测 CSV 路径，或 - 从标准输入读取")
        if args[1]=="-":
            rows=read_rows(sys.stdin)
        else:
            with Path(args[1]).open(encoding="utf-8-sig",newline="") as fh:
                rows=read_rows(fh)
        return {"kind":"csv_comparison", **check(rows)}
    if key=="selftest":
        must(set(SPEC["tests"])=={f"T{i:03d}" for i in range(1,73)}, "验收编号不全")
        must(set(SPEC["phases"])=={v["phase"] for v in SPEC["tests"].values()}, "阶段不匹配")
        must(all(k in SPEC for p in SPEC["phases"].values() for k in p["read"]), "引用失效")
        return {"kind":"spec_only","tests_defined":72,"platform_tests_executed":0,**check(reference())}
    must(key in SPEC, "未知主题。运行 list 查看可用键")
    return SPEC[key]

if __name__ == "__main__":
    from decimal import DecimalException
    try:
        if sys.stdout.encoding.lower()!="utf-8":
            sys.stdout.reconfigure(encoding="utf-8")
        result=select(sys.argv[1:])
        print(result if isinstance(result,str) else json.dumps(result, ensure_ascii=False, separators=(",",":")))
    except (ValueError,KeyError,OSError,DecimalException,csv.Error) as exc:
        sys.exit(f"ERROR {exc}")
