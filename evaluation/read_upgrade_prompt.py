"""Read the architecture prompt, a stage, a case or a mapped rule. Standard library, no writes.

python -B evaluation/read_upgrade_prompt.py [list|check|manifest|full|start|S00|U3|U3.04|DIM_03|WF_AUTO_001]
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "docs" / "曜金智投全平台升级Prompt.md"
LIB = ROOT / "竞品公开资料库"
ONT = LIB / "knowledge_base" / "ontology"
CHAPTERS = [f"S{n:02}" for n in range(13)]
STAGES = [f"U{n}" for n in range(10)]
PAGES = {"cockpit", "risk-dna", "portfolio-lab", "rebalance", "assets",
         "agent-council", "simulation", "copilot", "quant-ml", "model-ops"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return path.read_text(encoding="utf-8-sig")


def table(section):
    return [[x.strip() for x in line.strip("|").split("|")]
            for line in section.splitlines() if line.startswith("| ")]


def parse():
    text = read(FILE)
    heads = list(re.finditer(r"^## (S\d\d|U\d) ([^\n]+)$", text, re.M))
    require([h[1] for h in heads] == CHAPTERS + STAGES, "章节缺失或次序变更")
    sections, titles, stages, tests, dims = {}, {}, {}, {}, {}
    for pos, match in enumerate(heads):
        key = match[1]
        titles[key] = match[2]
        end = heads[pos+1].start() if pos+1 < len(heads) else len(text)
        sections[key] = text[match.start():end].strip()
    for i, key in enumerate(STAGES):
        body = sections[key]
        rd = re.search(r"^读取 (.+)$", body, re.M)
        dp = re.search(r"^依赖 (.+)$", body, re.M)
        require(rd and dp, "阶段元数据不全 "+key)
        topics = rd[1].split()
        deps = [] if dp[1] == "无" else dp[1].split()
        require(set(topics) <= set(CHAPTERS), "引用未定义章节 "+key)
        require(set(deps) <= set(STAGES[:i]), "存在环或未知依赖 "+key)
        test_ids = []
        for fields in table(body)[1:]:
            require(len(fields) == 3 and all(fields), "验收表格式错误 "+key)
            ident, action, expected = fields
            require(ident not in tests, "重复编号 "+ident)
            test_ids.append(ident)
            tests[ident] = dict(id=ident, stage=key, action=action, expected=expected, status="NOT_RUN")
        require(test_ids == [f"{key}.{k:02}" for k in range(1,11)], "验收编号不连续 "+key)
        stages[key] = dict(title=titles[key], needs=deps, read=["S00",*topics,"S12"], tests=test_ids)
    for fields in table(sections["S03"])[1:]:
        require(len(fields) == 5 and all(fields), "对照表列数或内容异常")
        dim, rules, base, extension, evidence = fields
        require(dim not in dims and set(evidence.split()) <= set(tests), "维度或验收引用错误 "+dim)
        dims[dim] = dict(rules=rules.split(), base=base, extension=extension, tests=evidence.split())
    require(list(dims) == [f"DIM_{k:02}" for k in range(1,19)], "维度不完整")
    pages = [r[0] for r in table(sections["S02"])[1:]]
    require(set(pages)==PAGES and len(pages)==len(PAGES), "旧页面映射不完整")
    return text,sections,dict(spec=FILE.name, sha256=hashlib.sha256(FILE.read_bytes()).hexdigest(),
                              chapters=titles, pages=pages, stages=stages, dimensions=dims, tests=tests)


def verify(text, sections, index):
    data = lambda name: json.loads(read(ONT / (name+".json")))
    rules = [r["rule_id"] for r in data("product_rules")["rules"]]
    mapped = [rule for dim in index["dimensions"].values() for rule in dim["rules"]]
    require(len(set(mapped)) == len(mapped) == len(rules) == 62 and set(mapped)==set(rules),
            "规则与本地本体不一致，请查新增、删除或重复项")
    dim_ids = [r["dim_id"] for r in data("subsystem_matrix")["dimensions"]]
    require(set(index["dimensions"])==set(dim_ids) and len(dim_ids)==18,"对照维度与本体不符")
    fsms = [r["fsm_id"] for r in data("state_machines")["state_machines"]]
    require(len(set(fsms))==6 and all(f in sections["S03"] for f in fsms), "状态机引用不齐")
    pages = read(ROOT / "src/components/layout/navigation.ts")
    require(all(re.search(r"\bid:\s*['\"]"+re.escape(p)+r"['\"]",pages) for p in PAGES),
            "当前页面 id 与提示词不匹配")
    require(set(json.loads(read(ROOT / "docs/NEON.json"))["tests"]) ==
            {f"T{n:03}" for n in range(1,73)}, "旧 NEON 编号已变")
    require(text.count("~~~")%2==0 and text.count("~~~mermaid")==3,"代码围栏或图清单异常")
    for block in re.findall(r"~~~json\n(.*?)\n~~~",text,re.S):
        sample=json.loads(block)
        require(sum(s["reserved_fen"] for s in sample["funding"]) == sample["confirmed_funding_fen"]
                == sample["outstanding_fen"]-sample["gap_fen"], "示例金额不一致")
    for i in re.findall(r"\bU\d\.\d\d\b",text):
        require(i in index["tests"],"未知验收编号 "+i)
    with (LIB/"05_原文复核与补充/有效资料清单.csv").open(encoding="utf-8-sig",newline="") as f:
        sources={x["doc_id"] for x in csv.DictReader(f)}
    require("BET_032R" in sources and "BET_032" not in sources, "原件纠错清单异常")
    paths = {p for p in re.findall(r"\x60([^\x60\n]+)\x60",text) if p.startswith(
        ("src/","backend/","docs/","训练集/","竞品公开资料库/","evaluation/","scripts/"))}
    # The implementation runner is a deliverable for the future development session.
    missing = [p for p in sorted(paths-{"evaluation/verify_upgrade.py"}) if not (ROOT/p).exists()]
    require(not missing,"未找到引用路径 "+str(missing))
    with (ROOT/"evaluation/定投情景明细.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    require(len({(r["情景号"],r["规则"]) for r in rows})==len(rows)==2880,"定投网格已变")
    groups = {}
    for row in rows:
        g=groups.setdefault(row["规则"],[0,0,0,0])
        g[0]+=1
        g[1]+=int(row["定投新增短缺事件"])
        g[2]+=int(row["合计投入元"])
        g[3]+=int(int(row["暂停时最大缺口元"])==0)
    expected={"全月暂停":(0,0),"按原计划":(66,20000),"按预计日期":(42,10000),
              "到账复核":(28,8250),"复核并多留一万":(14,7250),"月末复核":(0,7270.83)}
    require(set(groups)==set(expected) and all(n==480 and base==188 and
            (count,round(total/n,2))==expected[name] for name,(n,count,total,base) in groups.items()),
            "定投对照数值与提示词不再相符")
    return {"type":"spec_check_only","prompt_sha256":index["sha256"],"chapters":len(CHAPTERS),
            "stages":len(STAGES),"tests_defined":len(index["tests"]),"old_test_definitions":72,
            "competitor_rules":sum(not x.startswith("YJ_") for x in mapped),
            "yaojin_proposals":sum(x.startswith("YJ_") for x in mapped),
            "dimensions":len(dim_ids),"state_machine_references":len(fsms),"pages":len(PAGES),
            "source_catalog":len(sources),"grid_rows_checked":len(rows),
            "platform_tests_executed":0}


def select(key):
    text,sec,index = parse()
    if key=="full":
        return text
    if key=="list":
        return index["chapters"]
    if key=="manifest":
        return index
    if key=="check":
        return verify(text,sec,index)
    if key=="start":
        return "\n\n".join([sec["S00"],sec["S01"],sec["U0"]])
    if key in STAGES:
        return "\n\n".join(sec[t] for t in [*index["stages"][key]["read"],key])
    if key in sec:
        return sec[key]
    if key in index["tests"]:
        row=index["tests"][key]
        return dict(case=row, context=index["stages"][row["stage"]]["read"],
                    dimensions=[d for d,r in index["dimensions"].items() if key in r["tests"]])
    for d,r in index["dimensions"].items():
        if key==d or key in r["rules"]:
            return dict(dimension=d, **r, acceptance=[index["tests"][a] for a in r["tests"]])
    raise ValueError("未识别编号。可读 list、check、manifest、S00、U3、U3.04、DIM_03 或 WF_AUTO_001")


if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        result=select(sys.argv[1] if len(sys.argv)>1 else "start")
        print(result if isinstance(result,str) else json.dumps(result,ensure_ascii=False,indent=2))
    except (OSError,KeyError,ValueError) as exc:
        print(str(exc),file=sys.stderr)
        sys.exit(1)
