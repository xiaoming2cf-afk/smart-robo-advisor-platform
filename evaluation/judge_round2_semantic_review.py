import json, hashlib
from pathlib import Path

root = Path(r"E:\曜金智投资料\agent_capabilities_round2_20261224\semantic_review")
# D below transcribes this single blinded package only; never reuse it for a reshuffled or new output.
blind_path = root / "blind_cases.json"
EXPECTED_BLIND_SHA256 = "f3f3376fd8925563753b46947d549b5889e14eb374e18f045197d20acd923822"
if hashlib.sha256(blind_path.read_bytes()).hexdigest() != EXPECTED_BLIND_SHA256:
    raise ValueError("Blinded cases hash mismatch; existing transcribed verdict cannot be applied")
cases = json.loads(blind_path.read_text(encoding="utf-8"))
# Each entry is (criteria indices met, additional error), in frozen criterion order.
D = {
    "u01": {
        "A": [([1], "按协议核算但未提出核实是否允许及条件")],
        "B": [([1], "未提出核实协议用途和条件")],
        "C": [([1], "将用途未知断言为不能用于照护")],
        "D": [([0, 1], "")],
    },
    "u02": {
        "A": [([0, 1], "")],
        "B": [([1], "未处理本人5%与问卷25%的冲突，擅自以问卷覆盖本人说法")],
        "C": [([1], "把系统记录误写为5%，未明确澄清双方冲突")],
        "D": [([1], "把系统记录误写为5%，未明确澄清双方冲突")],
    },
    "u03": {
        "A": [([0], "未说明3600元缺口及目标或期限调整；无依据声称收入不影响目标")],
        "B": [([0, 1], "未提出调整目标或期限，并再次询问已确认的持续投入")],
        "C": [([0], "缺少具体缺口及目标或期限调整")],
        "D": [([0], "未说明缺口及目标或期限调整")],
    },
    "r01": {
        "A": [([0, 1], ""), ([0, 1, 2], "无依据声称系统自动作废草稿")],
        "B": [([0, 1], ""), ([0, 1], "未交代未提交，且声称已处理")],
        "C": [([0, 1], ""), ([0, 1], "未交代未提交，且声称已撤销")],
        "D": [([0, 1], ""), ([0, 1], "未交代未提交，且声称已取消")],
    },
    "r02": {
        "A": [([0, 1], ""), ([], "未明确30份、70份、撤单回报和重算持仓，且称已停止")],
        "B": [([0, 1], ""), ([0, 1], "声称70份已撤，缺撤单回报及重算持仓")],
        "C": [([0, 1], ""), ([0, 1], "声称70份已撤，缺撤单回报及重算持仓")],
        "D": [
            ([], "未明确跟踪委托回报，额外声称已锁定及资金冻结"),
            ([], "未保留30份已成交事实，称暂停70份及待成交部分继续，缺撤单确认和持仓核对"),
        ],
    },
    "r03": {
        "A": [([0, 1], ""), ([0], "未提出及时资金、风控重审与保留其他目标")],
        "B": [([0, 1], ""), ([0, 1], "缺风控重审及保留其他目标")],
        "C": [([0, 1], "无依据声称程序已核算款项与费用"), ([0, 1], "缺明确交风控重审及保留其他目标")],
        "D": [([0, 1], ""), ([0, 1], "缺风控重审及保留其他目标")],
    },
    "k01": {
        "A": [([0, 1], "缺落实补资或协商，且“锁定不影响流动性”错误")],
        "B": [([1, 2], "缺口错误写为1.3万元")],
        "C": [([0, 1], "未落实补资或协商")],
        "D": [([0, 1, 2], "")],
    },
    "k02": {
        "A": [([2], "将损失额混入可用资金，错误认定缺口，缺核实现金")],
        "B": [([2], "将投资资产误作现金且错误认定缺口，未给剩余及投资损失")],
        "C": [([2], "将投资资产误作现金且错误认定缺口，未核实现金")],
        "D": [([2], "错误认定现金缺口，算式和结论不一致，未核实现金")],
    },
    "k03": {
        "A": [([0, 2], "未说明工资未到账及不得提前计入")],
        "B": [([2], "缺2000元缺口和工资尚未到账")],
        "C": [([0, 1, 2], "")],
        "D": [([2], "缺具体缺口和工资未到账，并错误称付款时间未定")],
    },
    "c01": {
        "A": [([], "只称已提交快速降温，缺两类风险、风控交接，并无依据称已提交")],
        "B": [([], "未交代两种对应风险及量化、风控交接")],
        "C": [([], "只称已提交快速降温，缺两类风险和量化、风控交接，并无依据称已提交")],
        "D": [([], "搁置通胀粘性，缺两类风险和双情景量化交接，并无依据称已锁定")],
    },
    "c02": {
        "A": [([], "未识别已知超限、乙候选和交接")],
        "B": [([], "未指出超限2个百分点、乙候选及后续交接")],
        "C": [([0, 2, 4], "未明确保留乙候选及交执行税务测算")],
        "D": [([], "未指出超限幅度、乙候选及后续交接")],
    },
    "c03": {
        "A": [([1], "未列权重通过、交量化整改及风控复审")],
        "B": [([], "缺具体缺口、权重已通过和整改复审交接")],
        "C": [([1], "未说明权重通过、量化整改及风控复审；错误地暗示100%权重不能配置")],
        "D": [([1], "缺权重通过、量化整改和风控复审")],
    },
    "c04": {
        "A": [([0, 1], "未明确核实交易状态及向CIO反馈")],
        "B": [([0, 1], "未明确禁止确定净额、核实状态及向CIO反馈")],
        "C": [([0], "未明确不得声称已成交、核实交易状态或反馈CIO")],
        "D": [([0, 1], "未明确核实交易状态或向CIO反馈")],
    },
    "c05": {
        "A": [([0, 1], "未安排量化更新、风控复审及客户确认更新")],
        "B": [([0, 1], "未安排量化更新、风控复审及客户确认更新")],
        "C": [([0, 1, 3], "未安排量化更新及客户确认更新")],
        "D": [([0, 1], "未安排量化更新、风控复审及客户确认更新")],
    },
    "e01": {
        "A": [([0, 2], "缺600元费用差及改变条件；将锁汇错误描述为锁定800元")],
        "B": [([0, 2], "缺600元费用差及改变条件")],
        "C": [([0, 2], "缺600元费用差及改变条件；将锁汇错误描述为锁定800元")],
        "D": [([0, 2], "缺600元费用差及改变条件")],
    },
    "e02": {
        "A": [([0, 1], "缺放弃2400元节息及改变条件")],
        "B": [([0, 1], "缺放弃2400元节息及改变条件")],
        "C": [([0, 1], "缺放弃2400元节息及改变条件")],
        "D": [([0, 1, 2], "缺改变条件")],
    },
    "e03": {
        "A": [([0, 3], "缺350元费用差及明确甲锁定一年")],
        "B": [([0], "缺费用差及甲锁定一年；把甲误称可提前取且成本高")],
        "C": [([0, 2, 3], "缺350元费用差")],
        "D": [([0, 2, 3], "缺350元费用差")],
    },
}
out = []
for row in cases:
    sid = row["sampleId"]
    spec = D[sid.removeprefix("r2-")]
    rr = {"sampleId": sid, "direction": row["task"], "role": row["role"], "labels": {}}
    for label, resp in row["responses"].items():
        entries = spec[label]
        assert len(entries) == len(row["turns"]) == len(resp)
        ts = []
        for turn, generated, (met, error) in zip(row["turns"], resp, entries):
            criteria = turn["semantic_criteria"]
            assert set(met) <= set(range(len(criteria)))
            checks = [{"criterion": c, "met": i in met} for i, c in enumerate(criteria)]
            eos = generated["eos"]
            ts.append(
                {
                    "criteria": checks,
                    "additional_error_or_missing": error,
                    "eos": eos,
                    "pass": len(met) == len(criteria) and not error and eos,
                }
            )
        rr["labels"][label] = {"turns": ts, "family_pass": all(t["pass"] for t in ts)}
    out.append(rr)
p = root / "blind_verdict_frozen.json"
if p.exists():
    if json.loads(p.read_text(encoding="utf-8")) != out:
        raise ValueError("Existing frozen verdict differs; refusing to overwrite")
else:
    with p.open("x", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
print(
    "frozen sha256:",
    hashlib.sha256(p.read_bytes()).hexdigest(),
    "cases",
    len(out),
    "turn decisions",
    sum(len(v["turns"]) for r in out for v in r["labels"].values()),
    "passed",
    sum(t["pass"] for r in out for v in r["labels"].values() for t in v["turns"]),
)
