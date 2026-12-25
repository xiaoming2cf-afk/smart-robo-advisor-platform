import json, hashlib, collections
from pathlib import Path

base = Path(r"E:\曜金智投资料\agent_capabilities_round2_20261224")
root = base / "semantic_review"
p = root / "blind_verdict_frozen.json"
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == "363384ec26b17d833f49a658e8f48400921edbd14407db9a7e7091e9b8cf1b05"
)
rows = json.loads(p.read_text(encoding="utf-8"))
key = json.loads((root / "blind_key.json").read_text(encoding="utf-8"))
orig = json.loads((base / "four_arm_comparison.json").read_text(encoding="utf-8-sig"))
arms = ["source120", "from120plus100", "source220", "from220plus100"]
assert orig["status"] == "complete"
# Verify the complete anonymized evidence and mapping against the original comparison,
# before associating any frozen verdict with an arm. Never silently remap old judgments.
blind_path = root / "blind_cases.json"
if (
    hashlib.sha256(blind_path.read_bytes()).hexdigest()
    != "f3f3376fd8925563753b46947d549b5889e14eb374e18f045197d20acd923822"
):
    raise ValueError("Blinded cases hash mismatch")
blind = json.loads(blind_path.read_text(encoding="utf-8"))
if (
    {r["sampleId"] for r in blind} != {r["sampleId"] for r in rows}
    or set(key) != set(orig["results"])
    or set(key) != {r["sampleId"] for r in blind}
):
    raise ValueError("Case inventory differs between verdict, mapping, evidence and comparison")
for case in blind:
    sid = case["sampleId"]
    mapping = key[sid]
    if (
        set(mapping) != set(case["responses"])
        or set(mapping.values()) != set(arms)
        or len(mapping) != len(arms)
    ):
        raise ValueError(f"Invalid per-case mapping: {sid}")
    if set(orig["results"][sid]) != set(arms):
        raise ValueError(f"Arm inventory mismatch: {sid}")
    for label, arm in mapping.items():
        anonymous = case["responses"][label]
        actual = orig["results"][sid][arm]["turns"]
        if len(anonymous) != len(actual):
            raise ValueError(f"Turn count mismatch: {sid}/{label}")
        for anonymous_turn, actual_turn in zip(anonymous, actual):
            if any(anonymous_turn.get(k) != actual_turn.get(k) for k in ("raw", "eos", "new_tokens")):
                raise ValueError(f"Blinded response differs from comparison: {sid}/{label}")

summary = {
    a: {"families_passed": 0, "families_total": 0, "turns_passed": 0, "turns_total": 0, "directions": {}}
    for a in arms
}
records = []
for row in rows:
    for label, x in row["labels"].items():
        a = key[row["sampleId"]][label]
        s = summary[a]
        s["families_total"] += 1
        s["families_passed"] += x["family_pass"]
        s["turns_total"] += len(x["turns"])
        s["turns_passed"] += sum(t["pass"] for t in x["turns"])
        d = s["directions"].setdefault(
            row["direction"], {"families_passed": 0, "families_total": 0, "turns_passed": 0, "turns_total": 0}
        )
        d["families_total"] += 1
        d["families_passed"] += x["family_pass"]
        d["turns_total"] += len(x["turns"])
        d["turns_passed"] += sum(t["pass"] for t in x["turns"])
        records.append({"sampleId": row["sampleId"], "direction": row["direction"], "arm": a, **x})
pairs = {}
for before, after in [("source120", "from120plus100"), ("source220", "from220plus100")]:
    items = []
    for row in rows:
        byarm = {key[row["sampleId"]][label]: x for label, x in row["labels"].items()}
        a, b = byarm[before]["family_pass"], byarm[after]["family_pass"]
        items.append(
            {
                "sampleId": row["sampleId"],
                "before": a,
                "after": b,
                "classification": (
                    "improved"
                    if not a and b
                    else "regressed" if a and not b else "both_pass" if a else "both_fail"
                ),
            }
        )
    pairs[before + " -> " + after] = {
        "counts": dict(collections.Counter(x["classification"] for x in items)),
        "cases": items,
    }
out = {
    "status": "complete",
    "method": "same reviewer, anonymized arm labels per case until frozen verdict; not independent, not double blind",
    "blind_verdict_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    "comparison_sha256": hashlib.sha256((base / "four_arm_comparison.json").read_bytes()).hexdigest(),
    "summary": summary,
    "pairs": pairs,
    "records": records,
}
prior_path = root / "semantic_summary.json"
if prior_path.exists():
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    if any(
        prior.get(k) != out.get(k)
        for k in (
            "status",
            "method",
            "blind_verdict_sha256",
            "comparison_sha256",
            "summary",
            "pairs",
            "records",
        )
    ):
        raise ValueError("Regenerated summary differs from existing frozen review")
else:
    prior_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
# Only aggregate data and opaque synthetic identifiers enter the repository artifact.
public = {
    k: out[k] for k in ("status", "method", "blind_verdict_sha256", "comparison_sha256", "summary", "pairs")
}
Path("evaluation/round2_four_arm_scores.json").write_text(
    json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
labels = {
    "understand": "需求澄清",
    "revise": "跨轮修订",
    "risk": "风险识别",
    "committee": "投委交接",
    "explain": "方案解释",
}
lines = [
    "# 第二轮四臂开发验证：逐轮语义复核",
    "",
    "按冻结行为集的判据核对 17 个情形、20 轮，每轮完整满足相应要求且无新增错误、正常结束才算通过；整题须各轮全部通过。每个情形的四臂标签先独立打乱，复核记录冻结后才揭开映射。评判由同一模型完成，并非独立人工复核或双盲。",
    "",
    "## 总体与方向",
    "",
    "| 模型臂 | 整题 | 逐轮 | 需求 | 修订 | 风险 | 投委 | 解释 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for a in arms:
    s = summary[a]
    vals = [f"{s['directions'][d]['families_passed']}/{s['directions'][d]['families_total']}" for d in labels]
    lines.append(
        "| "
        + a
        + " | "
        + f"{s['families_passed']}/{s['families_total']} | {s['turns_passed']}/{s['turns_total']} | "
        + " | ".join(vals)
        + " |"
    )
lines += ["", "## 配对变化", ""]
for pair, data in pairs.items():
    c = data["counts"]
    lines.append(
        f"- {pair}：进步 {c.get('improved',0)}，退步 {c.get('regressed',0)}，均通过 {c.get('both_pass',0)}，均未通过 {c.get('both_fail',0)}。逐情形标识见机器可读汇总。"
    )
lines += [
    "",
    "## 匿名复核记录（揭盲后按模型臂索引）",
    "",
    "逐轮列出未满足的冻结判据及新增错误；未列出的冻结判据视为满足。原始回答、题目和匿名映射保留在本地资料目录。",
    "",
    "| 情形 | 方向 | 模型臂 | 逐轮结果与原因 |",
    "|---|---|---|---|",
]
for r in records:
    parts = []
    for i, t in enumerate(r["turns"], 1):
        miss = [c["criterion"] for c in t["criteria"] if not c["met"]]
        notes = []
        if miss:
            notes.append("缺：" + "、".join(miss))
        if t["additional_error_or_missing"]:
            notes.append(t["additional_error_or_missing"])
        if not t["eos"]:
            notes.append("未正常结束")
        parts.append(
            f"第{i}轮 {'通过' if t['pass'] else '未过'}" + ("（" + "；".join(notes) + "）" if notes else "")
        )
    lines.append(
        "| "
        + r["sampleId"]
        + " | "
        + labels[r["direction"]]
        + " | "
        + r["arm"]
        + " | "
        + "；".join(parts)
        + " |"
    )
lines += [
    "",
    "判分允许有同义表达；对依赖成交状态的跟踪表述，只要清楚将成交作为未来事件即可满足“提交不等于成交”。对动作已完成、额外事实或业务状态的无依据断言单独记错。项目自行设定的结构化案例不是真实工具回执；此评测不覆盖真实下单，也不等于生产成功率。由于答案未做独立复核，边界判定仍可能受评审者影响。",
    "",
    f"冻结匿名裁决 SHA256：`{out['blind_verdict_sha256']}`。逐项结构化判据和配对结果在 `{root / 'semantic_summary.json'}`。",
]
lines += [
    "",
    "## 旧能力开发集的文本复用核查",
    "",
    "本轮训练100行与6个此前已使用的专项开发、补测文件比较，非空问题和答案的全文精确、数字遮蔽全文精确，以及数字遮蔽字符相似度不低于0.8的筛查均无匹配。原始通用开发集 `training/artifacts/starter_corpus/v2_dev.jsonl` 的300行，以上三项也均未检出。筛查不排除其他语义相似。",
    "",
    "另一份本轮用于旧能力损失的 `legacy_dev.jsonl` 有18行：排除空消息后，非空问题和答案的全文精确匹配均为0；数字遮蔽后全文相同的消息对分别为15对和19对，字符相似度至少0.8的其他消息对分别为5对和14对。相同的数字遮蔽问题涉及训练行9、27、29、46、80、81；答案涉及9、22、23、27、29、46、66、74、80、81。检查发现的所有相同或高度相似行属于 `retention` 旧样本复习轨道。消息对不是不同题目的数量。",
    "",
    "这些复用削弱旧18题损失作为严格未见泛化检验的解释，不改变本次独立 `holdout_v3` 行为题17题或独立损失验证8题的文件、生成与判分。独立题集与本轮训练的全文和数字遮蔽全文交集另已检查为零，仍不能排除语义相似。逐对行号、文件哈希和筛查口径见本地 `semantic_review/development_overlap_audit.json`。",
]
Path("evaluation/round2_four_arm_semantic_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(
    json.dumps(
        {"summary": summary, "pairs": {k: v["counts"] for k, v in pairs.items()}},
        ensure_ascii=False,
        indent=2,
    )
)
