"""Audit grounded-v1 train/dev and v2 train/visible dev. No judge or blind examples accessed.

Run from the repository root with Python 3.10+. Default output is JSON on stdout.
--issues-csv takes a NEW output path. No example texts or account data are exported.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(r"E:\曜金智投资料\数据\样本划分")
# Scope limited to the 2024 and first-half 2025 dates observed here.
# Integers are annual basis points for management and custody separately.
NOTICES = {
    "510300": ("2024-11-22", (50, 10), (15, 5),
               "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-11-20/510300_20241120_FOBE.pdf"),
    "511010": ("2024-08-23", (30, 10), (15, 5),
               "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-08-23/511010_20240823_G75G.pdf"),
}


def values(row, role):
    return tuple(m.get("content", "") for m in row["messages"] if m["role"] == role)


def key(row):
    """Study-defined exact question and answer, excluding call IDs and tool trace."""
    return (values(row, "system"), values(row, "user"),
            json.dumps(row.get("tools", []), sort_keys=True, ensure_ascii=False),
            values(row, "assistant")[-1])


def trace(row):
    msgs = []
    for msg in row["messages"]:
        m = {k: v for k, v in msg.items() if k != "tool_call_id"}
        if "tool_calls" in m:
            m["tool_calls"] = [{k: v for k, v in tc.items() if k != "id"} for tc in m["tool_calls"]]
        msgs.append(m)
    return json.dumps([msgs, row.get("tools", [])], sort_keys=True, ensure_ascii=False)


def registry_names():
    tree = ast.parse((REPO / "backend/tools/registry.py").read_text("utf-8-sig"))
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != "ToolRegistry":
            continue
        for node in ast.walk(cls):
            if (isinstance(node, ast.AnnAssign) and getattr(node.target, "attr", "") == "_handlers"
                    and isinstance(node.value, ast.Dict)):
                return set(ast.literal_eval(k) for k in node.value.keys)
    raise RuntimeError("ToolRegistry._handlers 已变化，需要复核")


def load_part(root, part, file, manifest):
    raw = (root / file).read_bytes()
    normalized = raw.replace(b"\r\n", b"\n")
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not rows or any(r["split"] != part or r["dataVersion"] != manifest["dataVersion"] for r in rows):
        raise ValueError(f"{part} 分区或版本不符")
    if any(not values(r, "user") or r["messages"][-1]["role"] != "assistant" for r in rows):
        raise ValueError("缺用户或末轮助手答复")
    hashes = {"raw": sha256(raw).hexdigest(), "lf": sha256(normalized).hexdigest()}
    metrics = {
        "rows": len(rows), "unique_sample_ids": len({r["sampleId"] for r in rows}),
        "families": len({r["familyId"] for r in rows}),
        "unique_qa": len(set(map(key, rows))),
        "unique_trace_without_call_ids": len(set(map(trace, rows))),
        "turns_by_user": dict(Counter(len(values(r, "user")) for r in rows)),
        "reviewer": dict(Counter(r.get("reviewer") for r in rows)),
        "tasks": dict(Counter(r["task"] for r in rows)),
        "sha256": hashes, "matches_manifest": [k for k, v in hashes.items() if v == manifest["sha256"][part]],
    }
    return rows, metrics


def audit(root):
    manifest = json.loads((root / "样本清单.json").read_text("utf-8-sig"))
    train, a = load_part(root, "train", "训练集.jsonl", manifest)
    dev, b = load_part(root, "dev", "开发集.jsonl", manifest)
    issues = []
    def add(row, what, reference="", detail="", proof=""):
        issues.append((row["split"], row["task"], row["sampleId"], what, reference, detail, proof))
    index = defaultdict(list)
    for r in train:
        hits = index[key(r)]
        if hits:
            add(r, "训练内同题同答的后续行", hits[0], "核对完整工具轨迹后再决定是否合并")
        hits.append(r["sampleId"])
    collisions = [r for r in dev if key(r) in index]
    for r in collisions:
        add(r, "开发题与训练同题同答", " | ".join(index[key(r)]), "保留历史结果，重新构建独立开发组")
    counts = audit_fees(train + dev, add)
    calls = Counter(tc["function"]["name"] for r in train for m in r["messages"] for tc in m.get("tool_calls", []))
    registered = registry_names()
    stress = [r["checks"]["shortfall_fen"] for r in train
              if r["task"] == "stress" and r["checks"].get("shortfall_fen") is not None]
    qa_user = {values(r, "user") for r in train}
    norm = {trace(r) for r in train}
    result = {
        "version": manifest["dataVersion"], "train": a, "dev": b,
        "shared_family_ids": len({r["familyId"] for r in train} & {r["familyId"] for r in dev}),
        "dev_rows_same_user": sum(values(r, "user") in qa_user for r in dev),
        "dev_rows_same_qa_by_task": dict(Counter(r["task"] for r in collisions)),
        "dev_distinct_shared_qa": len(set(map(key, collisions))),
        "dev_same_full_trace_ignoring_call_ids": sum(trace(r) in norm for r in dev),
        "train_duplicate_extra_by_task": dict(Counter(r[1] for r in issues if r[3].startswith("训练内"))),
        "fees": dict(counts), "train_stress_with_number": len(stress),
        "train_stress_positive_shortfall": sum(x > 0 for x in stress),
        "train_function_calls": dict(calls), "registered_backend_names": sorted(registered),
        "exact_matches": sorted(registered.intersection(calls)),
        "issue_rows": len(issues), "affected_ids": len({(i[0], i[2]) for i in issues}),
    }
    return result, issues



def audit_fees(rows, add):
    counts = Counter()
    for r in rows:
        if r["task"] != "documents":
            continue
        for msg in values(r, "tool"):
            data = json.loads(msg)
            if "management_fee_pct" not in data:
                continue
            sym, dt = data["symbol"], data["trade_date"]
            if not ("2024-01-01" <= dt <= "2025-06-30" and dt == r["asOf"]):
                raise ValueError("费率核对超出本次审核范围或时点不一致")
            date.fromisoformat(dt)
            cutoff, old, new, notice = NOTICES[sym]
            expected = old if dt < cutoff else new
            actual = tuple(round(data[k] * 100) for k in ("management_fee_pct", "custody_fee_pct"))
            counts[f"{r['split']}_{sym}_fee_rows"] += 1
            if actual != expected:
                printed = f"管理费 {actual[0]/100:.2f}% + 托管费 {actual[1]/100:.2f}%" in values(r, "assistant")[-1]
                counts[f"{r['split']}_{sym}_wrong_receipt"] += 1
                counts[f"{r['split']}_{sym}_wrong_receipt_and_answer"] += int(printed)
                add(r, "按交易日核对费率不符", f"{sym} {dt}",
                    f"管理费/托管费（年基点）回执 {actual}，当日应为 {expected}，新费率自 {cutoff} 生效。"
                    f"末轮含回执费率={printed}", notice)
    return counts


def audit_v2(root):
    manifest = json.loads((root / "v2_manifest.json").read_text(encoding="utf-8-sig"))
    def load_file(filename):
        blob = (root / filename).read_bytes()
        digest = sha256(blob).hexdigest()
        rows = [json.loads(line) for line in blob.decode("utf-8-sig").splitlines() if line.strip()]
        return rows, digest, digest == manifest["hashes"][filename]["raw_bytes_sha256"]
    train, th, tm = load_file("v2_train.jsonl")
    dev, dh, dm = load_file("v2_dev.jsonl")
    if (not train or not dev or any(r["schema_version"] != "sft_turn.v2" for r in train)
            or any(r["schema_version"] != "visible_turn.v2" for r in dev)):
        raise ValueError("v2 结构变更")
    issues = []
    def add(row, what, reference="", detail="", proof=""):
        issues.append(("train", row["task"], row["sampleId"], what, reference, detail, proof))
    counts = audit_fees((dict(r, split="train") for r in train), add)
    index, tool_names, undeclared = {}, Counter(), Counter()
    stress = []
    for r in train:
        rk = key(r)
        if rk in index:
            add(r, "训练内同题同答的后续行", index[rk], "核对完整工具轨迹后再决定是否合并")
        else:
            index[rk] = r["sampleId"]
        functions = {t["function"]["name"] for t in r["tools"]}
        used = [c["function"]["name"] for m in r["messages"] for c in m.get("tool_calls", [])]
        tool_names.update(used)
        missing = set(used) - functions
        if missing:
            undeclared[r["task"]] += 1
            add(r, "调用名称未在本条 tools 声明", " | ".join(sorted(missing)),
                "本条声明 " + " | ".join(sorted(functions)) + "。统一函数名、参数和回执后重放")
        if r["task"] == "stress":
            for msg in values(r, "tool"):
                res = json.loads(msg)
                if res.get("shortfall_fen") is not None:
                    stress.append(res["shortfall_fen"])
    tu = {values(r, "user") for r in train}
    du = [values(r, "user") for r in dev]
    if () in tu or () in du:
        raise ValueError("用户轮次缺失")
    result = {
        "version": manifest["dataVersion"], "train_rows": len(train), "dev_rows": len(dev),
        "train_sha256": th, "dev_sha256": dh, "raw_matches_manifest": [tm, dm],
        "train_families": len({r["familyId"] for r in train}),
        "train_turns_by_user": dict(Counter(len(values(r, "user")) for r in train)),
        "train_unique_user": len(tu), "train_unique_qa": len(index),
        "train_distinct_traces_without_call_ids": len({trace(r) for r in train}),
        "dev_unique_user": len(set(du)), "dev_rows_same_user": sum(u in tu for u in du),
        "train_calls": dict(tool_names), "undeclared_rows_by_task": dict(undeclared),
        "train_names_matching_registry": sorted(set(tool_names) & registry_names()),
        "train_stress_with_number": len(stress),
        "train_stress_positive_shortfall": sum(v > 0 for v in stress),
        "fees": dict(counts), "issue_rows": len(issues), "affected_ids": len({r[2] for r in issues}),
    }
    return result, issues


def rows_with_version(results):
    yield ["版本", "分区", "任务", "样本编号", "问题", "对照样本或产品日期或调用名", "核验与处置", "公告原件"]
    for summary, issues in results:
        for item in issues:
            yield [summary["version"], *item]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--issues-csv", type=Path)
    parser.add_argument("--v2-root", type=Path, default=REPO / "training/artifacts/starter_corpus")
    args = parser.parse_args()
    results = [audit(args.root), audit_v2(args.v2_root)]
    if args.issues_csv:
        with args.issues_csv.open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerows(rows_with_version(results))
    print(json.dumps([r[0] for r in results], ensure_ascii=False, indent=2))
