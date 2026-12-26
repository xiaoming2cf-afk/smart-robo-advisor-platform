r"""Download the selected public training source files only when --fetch is passed.

Examples (run at repository root):
    python -B scripts/get_training_data.py
    python -B scripts/get_training_data.py --dest E:\Data --fetch
    python -B scripts/get_training_data.py --dest E:\Data --check --ids A02 A03
No extraction, training, log uploading or rewriting of existing files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import time
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile

CATALOG = Path(__file__).resolve().parents[1] / "docs" / "智能投顾全平台数据清单.csv"
FIRST = ("A01", "A02", "A03", "A04", "A09")
ALLOWED = FIRST + ("A05", "A06", "A10")


def load_catalog():
    with CATALOG.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["编号"]: r for r in csv.DictReader(f) if r["编号"] in ALLOWED}
    if set(rows) != set(ALLOWED):
        raise ValueError("清单缺少训练文件")
    for k, r in rows.items():
        url = urlparse(r["文件直链或补充入口"])
        if (url.scheme != "https" or url.netloc not in ("huggingface.co", "raw.githubusercontent.com")
                or not re.fullmatch(k + r"_[A-Za-z0-9.-]+\.(?:parquet|jsonl?|zip)", r["建议保存名"])
                or not re.fullmatch("[0-9a-f]{64}", r["核验SHA256"]) or not 0 < int(r["核验字节数"]) < 100_000_000):
            raise ValueError(f"{k} 的来源、文件名或校验信息不合法")
    return rows


def checked(data, row):
    if len(data) != int(row["核验字节数"]) or sha256(data).hexdigest() != row["核验SHA256"]:
        raise ValueError("文件与实测版本不一致，请核对发布方版本。未写入或覆盖文件")
    return data


def fetch(row):
    url = row["文件直链或补充入口"]
    for attempt in range(3):
        try:
            suffix = "?download=true" if attempt == 1 and "huggingface.co/" in url else ""
            with urlopen(url + suffix, timeout=60) as response:
                data = response.read(int(row["核验字节数"]) + 1)
            return checked(data, row)
        except (OSError, EOFError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def ingest(row, dest, download):
    path = dest / row["建议保存名"]
    if path.exists():
        if path.stat().st_size != int(row["核验字节数"]):
            raise ValueError(f"{path.name} 已存在且大小不同，原件未动")
        return checked(path.read_bytes(), row)
    if not download:
        raise FileNotFoundError(path)
    data = fetch(row)
    dest.mkdir(parents=True, exist_ok=True)
    # Exclusive creation ensures a concurrent file is never replaced.
    with path.open("xb") as f:
        f.write(data)
    return checked(path.read_bytes(), row)


def page_key(r):
    return re.sub(r"\.pdf.*$", ".pdf", r["filename"].lower())


def table_key(r):
    content = json.dumps(r["table"], ensure_ascii=False, separators=(",", ":"))
    return sha256(re.sub(r"\s+", "", content).lower().encode()).digest()


def profile(k, data, shared):
    """Read only training members of the mixed ConvFinQA archive."""
    if k == "A01":
        try:
            import pyarrow.parquet as parquet
        except ImportError:
            return {"Parquet结构": "未检查，解析另需 pyarrow"}
        t = parquet.read_table(io.BytesIO(data))
        return {"行": len(t), "任务": Counter(t["task"].to_pylist()),
                "空值": {c: t[c].null_count for c in t.column_names}}
    if k in ("A02", "A03"):
        if k == "A03":
            with ZipFile(io.BytesIO(data)) as zf:
                rows = json.loads(zf.read("data/train.json"))
                info = {"对话数": len(rows), "按轮拆分数": len(json.loads(zf.read("data/train_turn.json")))}
        else:
            rows = json.loads(data)
            info = {"行": len(rows), "不同ID": len({r["id"] for r in rows}),
                    "含运算程序": sum(bool(r["qa"].get("program")) for r in rows)}
        shared[k] = ([page_key(r) for r in rows], [table_key(r) for r in rows])
        info["不同来源页"] = len(set(shared[k][0]))
        return info
    if k == "A04":
        rows = json.loads(data)
        counts = Counter(q["answer_type"] for r in rows for q in r["questions"])
        return {"上下文": len(rows), "问题": sum(counts.values()), "题型": counts}
    rows = json.loads(data) if k == "A06" else [json.loads(x) for x in data.splitlines() if x.strip()]
    counts = Counter()
    for r in rows:
        messages = r.get("messages") or r.get("conversations") or []
        roles = [m.get("role", m.get("from")) for m in messages]
        counts["行"] += 1
        counts["仅用户助手两条消息"] += roles == ["user", "assistant"]
        counts["至少两次用户发言"] += roles.count("user") >= 2
        counts["有工具角色"] += "tool" in roles
        counts["工具列表非空"] += bool(r.get("tools"))
        counts["结构化调用非空"] += any(m.get("tool_calls") for m in messages)
        if k == "A10":
            a, b = r.get("chosen_response"), r.get("rejected_response")
            counts["偏好两项非空且不同"] += bool(a and b and a != b)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="下载不存在的文件，核对已有文件")
    mode.add_argument("--check", action="store_true", help="只核对本地文件，不联网")
    parser.add_argument("--ids", nargs="+", default=FIRST, choices=ALLOWED)
    parser.add_argument("--dest", type=Path, help="存放原始下载的目录")
    args = parser.parse_args()
    entries = load_catalog()
    ids = list(dict.fromkeys(args.ids))
    if not (args.fetch or args.check):
        for k in ids:
            r = entries[k]
            print(r["建议保存名"], r["核验字节数"], r["文件直链或补充入口"])
        print("字节合计", sum(int(entries[k]["核验字节数"]) for k in ids))
        return 0
    if args.dest is None:
        parser.error("请用 --dest 指定目录")
    shared, errors = {}, 0
    for k in ids:
        try:
            data = ingest(entries[k], args.dest, args.fetch)
            report = profile(k, data, shared)
            print(k, "字节数和 SHA256 一致", json.dumps(report, ensure_ascii=False), flush=True)
        except Exception as e:
            errors += 1
            print(k, "失败", str(e), flush=True)
    if "A02" in shared and "A03" in shared:
        for i, desc in enumerate(("来源页", "标准化表格")):
            a, b = set(shared["A02"][i]), shared["A03"][i]
            print(desc, "交集键数", len(a.intersection(b)), "命中对话数", sum(v in a for v in b))
    return int(errors != 0)


if __name__ == "__main__":
    raise SystemExit(main())
