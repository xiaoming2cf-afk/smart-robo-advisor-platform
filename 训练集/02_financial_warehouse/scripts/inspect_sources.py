"""Read-only inspection of backend tools, legacy v1/v2 tool schemas, and local Parquet files."""
from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

import duckdb
import pandas as pd

REPO = pathlib.Path(r"E:\智能投顾平台")


def inspect_legacy_corpora() -> None:
    targets = [
        ("v1_train", pathlib.Path(r"E:\曜金智投资料\数据\样本划分\训练集.jsonl")),
        ("v1_dev", pathlib.Path(r"E:\曜金智投资料\数据\样本划分\开发集.jsonl")),
        ("v2_train", REPO / "training/artifacts/starter_corpus/v2_train.jsonl"),
        ("v2_dev", REPO / "training/artifacts/starter_corpus/v2_dev.jsonl"),
    ]
    for label, p in targets:
        if not p.exists():
            print(f"[MISSING] {label}: {p}")
            continue
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        declared = {}
        called = {}
        tasks = {}
        sample_tool_outputs = {}
        for r in rows:
            t = r.get("task", "unknown")
            tasks[t] = tasks.get(t, 0) + 1
            for td in r.get("tools", []) or []:
                fn = td.get("function", {})
                name = fn.get("name")
                if name and name not in declared:
                    declared[name] = fn
            last_call_name = None
            for m in r.get("messages", []):
                for tc in m.get("tool_calls", []) or []:
                    fn = tc.get("function", {})
                    name = fn.get("name")
                    last_call_name = name
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            pass
                    if name:
                        entry = called.setdefault(name, {"count": 0, "arg_keys": set(), "tasks": set(), "sample_args": None})
                        entry["count"] += 1
                        entry["tasks"].add(t)
                        if isinstance(args, dict):
                            entry["arg_keys"].update(args.keys())
                            if entry["sample_args"] is None:
                                entry["sample_args"] = args
                if m.get("role") == "tool" and last_call_name and last_call_name not in sample_tool_outputs:
                    try:
                        out = json.loads(m.get("content", "{}"))
                        if isinstance(out, dict):
                            sample_tool_outputs[last_call_name] = sorted(out.keys())
                    except Exception:
                        pass
        print(f"\n=== {label} ({len(rows)} rows) tasks={tasks} ===")
        print("  DECLARED TOOLS:", sorted(declared.keys()))
        for dname, dfn in sorted(declared.items()):
            params = dfn.get("parameters", {})
            print(f"    DECL {dname}: props={sorted(params.get('properties', {}).keys())} req={params.get('required', [])}")
        for k, v in sorted(called.items()):
            print(
                f"  CALLED {k}: count={v['count']} tasks={sorted(v['tasks'])} "
                f"arg_keys={sorted(v['arg_keys'])} out_keys={sample_tool_outputs.get(k)}"
            )


def inspect_backend_tools() -> None:
    print("\n=== BACKEND TOOL SCAN ===")
    backend = REPO / "backend"
    for p in sorted(backend.rglob("*.py")):
        if "tests" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if any(tok in txt for tok in ("def tool_", "ALLOWED_TOOL_NAMES", "get_ollama_tool_schemas", "ToolRegistry")):
            funcs = re.findall(r"def (tool_\w+)\(", txt)
            print(f"  {p.relative_to(backend)}: tool_funcs={funcs}")


def inspect_curated_parquets() -> None:
    print("\n=== LOCAL CURATED PARQUETS ===")
    d = pathlib.Path(r"E:\曜金智投资料\数据\行情与宏观")
    for pq in sorted(d.glob("*.parquet")):
        df = pd.read_parquet(pq)
        print(f"\n  FILE: {pq.name} | shape={df.shape} | size={pq.stat().st_size}")
        print(f"    columns={list(df.columns)}")
        print(f"    dtypes={ {c: str(t) for c, t in df.dtypes.items()} }")
        print(f"    nulls={ {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0} }")
        if "observedAt" in df.columns:
            print(f"    observedAt: min={df['observedAt'].min()} max={df['observedAt'].max()} nunique={df['observedAt'].nunique()}")
        if "instrumentId" in df.columns:
            print(f"    instrumentId counts={df['instrumentId'].value_counts().to_dict()}")
        print("    head(2):", df.head(2).to_dict(orient="records"))
        print("    tail(1):", df.tail(1).to_dict(orient="records"))


if __name__ == "__main__":
    inspect_legacy_corpora()
    inspect_backend_tools()
    inspect_curated_parquets()
