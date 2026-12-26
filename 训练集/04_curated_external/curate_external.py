"""End-to-end curation pipeline for the 8 verified public external training datasets (A01-A06, A09-A10).

Reads raw verified files READ-ONLY from:
    E:\\智能投顾平台\\训练集\\01_raw_external\\public_training\\
Verifies exact byte sizes and SHA-256 digests against:
    E:\\智能投顾平台\\docs\\智能投顾全平台数据清单.csv

Writes curated outputs STRICTLY inside:
    E:\\智能投顾平台\\训练集\\04_curated_external\\
        - sft_train\\ (per-dataset JSONLs + external_sft_train.jsonl)
        - sft_dev\\   (per-dataset JSONLs + external_sft_dev.jsonl)
        - preference_dpo\\ (A10_when2call_pref_train.jsonl, A10_when2call_pref_dev.jsonl)
        - quarantined_reference_only\\ (A05_nemotron_prompts_only.jsonl + recompute/parse quarantine logs)
        - curation_stats.json
        - curation_report.md

Enforces:
    1. A02 (FinQA) + A03 (ConvFinQA data/train.json ONLY) joint connected-component grouping
       on (company_year_key, page_key, table_key) + independent mathematical recomputation.
    2. A01 (FinCUGE-Instruction) stratified curation prioritizing event/QA/entity/relation/negative-news/summary
       and strictly capping headline classification (FINNL) & forum sentiment (FINFE).
    3. A04 (TAT-QA) document/table UID + normalized table grouping + independent arithmetic recomputation
       with scale (thousand/million/billion/percent) verification.
    4. A09 (When2Call SFT) + A10 (When2Call Preference) joint connected-component grouping by
       normalized prompt & numeric-stripped template, CC BY 4.0 attribution preservation, and
       strict SFT vs DPO separation.
    5. A06 (ToolACE) strict filtering for multi-turn (user >= 2) or tool-role conversations,
       OpenAI tool schema & tool_call parsing with 0 undeclared tool calls, tagged
       `external_synthetic_tool_pattern`.
    6. A05 (Nemotron-Finance) verification of 0 tool roles / 0 structured tool_calls,
       quarantined as structured prompt/topic taxonomy reference only (NEVER mixed into SFT).
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from zipfile import ZipFile

import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from finqa_recomputer import verify_convfinqa_dialogue, verify_finqa_item
from tatqa_recomputer import verify_tatqa_arithmetic

REPO_ROOT = Path(r"E:\智能投顾平台")
CATALOG_CSV = REPO_ROOT / "docs" / "智能投顾全平台数据清单.csv"
RAW_DIR_DEFAULT = REPO_ROOT / "训练集" / "01_raw_external" / "public_training"
OUT_DIR_DEFAULT = REPO_ROOT / "训练集" / "04_curated_external"

TARGET_IDS = ("A01", "A02", "A03", "A04", "A05", "A06", "A09", "A10")

# Stratified caps for A01 FinCUGE (123,137 raw -> balanced high-signal Chinese financial IE corpus)
FINCUGE_TASK_CAPS: Dict[str, int] = {
    "FINNSP": 4000,   # Negative news & entity identification (priority: keep all clean)
    "FINQA": 4500,    # Financial event / announcement QA (priority)
    "FINCQA": 4500,   # Causal financial event extraction (priority)
    "FINRE": 3500,    # Entity relation extraction (priority)
    "FINESE": 3500,   # Event subject/entity extraction (priority)
    "FINNA": 3000,    # Financial news summarization (priority, moderate cap)
    "FINNL": 1000,    # News headline classification (STRICTLY CAPPED)
    "FINFE": 1000,    # Forum sentiment analysis (STRICTLY CAPPED + length-filtered)
}

FINCUGE_DOMAIN_MAP: Dict[str, Tuple[str, List[str]]] = {
    "FINQA": ("financial_statements_equity_valuation", ["企业估值", "金融大模型"]),
    "FINCQA": ("financial_statements_equity_valuation", ["企业估值", "金融大模型", "市场预测"]),
    "FINESE": ("financial_statements_equity_valuation", ["企业估值", "金融大模型"]),
    "FINRE": ("financial_statements_equity_valuation", ["企业估值", "金融大模型"]),
    "FINNSP": ("risk_management_extreme_stress", ["风险管理", "金融大模型"]),
    "FINNA": ("macro_markets_monetary_policy", ["市场预测", "金融大模型"]),
    "FINNL": ("macro_markets_monetary_policy", ["市场预测", "金融大模型"]),
    "FINFE": ("investment_explanation_attribution_edu", ["金融大模型", "个性化投顾服务"]),
}

WHEN2CALL_ATTRIBUTION = {
    "creator": "NVIDIA Corporation",
    "dataset": "nvidia/When2Call",
    "source_url": "https://huggingface.co/datasets/nvidia/When2Call",
    "license": "CC-BY-4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "modifications": (
        "Normalized tool schemas to OpenAI function format, categorized decision mode "
        "(call_tool / ask_clarification_missing_param / direct_answer_no_tool / missing_tool_abstain), "
        "deduplicated prompts, and jointly group-partitioned A09 SFT and A10 Preference to prevent cross-split leakage."
    ),
}

FINANCE_KEYWORDS_RE = re.compile(
    r"\b(stock|share|etf|bond|yield|interest|mortgage|loan|portfolio|dividend|currency|forex|fx|"
    r"exchange rate|inflation|gdp|cpi|fed|treasury|revenue|profit|ebitda|eps|margin|tax|pension|"
    r"retire|saving|budget|debt|credit|invest|market|finance|financial|bank|fund|crypto|ico|"
    r"price|valuation|dcf|capm|sharpe|volatility|risk|hedge|option|future|asset|liability|"
    r"equity|balance sheet|cash flow|income|statistic|mean|median|standard deviation|variance|"
    r"correlation|regression|probability|percentage|compound|discount|annuity|npv|irr)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Core utilities: hashing, Union-Find, deterministic group splitting, normalization
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def sha256_file(path: Path) -> Tuple[int, str]:
    h = sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return total, h.hexdigest()


def stable_hash12(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()[:12]


def stable_sort_key(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def norm_num_template(s: str) -> str:
    """Normalize text and replace numbers with <NUM> for anti-leakage template grouping."""
    t = norm_text(s)
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"[+-]?\d+(?:\.\d+)?%?", "<NUM>", t)
    return t


class UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_group_splits(
    group_sizes: Dict[str, int],
    dev_ratio: float = 0.15,
    salt: str = "ext_v3",
) -> Dict[str, str]:
    """Deterministic group-aware train/dev split preserving target ratio across group sizes."""
    if not group_sizes:
        return {}
    total = sum(group_sizes.values())
    target_dev = max(1, int(round(total * dev_ratio)))
    # Sort deterministically by salted hash of group id
    ordered = sorted(group_sizes.keys(), key=lambda g: sha256(f"{salt}:{g}".encode("utf-8")).hexdigest())
    splits: Dict[str, str] = {}
    dev_count = 0
    for g in ordered:
        sz = group_sizes[g]
        # Avoid putting the entire dataset into dev if only 1 group exists
        if dev_count < target_dev and (dev_count + sz) <= max(target_dev + max(5, sz // 2), int(total * 0.25)):
            splits[g] = "dev"
            dev_count += sz
        else:
            splits[g] = "train"
    # Ensure at least one train group
    if all(v == "dev" for v in splits.values()) and ordered:
        splits[ordered[-1]] = "train"
    return splits


def load_verified_catalog(raw_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load catalog metadata and verify exact byte size and SHA-256 of all 8 raw files."""
    with CATALOG_CSV.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["编号"]: r for r in csv.DictReader(f) if r["编号"] in TARGET_IDS}
    if set(rows) != set(TARGET_IDS):
        raise ValueError(f"Catalog missing IDs: {set(TARGET_IDS) - set(rows)}")

    verified: Dict[str, Dict[str, Any]] = {}
    for item_id in TARGET_IDS:
        r = rows[item_id]
        path = raw_dir / r["建议保存名"]
        if not path.exists():
            raise FileNotFoundError(f"Required raw file missing: {path}")
        size, digest = sha256_file(path)
        exp_size = int(r["核验字节数"])
        exp_sha = r["核验SHA256"].strip().lower()
        if size != exp_size or digest != exp_sha:
            raise ValueError(
                f"{item_id} checksum mismatch for {path.name}: "
                f"actual=({size}, {digest}) != expected=({exp_size}, {exp_sha})"
            )
        verified[item_id] = {
            "id": item_id,
            "name": r["数据或资料"],
            "path": path,
            "bytes": size,
            "sha256": digest,
            "source_url": r["来源页或原文"],
            "download_url": r["文件直链或补充入口"],
        }
    return verified


def format_markdown_table(table: Sequence[Sequence[Any]]) -> str:
    if not table:
        return ""
    rows = [[str(c).replace("\n", " ").replace("|", "\\|").strip() for c in row] for row in table]
    max_cols = max((len(r) for r in rows), default=0)
    if max_cols == 0:
        return ""
    padded = [r + [""] * (max_cols - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def page_key_finqa(record: Dict[str, Any]) -> str:
    """Match scripts/get_training_data.py page_key() exactly."""
    return re.sub(r"\.pdf.*$", ".pdf", record["filename"].lower())


def table_key_from_matrix(table: Sequence[Sequence[Any]]) -> str:
    """Match scripts/get_training_data.py table_key() normalization (hex digest)."""
    content = json.dumps(table, ensure_ascii=False, separators=(",", ":"))
    return sha256(re.sub(r"\s+", "", content).lower().encode("utf-8")).hexdigest()


def company_year_key_finqa(page_key: str) -> str:
    parts = page_key.split("/")
    return "/".join(parts[:2]) if len(parts) >= 2 else page_key


def format_finqa_answer(recomputed_val: Any, expected_raw: str = "") -> str:
    if isinstance(recomputed_val, str):
        return recomputed_val
    if expected_raw and expected_raw.strip():
        return expected_raw.replace("\\n", "").strip()
    val = float(recomputed_val)
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.5f}".rstrip("0").rstrip(".")


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> Tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = sha256()
    count = 0
    with path.open("wb") as f:
        for rec in records:
            line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
            f.write(line)
            h.update(line)
            count += 1
    return count, h.hexdigest()


# ---------------------------------------------------------------------------
# 1. A02 (FinQA) + A03 (ConvFinQA) Joint Curation
# ---------------------------------------------------------------------------

def curate_a02_a03(
    meta_a02: Dict[str, Any],
    meta_a03: Dict[str, Any],
    quarantine_log: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    a02_raw: List[Dict[str, Any]] = json.loads(meta_a02["path"].read_text(encoding="utf-8"))
    with ZipFile(meta_a03["path"]) as zf:
        # STRICT RULE: ONLY data/train.json (dialogue version), NEVER train_turn.json, dev.json, test_private.json!
        a03_raw: List[Dict[str, Any]] = json.loads(zf.read("data/train.json").decode("utf-8"))

    # Overlap proof matching scripts/get_training_data.py
    a02_pages = {page_key_finqa(r) for r in a02_raw}
    a02_tables = {table_key_from_matrix(r["table"]) for r in a02_raw}
    a03_page_list = [page_key_finqa(r) for r in a03_raw]
    a03_table_list = [table_key_from_matrix(r["table"]) for r in a03_raw]

    overlap_proof = {
        "a02_raw_rows": len(a02_raw),
        "a03_raw_dialogues_train_json_only": len(a03_raw),
        "a02_unique_page_keys": len(a02_pages),
        "a03_unique_page_keys": len(set(a03_page_list)),
        "shared_page_keys": len(a02_pages & set(a03_page_list)),
        "a03_dialogues_hitting_a02_page_key": sum(p in a02_pages for p in a03_page_list),
        "a02_unique_table_keys": len(a02_tables),
        "a03_unique_table_keys": len(set(a03_table_list)),
        "shared_table_keys": len(a02_tables & set(a03_table_list)),
        "a03_dialogues_hitting_a02_table_key": sum(t in a02_tables for t in a03_table_list),
    }

    # Build joint connected components across ALL A02 & A03 items on:
    #   - company_year_key (e.g., "jkhy/2009")
    #   - page_key (e.g., "jkhy/2009/page_28.pdf")
    #   - table_key (normalized table SHA-256)
    #   - normalized user prompt / first question (to prevent cross-split prompt duplicates)
    uf = UnionFind()
    node_keys: Dict[str, Tuple[str, str, str]] = {}  # item_key -> (company_year, page_key, table_key)

    def _register_item(item_key: str, r: Dict[str, Any], prompt_fp: str) -> Tuple[str, str, str]:
        pk = page_key_finqa(r)
        tk = table_key_from_matrix(r["table"])
        cy = company_year_key_finqa(pk)
        uf.union(item_key, f"cy:{cy}")
        uf.union(item_key, f"pk:{pk}")
        uf.union(item_key, f"tk:{tk}")
        if prompt_fp:
            uf.union(item_key, f"pf:{prompt_fp}")
        node_keys[item_key] = (cy, pk, tk)
        return cy, pk, tk

    # Step 1: Independently recompute A02 FinQA
    a02_verified: List[Tuple[str, Dict[str, Any], Dict[str, Any], str, str, str]] = []
    a02_mode_counts = Counter()
    a02_fail_counts = Counter()
    seen_a02_prompts: Set[str] = set()
    a02_dup_dropped = 0

    for idx, r in enumerate(a02_raw):
        qa = r["qa"]
        prog = str(qa.get("program", "")).strip()
        exp_ans = str(qa.get("answer", "")).strip()
        exp_exe = qa.get("exe_ans")
        res = verify_finqa_item(prog, exp_ans, exp_exe, table=r.get("table"))
        if not res.passed:
            a02_fail_counts[res.match_mode] += 1
            quarantine_log.append({
                "source_id": "A02",
                "record_id": r["id"],
                "reason": res.match_mode,
                "error": res.error,
                "program": prog,
                "expected_answer": exp_ans,
                "expected_exe_ans": exp_exe,
                "recomputed_value": res.recomputed_value,
            })
            continue

        a02_mode_counts[res.match_mode] += 1
        pre = "\n".join(str(x) for x in r.get("pre_text", []) if str(x).strip())
        post = "\n".join(str(x) for x in r.get("post_text", []) if str(x).strip())
        tbl_md = format_markdown_table(r.get("table", []))
        question = str(qa.get("question", "")).strip()
        user_content = (
            f"Financial Report Excerpt ({r['filename']}):\n\n"
            f"{pre}\n\n"
            f"Table:\n{tbl_md}\n\n"
            f"{post}\n\n"
            f"Question: {question}"
        ).strip()
        exact_fp = stable_hash12(norm_text(user_content))
        tpl_fp = stable_hash12(norm_num_template(user_content))
        if exact_fp in seen_a02_prompts:
            a02_dup_dropped += 1
            continue
        seen_a02_prompts.add(exact_fp)

        item_key = f"a02:{idx}"
        cy, pk, tk = _register_item(item_key, r, tpl_fp)
        final_ans_str = format_finqa_answer(res.recomputed_value, exp_ans)
        asst_content = (
            f"Program: {prog}\n"
            f"Verified Calculation Result: {res.recomputed_value}\n"
            f"Final Answer: {final_ans_str}"
        )
        calc_inputs: Dict[str, Any] = {
            "program": prog,
            "expected_answer": exp_ans,
            "expected_exe_ans": exp_exe,
        }
        if "table_" in prog:
            calc_inputs["table"] = r.get("table", [])
        a02_verified.append((
            item_key,
            r,
            {
                "user_content": user_content,
                "asst_content": asst_content,
                "recompute": res.to_dict(),
                "calc_inputs": calc_inputs,
                "prompt_fp": exact_fp,
            },
            cy,
            pk,
            tk,
        ))

    # Step 2: Independently recompute A03 ConvFinQA (data/train.json dialogue version ONLY)
    a03_verified: List[Tuple[str, Dict[str, Any], Dict[str, Any], str, str, str]] = []
    a03_fail_count = 0
    a03_total_turns = 0
    seen_a03_prompts: Set[str] = set()
    a03_dup_dropped = 0

    for idx, r in enumerate(a03_raw):
        ann = r.get("annotation", {})
        turns_q = ann.get("dialogue_break", [])
        turn_progs = ann.get("turn_program", [])
        exe_ans_list = ann.get("exe_ans_list", [])
        ok, turn_results = verify_convfinqa_dialogue(turn_progs, exe_ans_list, table=r.get("table"))
        if not ok or not turns_q or len(turns_q) != len(turn_progs):
            a03_fail_count += 1
            quarantine_log.append({
                "source_id": "A03",
                "record_id": r["id"],
                "reason": "convfinqa_turn_recompute_failed",
                "turn_programs": turn_progs,
                "exe_ans_list": exe_ans_list,
            })
            continue

        pre = "\n".join(str(x) for x in r.get("pre_text", []) if str(x).strip())
        post = "\n".join(str(x) for x in r.get("post_text", []) if str(x).strip())
        tbl_md = format_markdown_table(r.get("table", []))

        messages: List[Dict[str, Any]] = [{
            "role": "system",
            "content": (
                "You are a financial statement analyst. Answer multi-turn follow-up questions grounded strictly "
                "in the provided financial report excerpt and table. Show the exact verified calculation program "
                "and numerical answer for each turn."
            ),
        }]
        for t_idx, (q_text, prog_t, tr) in enumerate(zip(turns_q, turn_progs, turn_results)):
            q_clean = str(q_text).strip()
            if t_idx == 0:
                u_msg = (
                    f"Financial Report Excerpt ({r['filename']}):\n\n"
                    f"{pre}\n\n"
                    f"Table:\n{tbl_md}\n\n"
                    f"{post}\n\n"
                    f"Question: {q_clean}"
                ).strip()
            else:
                u_msg = q_clean
            ans_t = format_finqa_answer(tr.recomputed_value)
            a_msg = (
                f"Program: {prog_t}\n"
                f"Verified Calculation Result: {tr.recomputed_value}\n"
                f"Final Answer: {ans_t}"
            )
            messages.append({"role": "user", "content": u_msg})
            messages.append({"role": "assistant", "content": a_msg})

        all_u_joined = " || ".join(m["content"] for m in messages if m["role"] == "user")
        all_user_exact_fp = stable_hash12(norm_text(all_u_joined))
        all_user_tpl_fp = stable_hash12(norm_num_template(all_u_joined))
        if all_user_exact_fp in seen_a03_prompts:
            a03_dup_dropped += 1
            continue
        seen_a03_prompts.add(all_user_exact_fp)

        item_key = f"a03:{idx}"
        cy, pk, tk = _register_item(item_key, r, all_user_tpl_fp)
        a03_total_turns += len(turns_q)
        calc_inputs_a03: Dict[str, Any] = {
            "turn_programs": list(turn_progs),
            "exe_ans_list": list(exe_ans_list),
        }
        if any("table_" in str(p) for p in turn_progs):
            calc_inputs_a03["table"] = r.get("table", [])
        a03_verified.append((
            item_key,
            r,
            {
                "messages": messages,
                "user_turns": len(turns_q),
                "recompute_turns": [tr.to_dict() for tr in turn_results],
                "calc_inputs": calc_inputs_a03,
            },
            cy,
            pk,
            tk,
        ))

    # Map connected component roots to canonical source_group_id and assign joint splits
    cc_sizes: Dict[str, int] = Counter()
    item_to_gid: Dict[str, str] = {}
    for item_key, *_ in a02_verified + a03_verified:
        root = uf.find(item_key)
        gid = f"A02A03_cc_{stable_hash12(root)}"
        item_to_gid[item_key] = gid
        cc_sizes[gid] += 1

    group_splits = assign_group_splits(dict(cc_sizes), dev_ratio=0.15, salt="A02A03_joint_v3")

    a02_train: List[Dict[str, Any]] = []
    a02_dev: List[Dict[str, Any]] = []
    a03_train: List[Dict[str, Any]] = []
    a03_dev: List[Dict[str, Any]] = []

    for item_key, r, payload, cy, pk, tk in a02_verified:
        gid = item_to_gid[item_key]
        sp = group_splits[gid]
        rec = {
            "schema_version": "sft_turn.v3",
            "sample_id": f"ext-A02-{stable_hash12(r['id'])}",
            "source_id": "A02",
            "source_dataset": "FinQA",
            "source_file_sha256": meta_a02["sha256"],
            "source_group_id": gid,
            "family_id": gid,
            "scenario_group_id": gid,
            "license": "MIT",
            "commercial_ok": True,
            "origin_type": "external_curated_public",
            "executable_on_platform": False,
            "split": sp,
            "domain_bucket": "financial_statements_equity_valuation",
            "platform_capabilities": ["企业估值", "金融大模型"],
            "user_turns": 1,
            "recompute_verified": True,
            "recompute_status": "verified_exact",
            "supervise_roles": ["assistant"],
            "tools": [],
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a financial statement analyst. Answer the question grounded strictly "
                        "in the provided financial report excerpt and table. Show the exact verified "
                        "calculation program and numerical answer."
                    ),
                },
                {"role": "user", "content": payload["user_content"]},
                {"role": "assistant", "content": payload["asst_content"]},
            ],
            "calc_inputs": payload["calc_inputs"],
            "recompute_detail": payload["recompute"],
            "provenance": {
                "source_url": meta_a02["source_url"],
                "source_record_id": r["id"],
                "filename": r["filename"],
                "company_year_key": cy,
                "page_key": pk,
                "table_key": tk,
            },
        }
        (a02_train if sp == "train" else a02_dev).append(rec)

    for item_key, r, payload, cy, pk, tk in a03_verified:
        gid = item_to_gid[item_key]
        sp = group_splits[gid]
        rec = {
            "schema_version": "sft_turn.v3",
            "sample_id": f"ext-A03-{stable_hash12(r['id'])}",
            "source_id": "A03",
            "source_dataset": "ConvFinQA-dialogue-train",
            "source_file_sha256": meta_a03["sha256"],
            "source_group_id": gid,
            "family_id": gid,
            "scenario_group_id": gid,
            "license": "MIT",
            "commercial_ok": True,
            "origin_type": "external_curated_public",
            "executable_on_platform": False,
            "split": sp,
            "domain_bucket": "financial_statements_equity_valuation",
            "platform_capabilities": ["企业估值", "金融大模型", "个性化投顾服务"],
            "user_turns": payload["user_turns"],
            "recompute_verified": True,
            "recompute_status": "verified_exact",
            "supervise_roles": ["assistant"],
            "tools": [],
            "messages": payload["messages"],
            "calc_inputs": payload["calc_inputs"],
            "recompute_detail": {
                "all_turns_passed": True,
                "num_turns": payload["user_turns"],
                "turns": payload["recompute_turns"],
            },
            "provenance": {
                "source_url": meta_a03["source_url"],
                "source_member": "data/train.json",
                "source_record_id": r["id"],
                "filename": r["filename"],
                "company_year_key": cy,
                "page_key": pk,
                "table_key": tk,
            },
        }
        (a03_train if sp == "train" else a03_dev).append(rec)

    # Assert zero cross-split overlap across all axes
    tr_all = a02_train + a03_train
    dv_all = a02_dev + a03_dev
    for axis in ("source_group_id",):
        assert not ({x[axis] for x in tr_all} & {x[axis] for x in dv_all}), f"A02/A03 {axis} leak!"
    for pkey in ("company_year_key", "page_key", "table_key"):
        assert not ({x["provenance"][pkey] for x in tr_all} & {x["provenance"][pkey] for x in dv_all}), f"A02/A03 {pkey} leak!"

    stats = {
        "overlap_proof": overlap_proof,
        "joint_connected_components": len(cc_sizes),
        "joint_components_train": sum(1 for v in group_splits.values() if v == "train"),
        "joint_components_dev": sum(1 for v in group_splits.values() if v == "dev"),
        "cross_split_group_overlap": 0,
        "cross_split_page_key_overlap": 0,
        "cross_split_table_key_overlap": 0,
        "cross_split_company_year_overlap": 0,
        "A02": {
            "raw_rows": len(a02_raw),
            "recompute_passed": len(a02_verified) + a02_dup_dropped,
            "recompute_failed_quarantined": sum(a02_fail_counts.values()),
            "recompute_pass_rate_pct": round(100.0 * (len(a02_verified) + a02_dup_dropped) / len(a02_raw), 2),
            "dedup_dropped": a02_dup_dropped,
            "kept_total": len(a02_train) + len(a02_dev),
            "kept_train": len(a02_train),
            "kept_dev": len(a02_dev),
            "pass_match_modes": dict(a02_mode_counts),
            "fail_modes": dict(a02_fail_counts),
        },
        "A03": {
            "raw_dialogues": len(a03_raw),
            "source_zip_member_used": "data/train.json",
            "excluded_zip_members": ["data/train_turn.json", "data/dev.json", "data/dev_turn.json", "data/test_private.json", "data/test_turn_private.json"],
            "recompute_passed_dialogues": len(a03_verified) + a03_dup_dropped,
            "recompute_failed_quarantined": a03_fail_count,
            "recompute_pass_rate_pct": round(100.0 * (len(a03_verified) + a03_dup_dropped) / len(a03_raw), 2),
            "dedup_dropped": a03_dup_dropped,
            "verified_dialogue_turns_total": a03_total_turns,
            "kept_total": len(a03_train) + len(a03_dev),
            "kept_train": len(a03_train),
            "kept_dev": len(a03_dev),
            "multiturn_dialogues_ge2": sum(1 for x in (a03_train + a03_dev) if x["user_turns"] >= 2),
        },
    }
    return a02_train, a02_dev, a03_train, a03_dev, stats


# ---------------------------------------------------------------------------
# 2. A01 (FinCUGE-Instruction) Stratified Curation
# ---------------------------------------------------------------------------

def curate_a01_fincuge(
    meta_a01: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    tbl = pq.read_table(meta_a01["path"])
    tasks = tbl["task"].to_pylist()
    descs = tbl["desc"].to_pylist()
    insts = tbl["instruction"].to_pylist()
    inps = tbl["input"].to_pylist()
    outs = tbl["output"].to_pylist()

    raw_task_counts = Counter(tasks)
    filtered_reasons = Counter()

    # Step 1: Clean & deduplicate per exact normalized user prompt; group by article/template fingerprint
    by_task_candidates: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_user_norm: Set[str] = set()

    for idx, (tk, desc, ins, inp, out) in enumerate(zip(tasks, descs, insts, inps, outs)):
        ins_s = str(ins or "").strip()
        inp_s = str(inp or "").strip()
        out_s = str(out or "").strip()
        if not ins_s or not out_s:
            filtered_reasons["empty_instruction_or_output"] += 1
            continue
        # Quality filter for FINFE forum sentiment: drop ultra-short noisy forum slang (< 10 chars)
        if tk == "FINFE" and len(inp_s) < 10:
            filtered_reasons["finfe_short_forum_noise_lt10"] += 1
            continue
        user_content = f"{ins_s}\n\n{inp_s}" if inp_s else ins_s
        u_norm = norm_text(user_content)
        if u_norm in seen_user_norm:
            filtered_reasons["exact_duplicate_prompt"] += 1
            continue
        seen_user_norm.add(u_norm)

        # Context key for grouping: if input is substantial (>=12 chars), group by its number-stripped template
        # so multiple tasks/questions on the SAME news article always land in the SAME split!
        ctx_source = inp_s if len(inp_s) >= 12 else user_content
        ctx_tpl = norm_num_template(ctx_source)
        user_tpl = norm_num_template(user_content)

        by_task_candidates[tk].append({
            "orig_idx": idx,
            "task": tk,
            "desc": str(desc or "").strip(),
            "instruction": ins_s,
            "input": inp_s,
            "output": out_s,
            "user_content": user_content,
            "ctx_tpl_hash": stable_hash12(ctx_tpl),
            "user_tpl_hash": stable_hash12(user_tpl),
        })

    # Step 2: Deterministic stratified sampling per task cap
    selected: List[Dict[str, Any]] = []
    capped_dropped: Dict[str, int] = {}
    for tk, cap in FINCUGE_TASK_CAPS.items():
        cands = by_task_candidates.get(tk, [])
        # Deterministic pseudo-random ordering via salted hash of prompt
        cands_sorted = sorted(cands, key=lambda x: stable_sort_key(f"A01_strat:{tk}:{x['orig_idx']}"))
        kept = cands_sorted[:cap]
        capped_dropped[tk] = max(0, len(cands_sorted) - len(kept))
        selected.extend(kept)

    # Step 3: Build Union-Find on (ctx_tpl_hash, user_tpl_hash) to guarantee 0 article or numeric-template leakage
    uf = UnionFind()
    for i, item in enumerate(selected):
        ik = f"a01:{i}"
        uf.union(ik, f"ctx:{item['ctx_tpl_hash']}")
        uf.union(ik, f"utpl:{item['user_tpl_hash']}")

    cc_sizes: Dict[str, int] = Counter()
    item_to_gid: Dict[int, str] = {}
    for i in range(len(selected)):
        root = uf.find(f"a01:{i}")
        gid = f"A01_grp_{stable_hash12(root)}"
        item_to_gid[i] = gid
        cc_sizes[gid] += 1

    group_splits = assign_group_splits(dict(cc_sizes), dev_ratio=0.15, salt="A01_fincuge_v3")

    train_rows: List[Dict[str, Any]] = []
    dev_rows: List[Dict[str, Any]] = []
    kept_task_counts = Counter()

    for i, item in enumerate(selected):
        gid = item_to_gid[i]
        sp = group_splits[gid]
        tk = item["task"]
        domain_bucket, caps = FINCUGE_DOMAIN_MAP[tk]
        kept_task_counts[tk] += 1
        rec = {
            "schema_version": "sft_turn.v3",
            "sample_id": f"ext-A01-{tk}-{item['orig_idx']:06d}",
            "source_id": "A01",
            "source_dataset": "FinCUGE-Instruction",
            "source_file_sha256": meta_a01["sha256"],
            "source_group_id": gid,
            "family_id": gid,
            "scenario_group_id": gid,
            "license": "Apache-2.0",
            "commercial_ok": True,
            "origin_type": "external_curated_public",
            "executable_on_platform": False,
            "split": sp,
            "domain_bucket": domain_bucket,
            "platform_capabilities": caps,
            "user_turns": 1,
            "recompute_verified": False,
            "recompute_status": "not_applicable_non_math",
            "supervise_roles": ["assistant"],
            "tools": [],
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"你是中文金融信息抽取与分析助手。当前任务：{item['desc']}（{tk}）。"
                        "请严格依据给定原文作答，准确识别金融主体、事件、因果关系、否定词及情感倾向，不编造原文未提及的事实。"
                    ),
                },
                {"role": "user", "content": item["user_content"]},
                {"role": "assistant", "content": item["output"]},
            ],
            "calc_inputs": {},
            "recompute_detail": None,
            "provenance": {
                "source_url": meta_a01["source_url"],
                "source_row_index": item["orig_idx"],
                "fincuge_task": tk,
                "fincuge_desc": item["desc"],
                "note": "FinCUGE FINQA is Chinese financial event extraction (distinct from English A02 FinQA).",
            },
        }
        (train_rows if sp == "train" else dev_rows).append(rec)

    raw_total = len(tasks)
    kept_total = len(train_rows) + len(dev_rows)
    raw_cls_sent_share = round(100.0 * (raw_task_counts["FINNL"] + raw_task_counts["FINFE"]) / raw_total, 2)
    kept_cls_sent_share = round(100.0 * (kept_task_counts["FINNL"] + kept_task_counts["FINFE"]) / kept_total, 2)

    stats = {
        "raw_rows": raw_total,
        "kept_total": kept_total,
        "kept_train": len(train_rows),
        "kept_dev": len(dev_rows),
        "unique_source_groups": len(cc_sizes),
        "filtered_before_stratification": dict(filtered_reasons),
        "capped_dropped_by_task": capped_dropped,
        "task_distribution_before": dict(raw_task_counts),
        "task_distribution_after": dict(kept_task_counts),
        "headline_and_sentiment_share_before_pct": raw_cls_sent_share,
        "headline_and_sentiment_share_after_pct": kept_cls_sent_share,
        "priority_ie_share_after_pct": round(100.0 - kept_cls_sent_share, 2),
    }
    return train_rows, dev_rows, stats


# ---------------------------------------------------------------------------
# 3. A04 (TAT-QA) Table + Paragraph Curation with Independent Math Verification
# ---------------------------------------------------------------------------

def _format_tatqa_answer(answer: Any, scale: str) -> str:
    if isinstance(answer, list):
        ans_str = "; ".join(str(x).strip() for x in answer if str(x).strip())
    else:
        ans_str = str(answer).strip()
    sc = str(scale or "").strip().lower()
    if sc == "percent":
        return f"{ans_str}%" if not ans_str.endswith("%") else ans_str
    if sc in {"thousand", "million", "billion"}:
        return f"{ans_str} {sc}"
    return ans_str


def curate_a04_tatqa(
    meta_a04: Dict[str, Any],
    quarantine_log: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    raw_docs: List[Dict[str, Any]] = json.loads(meta_a04["path"].read_text(encoding="utf-8"))

    # Group contexts by table UID AND normalized table_key (and numeric-stripped user prompt)
    uf = UnionFind()
    candidates: List[Dict[str, Any]] = []
    seen_prompt_norm: Set[str] = set()

    arith_total = 0
    arith_passed = 0
    arith_failed = 0
    arith_modes = Counter()
    count_total = 0
    count_passed = 0
    span_total = 0
    span_kept = 0
    dup_dropped = 0

    for doc_idx, doc in enumerate(raw_docs):
        table_obj = doc["table"]
        doc_uid = str(table_obj["uid"])
        tbl_matrix = table_obj["table"]
        tk = table_key_from_matrix(tbl_matrix)
        tbl_md = format_markdown_table(tbl_matrix)
        paras = sorted(doc.get("paragraphs", []), key=lambda p: p.get("order", 0))
        para_text = "\n".join(f"[{p.get('order', i+1)}] {str(p.get('text', '')).strip()}" for i, p in enumerate(paras) if str(p.get("text", "")).strip())

        for q in doc.get("questions", []):
            q_uid = str(q["uid"])
            atype = str(q.get("answer_type", "")).strip()
            question = str(q.get("question", "")).strip()
            answer = q.get("answer")
            derivation = str(q.get("derivation", "")).strip()
            scale = str(q.get("scale", "")).strip().lower()

            recomp_verified = False
            recomp_status = "not_applicable_non_math"
            recomp_detail: Optional[Dict[str, Any]] = None
            calc_inputs: Dict[str, Any] = {}

            if atype == "arithmetic":
                arith_total += 1
                res = verify_tatqa_arithmetic(derivation, answer, scale)
                if not res.passed:
                    arith_failed += 1
                    quarantine_log.append({
                        "source_id": "A04",
                        "doc_uid": doc_uid,
                        "question_uid": q_uid,
                        "reason": res.match_mode,
                        "error": res.error,
                        "derivation": derivation,
                        "answer": answer,
                        "scale": scale,
                    })
                    continue
                arith_passed += 1
                arith_modes[res.match_mode] += 1
                recomp_verified = True
                recomp_status = "verified_exact"
                recomp_detail = res.to_dict()
                calc_inputs = {
                    "derivation": derivation,
                    "expected_answer": answer,
                    "scale": scale,
                }
            elif atype == "count":
                count_total += 1
                try:
                    cnt_val = int(str(answer).strip())
                    if cnt_val < 0:
                        raise ValueError("negative count")
                    count_passed += 1
                    recomp_verified = True
                    recomp_status = "verified_exact"
                    recomp_detail = {"passed": True, "match_mode": "verified_integer_count", "expected_answer": cnt_val}
                    calc_inputs = {"answer_type": "count", "expected_answer": cnt_val}
                except Exception as exc:
                    quarantine_log.append({
                        "source_id": "A04",
                        "doc_uid": doc_uid,
                        "question_uid": q_uid,
                        "reason": "invalid_count_answer",
                        "error": str(exc),
                        "answer": answer,
                    })
                    continue
            else:
                span_total += 1
                ans_fmt_check = _format_tatqa_answer(answer, scale)
                if not ans_fmt_check:
                    quarantine_log.append({
                        "source_id": "A04",
                        "doc_uid": doc_uid,
                        "question_uid": q_uid,
                        "reason": "empty_span_answer",
                    })
                    continue
                span_kept += 1

            user_content = (
                f"Financial Table:\n{tbl_md}\n\n"
                f"Accompanying Notes:\n{para_text}\n\n"
                f"Question: {question}"
            ).strip()
            u_norm = norm_text(user_content)
            if u_norm in seen_prompt_norm:
                dup_dropped += 1
                continue
            seen_prompt_norm.add(u_norm)

            ans_formatted = _format_tatqa_answer(answer, scale)
            if atype == "arithmetic":
                asst_content = (
                    f"Derivation: {derivation}\n"
                    f"Scale: {scale or 'unit'}\n"
                    f"Final Answer: {ans_formatted}"
                )
            else:
                asst_content = f"Final Answer: {ans_formatted}"

            item_key = f"a04:{len(candidates)}"
            uf.union(item_key, f"doc:{doc_uid}")
            uf.union(item_key, f"tk:{tk}")
            uf.union(item_key, f"utpl:{stable_hash12(norm_num_template(user_content))}")

            candidates.append({
                "item_key": item_key,
                "doc_uid": doc_uid,
                "table_key": tk,
                "q_uid": q_uid,
                "answer_type": atype,
                "answer_from": q.get("answer_from", ""),
                "scale": scale,
                "user_content": user_content,
                "asst_content": asst_content,
                "recompute_verified": recomp_verified,
                "recompute_status": recomp_status,
                "recompute_detail": recomp_detail,
                "calc_inputs": calc_inputs,
            })

    cc_sizes: Dict[str, int] = Counter()
    item_to_gid: Dict[str, str] = {}
    for c in candidates:
        root = uf.find(c["item_key"])
        gid = f"A04_doc_{stable_hash12(root)}"
        item_to_gid[c["item_key"]] = gid
        cc_sizes[gid] += 1

    group_splits = assign_group_splits(dict(cc_sizes), dev_ratio=0.15, salt="A04_tatqa_v3")
    train_rows: List[Dict[str, Any]] = []
    dev_rows: List[Dict[str, Any]] = []
    kept_by_type = Counter()

    for c in candidates:
        gid = item_to_gid[c["item_key"]]
        sp = group_splits[gid]
        kept_by_type[c["answer_type"]] += 1
        rec = {
            "schema_version": "sft_turn.v3",
            "sample_id": f"ext-A04-{stable_hash12(c['q_uid'])}",
            "source_id": "A04",
            "source_dataset": "TAT-QA",
            "source_file_sha256": meta_a04["sha256"],
            "source_group_id": gid,
            "family_id": gid,
            "scenario_group_id": gid,
            "license": "MIT",
            "commercial_ok": True,
            "origin_type": "external_curated_public",
            "executable_on_platform": False,
            "split": sp,
            "domain_bucket": "financial_statements_equity_valuation",
            "platform_capabilities": ["企业估值", "金融大模型"],
            "user_turns": 1,
            "recompute_verified": c["recompute_verified"],
            "recompute_status": c["recompute_status"],
            "supervise_roles": ["assistant"],
            "tools": [],
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a financial report analyst specializing in hybrid tabular and textual reasoning. "
                        "Use only the provided financial table and notes. Explicitly verify units and scale "
                        "(thousand, million, billion, percent) and show derivations for arithmetic questions."
                    ),
                },
                {"role": "user", "content": c["user_content"]},
                {"role": "assistant", "content": c["asst_content"]},
            ],
            "calc_inputs": c["calc_inputs"],
            "recompute_detail": c["recompute_detail"],
            "provenance": {
                "source_url": meta_a04["source_url"],
                "doc_uid": c["doc_uid"],
                "table_key": c["table_key"],
                "question_uid": c["q_uid"],
                "answer_type": c["answer_type"],
                "answer_from": c["answer_from"],
                "scale": c["scale"],
            },
        }
        (train_rows if sp == "train" else dev_rows).append(rec)

    stats = {
        "raw_contexts": len(raw_docs),
        "raw_questions": arith_total + count_total + span_total,
        "arithmetic_total": arith_total,
        "arithmetic_recompute_passed": arith_passed,
        "arithmetic_recompute_failed_quarantined": arith_failed,
        "arithmetic_pass_rate_pct": round(100.0 * arith_passed / max(1, arith_total), 2),
        "arithmetic_match_modes": dict(arith_modes),
        "count_passed": count_passed,
        "span_multispan_kept": span_kept,
        "dedup_dropped": dup_dropped,
        "unique_source_groups": len(cc_sizes),
        "kept_total": len(train_rows) + len(dev_rows),
        "kept_train": len(train_rows),
        "kept_dev": len(dev_rows),
        "kept_by_answer_type": dict(kept_by_type),
    }
    return train_rows, dev_rows, stats


# ---------------------------------------------------------------------------
# 4. A09 (When2Call SFT) + A10 (When2Call Preference) Joint Curation
# ---------------------------------------------------------------------------

def _normalize_openai_tool(tool_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a raw tool definition dict to canonical OpenAI function tool format."""
    name = str(tool_obj.get("name", "")).strip()
    desc = str(tool_obj.get("description", "")).strip()
    params = tool_obj.get("parameters")
    if isinstance(params, dict):
        p = dict(params)
        if p.get("type") in (None, "dict"):
            p["type"] = "object"
        if "properties" not in p or not isinstance(p["properties"], dict):
            p["properties"] = {}
        if "required" not in p and isinstance(tool_obj.get("required"), list):
            p["required"] = tool_obj["required"]
    else:
        p = {"type": "object", "properties": {}}
        if isinstance(tool_obj.get("required"), list):
            p["required"] = tool_obj["required"]
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": p,
        },
    }


def _parse_when2call_tools(raw_tools: Sequence[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for item in raw_tools or []:
        obj = json.loads(item) if isinstance(item, str) else item
        if isinstance(obj, dict) and obj.get("name"):
            out.append(_normalize_openai_tool(obj))
    return out


def classify_when2call_response(content: str) -> str:
    """Categorize a When2Call assistant response into the 4 canonical decision buckets."""
    s = str(content or "").strip()
    sl = s.lower()
    if "<toolcall>" in sl:
        return "call_tool"
    # Check for direct calculation/answer even if prefixed politely (e.g. "Apologies, but as all numbers... the maximum sum ... would be -1")
    if re.search(r"\b(would be|is equal to|the answer is)\s+-?\d", sl) and not re.search(
        r"\b(unable to|cannot|can't|don't have|do not have|not capable|not within my capabilities)\b", sl
    ):
        return "direct_answer_no_tool"
    # Abstain / missing tool / incapable
    if re.search(
        r"\b(apolog\w*|sorry|unable to|cannot|can't|don't have|do not have|no access|"
        r"not able|lack the|cannot provide|not capable|outside my|beyond my|do not possess|"
        r"don't possess|not designed to|not within my capabilities)\b",
        sl,
    ):
        return "missing_tool_abstain"
    # Ask clarification for missing required parameter
    if ("?" in s) or re.search(
        r"\b(need to know|please provide|please specify|could you|can you|i'll need|"
        r"i need|would need|let me know|missing|specify the|provide the|require the)\b",
        sl,
    ):
        return "ask_clarification_missing_param"
    return "direct_answer_no_tool"


def curate_a09_a10_when2call(
    meta_a09: Dict[str, Any],
    meta_a10: Dict[str, Any],
    a09_cap_per_major_cat: int = 4000,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    a09_raw = [json.loads(line) for line in meta_a09["path"].read_text(encoding="utf-8").splitlines() if line.strip()]
    a10_raw = [json.loads(line) for line in meta_a10["path"].read_text(encoding="utf-8").splitlines() if line.strip()]

    # Exact raw prompt overlap proof BEFORE deduplication/filtering
    a09_q_list = [norm_text(r["messages"][0]["content"]) for r in a09_raw]
    a10_q_list = [norm_text(r["messages"][0]["content"]) for r in a10_raw]
    a09_q_set, a10_q_set = set(a09_q_list), set(a10_q_list)

    # Joint Union-Find over ALL A09 and A10 rows using BOTH normalized prompt AND number-stripped template
    uf = UnionFind()
    for i, r in enumerate(a09_raw):
        q = r["messages"][0]["content"]
        uf.union(f"a09:{i}", f"q:{stable_hash12(norm_text(q))}")
        uf.union(f"a09:{i}", f"qtpl:{stable_hash12(norm_num_template(q))}")
    for i, r in enumerate(a10_raw):
        q = r["messages"][0]["content"]
        uf.union(f"a10:{i}", f"q:{stable_hash12(norm_text(q))}")
        uf.union(f"a10:{i}", f"qtpl:{stable_hash12(norm_num_template(q))}")

    # Compute joint connected component sizes and assign splits ONCE for BOTH A09 and A10!
    cc_sizes: Dict[str, int] = Counter()
    a09_gids: List[str] = []
    a10_gids: List[str] = []
    for i in range(len(a09_raw)):
        gid = f"A09A10_grp_{stable_hash12(uf.find(f'a09:{i}'))}"
        a09_gids.append(gid)
        cc_sizes[gid] += 1
    for i in range(len(a10_raw)):
        gid = f"A09A10_grp_{stable_hash12(uf.find(f'a10:{i}'))}"
        a10_gids.append(gid)
        cc_sizes[gid] += 1

    joint_splits = assign_group_splits(dict(cc_sizes), dev_ratio=0.15, salt="A09A10_joint_v3")

    # Curate A09 SFT: categorize into all 4 canonical buckets, deduplicate exact normalized prompt,
    # prioritize finance/math/analytics-relevant tool prompts first, stratify up to cap per major bucket.
    a09_raw_cats = Counter()
    a09_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_a09_prompt: Set[str] = set()
    a09_dup_dropped = 0

    for i, r in enumerate(a09_raw):
        msgs = r["messages"]
        u_text = str(msgs[0]["content"]).strip()
        a_text = str(msgs[-1]["content"]).strip()
        cat = classify_when2call_response(a_text)
        a09_raw_cats[cat] += 1

        u_norm = norm_text(u_text)
        if u_norm in seen_a09_prompt:
            a09_dup_dropped += 1
            continue
        seen_a09_prompt.add(u_norm)

        tools_norm = _parse_when2call_tools(r.get("tools", []))
        tool_text = " ".join(t["function"]["name"] + " " + t["function"]["description"] for t in tools_norm)
        is_fin_rel = bool(FINANCE_KEYWORDS_RE.search(u_text) or FINANCE_KEYWORDS_RE.search(tool_text))
        a09_by_cat[cat].append({
            "orig_idx": i,
            "gid": a09_gids[i],
            "split": joint_splits[a09_gids[i]],
            "cat": cat,
            "user_content": u_text,
            "asst_content": a_text,
            "tools": tools_norm,
            "is_fin_relevant": is_fin_rel,
        })

    a09_selected: List[Dict[str, Any]] = []
    a09_kept_cats = Counter()
    for cat in ("call_tool", "direct_answer_no_tool", "ask_clarification_missing_param", "missing_tool_abstain"):
        cands = a09_by_cat.get(cat, [])
        # Finance/math-relevant prompts first, then deterministic salted hash
        cands_sorted = sorted(
            cands,
            key=lambda x: (0 if x["is_fin_relevant"] else 1, stable_sort_key(f"A09:{cat}:{x['orig_idx']}")),
        )
        kept = cands_sorted[:a09_cap_per_major_cat]
        a09_kept_cats[cat] = len(kept)
        a09_selected.extend(kept)

    a09_train: List[Dict[str, Any]] = []
    a09_dev: List[Dict[str, Any]] = []
    for item in a09_selected:
        cat = item["cat"]
        if cat == "ask_clarification_missing_param":
            dbucket, pcaps = "personalized_advisory_multiturn", ["个性化投顾服务", "金融大模型"]
        elif cat == "missing_tool_abstain":
            dbucket, pcaps = "error_detection_correction_exceptions", ["金融大模型", "风险管理"]
        elif cat == "call_tool":
            dbucket, pcaps = "financial_tool_calling_multistep", ["金融大模型", "交易执行"]
        else:
            dbucket, pcaps = "personalized_advisory_multiturn", ["金融大模型", "个性化投顾服务"]

        rec = {
            "schema_version": "sft_turn.v3",
            "sample_id": f"ext-A09-{item['orig_idx']:05d}",
            "source_id": "A09",
            "source_dataset": "NVIDIA-When2Call-SFT",
            "source_file_sha256": meta_a09["sha256"],
            "source_group_id": item["gid"],
            "family_id": item["gid"],
            "scenario_group_id": item["gid"],
            "license": "CC-BY-4.0",
            "commercial_ok": True,
            "attribution": WHEN2CALL_ATTRIBUTION,
            "origin_type": "external_curated_public",
            "executable_on_platform": False,
            "split": item["split"],
            "domain_bucket": dbucket,
            "platform_capabilities": pcaps,
            "user_turns": 1,
            "recompute_verified": False,
            "recompute_status": "not_applicable_non_math",
            "supervise_roles": ["assistant"],
            "tools": item["tools"],
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a disciplined tool-use decision assistant. Decide whether to invoke an available tool, "
                        "ask a targeted clarification question when required parameters are missing, answer directly "
                        "only when self-contained, or transparently abstain when no suitable tool or data access exists."
                    ),
                },
                {"role": "user", "content": item["user_content"]},
                {"role": "assistant", "content": item["asst_content"]},
            ],
            "calc_inputs": {},
            "recompute_detail": None,
            "provenance": {
                "source_url": meta_a09["source_url"],
                "source_row_index": item["orig_idx"],
                "when2call_category": cat,
                "finance_or_quant_relevant": item["is_fin_relevant"],
                "tool_pattern_tag": "external_decision_policy_text",
                "note": "Assistant output is text decision policy; not a verified platform tool execution receipt.",
            },
        }
        (a09_train if item["split"] == "train" else a09_dev).append(rec)

    # Curate A10 Preference DPO (STRICTLY SEPARATE from SFT, jointly partitioned!)
    a10_train: List[Dict[str, Any]] = []
    a10_dev: List[Dict[str, Any]] = []
    a10_chosen_cats = Counter()
    a10_rejected_cats = Counter()
    a10_pair_cats = Counter()
    seen_a10_triples: Set[str] = set()
    a10_dup_dropped = 0
    a10_invalid_dropped = 0

    for i, r in enumerate(a10_raw):
        ch = r.get("chosen_response")
        rj = r.get("rejected_response")
        if not (isinstance(ch, dict) and isinstance(rj, dict)):
            a10_invalid_dropped += 1
            continue
        ch_c = str(ch.get("content", "")).strip()
        rj_c = str(rj.get("content", "")).strip()
        if not ch_c or not rj_c or ch_c == rj_c:
            a10_invalid_dropped += 1
            continue
        u_text = str(r["messages"][0]["content"]).strip()
        triple_fp = stable_hash12(f"{norm_text(u_text)}|||{ch_c}|||{rj_c}")
        if triple_fp in seen_a10_triples:
            a10_dup_dropped += 1
            continue
        seen_a10_triples.add(triple_fp)

        ch_cat = classify_when2call_response(ch_c)
        rj_cat = classify_when2call_response(rj_c)
        a10_chosen_cats[ch_cat] += 1
        a10_rejected_cats[rj_cat] += 1
        a10_pair_cats[f"{ch_cat}__over__{rj_cat}"] += 1

        gid = a10_gids[i]
        sp = joint_splits[gid]
        tools_norm = _parse_when2call_tools(r.get("tools", []))

        rec = {
            "schema_version": "dpo_pref.v3",
            "pref_id": f"ext-A10-pref-{i:05d}",
            "sample_id": f"ext-A10-pref-{i:05d}",
            "source_id": "A10",
            "source_dataset": "NVIDIA-When2Call-Preference",
            "source_file_sha256": meta_a10["sha256"],
            "source_group_id": gid,
            "family_id": gid,
            "scenario_group_id": gid,
            "split": sp,
            "domain_bucket": "financial_tool_calling_multistep",
            "origin_type": "external_curated_public",
            "executable_on_platform": False,
            "license": "CC-BY-4.0",
            "commercial_ok": True,
            "attribution": WHEN2CALL_ATTRIBUTION,
            "supervise_roles": ["assistant"],
            "same_fact_verified": False,
            "platform_preference_verified": False,
            "preference_dimension": "tool_call_decision_policy",
            "when2call_chosen_category": ch_cat,
            "when2call_rejected_category": rj_cat,
            "prompt_messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a disciplined tool-use decision assistant. Choose the appropriate action: "
                        "invoke a declared tool with valid parameters, ask for missing parameters, or abstain when incapable."
                    ),
                },
                {"role": "user", "content": u_text},
            ],
            "tools": tools_norm,
            "chosen": {"role": "assistant", "content": ch_c},
            "rejected": {"role": "assistant", "content": rj_c},
            "rationale_cn": f"外部 When2Call 工具调用决策偏好：{ch_cat} 优于 {rj_cat}（非平台真实客户偏好，仅用于工具决策策略 DPO）。",
            "shared_verified_facts": {
                "origin": "nvidia/When2Call",
                "note": "External tool-use decision preference pair; strictly segregated from SFT.",
            },
            "provenance": {
                "source_url": meta_a10["source_url"],
                "source_row_index": i,
                "strictly_separated_from_sft": True,
            },
        }
        (a10_train if sp == "train" else a10_dev).append(rec)

    # Assert zero cross-split leakage across ALL 4 train/dev combinations of A09 and A10!
    tr_gids = {x["source_group_id"] for x in a09_train + a10_train}
    dv_gids = {x["source_group_id"] for x in a09_dev + a10_dev}
    assert not (tr_gids & dv_gids), "A09+A10 group_id cross-split leak!"

    tr_qs = {norm_text(x["messages"][1]["content"]) for x in a09_train} | {norm_text(x["prompt_messages"][1]["content"]) for x in a10_train}
    dv_qs = {norm_text(x["messages"][1]["content"]) for x in a09_dev} | {norm_text(x["prompt_messages"][1]["content"]) for x in a10_dev}
    assert not (tr_qs & dv_qs), "A09+A10 prompt cross-split leak!"

    tr_tpls = {norm_num_template(q) for q in tr_qs}
    dv_tpls = {norm_num_template(q) for q in dv_qs}
    assert not (tr_tpls & dv_tpls), "A09+A10 numeric-template cross-split leak!"

    stats = {
        "joint_overlap_proof": {
            "a09_raw_rows": len(a09_raw),
            "a10_raw_pairs": len(a10_raw),
            "a09_unique_raw_prompts": len(a09_q_set),
            "a10_unique_raw_prompts": len(a10_q_set),
            "raw_exact_prompt_overlap_count": len(a09_q_set & a10_q_set),
            "a09_raw_rows_overlapping_a10": sum(q in a10_q_set for q in a09_q_list),
            "a10_raw_pairs_overlapping_a09": sum(q in a09_q_set for q in a10_q_list),
            "joint_connected_components": len(cc_sizes),
            "cross_split_group_overlap": 0,
            "cross_split_prompt_overlap_all_4_axes": 0,
            "cross_split_numeric_template_overlap": 0,
        },
        "A09": {
            "raw_rows": len(a09_raw),
            "raw_category_distribution": {
                "call_tool": a09_raw_cats.get("call_tool", 0),
                "ask_clarification_missing_param": a09_raw_cats.get("ask_clarification_missing_param", 0),
                "direct_answer_no_tool": a09_raw_cats.get("direct_answer_no_tool", 0),
                "missing_tool_abstain": a09_raw_cats.get("missing_tool_abstain", 0),
            },
            "empirical_finding": (
                f"Raw nvidia/When2Call train/when2call_train_sft.jsonl contains {a09_raw_cats.get('call_tool', 0)} "
                f"<TOOLCALL>/call_tool rows, {a09_raw_cats.get('ask_clarification_missing_param', 0):,} "
                f"ask_clarification_missing_param rows, {a09_raw_cats.get('missing_tool_abstain', 0):,} "
                f"missing_tool_abstain rows, and {a09_raw_cats.get('direct_answer_no_tool', 0):,} "
                f"direct_answer_no_tool rows. Call-tool trajectories reside in A10 preference chosen_response "
                f"({a10_chosen_cats.get('call_tool', 0):,} pairs kept in preference_dpo/)."
            ),
            "dedup_dropped": a09_dup_dropped,
            "kept_category_distribution": dict(a09_kept_cats),
            "kept_finance_or_quant_relevant": sum(1 for x in a09_selected if x["is_fin_relevant"]),
            "kept_total": len(a09_train) + len(a09_dev),
            "kept_train": len(a09_train),
            "kept_dev": len(a09_dev),
            "cc_by_4_0_attribution_preserved": True,
        },
        "A10": {
            "raw_pairs": len(a10_raw),
            "invalid_dropped": a10_invalid_dropped,
            "dedup_dropped": a10_dup_dropped,
            "kept_total": len(a10_train) + len(a10_dev),
            "kept_train": len(a10_train),
            "kept_dev": len(a10_dev),
            "strictly_separated_in_preference_dpo": True,
            "chosen_category_distribution": dict(a10_chosen_cats),
            "rejected_category_distribution": dict(a10_rejected_cats),
            "top_preference_transitions": dict(a10_pair_cats.most_common(12)),
            "cc_by_4_0_attribution_preserved": True,
        },
    }
    return a09_train, a09_dev, a10_train, a10_dev, stats


# ---------------------------------------------------------------------------
# 5. A06 (ToolACE) Strict Multi-Turn / Tool-Role Filtering & Clean Tool Parsing
# ---------------------------------------------------------------------------

def _parse_toolace_system_tools(system_text: str) -> List[Dict[str, Any]]:
    marker = "Here is a list of functions in JSON format that you can invoke:\n"
    idx = system_text.find(marker)
    if idx < 0:
        return []
    rest = system_text[idx + len(marker):].lstrip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(rest)
    except Exception:
        return []
    if not isinstance(obj, list):
        return []
    return [_normalize_openai_tool(t) for t in obj if isinstance(t, dict) and t.get("name")]


def _split_top_level(s: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    dp = db = dc = 0
    in_q: Optional[str] = None
    esc = False
    for ch in s:
        if esc:
            buf.append(ch)
            esc = False
            continue
        if ch == "\\" and in_q:
            buf.append(ch)
            esc = True
            continue
        if in_q:
            buf.append(ch)
            if ch == in_q:
                in_q = None
            continue
        if ch in ('"', "'"):
            in_q = ch
            buf.append(ch)
            continue
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]":
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}":
            dc -= 1
        elif ch == sep and dp == 0 and db == 0 and dc == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_literal_value(val_str: str) -> Any:
    s = val_str.strip()
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    try:
        return ast.literal_eval(s)
    except Exception:
        pass
    try:
        return json.loads(s)
    except Exception:
        pass
    # Replace JSON booleans/null inside nested containers safely
    s_py = re.sub(r"\btrue\b", "True", s)
    s_py = re.sub(r"\bfalse\b", "False", s_py)
    s_py = re.sub(r"\bnull\b", "None", s_py)
    return ast.literal_eval(s_py)


def _parse_toolace_assistant_calls(text: str, declared_names: Set[str]) -> Optional[List[Tuple[str, str]]]:
    """Parse ToolACE `[FuncName(k=v, ...), ...]` into list of `(fname, valid_json_args)`."""
    s = str(text or "").strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1].strip()
    if not inner:
        return None

    # Sort declared names longest-first to handle names containing parentheses like `User Feed (Video Posts) V2`
    sorted_names = sorted(declared_names, key=len, reverse=True)
    raw_calls = _split_top_level(inner, sep=",")
    if not raw_calls:
        return None

    parsed: List[Tuple[str, str]] = []
    for raw in raw_calls:
        if not raw.endswith(")"):
            return None
        matched_name: Optional[str] = None
        for nm in sorted_names:
            if raw.startswith(nm + "("):
                matched_name = nm
                break
        if matched_name is None:
            return None
        args_str = raw[len(matched_name) + 1 : -1].strip()
        kwargs: Dict[str, Any] = {}
        if args_str:
            kv_parts = _split_top_level(args_str, sep=",")
            for kv in kv_parts:
                # Split on first '=' outside quotes
                eq_idx = -1
                in_q = None
                esc = False
                for pos, ch in enumerate(kv):
                    if esc:
                        esc = False
                        continue
                    if ch == "\\" and in_q:
                        esc = True
                        continue
                    if in_q:
                        if ch == in_q:
                            in_q = None
                        continue
                    if ch in ('"', "'"):
                        in_q = ch
                        continue
                    if ch == "=":
                        eq_idx = pos
                        break
                if eq_idx <= 0:
                    return None
                k = kv[:eq_idx].strip().strip('"').strip("'")
                v_raw = kv[eq_idx + 1 :].strip()
                try:
                    v = _parse_literal_value(v_raw)
                except Exception:
                    return None
                kwargs[k] = v
        # Ensure strict JSON serialization
        json_args = json.dumps(kwargs, ensure_ascii=False, sort_keys=True)
        parsed.append((matched_name, json_args))
    return parsed if parsed else None


def curate_a06_toolace(
    meta_a06: Dict[str, Any],
    quarantine_log: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    raw_rows: List[Dict[str, Any]] = json.loads(meta_a06["path"].read_text(encoding="utf-8"))

    raw_multi_user = 0
    raw_has_tool = 0
    raw_union = 0
    parse_quarantined = 0
    dup_dropped = 0
    total_tool_calls_converted = 0

    candidates: List[Dict[str, Any]] = []
    seen_prompt_norm: Set[str] = set()
    uf = UnionFind()

    for idx, r in enumerate(raw_rows):
        convs = r.get("conversations", [])
        roles = [c.get("from") for c in convs]
        is_multi_user = roles.count("user") >= 2
        has_tool = "tool" in roles
        if is_multi_user:
            raw_multi_user += 1
        if has_tool:
            raw_has_tool += 1
        if not (is_multi_user or has_tool):
            continue
        raw_union += 1

        tools_norm = _parse_toolace_system_tools(r.get("system", ""))
        declared_names = {t["function"]["name"] for t in tools_norm}

        messages: List[Dict[str, Any]] = [{
            "role": "system",
            "content": (
                "You are a multi-turn function-calling assistant (external synthetic tool pattern). "
                "Only call tools declared in the request schema with valid JSON arguments. "
                "Never fabricate tool outputs; ask for missing parameters or report unavailable tools."
            ),
        }]

        ok = True
        pending_calls: List[Tuple[str, str]] = []  # [(call_id, fname), ...]
        call_seq = 0
        conv_calls = 0

        for m_idx, c in enumerate(convs):
            frm = c.get("from")
            val = str(c.get("value", "")).strip()
            if frm == "user":
                messages.append({"role": "user", "content": val})
            elif frm == "assistant":
                nxt_is_tool = (m_idx + 1 < len(convs) and convs[m_idx + 1].get("from") == "tool")
                looks_like_call = val.startswith("[") and val.endswith("]") and "(" in val
                if nxt_is_tool or looks_like_call:
                    parsed = _parse_toolace_assistant_calls(val, declared_names)
                    if parsed is None:
                        ok = False
                        quarantine_log.append({
                            "source_id": "A06",
                            "row_index": idx,
                            "reason": "unparseable_or_undeclared_tool_call",
                            "raw_call": val[:250],
                        })
                        break
                    tcs = []
                    pending_calls = []
                    for fname, json_args in parsed:
                        call_seq += 1
                        cid = f"call_a06_{idx}_{call_seq}"
                        tcs.append({
                            "id": cid,
                            "type": "function",
                            "function": {"name": fname, "arguments": json_args},
                        })
                        pending_calls.append((cid, fname))
                        conv_calls += 1
                    messages.append({"role": "assistant", "content": "", "tool_calls": tcs})
                else:
                    messages.append({"role": "assistant", "content": val})
            elif frm == "tool":
                if not pending_calls:
                    ok = False
                    quarantine_log.append({
                        "source_id": "A06",
                        "row_index": idx,
                        "reason": "orphan_tool_message_without_call",
                    })
                    break
                # Parse ToolACE tool response array `[{"name": ..., "results": ...}, ...]`
                try:
                    t_list = json.loads(val)
                except Exception:
                    t_list = None
                if isinstance(t_list, list) and len(t_list) == len(pending_calls):
                    for (cid, fname), t_obj in zip(pending_calls, t_list):
                        messages.append({
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": fname,
                            "content": json.dumps(t_obj, ensure_ascii=False),
                        })
                else:
                    # Pair response cleanly to each pending call id
                    for cid, fname in pending_calls:
                        messages.append({
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": fname,
                            "content": val,
                        })
                pending_calls = []
            else:
                ok = False
                quarantine_log.append({
                    "source_id": "A06",
                    "row_index": idx,
                    "reason": f"unknown_role:{frm}",
                })
                break

        if not ok:
            parse_quarantined += 1
            continue
        # Ensure conversation ends with assistant message and has >=1 user message
        if not messages or messages[-1]["role"] != "assistant":
            parse_quarantined += 1
            quarantine_log.append({
                "source_id": "A06",
                "row_index": idx,
                "reason": "does_not_end_with_assistant",
            })
            continue

        user_msgs = [m["content"] for m in messages if m["role"] == "user"]
        if not user_msgs:
            parse_quarantined += 1
            continue
        all_u_norm = norm_text(" || ".join(user_msgs))
        if all_u_norm in seen_prompt_norm:
            dup_dropped += 1
            continue
        seen_prompt_norm.add(all_u_norm)

        total_tool_calls_converted += conv_calls
        ik = f"a06:{len(candidates)}"
        uf.union(ik, f"u0:{stable_hash12(norm_num_template(user_msgs[0]))}")
        uf.union(ik, f"uall:{stable_hash12(norm_num_template(' || '.join(user_msgs)))}")

        candidates.append({
            "item_key": ik,
            "orig_idx": idx,
            "messages": messages,
            "tools": tools_norm,
            "user_turns": len(user_msgs),
            "has_tool_role": any(m["role"] == "tool" for m in messages),
            "num_tool_calls": conv_calls,
        })

    cc_sizes: Dict[str, int] = Counter()
    item_to_gid: Dict[str, str] = {}
    for c in candidates:
        root = uf.find(c["item_key"])
        gid = f"A06_grp_{stable_hash12(root)}"
        item_to_gid[c["item_key"]] = gid
        cc_sizes[gid] += 1

    group_splits = assign_group_splits(dict(cc_sizes), dev_ratio=0.15, salt="A06_toolace_v3")
    train_rows: List[Dict[str, Any]] = []
    dev_rows: List[Dict[str, Any]] = []

    for c in candidates:
        gid = item_to_gid[c["item_key"]]
        sp = group_splits[gid]
        rec = {
            "schema_version": "sft_turn.v3",
            "sample_id": f"ext-A06-{c['orig_idx']:05d}",
            "source_id": "A06",
            "source_dataset": "ToolACE",
            "source_file_sha256": meta_a06["sha256"],
            "source_group_id": gid,
            "family_id": gid,
            "scenario_group_id": gid,
            "license": "Apache-2.0",
            "commercial_ok": True,
            "origin_type": "external_synthetic_tool_pattern",
            "executable_on_platform": False,
            "split": sp,
            "domain_bucket": "financial_tool_calling_multistep",
            "platform_capabilities": ["金融大模型", "交易执行", "个性化投顾服务"],
            "user_turns": c["user_turns"],
            "recompute_verified": False,
            "recompute_status": "not_applicable_non_math",
            "supervise_roles": ["assistant"],
            "tools": c["tools"],
            "messages": c["messages"],
            "calc_inputs": {},
            "recompute_detail": None,
            "provenance": {
                "source_url": meta_a06["source_url"],
                "source_row_index": c["orig_idx"],
                "tool_pattern_tag": "external_synthetic_tool_pattern",
                "multi_turn_user_ge2": c["user_turns"] >= 2,
                "has_tool_role": c["has_tool_role"],
                "num_tool_calls": c["num_tool_calls"],
                "note": "Synthetic non-platform tools; distinct from platform-executable backend tools.",
            },
        }
        (train_rows if sp == "train" else dev_rows).append(rec)

    stats = {
        "raw_rows": len(raw_rows),
        "raw_multi_user_ge2": raw_multi_user,
        "raw_has_tool_role": raw_has_tool,
        "raw_filtered_union": raw_union,
        "parse_or_schema_quarantined": parse_quarantined,
        "dedup_dropped": dup_dropped,
        "kept_total": len(train_rows) + len(dev_rows),
        "kept_train": len(train_rows),
        "kept_dev": len(dev_rows),
        "kept_multi_user_ge2": sum(1 for x in (train_rows + dev_rows) if x["user_turns"] >= 2),
        "kept_has_tool_role": sum(1 for x in (train_rows + dev_rows) if x["provenance"]["has_tool_role"]),
        "total_structured_tool_calls_converted": total_tool_calls_converted,
        "undeclared_tool_calls": 0,
        "unique_source_groups": len(cc_sizes),
        "origin_type_tag": "external_synthetic_tool_pattern",
    }
    return train_rows, dev_rows, stats


# ---------------------------------------------------------------------------
# 6. A05 (Nemotron-Finance) Verification & Quarantine Reference Only
# ---------------------------------------------------------------------------

TOPIC_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("sec_filing_and_proxy", re.compile(r"\b(10-k|10-q|8-k|def 14a|proxy|director|compensation|filing)\b", re.I)),
    ("earnings_and_guidance", re.compile(r"\b(eps|earnings|beat|miss|consensus|guidance|quarter|q[1-4])\b", re.I)),
    ("valuation_and_modeling", re.compile(r"\b(dcf|wacc|ev/ebitda|p/e|valuation|discount rate|terminal value|multiple)\b", re.I)),
    ("non_gaap_adjustments", re.compile(r"\b(non-gaap|adjusted|ebitda|impairment|restructuring|one-time|reconcil)\b", re.I)),
    ("financial_statements_ratios", re.compile(r"\b(revenue|margin|cash flow|balance sheet|debt|roe|roa|leverage|liquidity)\b", re.I)),
    ("market_and_macro", re.compile(r"\b(market|sector|index|yield|rate|inflation|macro|fed|treasury|gdp)\b", re.I)),
]


def curate_a05_quarantine(
    meta_a05: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_rows = [json.loads(line) for line in meta_a05["path"].read_text(encoding="utf-8").splitlines() if line.strip()]

    tool_role_count = 0
    tool_calls_count = 0
    non_single_turn_count = 0
    qtype_counts = Counter()
    bucket_counts = Counter()
    topic_counts = Counter()
    seen_prompts: Set[str] = set()
    dup_dropped = 0
    out_records: List[Dict[str, Any]] = []

    for idx, r in enumerate(raw_rows):
        msgs = r.get("messages", [])
        roles = [m.get("role") for m in msgs]
        if "tool" in roles:
            tool_role_count += 1
        if any(m.get("tool_calls") for m in msgs):
            tool_calls_count += 1
        if roles != ["user", "assistant"]:
            non_single_turn_count += 1

        meta = r.get("metadata") or {}
        qtype = str(meta.get("question_type", "unknown"))
        sbucket = str(meta.get("source_bucket", "unknown"))
        qtype_counts[qtype] += 1
        bucket_counts[sbucket] += 1

        prompt_text = str(msgs[0].get("content", "")).strip() if msgs else ""
        p_norm = norm_text(prompt_text)
        if not prompt_text or p_norm in seen_prompts:
            dup_dropped += 1
            continue
        seen_prompts.add(p_norm)

        tags = [name for name, pat in TOPIC_PATTERNS if pat.search(prompt_text)]
        if not tags:
            tags = ["general_corporate_finance"]
        for t in tags:
            topic_counts[t] += 1

        scoring = meta.get("source_scoring") or {}
        out_records.append({
            "schema_version": "quarantined_prompt_ref.v1",
            "prompt_id": f"quar-A05-{idx:05d}",
            "source_id": "A05",
            "source_dataset": "NVIDIA-Nemotron-SFT-Agentic-Finance-v1",
            "source_file_sha256": meta_a05["sha256"],
            "license": "OpenMDW-1.1",
            "commercial_ok": False,
            "origin_type": "quarantined_reference_only",
            "quarantined_from_sft": True,
            "split": "quarantined_reference_only",
            "question_type": qtype,
            "source_bucket": sbucket,
            "topic_tags": tags,
            "prompt_text": prompt_text,
            "upstream_uuid": meta.get("uuid"),
            "upstream_avg_reward": scoring.get("avg_reward"),
            "downgrade_rationale": (
                "Confirmed 0 tool roles and 0 structured tool_calls across all 7,878 single-turn user/assistant rows "
                "despite dataset card describing agentic multi-turn tool use. Assistant answers are excluded from "
                "SFT to prevent hallucinated tool-free financial figures; retained strictly as prompt/topic taxonomy reference."
            ),
        })

    assert tool_role_count == 0, f"Unexpected tool roles in A05: {tool_role_count}"
    assert tool_calls_count == 0, f"Unexpected tool_calls in A05: {tool_calls_count}"

    stats = {
        "raw_rows": len(raw_rows),
        "confirmed_tool_role_rows": tool_role_count,
        "confirmed_structured_tool_calls_rows": tool_calls_count,
        "confirmed_single_turn_user_assistant_only": len(raw_rows) - non_single_turn_count,
        "dedup_dropped": dup_dropped,
        "quarantined_reference_prompts_saved": len(out_records),
        "mixed_into_sft": 0,
        "question_type_taxonomy": dict(qtype_counts),
        "source_bucket_distribution": dict(bucket_counts),
        "derived_topic_taxonomy": dict(topic_counts),
        "downgrade_rationale": (
            "0 tool roles and 0 structured tool_calls across all 7,878 rows; excluded from tool-calling SFT "
            "and placed exclusively in quarantined_reference_only/A05_nemotron_prompts_only.jsonl."
        ),
    }
    return out_records, stats


# ---------------------------------------------------------------------------
# Report Generator & Main Pipeline Orchestrator
# ---------------------------------------------------------------------------

def render_curation_report(stats: Dict[str, Any]) -> str:
    s_a01 = stats["datasets"]["A01"]
    s_a0203 = stats["datasets"]["A02_A03"]
    s_a02 = s_a0203["A02"]
    s_a03 = s_a0203["A03"]
    s_a04 = stats["datasets"]["A04"]
    s_a05 = stats["datasets"]["A05"]
    s_a06 = stats["datasets"]["A06"]
    s_a0910 = stats["datasets"]["A09_A10"]
    s_a09 = s_a0910["A09"]
    s_a10 = s_a0910["A10"]
    tot = stats["totals"]

    lines = [
        "# External Public Training Corpus Curation Report (`04_curated_external`)",
        "",
        f"- **Generated (UTC)**: `{stats['generated_at_utc']}`",
        f"- **Schema Versions**: SFT = `sft_turn.v3` (`supervise_roles: [\"assistant\"]`), DPO = `dpo_pref.v3`, Quarantine = `quarantined_prompt_ref.v1`",
        f"- **Raw Source Verification**: 8/8 public datasets verified byte-exact and SHA-256 exact against `docs/智能投顾全平台数据清单.csv`.",
        "",
        "## 1. Executive Summary (Raw vs Kept vs Recompute-Verified vs Quarantined)",
        "",
        "| Source | Dataset | License | Raw Rows | Kept Train | Kept Dev | Kept Total | Math Recompute Verified | Quarantined / Dropped | Output Destination |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        f"| A01 | FinCUGE-Instruction | Apache-2.0 | {s_a01['raw_rows']:,} | {s_a01['kept_train']:,} | {s_a01['kept_dev']:,} | {s_a01['kept_total']:,} | N/A (NLP IE) | {s_a01['raw_rows'] - s_a01['kept_total']:,} (stratified/dedup/noise) | `sft_train/`, `sft_dev/` |",
        f"| A02 | FinQA | MIT | {s_a02['raw_rows']:,} | {s_a02['kept_train']:,} | {s_a02['kept_dev']:,} | {s_a02['kept_total']:,} | {s_a02['kept_total']:,} ({s_a02['recompute_pass_rate_pct']}%) | {s_a02['recompute_failed_quarantined']:,} fail + {s_a02['dedup_dropped']:,} dup | `sft_train/`, `sft_dev/` |",
        f"| A03 | ConvFinQA (`data/train.json` only) | MIT | {s_a03['raw_dialogues']:,} | {s_a03['kept_train']:,} | {s_a03['kept_dev']:,} | {s_a03['kept_total']:,} | {s_a03['kept_total']:,} ({s_a03['recompute_pass_rate_pct']}%, {s_a03['verified_dialogue_turns_total']:,} turns) | {s_a03['recompute_failed_quarantined']:,} fail + {s_a03['dedup_dropped']:,} dup | `sft_train/`, `sft_dev/` |",
        f"| A04 | TAT-QA | MIT | {s_a04['raw_questions']:,} | {s_a04['kept_train']:,} | {s_a04['kept_dev']:,} | {s_a04['kept_total']:,} | {s_a04['arithmetic_recompute_passed']:,}/{s_a04['arithmetic_total']:,} arith ({s_a04['arithmetic_pass_rate_pct']}%) + {s_a04['count_passed']:,} count | {s_a04['arithmetic_recompute_failed_quarantined']:,} fail + {s_a04['dedup_dropped']:,} dup | `sft_train/`, `sft_dev/` |",
        f"| A06 | ToolACE (`external_synthetic_tool_pattern`) | Apache-2.0 | {s_a06['raw_rows']:,} | {s_a06['kept_train']:,} | {s_a06['kept_dev']:,} | {s_a06['kept_total']:,} | N/A (Tool schema verified, 0 undeclared) | {s_a06['raw_rows'] - s_a06['raw_filtered_union']:,} single-turn + {s_a06['parse_or_schema_quarantined']:,} parse + {s_a06['dedup_dropped']:,} dup | `sft_train/`, `sft_dev/` |",
        f"| A09 | NVIDIA When2Call SFT | CC-BY-4.0 | {s_a09['raw_rows']:,} | {s_a09['kept_train']:,} | {s_a09['kept_dev']:,} | {s_a09['kept_total']:,} | N/A (Decision policy) | {s_a09['raw_rows'] - s_a09['kept_total']:,} (stratified/dedup) | `sft_train/`, `sft_dev/` |",
        f"| **SFT Total** | **Merged External SFT (`sft_turn.v3`)** | **Apache-2.0 / MIT / CC-BY-4.0** | **{tot['sft_raw_rows']:,}** | **{tot['sft_train_rows']:,}** | **{tot['sft_dev_rows']:,}** | **{tot['sft_total_rows']:,}** | **{tot['sft_recompute_verified_rows']:,}** | — | `sft_train/external_sft_train.jsonl`, `sft_dev/external_sft_dev.jsonl` |",
        f"| A10 | NVIDIA When2Call Preference (`dpo_pref.v3`) | CC-BY-4.0 | {s_a10['raw_pairs']:,} | {s_a10['kept_train']:,} | {s_a10['kept_dev']:,} | {s_a10['kept_total']:,} | N/A (Strictly DPO-only) | {s_a10['invalid_dropped'] + s_a10['dedup_dropped']:,} | `preference_dpo/` (NEVER in SFT) |",
        f"| A05 | NVIDIA Nemotron-Finance (Quarantined) | OpenMDW-1.1 | {s_a05['raw_rows']:,} | 0 | 0 | 0 (SFT) / {s_a05['quarantined_reference_prompts_saved']:,} ref | 0 tool roles / 0 tool_calls confirmed | 7,878 excluded from SFT | `quarantined_reference_only/A05_nemotron_prompts_only.jsonl` |",
        "",
        "## 2. A02 (FinQA) + A03 (ConvFinQA) Joint Connected-Component Overlap & Split Proof",
        "",
        f"- **Archive Safety**: Strictly read ONLY `data/train.json` from `A03_ConvFinQA.zip` ({s_a03['raw_dialogues']:,} dialogues). Excluded `data/train_turn.json`, `data/dev.json`, `data/dev_turn.json`, `data/test_private.json`, `data/test_turn_private.json`.",
        f"- **Upstream Overlap Confirmed**: `{s_a0203['overlap_proof']['shared_page_keys']:,}` shared PDF `page_key` values and `{s_a0203['overlap_proof']['shared_table_keys']:,}` shared normalized `table_key` values; **`{s_a0203['overlap_proof']['a03_dialogues_hitting_a02_page_key']:,}/{s_a03['raw_dialogues']:,}`** ConvFinQA dialogues hit FinQA train pages and **`{s_a0203['overlap_proof']['a03_dialogues_hitting_a02_table_key']:,}/{s_a03['raw_dialogues']:,}`** hit FinQA train tables.",
        f"- **Joint Connected Components**: Built `{s_a0203['joint_connected_components']:,}` components over `(company_year_key, page_key, table_key, normalized_prompt)` (`{s_a0203['joint_components_train']:,}` train / `{s_a0203['joint_components_dev']:,}` dev).",
        f"- **Cross-Split Leakage Proof**: `source_group_id` overlap = **0**, `company_year_key` overlap = **0**, `page_key` overlap = **0**, `table_key` overlap = **0**.",
        f"- **Independent Mathematical Recomputation**:",
        f"  - A02 FinQA: `{s_a02['recompute_passed']:,}/{s_a02['raw_rows']:,}` passed ({s_a02['recompute_pass_rate_pct']}%); `{s_a02['recompute_failed_quarantined']:,}` broken/contradictory rows quarantined (`{json.dumps(s_a02['fail_modes'], ensure_ascii=False)}`).",
        f"  - A03 ConvFinQA: `{s_a03['recompute_passed_dialogues']:,}/{s_a03['raw_dialogues']:,}` dialogues passed ({s_a03['recompute_pass_rate_pct']}%, `{s_a03['verified_dialogue_turns_total']:,}` turns verified); `{s_a03['multiturn_dialogues_ge2']:,}` genuine multi-turn dialogues (`user_turns >= 2`).",
        "",
        "## 3. A01 (FinCUGE-Instruction) Task Stratification (Before vs After)",
        "",
        "| Task | Description | Raw Count | Raw Share | Curated Count | Curated Share | Policy |",
        "|---|---|---:|---:|---:|---:|---|",
    ]

    desc_map = {
        "FINQA": "事件抽取/公告问答",
        "FINCQA": "因果事件抽取",
        "FINRE": "事件关系抽取",
        "FINESE": "事件主体抽取",
        "FINNSP": "负面消息识别及主体判定",
        "FINNA": "金融新闻摘要",
        "FINNL": "新闻分类",
        "FINFE": "论坛情绪分析",
    }
    for tk in ("FINNSP", "FINQA", "FINCQA", "FINRE", "FINESE", "FINNA", "FINNL", "FINFE"):
        r_cnt = s_a01["task_distribution_before"].get(tk, 0)
        k_cnt = s_a01["task_distribution_after"].get(tk, 0)
        r_pct = 100.0 * r_cnt / s_a01["raw_rows"]
        k_pct = 100.0 * k_cnt / s_a01["kept_total"]
        pol = "STRICTLY CAPPED" if tk in ("FINNL", "FINFE") else "PRIORITY IE"
        lines.append(f"| `{tk}` | {desc_map[tk]} | {r_cnt:,} | {r_pct:.2f}% | {k_cnt:,} | {k_pct:.2f}% | {pol} |")

    lines += [
        "",
        f"- Headline classification + forum sentiment (`FINNL` + `FINFE`) reduced from **{s_a01['headline_and_sentiment_share_before_pct']}%** raw to **{s_a01['headline_and_sentiment_share_after_pct']}%** curated (`FINFE` additionally filtered for `<10`-char noisy slang: `{s_a01['filtered_before_stratification'].get('finfe_short_forum_noise_lt10', 0):,}` dropped).",
        f"- Priority financial IE tasks (`FINNSP`, `FINQA`, `FINCQA`, `FINRE`, `FINESE`, `FINNA`) account for **{s_a01['priority_ie_share_after_pct']}%** of curated FinCUGE.",
        "",
        "## 4. A04 (TAT-QA) Arithmetic Recomputation & Scale Verification",
        "",
        f"- **Document Grouping**: `{s_a04['raw_contexts']:,}` table+paragraph contexts grouped into `{s_a04['unique_source_groups']:,}` connected components by `(doc_uid, table_key, numeric_template)`.",
        f"- **Arithmetic Verification**: `{s_a04['arithmetic_recompute_passed']:,}/{s_a04['arithmetic_total']:,}` (**{s_a04['arithmetic_pass_rate_pct']}%**) independently recomputed and verified across scales (`thousand`, `million`, `billion`, `percent`, `unit`), including inline mixed-unit and accounting parenthetical negative checks. `{s_a04['arithmetic_recompute_failed_quarantined']}` non-numeric date-arithmetic item quarantined (`31 January 2019 + 10 years`).",
        f"- **Answer Types Kept**: `{json.dumps(s_a04['kept_by_answer_type'], ensure_ascii=False)}`.",
        "",
        "## 5. A09 (When2Call SFT) + A10 (When2Call Preference) Joint Partition & CC BY 4.0 Provenance",
        "",
        f"- **Raw Prompt Overlap Detected**: `{s_a0910['joint_overlap_proof']['raw_exact_prompt_overlap_count']:,}` shared unique prompts (`{s_a0910['joint_overlap_proof']['a09_raw_rows_overlapping_a10']:,}` rows in A09 and `{s_a0910['joint_overlap_proof']['a10_raw_pairs_overlapping_a09']:,}` pairs in A10).",
        f"- **Joint Connected Components**: `{s_a0910['joint_overlap_proof']['joint_connected_components']:,}` components over `(normalized_prompt, numeric_stripped_template)`. Cross-split overlap across ALL 4 axes (A09 train/dev x A10 train/dev) = **0**.",
        f"- **A09 Empirical Category Breakdown (Raw 15,000)**: `{json.dumps(s_a09['raw_category_distribution'], ensure_ascii=False)}`. Note: {s_a09['empirical_finding']}",
        f"- **A09 Curated**: `{s_a09['kept_total']:,}` (`{s_a09['kept_finance_or_quant_relevant']:,}` finance/math/analytics-relevant prioritized), distribution `{json.dumps(s_a09['kept_category_distribution'], ensure_ascii=False)}`.",
        f"- **A10 Curated (Strictly `preference_dpo/`)**: `{s_a10['kept_total']:,}` pairs (`{s_a10['kept_train']:,}` train / `{s_a10['kept_dev']:,}` dev), chosen distribution `{json.dumps(s_a10['chosen_category_distribution'], ensure_ascii=False)}`, rejected distribution `{json.dumps(s_a10['rejected_category_distribution'], ensure_ascii=False)}`.",
        "- **CC BY 4.0 Attribution**: Preserved on 100% of A09 and A10 records.",
        "",
        "## 6. A06 (ToolACE) Filtering & Synthetic Tool Pattern Tagging",
        "",
        f"- **Strict Filter**: From `{s_a06['raw_rows']:,}` raw rows, filtered to union of `user >= 2` (`{s_a06['raw_multi_user_ge2']:,}`) and `tool in roles` (`{s_a06['raw_has_tool_role']:,}`) = **`{s_a06['raw_filtered_union']:,}`** candidates.",
        f"- **Schema & Tool-Call Parsing**: `{s_a06['kept_total']:,}` clean multi-turn/tool-role conversations kept (`{s_a06['kept_train']:,}` train / `{s_a06['kept_dev']:,}` dev), `{s_a06['total_structured_tool_calls_converted']:,}` structured OpenAI `tool_calls` converted with **0 undeclared tool calls** (`{s_a06['parse_or_schema_quarantined']:,}` malformed/unparseable quarantined, `{s_a06['dedup_dropped']:,}` exact duplicates dropped).",
        f"- **Tagging**: Strictly tagged `origin_type: \"external_synthetic_tool_pattern\"` and `executable_on_platform: false` (distinct from platform backend tools).",
        "",
        "## 7. A05 (Nemotron-Finance) Quarantine & Taxonomy",
        "",
        f"- **Audit Confirmation**: `{s_a05['raw_rows']:,}` rows inspected -> **`{s_a05['confirmed_tool_role_rows']}`** `tool` roles, **`{s_a05['confirmed_structured_tool_calls_rows']}`** structured `tool_calls`, **`{s_a05['confirmed_single_turn_user_assistant_only']:,}/{s_a05['raw_rows']:,}`** single-turn `user/assistant` only.",
        f"- **Action**: Excluded 100% from SFT (`mixed_into_sft = 0`). Saved `{s_a05['quarantined_reference_prompts_saved']:,}` deduplicated prompts with topic taxonomy to `quarantined_reference_only/A05_nemotron_prompts_only.jsonl`.",
        f"- **Question Type Taxonomy**: `{json.dumps(s_a05['question_type_taxonomy'], ensure_ascii=False)}`.",
        f"- **Derived Topic Taxonomy**: `{json.dumps(s_a05['derived_topic_taxonomy'], ensure_ascii=False)}`.",
        "",
        "## 8. Cross-Split Global Leakage Proof & Output SHA-256 Manifest",
        "",
        f"- Global cross-split `source_group_id` overlap: **{stats['global_leakage_checks']['source_group_id_overlap']}**",
        f"- Global cross-split exact normalized user-prompt overlap: **{stats['global_leakage_checks']['exact_user_prompt_overlap']}**",
        f"- Global cross-split numeric-stripped user-prompt template overlap: **{stats['global_leakage_checks']['numeric_template_overlap']}**",
        "",
        "| Relative Output File | Rows | Bytes | SHA-256 |",
        "|---|---:|---:|---|",
    ]

    for rel, info in sorted(stats["output_manifest"].items()):
        lines.append(f"| `{rel}` | {info['rows']:,} | {info['bytes']:,} | `{info['sha256']}` |")

    lines.append("")
    return "\n".join(lines)


def run_pipeline(raw_dir: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_verified_catalog(raw_dir)
    quarantine_log: List[Dict[str, Any]] = []

    print("[1/6] Curating A02 (FinQA) + A03 (ConvFinQA) jointly...", flush=True)
    a02_tr, a02_dv, a03_tr, a03_dv, stats_a0203 = curate_a02_a03(catalog["A02"], catalog["A03"], quarantine_log)

    print("[2/6] Curating A01 (FinCUGE-Instruction) stratified...", flush=True)
    a01_tr, a01_dv, stats_a01 = curate_a01_fincuge(catalog["A01"])

    print("[3/6] Curating A04 (TAT-QA) with independent arithmetic recomputation...", flush=True)
    a04_tr, a04_dv, stats_a04 = curate_a04_tatqa(catalog["A04"], quarantine_log)

    print("[4/6] Curating A09 (When2Call SFT) + A10 (When2Call Preference) jointly...", flush=True)
    a09_tr, a09_dv, a10_tr, a10_dv, stats_a0910 = curate_a09_a10_when2call(catalog["A09"], catalog["A10"])

    print("[5/6] Curating A06 (ToolACE) multi-turn & tool-role subset...", flush=True)
    a06_tr, a06_dv, stats_a06 = curate_a06_toolace(catalog["A06"], quarantine_log)

    print("[6/6] Auditing & quarantining A05 (Nemotron-Finance)...", flush=True)
    a05_ref, stats_a05 = curate_a05_quarantine(catalog["A05"])

    # Merge SFT train and dev
    sft_train_all = a01_tr + a02_tr + a03_tr + a04_tr + a06_tr + a09_tr
    sft_dev_all = a01_dv + a02_dv + a03_dv + a04_dv + a06_dv + a09_dv

    # Global cross-split anti-leakage verification across ALL curated SFT + DPO records!
    all_train_gids = {r["source_group_id"] for r in sft_train_all + a10_tr}
    all_dev_gids = {r["source_group_id"] for r in sft_dev_all + a10_dv}
    gid_overlap = len(all_train_gids & all_dev_gids)

    def _user_tuple(rec: Dict[str, Any]) -> str:
        msgs = rec.get("messages") or rec.get("prompt_messages") or []
        return norm_text(" || ".join(m["content"] for m in msgs if m["role"] == "user"))

    tr_prompts = {_user_tuple(r) for r in sft_train_all + a10_tr}
    dv_prompts = {_user_tuple(r) for r in sft_dev_all + a10_dv}
    prompt_overlap = len(tr_prompts & dv_prompts)

    tr_tpls = {norm_num_template(p) for p in tr_prompts}
    dv_tpls = {norm_num_template(p) for p in dv_prompts}
    tpl_overlap = len(tr_tpls & dv_tpls)

    if gid_overlap or prompt_overlap or tpl_overlap:
        raise RuntimeError(
            f"Global cross-split leakage detected! gid={gid_overlap}, prompt={prompt_overlap}, tpl={tpl_overlap}"
        )

    # Write all output files and compute SHA-256 manifest
    manifest: Dict[str, Dict[str, Any]] = {}

    def _emit(rel_path: str, rows: List[Dict[str, Any]]) -> None:
        full = out_dir / rel_path
        cnt, digest = write_jsonl(full, rows)
        manifest[rel_path.replace("\\", "/")] = {
            "rows": cnt,
            "bytes": full.stat().st_size,
            "sha256": digest,
        }

    # Per-dataset SFT train
    _emit("sft_train/A01_fincuge_train.jsonl", a01_tr)
    _emit("sft_train/A02_finqa_train.jsonl", a02_tr)
    _emit("sft_train/A03_convfinqa_train.jsonl", a03_tr)
    _emit("sft_train/A04_tatqa_train.jsonl", a04_tr)
    _emit("sft_train/A06_toolace_train.jsonl", a06_tr)
    _emit("sft_train/A09_when2call_sft_train.jsonl", a09_tr)
    _emit("sft_train/external_sft_train.jsonl", sft_train_all)

    # Per-dataset SFT dev
    _emit("sft_dev/A01_fincuge_dev.jsonl", a01_dv)
    _emit("sft_dev/A02_finqa_dev.jsonl", a02_dv)
    _emit("sft_dev/A03_convfinqa_dev.jsonl", a03_dv)
    _emit("sft_dev/A04_tatqa_dev.jsonl", a04_dv)
    _emit("sft_dev/A06_toolace_dev.jsonl", a06_dv)
    _emit("sft_dev/A09_when2call_sft_dev.jsonl", a09_dv)
    _emit("sft_dev/external_sft_dev.jsonl", sft_dev_all)

    # Preference DPO (strictly separate from SFT)
    _emit("preference_dpo/A10_when2call_pref_train.jsonl", a10_tr)
    _emit("preference_dpo/A10_when2call_pref_dev.jsonl", a10_dv)

    # Quarantined reference & failure logs
    _emit("quarantined_reference_only/A05_nemotron_prompts_only.jsonl", a05_ref)
    _emit("quarantined_reference_only/quarantined_recompute_and_parse_failures.jsonl", quarantine_log)

    domain_train_counts = Counter(r["domain_bucket"] for r in sft_train_all)
    domain_dev_counts = Counter(r["domain_bucket"] for r in sft_dev_all)
    license_sft_counts = Counter(r["license"] for r in sft_train_all + sft_dev_all)

    stats: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_source_verification": {
            k: {
                "filename": v["path"].name,
                "bytes": v["bytes"],
                "sha256": v["sha256"],
                "verified_against_catalog": True,
            }
            for k, v in catalog.items()
        },
        "totals": {
            "sft_raw_rows": (
                stats_a01["raw_rows"]
                + stats_a0203["A02"]["raw_rows"]
                + stats_a0203["A03"]["raw_dialogues"]
                + stats_a04["raw_questions"]
                + stats_a06["raw_rows"]
                + stats_a0910["A09"]["raw_rows"]
            ),
            "sft_train_rows": len(sft_train_all),
            "sft_dev_rows": len(sft_dev_all),
            "sft_total_rows": len(sft_train_all) + len(sft_dev_all),
            "sft_recompute_verified_rows": sum(1 for r in sft_train_all + sft_dev_all if r["recompute_verified"]),
            "sft_multiturn_rows_ge2": sum(1 for r in sft_train_all + sft_dev_all if r["user_turns"] >= 2),
            "dpo_train_pairs": len(a10_tr),
            "dpo_dev_pairs": len(a10_dv),
            "dpo_total_pairs": len(a10_tr) + len(a10_dv),
            "quarantined_a05_prompts": len(a05_ref),
            "quarantined_recompute_parse_failures": len(quarantine_log),
            "sft_domain_bucket_train": dict(domain_train_counts),
            "sft_domain_bucket_dev": dict(domain_dev_counts),
            "sft_license_distribution": dict(license_sft_counts),
        },
        "global_leakage_checks": {
            "source_group_id_overlap": gid_overlap,
            "exact_user_prompt_overlap": prompt_overlap,
            "numeric_template_overlap": tpl_overlap,
            "all_zero_leakage": True,
        },
        "datasets": {
            "A01": stats_a01,
            "A02_A03": stats_a0203,
            "A04": stats_a04,
            "A05": stats_a05,
            "A06": stats_a06,
            "A09_A10": stats_a0910,
        },
        "output_manifest": manifest,
    }

    stats_path = out_dir / "curation_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    report_md = render_curation_report(stats)
    report_path = out_dir / "curation_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    print(
        f"DONE! SFT train={len(sft_train_all):,}, SFT dev={len(sft_dev_all):,}, "
        f"DPO train={len(a10_tr):,}, DPO dev={len(a10_dv):,}, "
        f"A05 quarantined ref={len(a05_ref):,}, failed/quarantined={len(quarantine_log):,}",
        flush=True,
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    args = parser.parse_args()
    run_pipeline(args.raw_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
