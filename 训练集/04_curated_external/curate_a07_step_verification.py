"""A07 (DianJin-Fin-PRM-Data) Overlap Audit & Step-Verification Dataset Curator.

Reads READ-ONLY from:
    - E:\\智能投顾平台\\训练集\\01_raw_external\\public_research_candidates\\A07_DianJin-Fin-PRM\\train.parquet
    - E:\\智能投顾平台\\训练集\\06_external_eval_isolated\\{G01..G05} (in-memory hash/shingle screening ONLY;
      ZERO eval text is ever printed, copied, or written to any output file!)
    - E:\\智能投顾平台\\训练集\\04_curated_external\\sft_dev\\external_sft_dev.jsonl
    - E:\\智能投顾平台\\训练集\\04_curated_external\\sft_train\\external_sft_train.jsonl
    - E:\\智能投顾平台\\训练集\\03_remediated_v2\\v2_remediated_dev.jsonl (if present)
    - E:\\智能投顾平台\\训练集\\05_platform_dataset\\pilot_500_{dev,eval_pilot}.jsonl (if present)

Writes STRICTLY inside:
    E:\\智能投顾平台\\训练集\\04_curated_external\\step_verification\\
        - A07_step_verification_train.jsonl   (sft_turn.v3, Domain D12 error_detection_correction_exceptions)
        - A07_step_verification_dev.jsonl     (sft_turn.v3, Domain D12 error_detection_correction_exceptions)
        - A07_quarantined_overlap.jsonl       (overlapping/ambiguous/contradictory A07 rows; NO eval text!)
        - A07_audit_report.json               (full overlap screening & consistency metrics + SHA-256 manifest)
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from curate_external import (
    UnionFind,
    assign_group_splits,
    norm_num_template,
    norm_text,
    sha256_file,
    stable_hash12,
    write_jsonl,
)

REPO_ROOT = Path(r"E:\智能投顾平台")
A07_PARQUET = (
    REPO_ROOT
    / "训练集"
    / "01_raw_external"
    / "public_research_candidates"
    / "A07_DianJin-Fin-PRM"
    / "train.parquet"
)
EVAL_ISOLATED_ROOT = REPO_ROOT / "训练集" / "06_external_eval_isolated"
OUT_STEP_DIR = SCRIPT_DIR / "step_verification"

A07_SOURCE_URL = "https://huggingface.co/datasets/DianJin/DianJin-Fin-PRM-Data"


def norm_strict(s: Any) -> str:
    """Aggressive text normalization stripping whitespace, punctuation, brackets, and blanks."""
    t = str(s or "").strip().lower()
    t = re.sub(r"[\s\u3000\(\)（）\[\]【】《》<>\"'“”‘’.,，。?!？！:：;；\-—_、/\\·•]+", "", t)
    return t


def norm_strict_num(s: Any) -> str:
    """Strict normalization with numbers replaced by <N> for template overlap detection."""
    t = norm_strict(s)
    return re.sub(r"\d+", "<N>", t)


def char_ngrams(s: str, n: int = 4) -> Set[str]:
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def _extract_json_strings(obj: Any, out: List[str], min_len: int = 8) -> None:
    if isinstance(obj, str):
        if len(obj.strip()) >= min_len:
            out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"sha256", "id", "uid", "uuid", "file", "path", "url", "license", "hash"}:
                continue
            _extract_json_strings(v, out, min_len)
    elif isinstance(obj, list):
        for x in obj:
            _extract_json_strings(x, out, min_len)


def load_isolated_eval_index(
    eval_root: Path = EVAL_ISOLATED_ROOT,
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, Set[Tuple[str, int]]], Dict[Tuple[str, int], str], Dict[str, Any]]:
    """Load G01-G05 isolated evaluation strings strictly in-memory for overlap screening.

    NEVER persists or prints any raw evaluation text.
    """
    by_bench: Dict[str, List[str]] = defaultdict(list)
    files_scanned: Dict[str, int] = Counter()

    # G01 FinMCP-Bench
    g01 = eval_root / "G01_FinMCP-Bench" / "benchmark_all.json"
    if g01.exists():
        _extract_json_strings(json.loads(g01.read_text(encoding="utf-8", errors="ignore")), by_bench["G01_FinMCP-Bench"])
        files_scanned["G01_FinMCP-Bench"] += 1

    # G02 FinanceBench
    g02_dir = eval_root / "G02_FinanceBench" / "data"
    if g02_dir.exists():
        for f in sorted(g02_dir.glob("*.jsonl")):
            files_scanned["G02_FinanceBench"] += 1
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip():
                    _extract_json_strings(json.loads(line), by_bench["G02_FinanceBench"])

    # G03 Fin-Eva (all CSVs)
    g03_dir = eval_root / "G03_Fin-Eva"
    if g03_dir.exists():
        for f in sorted(g03_dir.rglob("*.csv")):
            files_scanned["G03_Fin-Eva"] += 1
            for enc in ("utf-8-sig", "utf-8", "gb18030"):
                try:
                    with f.open(encoding=enc, newline="") as fh:
                        for row in csv.reader(fh):
                            for cell in row:
                                if len(cell.strip()) >= 8:
                                    by_bench["G03_Fin-Eva"].append(cell)
                    break
                except Exception:
                    continue

    # G04 CFBenchmark (.arrow + .txt)
    g04_dir = eval_root / "G04_CFBenchmark"
    if g04_dir.exists():
        for f in sorted(g04_dir.rglob("*.arrow")):
            files_scanned["G04_CFBenchmark"] += 1
            with pa.memory_map(str(f), "r") as src:
                try:
                    tbl = ipc.open_stream(src).read_all()
                except Exception:
                    src.seek(0)
                    tbl = ipc.open_file(src).read_all()
            for col in tbl.column_names:
                for val in tbl[col].to_pylist():
                    if isinstance(val, str) and len(val.strip()) >= 8:
                        by_bench["G04_CFBenchmark"].append(val)
        for f in sorted(g04_dir.rglob("*.txt")):
            files_scanned["G04_CFBenchmark"] += 1
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                if len(line.strip()) >= 8:
                    by_bench["G04_CFBenchmark"].append(line)

    # G05 tau2-bench (.py string literals & any .json task data)
    g05_dir = eval_root / "G05_tau2-bench"
    if g05_dir.exists():
        for f in sorted(g05_dir.rglob("*.py")):
            files_scanned["G05_tau2-bench"] += 1
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r'["\']([^"\']{15,300})["\']', txt):
                by_bench["G05_tau2-bench"].append(m.group(1))
        for f in sorted(g05_dir.rglob("*.json")):
            if f.name == "sha256_manifest.json":
                continue
            files_scanned["G05_tau2-bench"] += 1
            _extract_json_strings(json.loads(f.read_text(encoding="utf-8", errors="ignore")), by_bench["G05_tau2-bench"])

    # Also include 04_curated_external/sft_dev and other visible dev/eval_pilot holdouts!
    extra_holdouts = [
        ("curated_external_sft_dev", SCRIPT_DIR / "sft_dev" / "external_sft_dev.jsonl"),
        ("remediated_v2_dev", REPO_ROOT / "训练集" / "03_remediated_v2" / "v2_remediated_dev.jsonl"),
        ("pilot_500_dev", REPO_ROOT / "训练集" / "05_platform_dataset" / "pilot_500_dev.jsonl"),
        ("pilot_500_eval_pilot", REPO_ROOT / "训练集" / "05_platform_dataset" / "pilot_500_eval_pilot.jsonl"),
    ]
    for label, path in extra_holdouts:
        if path.exists():
            files_scanned[label] += 1
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                for m in rec.get("messages", []):
                    if m.get("role") == "user":
                        by_bench[label].append(str(m.get("content", "")))

    bench_exact: Dict[str, Set[str]] = {}
    bench_num_tpl: Dict[str, Set[str]] = {}
    shingle_index: Dict[str, Set[Tuple[str, int]]] = defaultdict(set)
    bench_docs: Dict[Tuple[str, int], str] = {}
    doc_counts: Dict[str, int] = {}

    for b, items in by_bench.items():
        uniq: Set[str] = set()
        uniq_num: Set[str] = set()
        for s in items:
            ns = norm_strict(s)
            if len(ns) >= 10:
                uniq.add(ns)
                uniq_num.add(norm_strict_num(s))
        bench_exact[b] = uniq
        bench_num_tpl[b] = uniq_num
        doc_counts[b] = len(uniq)
        for did, ns in enumerate(sorted(uniq)):
            key = (b, did)
            bench_docs[key] = ns
            # Fast optimization for 100%-Chinese A07 screening: skip shingling giant (>600 char)
            # pure-ASCII English table prompts (e.g. FinQA/TAT-QA in sft_dev), while ALWAYS keeping
            # exact + numeric-template sets for 100% of strings and full 6-char shingles for all
            # CJK strings and all shorter (<600 char) strings across G01-G05 & holdouts.
            if len(ns) > 600 and ns.isascii():
                continue
            stride = 2 if len(ns) <= 400 else 4
            for pos in range(0, max(1, len(ns) - 5), stride):
                sh = ns[pos : pos + 6]
                if len(sh) == 6:
                    shingle_index[sh].add(key)

    meta = {
        "files_scanned": dict(files_scanned),
        "unique_normalized_strings_indexed": doc_counts,
    }
    return bench_exact, bench_num_tpl, shingle_index, bench_docs, meta


def check_text_overlap(
    text: str,
    bench_exact: Dict[str, Set[str]],
    bench_num_tpl: Dict[str, Set[str]],
    shingle_index: Dict[str, Set[Tuple[str, int]]],
    bench_docs: Dict[Tuple[str, int], str],
    jaccard_thresh: float = 0.40,
    containment_thresh: float = 0.60,
) -> Optional[Tuple[str, str, float]]:
    """Return `(matched_source, match_type, similarity_score)` if `text` overlaps any indexed holdout."""
    nq = norm_strict(text)
    if len(nq) < 10:
        return None

    # 1. Exact strict normalized match
    for b, eset in bench_exact.items():
        if nq in eset:
            return b, "exact_normalized", 1.0

    # 2. Numeric-stripped exact template match
    nq_num = norm_strict_num(text)
    if len(nq_num) >= 12:
        for b, nset in bench_num_tpl.items():
            if nq_num in nset:
                return b, "numeric_template_exact", 0.99

    # 3. High-recall 6-char shingle retrieval -> substring & 4-gram Jaccard/Containment
    cand_counts: Counter = Counter()
    q_shingles = {nq[p : p + 6] for p in range(0, len(nq) - 5)}
    for sh in q_shingles:
        hits = shingle_index.get(sh)
        if hits and len(hits) <= 500:
            for key in hits:
                cand_counts[key] += 1

    if not cand_counts:
        return None

    q4 = char_ngrams(nq, 4)
    ranked_cands = sorted(cand_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
    for key, shared in ranked_cands:
        if shared < 2:
            break
        b, _ = key
        ds = bench_docs[key]
        # Substring containment (either direction, min 12 chars)
        if len(nq) >= 12 and (nq in ds or (len(ds) >= 12 and ds in nq)):
            ratio = min(len(nq), len(ds)) / max(len(nq), len(ds))
            return b, "substring_containment", round(ratio, 4)
        d4 = char_ngrams(ds, 4)
        inter = len(q4 & d4)
        if inter == 0:
            continue
        jacc = inter / max(1, len(q4 | d4))
        cont = inter / max(1, min(len(q4), len(d4)))
        if jacc >= jaccard_thresh or cont >= containment_thresh:
            return b, "fuzzy_4gram_near_duplicate", round(max(jacc, cont), 4)
    return None


def _format_choices(choices_raw: str) -> str:
    s = str(choices_raw or "").strip()
    if not s:
        return ""
    try:
        d = ast.literal_eval(s)
        if isinstance(d, dict):
            return "\n".join(f"{k}. {v}" for k, v in d.items())
    except Exception:
        pass
    return s


def _build_step_audit_assistant(
    step_labels: List[int],
    knowledge_accuracy: List[Dict[str, Any]],
    trajectory_label: int,
    answer: str,
    model_answer: str,
    analysis: str,
) -> Tuple[str, Optional[int], str]:
    """Construct verified step-by-step audit response grounded strictly in A07 labels & analysis."""
    error_indices = [i + 1 for i, lbl in enumerate(step_labels) if int(lbl) == 0]
    first_err = error_indices[0] if error_indices else None
    has_err = bool(error_indices) or int(trajectory_label) == 0
    ans_matches = (answer == model_answer)

    if int(trajectory_label) == 0 and has_err:
        cat = "trajectory_and_step_error"
    elif has_err and not ans_matches:
        cat = "intermediate_step_error_wrong_answer"
    elif has_err and ans_matches:
        cat = "intermediate_step_error_lucky_answer"
    else:
        cat = "all_steps_verified_correct"

    lines: List[str] = []
    if has_err:
        lines.append(
            f"【轨迹审核结论】存在推理错误（整体轨迹标签={trajectory_label}；"
            f"共 {len(step_labels)} 步，错误步骤数={len(error_indices)}，首个错误步骤=第 {first_err} 步）。"
        )
    else:
        lines.append(
            f"【轨迹审核结论】全部推理步骤核验通过（整体轨迹标签={trajectory_label}；"
            f"共 {len(step_labels)} 步，错误步骤数=0）。"
        )

    lines.append(f"【步骤判定序列】{step_labels}（1=正确，0=存在逻辑或知识点错误）")
    lines.append("【逐步骤核查依据】")
    for idx, (lbl, ka_item) in enumerate(zip(step_labels, knowledge_accuracy), start=1):
        status_cn = "正确" if int(lbl) == 1 else "错误"
        reason = ""
        if isinstance(ka_item, dict):
            reason = str(ka_item.get("judge_reason", "")).strip()
        if not reason:
            reason = "该步骤推理符合金融知识点与逻辑要求。" if int(lbl) == 1 else "该步骤存在金融知识点偏差或逻辑推导错误。"
        lines.append(f"- 第 {idx} 步（{status_cn}）：{reason}")

    if not ans_matches:
        lines.append(
            f"【答案纠正】候选答案「{model_answer or '空'}」有误，核验后的正确答案为「{answer}」。"
        )
    else:
        if has_err:
            lines.append(
                f"【答案核验】尽管最终选项「{answer}」碰巧一致，但中间步骤（第 {error_indices} 步）存在错误，须以权威解析修正推理过程。"
            )
        else:
            lines.append(f"【答案核验】候选答案与核验正确答案一致，均为「{answer}」。")

    if analysis:
        lines.append(f"【权威解析依据】{analysis}")

    return "\n".join(lines), first_err, cat


def run_a07_curation() -> Dict[str, Any]:
    if not A07_PARQUET.exists():
        raise FileNotFoundError(f"Missing A07 parquet: {A07_PARQUET}")

    OUT_STEP_DIR.mkdir(parents=True, exist_ok=True)
    a07_bytes, a07_sha256 = sha256_file(A07_PARQUET)

    print("[A07 1/4] Indexing isolated eval benchmarks (G01-G05) and visible dev holdouts...", flush=True)
    bench_exact, bench_num_tpl, shingle_index, bench_docs, index_meta = load_isolated_eval_index()

    print("[A07 2/4] Screening all 4,969 A07 rows for eval/dev overlap and label consistency...", flush=True)
    tbl = pq.read_table(A07_PARQUET)
    n_rows = len(tbl)

    quarantined_rows: List[Dict[str, Any]] = []
    quarantine_reasons = Counter()
    overlap_by_source = Counter()
    overlap_by_match_type = Counter()
    clean_candidates: List[Dict[str, Any]] = []
    seen_qt_exact: Set[str] = set()

    for idx in range(n_rows):
        exam_name = str(tbl["名称"][idx].as_py() or "").strip()
        subject = str(tbl["科目"][idx].as_py() or "").strip()
        chapter = str(tbl["章节"][idx].as_py() or "").strip()
        task_cn = str(tbl["task"][idx].as_py() or "").strip()
        question = str(tbl["question"][idx].as_py() or "").strip()
        choices_raw = str(tbl["choices"][idx].as_py() or "").strip()
        answer = str(tbl["answer"][idx].as_py() or "").strip()
        analysis = str(tbl["analysis"][idx].as_py() or "").strip()
        trace = str(tbl["trace"][idx].as_py() or "").strip()
        model_answer = str(tbl["model_answer"][idx].as_py() or "").strip()
        traj_label = int(tbl["trajectory_label"][idx].as_py())

        q_sha = sha256(norm_strict(question).encode("utf-8")).hexdigest()

        # Check overlap on question AND (question + formatted choices)
        choices_fmt = _format_choices(choices_raw)
        hit = check_text_overlap(question, bench_exact, bench_num_tpl, shingle_index, bench_docs)
        if hit is None and choices_fmt:
            hit = check_text_overlap(f"{question} {choices_fmt}", bench_exact, bench_num_tpl, shingle_index, bench_docs)

        if hit is not None:
            matched_src, mtype, sim = hit
            reason = "eval_benchmark_overlap" if matched_src.startswith("G0") else "dev_or_holdout_overlap"
            quarantine_reasons[reason] += 1
            overlap_by_source[matched_src] += 1
            overlap_by_match_type[f"{matched_src}:{mtype}"] += 1
            # STRICT SAFETY: NEVER store any eval benchmark text in quarantine file!
            quarantined_rows.append({
                "source_id": "A07",
                "a07_row_index": idx,
                "a07_question_sha256": q_sha,
                "exam_name": exam_name,
                "subject": subject,
                "trajectory_label": traj_label,
                "quarantine_reason": reason,
                "matched_source": matched_src,
                "match_type": mtype,
                "similarity_score": sim,
            })
            continue

        # Parse step labels & knowledge_accuracy and enforce label consistency
        try:
            sl = json.loads(tbl["step_labels"][idx].as_py())
            ka = json.loads(tbl["knowledge_accuracy"][idx].as_py())
            if not isinstance(sl, list) or not sl or not isinstance(ka, list) or len(ka) != len(sl):
                raise ValueError("Mismatched step_labels and knowledge_accuracy")
            sl_int = [int(x) for x in sl]
        except Exception as exc:
            quarantine_reasons["malformed_step_labels"] += 1
            quarantined_rows.append({
                "source_id": "A07",
                "a07_row_index": idx,
                "a07_question_sha256": q_sha,
                "quarantine_reason": "malformed_step_labels",
                "error": str(exc),
            })
            continue

        if not question or not trace or not answer:
            quarantine_reasons["empty_required_field"] += 1
            quarantined_rows.append({
                "source_id": "A07",
                "a07_row_index": idx,
                "a07_question_sha256": q_sha,
                "quarantine_reason": "empty_required_field",
            })
            continue

        has_zero_step = any(x == 0 for x in sl_int)
        ans_match = (answer == model_answer)
        # Reject logically contradictory upstream annotations where ALL steps are labeled 1 yet traj==0 or answer!=model_answer
        if (not has_zero_step) and (traj_label == 0 or not ans_match):
            quarantine_reasons["label_contradiction_all_steps_1_but_wrong_traj_or_ans"] += 1
            quarantined_rows.append({
                "source_id": "A07",
                "a07_row_index": idx,
                "a07_question_sha256": q_sha,
                "exam_name": exam_name,
                "subject": subject,
                "trajectory_label": traj_label,
                "answer": answer,
                "model_answer": model_answer,
                "step_labels": sl_int,
                "quarantine_reason": "label_contradiction_all_steps_1_but_wrong_traj_or_ans",
            })
            continue

        qt_fp = stable_hash12(norm_text(question) + " ||| " + norm_text(trace))
        if qt_fp in seen_qt_exact:
            quarantine_reasons["exact_duplicate_question_trace"] += 1
            quarantined_rows.append({
                "source_id": "A07",
                "a07_row_index": idx,
                "a07_question_sha256": q_sha,
                "quarantine_reason": "exact_duplicate_question_trace",
            })
            continue
        seen_qt_exact.add(qt_fp)

        asst_content, first_err, step_cat = _build_step_audit_assistant(
            sl_int, ka, traj_label, answer, model_answer, analysis
        )

        user_parts = [
            f"【考试科目】{exam_name} / {subject}" + (f" / {chapter}" if chapter else "") + f"（{task_cn}）",
            f"【题干】{question}",
        ]
        if choices_fmt:
            user_parts.append(f"【选项】\n{choices_fmt}")
        user_parts.append(f"【候选推理轨迹】\n{trace}")
        user_parts.append(f"【候选最终答案】{model_answer or '未给出'}")
        user_parts.append("【审计任务】请逐步骤核查上述候选推理轨迹是否存在金融概念、计算或逻辑错误，定位首个错误步骤（如有），说明核查依据，并确认最终正确答案。")
        user_content = "\n\n".join(user_parts)

        clean_candidates.append({
            "orig_idx": idx,
            "exam_name": exam_name,
            "subject": subject,
            "chapter": chapter,
            "task_cn": task_cn,
            "question": question,
            "analysis": analysis,
            "answer": answer,
            "model_answer": model_answer,
            "trajectory_label": traj_label,
            "step_labels": sl_int,
            "first_error_step": first_err,
            "has_erroneous_step": has_zero_step,
            "step_category": step_cat,
            "user_content": user_content,
            "asst_content": asst_content,
        })

    print(f"[A07 3/4] Grouping {len(clean_candidates):,} clean A07 rows with Union-Find and splitting train/dev...", flush=True)
    # Group strictly by normalized question, numeric-stripped question template, AND analysis fingerprint
    uf = UnionFind()
    for i, c in enumerate(clean_candidates):
        ik = f"a07:{i}"
        uf.union(ik, f"q:{stable_hash12(norm_strict(c['question']))}")
        uf.union(ik, f"qtpl:{stable_hash12(norm_strict_num(c['question']))}")
        uf.union(ik, f"utpl:{stable_hash12(norm_num_template(c['user_content']))}")
        na = norm_strict(c["analysis"])
        if len(na) >= 30:
            uf.union(ik, f"ana:{stable_hash12(na)}")

    cc_sizes: Dict[str, int] = Counter()
    item_to_gid: Dict[int, str] = {}
    for i in range(len(clean_candidates)):
        root = uf.find(f"a07:{i}")
        gid = f"A07_grp_{stable_hash12(root)}"
        item_to_gid[i] = gid
        cc_sizes[gid] += 1

    group_splits = assign_group_splits(dict(cc_sizes), dev_ratio=0.15, salt="A07_step_verif_v3")

    train_rows: List[Dict[str, Any]] = []
    dev_rows: List[Dict[str, Any]] = []
    cat_counts_train = Counter()
    cat_counts_dev = Counter()
    exam_counts = Counter()

    for i, c in enumerate(clean_candidates):
        gid = item_to_gid[i]
        sp = group_splits[gid]
        exam_counts[c["exam_name"]] += 1
        (cat_counts_train if sp == "train" else cat_counts_dev)[c["step_category"]] += 1

        rec = {
            "schema_version": "sft_turn.v3",
            "sample_id": f"ext-A07-{c['orig_idx']:05d}",
            "source_id": "A07",
            "source_dataset": "DianJin-Fin-PRM-Data",
            "source_file_sha256": a07_sha256,
            "source_group_id": gid,
            "family_id": gid,
            "scenario_group_id": gid,
            "license": "Apache-2.0",
            "commercial_ok": True,
            "origin_type": "external_curated_public",
            "executable_on_platform": False,
            "split": sp,
            "domain_bucket": "error_detection_correction_exceptions",
            "platform_capabilities": ["金融大模型", "风险管理", "个性化投顾服务"],
            "user_turns": 1,
            "recompute_verified": False,
            "recompute_status": "step_label_consistency_verified",
            "supervise_roles": ["assistant"],
            "tools": [],
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是曜金智投的金融推理步骤审计助手。请逐步骤核查候选金融解题轨迹的逻辑严密性与知识点准确性，"
                        "准确定位首个错误步骤（若存在）、给出错误原因与修正依据，并确认最终正确结论。"
                    ),
                },
                {"role": "user", "content": c["user_content"]},
                {"role": "assistant", "content": c["asst_content"]},
            ],
            "calc_inputs": {},
            "recompute_detail": {
                "trajectory_label": c["trajectory_label"],
                "num_steps": len(c["step_labels"]),
                "num_error_steps": sum(1 for x in c["step_labels"] if x == 0),
                "first_error_step": c["first_error_step"],
                "has_erroneous_step": c["has_erroneous_step"],
                "step_labels": c["step_labels"],
                "answer_matches_model": c["answer"] == c["model_answer"],
            },
            "provenance": {
                "source_url": A07_SOURCE_URL,
                "source_row_index": c["orig_idx"],
                "exam_name": c["exam_name"],
                "subject": c["subject"],
                "chapter": c["chapter"],
                "question_type": c["task_cn"],
                "step_verification_category": c["step_category"],
                "eval_overlap_screened_against": [
                    "G01_FinMCP-Bench",
                    "G02_FinanceBench",
                    "G03_Fin-Eva",
                    "G04_CFBenchmark",
                    "G05_tau2-bench",
                    "curated_external_sft_dev",
                    "remediated_v2_dev",
                    "pilot_500_dev",
                    "pilot_500_eval_pilot",
                ],
                "eval_overlap_passed": True,
            },
        }
        (train_rows if sp == "train" else dev_rows).append(rec)

    # Assert 0 cross-split group / question / template leakage between A07 train and dev!
    tr_g = {r["source_group_id"] for r in train_rows}
    dv_g = {r["source_group_id"] for r in dev_rows}
    assert not (tr_g & dv_g), "A07 group leak!"
    tr_u = {norm_text(r["messages"][1]["content"]) for r in train_rows}
    dv_u = {norm_text(r["messages"][1]["content"]) for r in dev_rows}
    assert not (tr_u & dv_u), "A07 user prompt leak!"
    tr_tpl = {norm_num_template(u) for u in tr_u}
    dv_tpl = {norm_num_template(u) for u in dv_u}
    assert not (tr_tpl & dv_tpl), "A07 numeric template leak!"

    print("[A07 4/4] Writing step_verification outputs & A07_audit_report.json...", flush=True)
    tr_path = OUT_STEP_DIR / "A07_step_verification_train.jsonl"
    dv_path = OUT_STEP_DIR / "A07_step_verification_dev.jsonl"
    q_path = OUT_STEP_DIR / "A07_quarantined_overlap.jsonl"

    tr_n, tr_sha = write_jsonl(tr_path, train_rows)
    dv_n, dv_sha = write_jsonl(dv_path, dev_rows)
    q_n, q_sha = write_jsonl(q_path, quarantined_rows)

    audit_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_id": "A07",
        "source_dataset": "DianJin-Fin-PRM-Data",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "source_file": str(A07_PARQUET),
        "source_bytes": a07_bytes,
        "source_sha256": a07_sha256,
        "domain_bucket": "error_detection_correction_exceptions",
        "screening_policy": {
            "layers": [
                "exact_normalized",
                "numeric_template_exact",
                "substring_containment (min_len=12)",
                "fuzzy_4gram_near_duplicate (jaccard>=0.40 or containment>=0.60 via 6-char shingles)",
            ],
            "eval_text_exported": False,
            "holdouts_indexed": index_meta,
        },
        "counts": {
            "raw_rows": n_rows,
            "quarantined_total": q_n,
            "quarantined_eval_overlap": quarantine_reasons.get("eval_benchmark_overlap", 0),
            "quarantined_dev_holdout_overlap": quarantine_reasons.get("dev_or_holdout_overlap", 0),
            "quarantined_label_contradiction": quarantine_reasons.get("label_contradiction_all_steps_1_but_wrong_traj_or_ans", 0),
            "quarantined_duplicates_or_malformed": (
                quarantine_reasons.get("exact_duplicate_question_trace", 0)
                + quarantine_reasons.get("malformed_step_labels", 0)
                + quarantine_reasons.get("empty_required_field", 0)
            ),
            "kept_total": tr_n + dv_n,
            "kept_train": tr_n,
            "kept_dev": dv_n,
            "unique_source_groups": len(cc_sizes),
            "kept_with_erroneous_step": sum(1 for r in train_rows + dev_rows if r["recompute_detail"]["has_erroneous_step"]),
            "kept_trajectory_label_0": sum(1 for r in train_rows + dev_rows if r["recompute_detail"]["trajectory_label"] == 0),
            "kept_all_steps_correct": sum(1 for r in train_rows + dev_rows if not r["recompute_detail"]["has_erroneous_step"]),
        },
        "quarantine_breakdown": dict(quarantine_reasons),
        "overlap_by_benchmark": dict(overlap_by_source),
        "overlap_by_benchmark_and_type": dict(overlap_by_match_type),
        "kept_category_train": dict(cat_counts_train),
        "kept_category_dev": dict(cat_counts_dev),
        "kept_exam_distribution": dict(exam_counts),
        "cross_split_leakage": {
            "source_group_id_overlap": 0,
            "exact_user_prompt_overlap": 0,
            "numeric_template_overlap": 0,
            "g01_to_g05_overlap_in_kept": 0,
        },
        "output_manifest": {
            "step_verification/A07_step_verification_train.jsonl": {
                "rows": tr_n,
                "bytes": tr_path.stat().st_size,
                "sha256": tr_sha,
            },
            "step_verification/A07_step_verification_dev.jsonl": {
                "rows": dv_n,
                "bytes": dv_path.stat().st_size,
                "sha256": dv_sha,
            },
            "step_verification/A07_quarantined_overlap.jsonl": {
                "rows": q_n,
                "bytes": q_path.stat().st_size,
                "sha256": q_sha,
            },
        },
    }

    report_path = OUT_STEP_DIR / "A07_audit_report.json"
    report_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"A07 DONE! raw={n_rows:,}, quarantined={q_n:,} (eval_overlap={quarantine_reasons.get('eval_benchmark_overlap', 0)}, "
        f"contradiction={quarantine_reasons.get('label_contradiction_all_steps_1_but_wrong_traj_or_ans', 0)}), "
        f"kept_train={tr_n:,}, kept_dev={dv_n:,}",
        flush=True,
    )
    return audit_report


if __name__ == "__main__":
    run_a07_curation()
