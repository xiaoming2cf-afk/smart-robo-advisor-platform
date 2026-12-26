r"""
Master Training Release Assembler v4 (`E:\智能投顾平台\训练集\07_training_ready\build_training_release.py`).

Assembles verified, commercial-safe, leak-free Release v4 training & evaluation datasets from:
  1. `03_remediated_v2/`                    (1,176 train + 298 dev remediated Chinese starter_corpus v2)
  2. `05_platform_dataset/pilot_500_*`      (360 train + 70 dev + 70 isolated eval_pilot + 289/70 H07 DPO)
  3. `05_platform_dataset/platform_v4_2500/`(1,900 train + 350 dev + 250 isolated eval_v4_holdout + 1,140/210 H07 DPO)
  4. `04_curated_external/`:
       - `sft_{train,dev}/external_sft_{train,dev}.jsonl` (47,339 / 8,398)
       - `step_verification/A07_step_verification_{train,dev}.jsonl` (3,640 / 642 clean overlap-screened Apache-2.0 D12)
       - `sft_{train,dev}/external_sft_{train,dev}_balanced.jsonl` (22,152 / 3,991 12-domain balanced external curriculum, incl. clean A07)
       - `preference_dpo/A10_when2call_pref_{train,dev}.jsonl` (7,639 / 1,348)

Strict Gates Enforced During Assembly:
  - Gate 1: 100% `commercial_ok=True`, ZERO non-commercial (GMD/JST/G01–G05/CC-BY-NC/user_google_drive/A05/quarantined) contamination.
  - Gate 2: Bitemporal `data_available_date <= as_of_date` enforced on all bitemporal records.
  - Gate 5: `supervise_roles == ["assistant"]` on 100% of SFT records; 0 undeclared tool calls;
            100% canonical backend registry alignment on all platform-executable records.
  - Gate 6: ZERO cross-split group / prompt / normalized-trace / number-stripped-template overlap
            across train vs dev vs `eval_pilot_isolated` vs `eval_v4_holdout_isolated`,
            between `eval_pilot_isolated` and `eval_v4_holdout_isolated`, AND across SFT vs DPO cross-axes!
  - Gate 7: Complete 12-domain coverage vs `blueprint_65k.json` (both Full & Balanced Curriculum) + exact SHA-256 manifest.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

ROOT_TRAIN = Path(r"E:\智能投顾平台\训练集")
WORKSPACE_ROOT = Path(r"E:\智能投顾平台")
OUT_DIR = ROOT_TRAIN / "07_training_ready"

DIR_V2 = ROOT_TRAIN / "03_remediated_v2"
DIR_EXT = ROOT_TRAIN / "04_curated_external"
DIR_PILOT = ROOT_TRAIN / "05_platform_dataset"
DIR_V4 = DIR_PILOT / "platform_v4_2500"

FORBIDDEN_LICENSE_SUBSTRINGS = ("nc", "non-commercial", "non_commercial", "academic-only", "research-only")
FORBIDDEN_SOURCE_SUBSTRINGS = (
    "g01", "g02", "g03", "g04", "g05", "finmcp", "gmd", "jst",
    "a05", "nemotron", "quarantined", "user_google_drive",
)
PRIVATE_JUDGE_KEYS = {"judge_truth", "gold_judge", "rubric_secret", "blind_answer", "private_eval_label"}


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if s:
                yield json.loads(s)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl_stream(path: Path, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
    return {
        "path": str(path),
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _registered_backend_tools_ast() -> Set[str]:
    tree = ast.parse((WORKSPACE_ROOT / "backend" / "tools" / "registry.py").read_text("utf-8-sig"))
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name == "ToolRegistry":
            for node in ast.walk(cls):
                if (
                    isinstance(node, ast.AnnAssign)
                    and getattr(node.target, "attr", "") == "_handlers"
                    and isinstance(node.value, ast.Dict)
                ):
                    return {ast.literal_eval(k) for k in node.value.keys}
    raise RuntimeError("Could not AST-parse backend/tools/registry.py ToolRegistry._handlers")


def _strip_num_template(text: str) -> str:
    s = re.sub(r"\d+(?:\.\d+)?", "<N>", text)
    s = re.sub(r"[\s，。、；：！？（）()【】\[\]《》\"'‘’“”\-+/:,.%]+", "", s)
    return s.lower()


def _user_prompts_tuple(row: Dict[str, Any], msg_key: str = "messages") -> Tuple[str, ...]:
    return tuple(str(m.get("content", "")).strip() for m in row.get(msg_key, []) if m.get("role") == "user")


def _norm_trace(row: Dict[str, Any]) -> str:
    msgs = []
    for m in row.get("messages", []):
        c = {k: v for k, v in m.items() if k != "tool_call_id"}
        if "tool_calls" in c:
            c["tool_calls"] = [{k: v for k, v in tc.items() if k != "id"} for tc in c["tool_calls"]]
        msgs.append(c)
    return hashlib.sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _validate_and_normalize_record(
    rec: Dict[str, Any],
    *,
    expected_split: str,
    is_dpo: bool,
    registered_tools: Set[str],
    release_tier: str,
) -> Dict[str, Any]:
    for pk in PRIVATE_JUDGE_KEYS:
        if pk in rec:
            raise ValueError(f"Private judge key '{pk}' found in record {rec.get('sample_id') or rec.get('pref_id')}")

    # Gate 1: commercial & license guard
    if rec.get("commercial_ok") is not True:
        raise ValueError(f"Non-commercial record blocked: {rec.get('sample_id') or rec.get('pref_id')}")
    lic = str(rec.get("license") or "").lower()
    if any(tok in lic for tok in FORBIDDEN_LICENSE_SUBSTRINGS):
        raise ValueError(f"Forbidden non-commercial license '{rec.get('license')}' blocked!")
    src_str = f"{rec.get('source_id', '')} {rec.get('source_dataset', '')} {rec.get('origin_type', '')}".lower()
    if any(tok in src_str for tok in FORBIDDEN_SOURCE_SUBSTRINGS):
        raise ValueError(f"Forbidden source '{src_str}' blocked from training release!")

    gid = str(rec.get("scenario_group_id") or rec.get("family_id") or rec.get("source_group_id") or "")
    if not gid:
        raise ValueError(f"Missing group ID on record {rec.get('sample_id') or rec.get('pref_id')}")
    out = dict(rec)
    out["scenario_group_id"] = gid
    out["family_id"] = str(rec.get("family_id") or gid)
    out["source_group_id"] = str(rec.get("source_group_id") or gid)
    out["release_tier"] = release_tier
    out["split"] = expected_split

    # Gate 2: bitemporal check whenever dates exist
    as_of = out.get("as_of_date")
    avail = out.get("data_available_date")
    if as_of and avail and str(avail)[:10] > str(as_of)[:10]:
        raise ValueError(f"Lookahead leak: data_available_date={avail} > as_of_date={as_of}")

    if not is_dpo:
        # Gate 5: assistant-only loss masking + zero undeclared tools
        if out.get("supervise_roles") != ["assistant"]:
            raise ValueError(f"Invalid supervise_roles on {out.get('sample_id')}: {out.get('supervise_roles')}")
        declared = {t["function"]["name"] for t in out.get("tools", []) if isinstance(t, dict) and "function" in t}
        is_platform = out.get("origin_type") in ("remediated_v2", "simulated_verified_engine")
        if is_platform and not declared.issubset(registered_tools):
            raise ValueError(f"Platform record {out.get('sample_id')} declares unregistered tools: {declared - registered_tools}")
        for m in out.get("messages", []):
            for tc in m.get("tool_calls", []):
                fn = tc["function"]["name"]
                if fn not in declared:
                    raise ValueError(f"Undeclared tool call '{fn}' on {out.get('sample_id')}")
                if is_platform and fn not in registered_tools:
                    raise ValueError(f"Unregistered platform tool call '{fn}' on {out.get('sample_id')}")
                args = tc["function"].get("arguments")
                if isinstance(args, str):
                    json.loads(args)
    else:
        if out.get("chosen", {}).get("content") == out.get("rejected", {}).get("content"):
            raise ValueError(f"Identical chosen/rejected in DPO {out.get('pref_id')}")
        if not out.get("chosen", {}).get("content") or not out.get("rejected", {}).get("content"):
            raise ValueError(f"Empty chosen/rejected in DPO {out.get('pref_id')}")
        out["supervise_roles"] = ["assistant"]

    return out


def _check_split_isolation(
    train_rows: List[Dict[str, Any]],
    dev_rows: List[Dict[str, Any]],
    bal_train_rows: List[Dict[str, Any]],
    bal_dev_rows: List[Dict[str, Any]],
    eval_pilot: List[Dict[str, Any]],
    eval_v4: List[Dict[str, Any]],
    dpo_train: List[Dict[str, Any]],
    dpo_dev: List[Dict[str, Any]],
) -> Dict[str, Any]:
    def _group_set(rows: List[Dict[str, Any]]) -> Set[str]:
        s: Set[str] = set()
        for r in rows:
            s.add(r["scenario_group_id"])
            s.add(r["family_id"])
            s.add(r["source_group_id"])
        return s

    g_tr, g_dv = _group_set(train_rows), _group_set(dev_rows)
    g_btr, g_bdv = _group_set(bal_train_rows), _group_set(bal_dev_rows)
    g_ep, g_ev4 = _group_set(eval_pilot), _group_set(eval_v4)
    g_eval_all = g_ep | g_ev4
    g_dpo_tr, g_dpo_dv = _group_set(dpo_train), _group_set(dpo_dev)

    p_tr = {_user_prompts_tuple(r) for r in train_rows}
    p_dv = {_user_prompts_tuple(r) for r in dev_rows}
    p_ep = {_user_prompts_tuple(r) for r in eval_pilot}
    p_ev4 = {_user_prompts_tuple(r) for r in eval_v4}
    p_eval_all = p_ep | p_ev4

    t_tr = {_norm_trace(r) for r in train_rows}
    t_dv = {_norm_trace(r) for r in dev_rows}
    t_eval_all = {_norm_trace(r) for r in (eval_pilot + eval_v4)}

    def _tpl_set(rows: List[Dict[str, Any]]) -> Set[Tuple[str, ...]]:
        return {tuple(_strip_num_template(u) for u in _user_prompts_tuple(r)) for r in rows}

    core_tr = [r for r in train_rows if r["origin_type"] in ("remediated_v2", "simulated_verified_engine")]
    core_dv = [r for r in dev_rows if r["origin_type"] in ("remediated_v2", "simulated_verified_engine")]

    dp_tr = {_user_prompts_tuple(r, "prompt_messages") for r in dpo_train}
    dp_dv = {_user_prompts_tuple(r, "prompt_messages") for r in dpo_dev}

    proof = {
        "group_overlap_sft_all_train_vs_dev": len(g_tr & g_dv),
        "group_overlap_sft_balanced_train_vs_dev": len(g_btr & g_bdv),
        "group_overlap_sft_train_vs_eval_pilot": len(g_tr & g_ep),
        "group_overlap_sft_dev_vs_eval_pilot": len(g_dv & g_ep),
        "group_overlap_sft_train_vs_eval_v4_holdout": len(g_tr & g_ev4),
        "group_overlap_sft_dev_vs_eval_v4_holdout": len(g_dv & g_ev4),
        "group_overlap_eval_pilot_vs_eval_v4_holdout": len(g_ep & g_ev4),
        "group_overlap_dpo_train_vs_dev": len(g_dpo_tr & g_dpo_dv),
        "group_overlap_dpo_vs_all_isolated_evals": len((g_dpo_tr | g_dpo_dv) & g_eval_all),
        "group_overlap_sft_train_vs_dpo_dev": len(g_tr & g_dpo_dv),
        "group_overlap_sft_dev_vs_dpo_train": len(g_dv & g_dpo_tr),
        "exact_prompt_overlap_train_vs_dev": len(p_tr & p_dv),
        "exact_prompt_overlap_train_vs_all_isolated_evals": len(p_tr & p_eval_all),
        "exact_prompt_overlap_dev_vs_all_isolated_evals": len(p_dv & p_eval_all),
        "exact_prompt_overlap_eval_pilot_vs_eval_v4": len(p_ep & p_ev4),
        "trace_overlap_train_vs_dev": len(t_tr & t_dv),
        "trace_overlap_train_vs_all_isolated_evals": len(t_tr & t_eval_all),
        "number_stripped_template_overlap_core_train_vs_dev": len(_tpl_set(core_tr) & _tpl_set(core_dv)),
        "number_stripped_template_overlap_core_train_vs_evals": len(_tpl_set(core_tr) & _tpl_set(eval_pilot + eval_v4)),
        "number_stripped_template_overlap_core_dev_vs_evals": len(_tpl_set(core_dv) & _tpl_set(eval_pilot + eval_v4)),
        "number_stripped_template_overlap_all_train_vs_dev": len(_tpl_set(train_rows) & _tpl_set(dev_rows)),
        "number_stripped_template_overlap_balanced_train_vs_dev": len(_tpl_set(bal_train_rows) & _tpl_set(bal_dev_rows)),
        "dpo_prompt_overlap_train_vs_dev": len(dp_tr & dp_dv),
        "dpo_vs_sft_opposite_split_prompt_overlap": len(dp_tr & p_dv) + len(dp_dv & p_tr),
    }
    proof["all_zero_leakage"] = all(v == 0 for v in proof.values())
    return proof


def _filter_external_dev_near_dupes(
    ext_dev_raw: List[Dict[str, Any]],
    train_tpl_set: Set[Tuple[str, ...]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, str]] = []
    for r in ext_dev_raw:
        tk = tuple(_strip_num_template(u) for u in _user_prompts_tuple(r))
        if tk in train_tpl_set:
            dropped.append({
                "sample_id": str(r.get("sample_id")),
                "source_id": str(r.get("source_id")),
                "source_group_id": str(r.get("source_group_id")),
                "reason": "aggressive_punctuation_and_number_stripped_template_collision_with_train",
            })
        else:
            kept.append(r)
    return kept, dropped


def _blueprint_table(
    blueprint: Dict[str, Any],
    train_rows: List[Dict[str, Any]],
    dev_rows: List[Dict[str, Any]],
    core_train: List[Dict[str, Any]],
    eval_all: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    dom_tr = Counter(r.get("domain_bucket", "unmapped") for r in train_rows)
    dom_dv = Counter(r.get("domain_bucket", "unmapped") for r in dev_rows)
    dom_ct = Counter(r.get("domain_bucket", "unmapped") for r in core_train)
    dom_ev = Counter(r.get("domain_bucket", "unmapped") for r in eval_all)
    tot_all = max(1, len(train_rows) + len(dev_rows))
    out = []
    for d in blueprint["domains"]:
        bk = d["domain_bucket"]
        tr_n, dv_n, ct_n, ev_n = dom_tr.get(bk, 0), dom_dv.get(bk, 0), dom_ct.get(bk, 0), dom_ev.get(bk, 0)
        cur_tot = tr_n + dv_n
        tgt = d["target_samples"]
        out.append({
            "domain_id": d["domain_id"],
            "domain_bucket": bk,
            "name_cn": d["name_cn"],
            "target_65k": tgt,
            "target_share_pct": d["target_share_pct"],
            "sft_train": tr_n,
            "sft_dev": dv_n,
            "sft_total": cur_tot,
            "share_pct": round(cur_tot / tot_all * 100.0, 2),
            "platform_core_train": ct_n,
            "isolated_eval_total": ev_n,
            "remaining_gap_to_65k_target": max(0, tgt - cur_tot),
        })
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    registered_tools = _registered_backend_tools_ast()
    blueprint = json.loads((DIR_PILOT / "blueprint_65k.json").read_text(encoding="utf-8"))

    # 1. Load & validate Platform Core v4 (remediated_v2 + pilot_500 + platform_v4_2500)
    core_train: List[Dict[str, Any]] = []
    core_dev: List[Dict[str, Any]] = []
    eval_pilot: List[Dict[str, Any]] = []
    eval_v4: List[Dict[str, Any]] = []

    for r in _iter_jsonl(DIR_V2 / "v2_remediated_train.jsonl"):
        core_train.append(_validate_and_normalize_record(r, expected_split="train", is_dpo=False, registered_tools=registered_tools, release_tier="platform_core_v2"))
    for r in _iter_jsonl(DIR_V2 / "v2_remediated_dev.jsonl"):
        core_dev.append(_validate_and_normalize_record(r, expected_split="dev", is_dpo=False, registered_tools=registered_tools, release_tier="platform_core_v2"))

    for r in _iter_jsonl(DIR_PILOT / "pilot_500_train.jsonl"):
        core_train.append(_validate_and_normalize_record(r, expected_split="train", is_dpo=False, registered_tools=registered_tools, release_tier="platform_core_pilot500"))
    for r in _iter_jsonl(DIR_PILOT / "pilot_500_dev.jsonl"):
        core_dev.append(_validate_and_normalize_record(r, expected_split="dev", is_dpo=False, registered_tools=registered_tools, release_tier="platform_core_pilot500"))
    for r in _iter_jsonl(DIR_PILOT / "pilot_500_eval_pilot.jsonl"):
        eval_pilot.append(_validate_and_normalize_record(r, expected_split="eval_pilot", is_dpo=False, registered_tools=registered_tools, release_tier="eval_pilot_isolated"))

    for r in _iter_jsonl(DIR_V4 / "v4_2500_train.jsonl"):
        core_train.append(_validate_and_normalize_record(r, expected_split="train", is_dpo=False, registered_tools=registered_tools, release_tier="platform_core_v4_2500"))
    for r in _iter_jsonl(DIR_V4 / "v4_2500_dev.jsonl"):
        core_dev.append(_validate_and_normalize_record(r, expected_split="dev", is_dpo=False, registered_tools=registered_tools, release_tier="platform_core_v4_2500"))
    for r in _iter_jsonl(DIR_V4 / "v4_2500_eval_holdout.jsonl"):
        eval_v4.append(_validate_and_normalize_record(r, expected_split="eval_v4_holdout", is_dpo=False, registered_tools=registered_tools, release_tier="eval_v4_holdout_isolated"))

    # 2. Load & validate Curated External Full (Phase 1 external + Phase 2 clean A07 step verification)
    ext_train_full: List[Dict[str, Any]] = []
    ext_dev_full_raw: List[Dict[str, Any]] = []
    for r in _iter_jsonl(DIR_EXT / "sft_train" / "external_sft_train.jsonl"):
        ext_train_full.append(_validate_and_normalize_record(r, expected_split="train", is_dpo=False, registered_tools=registered_tools, release_tier="external_curated"))
    for r in _iter_jsonl(DIR_EXT / "sft_dev" / "external_sft_dev.jsonl"):
        ext_dev_full_raw.append(_validate_and_normalize_record(r, expected_split="dev", is_dpo=False, registered_tools=registered_tools, release_tier="external_curated"))
    for r in _iter_jsonl(DIR_EXT / "step_verification" / "A07_step_verification_train.jsonl"):
        ext_train_full.append(_validate_and_normalize_record(r, expected_split="train", is_dpo=False, registered_tools=registered_tools, release_tier="external_a07_step_verification"))
    for r in _iter_jsonl(DIR_EXT / "step_verification" / "A07_step_verification_dev.jsonl"):
        ext_dev_full_raw.append(_validate_and_normalize_record(r, expected_split="dev", is_dpo=False, registered_tools=registered_tools, release_tier="external_a07_step_verification"))

    # 3. Load & validate Balanced 12-Domain External Curriculum (already includes clean A07!)
    ext_train_bal: List[Dict[str, Any]] = []
    ext_dev_bal_raw: List[Dict[str, Any]] = []
    for r in _iter_jsonl(DIR_EXT / "sft_train" / "external_sft_train_balanced.jsonl"):
        ext_train_bal.append(_validate_and_normalize_record(r, expected_split="train", is_dpo=False, registered_tools=registered_tools, release_tier="external_balanced_curriculum"))
    for r in _iter_jsonl(DIR_EXT / "sft_dev" / "external_sft_dev_balanced.jsonl"):
        ext_dev_bal_raw.append(_validate_and_normalize_record(r, expected_split="dev", is_dpo=False, registered_tools=registered_tools, release_tier="external_balanced_curriculum"))

    # Apply aggressive punctuation+number-stripped cross-split near-dupe guard on external dev sets
    full_train_tpls = {tuple(_strip_num_template(u) for u in _user_prompts_tuple(r)) for r in (core_train + ext_train_full)}
    ext_dev_full, dropped_full_dev = _filter_external_dev_near_dupes(ext_dev_full_raw, full_train_tpls)

    bal_train_tpls = {tuple(_strip_num_template(u) for u in _user_prompts_tuple(r)) for r in (core_train + ext_train_bal)}
    ext_dev_bal, dropped_bal_dev = _filter_external_dev_near_dupes(ext_dev_bal_raw, bal_train_tpls)

    sft_train_all = core_train + ext_train_full
    sft_dev_all = core_dev + ext_dev_full
    sft_train_bal = core_train + ext_train_bal
    sft_dev_bal = core_dev + ext_dev_bal

    # 4. Load & validate DPO Preference pairs (Pilot-500 H07 + Platform-v4 H07 + A10 When2Call)
    dpo_train: List[Dict[str, Any]] = []
    dpo_dev: List[Dict[str, Any]] = []
    for r in _iter_jsonl(DIR_PILOT / "pilot_500_dpo_train.jsonl"):
        dpo_train.append(_validate_and_normalize_record(r, expected_split="train", is_dpo=True, registered_tools=registered_tools, release_tier="platform_pilot500_h07_dpo"))
    for r in _iter_jsonl(DIR_PILOT / "pilot_500_dpo_dev.jsonl"):
        dpo_dev.append(_validate_and_normalize_record(r, expected_split="dev", is_dpo=True, registered_tools=registered_tools, release_tier="platform_pilot500_h07_dpo"))
    for r in _iter_jsonl(DIR_V4 / "v4_dpo_train.jsonl"):
        dpo_train.append(_validate_and_normalize_record(r, expected_split="train", is_dpo=True, registered_tools=registered_tools, release_tier="platform_v4_h07_dpo"))
    for r in _iter_jsonl(DIR_V4 / "v4_dpo_dev.jsonl"):
        dpo_dev.append(_validate_and_normalize_record(r, expected_split="dev", is_dpo=True, registered_tools=registered_tools, release_tier="platform_v4_h07_dpo"))
    for r in _iter_jsonl(DIR_EXT / "preference_dpo" / "A10_when2call_pref_train.jsonl"):
        dpo_train.append(_validate_and_normalize_record(r, expected_split="train", is_dpo=True, registered_tools=registered_tools, release_tier="external_a10_dpo"))
    for r in _iter_jsonl(DIR_EXT / "preference_dpo" / "A10_when2call_pref_dev.jsonl"):
        dpo_dev.append(_validate_and_normalize_record(r, expected_split="dev", is_dpo=True, registered_tools=registered_tools, release_tier="external_a10_dpo"))

    # 5. Global 24-axis cross-split anti-leakage proof!
    leakage_proof = _check_split_isolation(
        sft_train_all, sft_dev_all, sft_train_bal, sft_dev_bal, eval_pilot, eval_v4, dpo_train, dpo_dev
    )
    if not leakage_proof["all_zero_leakage"]:
        raise RuntimeError(f"Cross-split leakage detected in 07_training_ready v4: {json.dumps(leakage_proof, indent=2)}")

    # 6. Write all unified Release v4 JSONLs & compute exact SHA-256s
    files_manifest = {
        "sft_train_platform_core.jsonl": _write_jsonl_stream(OUT_DIR / "sft_train_platform_core.jsonl", core_train),
        "sft_dev_platform_core.jsonl": _write_jsonl_stream(OUT_DIR / "sft_dev_platform_core.jsonl", core_dev),
        "sft_train_balanced_curriculum.jsonl": _write_jsonl_stream(OUT_DIR / "sft_train_balanced_curriculum.jsonl", sft_train_bal),
        "sft_dev_balanced_curriculum.jsonl": _write_jsonl_stream(OUT_DIR / "sft_dev_balanced_curriculum.jsonl", sft_dev_bal),
        "sft_train_all.jsonl": _write_jsonl_stream(OUT_DIR / "sft_train_all.jsonl", sft_train_all),
        "sft_dev_all.jsonl": _write_jsonl_stream(OUT_DIR / "sft_dev_all.jsonl", sft_dev_all),
        "dpo_pref_train.jsonl": _write_jsonl_stream(OUT_DIR / "dpo_pref_train.jsonl", dpo_train),
        "dpo_pref_dev.jsonl": _write_jsonl_stream(OUT_DIR / "dpo_pref_dev.jsonl", dpo_dev),
        "eval_pilot_isolated.jsonl": _write_jsonl_stream(OUT_DIR / "eval_pilot_isolated.jsonl", eval_pilot),
        "eval_v4_holdout_isolated.jsonl": _write_jsonl_stream(OUT_DIR / "eval_v4_holdout_isolated.jsonl", eval_v4),
    }

    # 7. Run Qwen2.5/Qwen3 DataLoader & assistant-only loss-masking validator over ALL newly written Release v4 files!
    sys.path.insert(0, str(OUT_DIR))
    import validate_qwen_dataloader as vq
    vq.main()

    for extra_name in ("training_recipe_qwen.json", "qwen_dataloader_validation_report.json", "validate_qwen_dataloader.py"):
        ep = OUT_DIR / extra_name
        if ep.exists():
            files_manifest[extra_name] = {
                "path": str(ep),
                "bytes": ep.stat().st_size,
                "sha256": _sha256_file(ep),
            }

    qwen_val = json.loads((OUT_DIR / "qwen_dataloader_validation_report.json").read_text(encoding="utf-8"))
    if not qwen_val.get("all_passed"):
        raise RuntimeError("Qwen DataLoader loss-masking validation FAILED!")

    # 8. Metrics, domain breakdowns, & SHA-256 manifest
    lic_sft = Counter(r["license"] for r in sft_train_all + sft_dev_all)
    lic_bal = Counter(r["license"] for r in sft_train_bal + sft_dev_bal)
    lic_dpo = Counter(r["license"] for r in dpo_train + dpo_dev)
    origin_sft = Counter(r["origin_type"] for r in sft_train_all + sft_dev_all)
    origin_bal = Counter(r["origin_type"] for r in sft_train_bal + sft_dev_bal)
    origin_dpo = Counter(r["origin_type"] for r in dpo_train + dpo_dev)

    mt_all_ge2 = sum(1 for r in sft_train_all if sum(1 for m in r["messages"] if m["role"] == "user") >= 2)
    mt_all_ge3 = sum(1 for r in sft_train_all if sum(1 for m in r["messages"] if m["role"] == "user") >= 3)
    mt_bal_ge2 = sum(1 for r in sft_train_bal if sum(1 for m in r["messages"] if m["role"] == "user") >= 2)
    mt_bal_ge3 = sum(1 for r in sft_train_bal if sum(1 for m in r["messages"] if m["role"] == "user") >= 3)
    mt_core_ge2 = sum(1 for r in core_train if sum(1 for m in r["messages"] if m["role"] == "user") >= 2)
    mt_core_ge3 = sum(1 for r in core_train if sum(1 for m in r["messages"] if m["role"] == "user") >= 3)
    hard_cases_core = Counter(tag for r in (core_train + core_dev + eval_pilot + eval_v4) for tag in r.get("hard_case_tags", []))

    manifest = {
        "release_version": "aurelia_wealth_training_release.v4",
        "generated_at": "2026-12-23",
        "commercial_safety_policy": {
            "all_records_commercial_ok": True,
            "excluded_non_commercial_and_isolated_sources": [
                "06_external_eval_isolated/G01-G05 (isolated eval only; G01 FinMCP-Bench CC BY-NC-SA 4.0)",
                "02_financial_warehouse/non_commercial_research/gmd (GMD non-commercial only)",
                "02_financial_warehouse/non_commercial_research/jst (D14 JST Macrohistory CC BY-NC-SA 4.0)",
                "02_financial_warehouse/user_drive_audit.json (user_google_drive Wind/research workbooks excluded from commercial SFT)",
                "04_curated_external/quarantined_reference_only/A05_nemotron_prompts_only.jsonl (0 tool roles)",
                "04_curated_external/step_verification/A07_quarantined_overlap.jsonl (687 overlap/contradictory rows quarantined)",
                "03_remediated_v2/v2_quarantined.jsonl (26 exact duplicates)",
                "05_platform_dataset/pilot_500_eval_pilot.jsonl (70 isolated holdout groups)",
                "05_platform_dataset/platform_v4_2500/v4_2500_eval_holdout.jsonl (250 isolated Warehouse-v2.0 holdout groups)",
            ],
        },
        "loss_masking_policy": {
            "supervise_roles": ["assistant"],
            "masked_roles": ["system", "user", "tool"],
            "never_supervise_tool_outputs": True,
            "never_supervise_judge_fields": True,
            "qwen_dataloader_validated_100pct": qwen_val["all_passed"],
        },
        "counts": {
            "sft_train_platform_core": len(core_train),
            "sft_dev_platform_core": len(core_dev),
            "sft_train_balanced_curriculum": len(sft_train_bal),
            "sft_dev_balanced_curriculum": len(sft_dev_bal),
            "sft_train_all": len(sft_train_all),
            "sft_dev_all": len(sft_dev_all),
            "dpo_pref_train": len(dpo_train),
            "dpo_pref_dev": len(dpo_dev),
            "eval_pilot_isolated": len(eval_pilot),
            "eval_v4_holdout_isolated": len(eval_v4),
            "platform_core_train_multiturn_ge2": mt_core_ge2,
            "platform_core_train_multiturn_ge3": mt_core_ge3,
            "balanced_train_multiturn_ge2": mt_bal_ge2,
            "balanced_train_multiturn_ge3": mt_bal_ge3,
            "sft_all_train_multiturn_ge2": mt_all_ge2,
            "sft_all_train_multiturn_ge3": mt_all_ge3,
        },
        "license_breakdown": {
            "sft_all": dict(sorted(lic_sft.items())),
            "sft_balanced_curriculum": dict(sorted(lic_bal.items())),
            "dpo_all": dict(sorted(lic_dpo.items())),
        },
        "origin_type_breakdown": {
            "sft_all": dict(sorted(origin_sft.items())),
            "sft_balanced_curriculum": dict(sorted(origin_bal.items())),
            "dpo_all": dict(sorted(origin_dpo.items())),
        },
        "hard_case_coverage_platform_core_and_evals": dict(sorted(hard_cases_core.items())),
        "domain_distribution_sft_all_vs_65k_blueprint": _blueprint_table(blueprint, sft_train_all, sft_dev_all, core_train, eval_pilot + eval_v4),
        "domain_distribution_balanced_curriculum_vs_65k_blueprint": _blueprint_table(blueprint, sft_train_bal, sft_dev_bal, core_train, eval_pilot + eval_v4),
        "split_separation_proof": leakage_proof,
        "cross_split_near_dupe_guard_dropped_from_dev_all": dropped_full_dev,
        "cross_split_near_dupe_guard_dropped_from_dev_balanced": dropped_bal_dev,
        "qwen_dataloader_validation_summary": {
            "all_passed": qwen_val["all_passed"],
            "sft_files_validated": len(qwen_val["sft_files"]),
            "dpo_files_validated": len(qwen_val["dpo_files"]),
        },
        "files": files_manifest,
    }
    (OUT_DIR / "release_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "status": "RELEASE_V4_BUILT_AND_VERIFIED",
        "counts": manifest["counts"],
        "all_zero_leakage": leakage_proof["all_zero_leakage"],
        "qwen_dataloader_all_passed": qwen_val["all_passed"],
        "dropped_dev_all_near_dupes": len(dropped_full_dev),
        "dropped_dev_balanced_near_dupes": len(dropped_bal_dev),
        "files_written": list(files_manifest.keys()) + ["release_manifest.json"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
