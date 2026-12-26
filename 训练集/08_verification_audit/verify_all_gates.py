"""Independent 7-Gate Verification Suite for E:\\智能投顾平台\\训练集\\.

Usage:
    python -B verify_all_gates.py --stage public_external
    python -B verify_all_gates.py --stage warehouse
    python -B verify_all_gates.py --stage remediated_v2
    python -B verify_all_gates.py --stage curated_external
    python -B verify_all_gates.py --stage platform_dataset
    python -B verify_all_gates.py --stage training_ready
    python -B verify_all_gates.py --stage all --json-out gate_results.json

NEVER modifies any builder directory or repo file.
NEVER opens sealed/blind test files or judge files.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from verifier_core import (
    AUDIT_DIR,
    BASELINE_JSON,
    CATALOG_CSV,
    CSRC_SALES_FEE_NEW_RULE_DATE,
    DATASET_ROOT,
    EXPECTED_35_ETFS,
    EXPECTED_65K_BLUEPRINT_QUOTAS,
    EXPECTED_PILOT_BUCKETS,
    FORBIDDEN_JUDGE_KEYS,
    FORBIDDEN_NONCOMM_OR_EVAL_PATTERNS,
    MANDATORY_10_HARD_SCENARIOS,
    OFFICIAL_ETF_FEE_CUTOFFS,
    PUBLIC_TRAINING_IDS,
    REPO_ROOT,
    SGOV_INCEPTION_DATE,
    US_T1_SETTLEMENT_DATE,
    assistant_messages,
    build_raw_finqa_convfinqa_index,
    build_raw_tatqa_index,
    char_ngrams,
    eval_finqa_program,
    eval_tatqa_derivation,
    eval_tatqa_derivation_candidates,
    exact_qa_fingerprint,
    expected_etf_fee_bps,
    extract_as_of_date,
    extract_group_ids,
    extract_iso_date,
    extract_primary_group_id,
    extract_sample_id,
    get_messages,
    jaccard_sim,
    load_catalog_rows,
    load_jsonl,
    normalize_prompt_text,
    normalized_trace_fingerprint,
    parse_registry_ast,
    recompute_cash_gap_independent,
    recompute_portfolio_constraints_independent,
    recompute_shock_independent,
    round_half_up_int,
    sha256_file,
    strip_numbers_to_template,
    tatqa_values_match,
    to_decimal,
    tool_messages,
    user_messages,
)


from verify_phase2_ext import (
    audit_eval_harness_and_dataloader,
    audit_external_phase2,
    audit_warehouse_v2,
    audit_wave3_raw,
    build_isolated_eval_fingerprints,
    check_record_phase2_bitemporal,
    scan_for_leaked_secrets,
)


def make_result(gate: str) -> Dict[str, Any]:
    return {
        "gate": gate,
        "status": "PASS",
        "checks": {},
        "defects": [],
        "warnings": [],
    }


def add_defect(res: Dict[str, Any], owner: str, file_path: str, sample_id: str, detail: str) -> None:
    res["status"] = "FAIL"
    res["defects"].append({
        "owner": owner,
        "file": file_path,
        "sample_id": sample_id,
        "detail": detail,
    })


def add_warning(res: Dict[str, Any], owner: str, file_path: str, detail: str) -> None:
    res["warnings"].append({
        "owner": owner,
        "file": file_path,
        "detail": detail,
    })


def _collect_jsonl_files(root: Path, exclude_names: Sequence[str] = ()) -> List[Path]:
    if not root.exists():
        return []
    out = []
    for p in sorted(root.rglob("*.jsonl")):
        low = str(p).lower()
        if any(ex.lower() in low for ex in exclude_names):
            continue
        out.append(p)
    return out


def _scan_record_for_forbidden_isolation(row: Dict[str, Any], file_path: str, sample_id: str, is_sft: bool) -> List[str]:
    issues: List[str] = []
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}

    # Check commercial / non-commercial flags
    for container in (row, meta, prov):
        if container.get("commercial_ok") is False or container.get("commercial_use_allowed") is False:
            issues.append("commercial_ok=False inside commercial training split")
        if container.get("non_commercial_only") is True:
            issues.append("non_commercial_only=True inside commercial training split")

    # Check license & source fields for forbidden non-commercial / eval contamination
    check_fields = []
    for container in (row, meta, prov):
        for k in ("source_id", "source_origin", "origin_type", "source", "sourceKind", "license", "license_scope", "dataset", "split", "source_file"):
            if container.get(k) is not None:
                check_fields.append(f"{k}={container.get(k)}")
    joined = " | ".join(check_fields).lower()
    for pat in FORBIDDEN_NONCOMM_OR_EVAL_PATTERNS:
        if pat in joined:
            issues.append(f"forbidden pattern {pat!r} found in provenance ({joined[:160]})")

    if is_sft:
        for container in (row, meta, prov):
            sid = str(container.get("source_id") or "").upper()
            if sid in {"A05", "A10"}:
                issues.append(f"source_id={sid} must NOT be placed in SFT split")

    # Check forbidden judge keys at top level or metadata
    for k in row.keys():
        if k.lower() in FORBIDDEN_JUDGE_KEYS:
            issues.append(f"forbidden private judge key {k!r} leaked into training record")
    for k in meta.keys():
        if k.lower() in FORBIDDEN_JUDGE_KEYS:
            issues.append(f"forbidden private judge key metadata.{k!r} leaked into training record")

    return issues


def _check_required_provenance(row: Dict[str, Any]) -> List[str]:
    missing: List[str] = []
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}

    def has_any(*keys: str) -> bool:
        for container in (row, meta, prov):
            for k in keys:
                v = container.get(k)
                if v is not None and str(v).strip():
                    return True
        return False

    if not has_any("source_id", "source_origin", "sourceKind", "dataset"):
        missing.append("source_id/source_origin")
    if not has_any("license", "license_scope"):
        missing.append("license")
    if not has_any("origin_type", "source_origin", "sourceKind"):
        missing.append("origin_type")
    return missing


# ---------------------------------------------------------------------------
# GATE 1: Provenance, SHA-256 & License Isolation
# ---------------------------------------------------------------------------

def run_gate1(scope: str = "all") -> Dict[str, Any]:
    res = make_result("Gate 1 — Provenance, SHA-256 & License Isolation")
    catalog = load_catalog_rows()

    if scope in ("all", "public_external"):
        pub_dir = DATASET_ROOT / "01_raw_external" / "public_training"
        pub_stats: Dict[str, Any] = {}
        for item_id in PUBLIC_TRAINING_IDS:
            cat = catalog[item_id]
            fname = cat["建议保存名"]
            exp_bytes = int(cat["核验字节数"])
            exp_sha = cat["核验SHA256"].lower()
            fpath = pub_dir / fname
            if not fpath.is_file():
                add_defect(res, "@public-fetcher", str(fpath), item_id, f"Missing required public training file {fname}")
                pub_stats[item_id] = {"ok": False, "reason": "missing"}
                continue
            act_bytes, act_sha = sha256_file(fpath)
            ok = (act_bytes == exp_bytes and act_sha == exp_sha)
            pub_stats[item_id] = {"ok": ok, "bytes": act_bytes, "sha256": act_sha}
            if not ok:
                add_defect(
                    res, "@public-fetcher", str(fpath), item_id,
                    f"Byte/SHA-256 mismatch: expected ({exp_bytes}, {exp_sha}), got ({act_bytes}, {act_sha})",
                )
        res["checks"]["public_training_8_files"] = pub_stats

        # Check fee notice PDFs magic bytes
        fee_dir = DATASET_ROOT / "01_raw_external" / "fee_notices"
        pdf_checks = {}
        if fee_dir.is_dir():
            for pdf in sorted(fee_dir.glob("*.pdf")):
                head = pdf.read_bytes()[:5]
                ok = head == b"%PDF-"
                pdf_checks[pdf.name] = {"is_pdf": ok, "bytes": pdf.stat().st_size}
                if not ok:
                    add_defect(res, "@public-fetcher", str(pdf), pdf.name, f"Invalid PDF magic header: {head!r}")
        else:
            add_defect(res, "@public-fetcher", str(fee_dir), "fee_notices", "Missing 01_raw_external/fee_notices directory")
        res["checks"]["fee_notice_pdfs"] = pdf_checks

        # Check provenance_manifest.json disk integrity
        prov_path = DATASET_ROOT / "01_raw_external" / "provenance_manifest.json"
        if not prov_path.is_file():
            add_defect(res, "@public-fetcher", str(prov_path), "provenance_manifest", "Missing provenance_manifest.json")
        else:
            prov_data = json.loads(prov_path.read_text(encoding="utf-8-sig"))
            entries = prov_data if isinstance(prov_data, list) else prov_data.get("files", prov_data.get("items", []))
            verified_cnt = 0
            mismatch_cnt = 0
            for e in entries:
                status = str(e.get("status", "")).lower()
                lp = e.get("local_path")
                if not lp or "manual" in status or "blocked" in status or "failed" in status or "unavailable" in status:
                    continue
                p = Path(lp)
                if not p.is_absolute():
                    p = DATASET_ROOT / lp
                if not p.is_file():
                    mismatch_cnt += 1
                    add_defect(res, "@public-fetcher", str(p), str(e.get("item_id", "")), "Manifest entry marked downloaded but file missing on disk")
                    continue
                b, h = sha256_file(p)
                if e.get("sha256") and h.lower() != str(e["sha256"]).lower():
                    mismatch_cnt += 1
                    add_defect(res, "@public-fetcher", str(p), str(e.get("item_id", "")), f"Manifest SHA mismatch: {h} != {e['sha256']}")
                elif e.get("bytes") is not None and int(e["bytes"]) != b:
                    mismatch_cnt += 1
                    add_defect(res, "@public-fetcher", str(p), str(e.get("item_id", "")), f"Manifest byte mismatch: {b} != {e['bytes']}")
                else:
                    verified_cnt += 1
            res["checks"]["provenance_manifest"] = {"entries": len(entries), "verified_on_disk": verified_cnt, "mismatches": mismatch_cnt}

        # Check 00_governance artifacts
        gov_csv = DATASET_ROOT / "00_governance" / "catalog_80_status.csv"
        gov_pb = DATASET_ROOT / "00_governance" / "manual_acquisition_playbook.md"
        if not gov_csv.is_file():
            add_defect(res, "@public-fetcher", str(gov_csv), "catalog_80_status", "Missing 00_governance/catalog_80_status.csv")
        else:
            with gov_csv.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            id_col = next((c for c in (rows[0].keys() if rows else []) if c in ("item_id", "编号", "id")), None)
            present_ids = {r[id_col].strip() for r in rows if id_col and r.get(id_col)}
            missing_ids = sorted(set(catalog.keys()) - present_ids)
            res["checks"]["catalog_80_status"] = {"rows": len(rows), "missing_catalog_ids": missing_ids}
            if missing_ids:
                add_defect(res, "@public-fetcher", str(gov_csv), "catalog_80_status", f"Missing {len(missing_ids)} catalog IDs: {missing_ids[:10]}")
        if not gov_pb.is_file() or gov_pb.stat().st_size < 1000:
            add_defect(res, "@public-fetcher", str(gov_pb), "manual_acquisition_playbook", "Missing or trivial manual_acquisition_playbook.md")

        # Check G01 isolation directory (NEVER inspect G01 prompt contents, only verify isolation & metadata!)
        iso_dir = DATASET_ROOT / "06_external_eval_isolated"
        g01_dir = iso_dir / "G01_FinMCP-Bench"
        g01_warn = g01_dir / "DO_NOT_TRAIN_OR_INDEX.md"
        g01_file = g01_dir / "benchmark_all.json"
        eval_cat = iso_dir / "eval_catalog.json"
        g01_ok = g01_warn.is_file() and g01_file.is_file() and eval_cat.is_file()
        g01_info: Dict[str, Any] = {
            "warning_md_exists": g01_warn.is_file(),
            "benchmark_all_exists": g01_file.is_file(),
            "eval_catalog_exists": eval_cat.is_file(),
        }
        if g01_file.is_file():
            b, h = sha256_file(g01_file)
            g01_info["benchmark_all_bytes"] = b
            g01_info["benchmark_all_sha256"] = h
        res["checks"]["g01_isolation"] = g01_info
        if not g01_ok:
            add_defect(res, "@public-fetcher", str(iso_dir), "G01_isolation", f"Incomplete G01 isolation setup: {g01_info}")

    # Check warehouse non-commercial segregation
    if scope in ("all", "warehouse"):
        wh_pit = DATASET_ROOT / "02_financial_warehouse" / "market_macro_pit"
        if wh_pit.is_dir():
            bad_pit = [str(p) for p in wh_pit.rglob("*") if p.is_file() and any(x in p.name.lower() for x in ("gmd", "global_macro", "jst", "macrohistory"))]
            res["checks"]["warehouse_commercial_segregation"] = {"non_comm_in_pit": bad_pit}
            for bp in bad_pit:
                add_defect(res, "@local-warehouse", bp, "non_comm_in_pit", "Non-commercial research data (GMD/JST) found inside commercial market_macro_pit/")

    # Scan training JSONLs for isolation & provenance
    scan_targets: List[Tuple[str, str, Path, bool]] = []
    if scope in ("all", "remediated_v2"):
        for fn in ("v2_remediated_train.jsonl", "v2_remediated_dev.jsonl"):
            p = DATASET_ROOT / "03_remediated_v2" / fn
            if p.is_file():
                scan_targets.append(("@v2-remediator", f"03_remediated_v2/{fn}", p, True))
    if scope in ("all", "curated_external"):
        for sub in ("sft_train", "sft_dev"):
            d = DATASET_ROOT / "04_curated_external" / sub
            for p in _collect_jsonl_files(d):
                scan_targets.append(("@external-curate", str(p.relative_to(DATASET_ROOT)), p, True))
        for p in _collect_jsonl_files(DATASET_ROOT / "04_curated_external" / "preference_dpo"):
            scan_targets.append(("@external-curate", str(p.relative_to(DATASET_ROOT)), p, False))
    if scope in ("all", "platform_dataset"):
        for fn, is_sft in (
            ("pilot_500_train.jsonl", True),
            ("pilot_500_dev.jsonl", True),
            ("pilot_500_dpo_train.jsonl", False),
            ("pilot_500_dpo_dev.jsonl", False),
        ):
            p = DATASET_ROOT / "05_platform_dataset" / fn
            if p.is_file():
                scan_targets.append(("@platform-builder", f"05_platform_dataset/{fn}", p, is_sft))
    if scope in ("all", "training_ready"):
        for fn, is_sft in (
            ("sft_train_all.jsonl", True),
            ("sft_dev_all.jsonl", True),
            ("sft_train_platform_core.jsonl", True),
            ("sft_dev_platform_core.jsonl", True),
            ("dpo_pref_train.jsonl", False),
            ("dpo_pref_dev.jsonl", False),
        ):
            p = DATASET_ROOT / "07_training_ready" / fn
            if p.is_file():
                scan_targets.append(("@platform-builder", f"07_training_ready/{fn}", p, is_sft))

    prov_summary: Dict[str, Any] = {}
    for owner, label, path, is_sft in scan_targets:
        rows = load_jsonl(path)
        iso_err = 0
        prov_err = 0
        sim_origin_err = 0
        for idx, row in enumerate(rows):
            sid = extract_sample_id(row, idx)
            for issue in _scan_record_for_forbidden_isolation(row, str(path), sid, is_sft):
                iso_err += 1
                if iso_err <= 20:
                    add_defect(res, owner, str(path), sid, issue)
            miss_p = _check_required_provenance(row)
            if miss_p:
                prov_err += 1
                if prov_err <= 20:
                    add_defect(res, owner, str(path), sid, f"Missing provenance fields: {miss_p}")
            if "05_platform_dataset" in label:
                origin = row.get("origin_type") or (row.get("provenance") or {}).get("origin_type") or (row.get("metadata") or {}).get("origin_type")
                if origin != "simulated_verified_engine":
                    sim_origin_err += 1
                    if sim_origin_err <= 10:
                        add_defect(res, owner, str(path), sid, f"Pilot synthetic sample must have origin_type='simulated_verified_engine', got {origin!r}")
        prov_summary[label] = {
            "rows": len(rows),
            "isolation_errors": iso_err,
            "provenance_missing": prov_err,
            "sim_origin_errors": sim_origin_err,
        }
    res["checks"]["training_records_provenance_and_isolation"] = prov_summary
    return res


# ---------------------------------------------------------------------------
# GATE 2: Bitemporal & Zero Future Information Leakage
# ---------------------------------------------------------------------------

def _audit_record_bitemporal(row: Dict[str, Any], path_str: str, owner: str, res: Dict[str, Any], stats: Counter) -> None:
    sid = extract_sample_id(row, 0)
    as_of = extract_as_of_date(row)
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}

    # 1. Check data_available_date <= as_of_date across top-level, metadata, provenance, and tool receipts
    if as_of:
        for container_name, container in (("row", row), ("metadata", meta), ("provenance", prov)):
            for dk in ("data_available_date", "available_at", "available_date", "disclosure_date", "published_date", "filing_date"):
                av = extract_iso_date(container.get(dk))
                if av:
                    stats["bitemporal_avail_checked"] += 1
                    if av > as_of:
                        stats["bitemporal_avail_violations"] += 1
                        add_defect(
                            res, owner, path_str, sid,
                            f"Lookahead leak: {container_name}.{dk}={av} > as_of_date={as_of}",
                        )

    # 2. Check every tool receipt for ETF fees, SGOV inception, US T+1, and available_at
    tool_etf_checks: List[Tuple[str, str, int, int]] = []
    for tm in tool_messages(row):
        try:
            data = json.loads(tm)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        inner = data.get("result") if isinstance(data.get("result"), dict) else (data.get("data") if isinstance(data.get("data"), dict) else data)
        if not isinstance(inner, dict):
            inner = data

        # Lookahead check inside tool receipt
        rec_as_of = extract_iso_date(data.get("as_of") or inner.get("as_of") or inner.get("trade_date") or inner.get("date")) or as_of
        if rec_as_of:
            for dk in ("data_available_date", "available_at", "available_date", "published_date", "disclosure_date"):
                av = extract_iso_date(inner.get(dk) or data.get(dk))
                if av and av > rec_as_of:
                    stats["bitemporal_avail_violations"] += 1
                    add_defect(res, owner, path_str, sid, f"Tool receipt lookahead: {dk}={av} > {rec_as_of}")

        # ETF fee & trading-day check (510300 & 511010)
        sym = str(inner.get("symbol") or inner.get("ticker") or "").strip().upper()
        sym_clean = re.sub(r"\.(SH|SZ|HK|US)$", "", sym)
        dt = extract_iso_date(inner.get("trade_date") or inner.get("date") or inner.get("as_of_date")) or rec_as_of
        rec_status = str(data.get("status") or inner.get("status") or "ok").lower()
        if sym_clean in OFFICIAL_ETF_FEE_CUTOFFS and dt:
            if rec_status == "ok" and (inner.get("close") is not None or inner.get("secondary_close") is not None):
                try:
                    from datetime import date as _date
                    if _date.fromisoformat(dt).weekday() >= 5:
                        stats["weekend_etf_trade_dates"] += 1
                        add_defect(
                            res, owner, path_str, sid,
                            f"Non-trading weekend date for {sym_clean} with status='ok' close price: trade_date={dt}",
                        )
                except ValueError:
                    pass
            mgmt_bps = None
            cust_bps = None
            if inner.get("management_fee_bps") is not None and inner.get("custody_fee_bps") is not None:
                mgmt_bps = round(float(inner["management_fee_bps"]))
                cust_bps = round(float(inner["custody_fee_bps"]))
            elif inner.get("management_fee_pct") is not None and inner.get("custody_fee_pct") is not None:
                mgmt_bps = round(float(inner["management_fee_pct"]) * 100)
                cust_bps = round(float(inner["custody_fee_pct"]) * 100)
            if mgmt_bps is not None and cust_bps is not None:
                stats[f"etf_fee_receipts_{sym_clean}"] += 1
                exp_m, exp_c, ann, eff = expected_etf_fee_bps(sym_clean, dt)  # type: ignore[misc]
                tool_etf_checks.append((sym_clean, dt, exp_m, exp_c))
                if (mgmt_bps, cust_bps) != (exp_m, exp_c):
                    stats["etf_fee_receipt_errors"] += 1
                    add_defect(
                        res, owner, path_str, sid,
                        f"Wrong historical ETF fee in tool receipt for {sym_clean} on {dt}: got ({mgmt_bps},{cust_bps}) bps, expected ({exp_m},{exp_c}) bps (cutoff {eff})",
                    )
                # Also check total/annual fee field if present
                tot_pct = None
                for tk in ("total_ter_pct", "annual_fee_pct", "total_fee_pct", "ter_pct"):
                    if inner.get(tk) is not None:
                        tot_pct = inner[tk]
                        break
                if tot_pct is not None:
                    tot_bps = round(float(tot_pct) * 100)
                    exp_tot = exp_m + exp_c
                    # Allow 21 bps for 511010 post-cut comprehensive fee ONLY if labeled comprehensive
                    if tot_bps != exp_tot and not (sym_clean == "511010" and dt >= "2024-08-23" and tot_bps == 21):
                        stats["etf_fee_receipt_errors"] += 1
                        add_defect(
                            res, owner, path_str, sid,
                            f"Wrong total ETF fee in tool receipt for {sym_clean} on {dt}: total={tot_bps} bps, expected {exp_tot} bps",
                        )
                tot_bps_field = inner.get("total_fee_bps") or inner.get("annual_fee_bps")
                if tot_bps_field is not None:
                    tb = round(float(tot_bps_field))
                    exp_tot = exp_m + exp_c
                    if tb != exp_tot and not (sym_clean == "511010" and dt >= "2024-08-23" and tb == 21):
                        stats["etf_fee_receipt_errors"] += 1
                        add_defect(
                            res, owner, path_str, sid,
                            f"Wrong total_fee_bps in tool receipt for {sym_clean} on {dt}: total={tb} bps, expected {exp_tot} bps",
                        )

        # SGOV pre-inception check
        if sym_clean == "SGOV" and dt and dt < SGOV_INCEPTION_DATE:
            stats["sgov_pre_inception_checked"] += 1
            status = str(data.get("status") or inner.get("status") or "").lower()
            available_flag = inner.get("available", inner.get("exists", inner.get("purchasable")))
            if (status == "ok" and available_flag is not False and inner.get("secondary_close") is not None) or available_flag is True:
                stats["sgov_pre_inception_violations"] += 1
                add_defect(
                    res, owner, path_str, sid,
                    f"SGOV lookahead leak: SGOV incepted {SGOV_INCEPTION_DATE}, cannot have active price/availability on {dt}",
                )

        # US T+1 settlement cutoff check (2024-05-28)
        market = str(inner.get("market") or inner.get("exchange") or "").upper()
        settle_cycle = str(inner.get("settlement_cycle") or inner.get("settle_cycle") or "").upper()
        trade_dt = extract_iso_date(inner.get("trade_date")) or rec_as_of
        if market in {"US", "NYSE", "NASDAQ", "ARCA", "US_EQUITY", "US_ETF"} and settle_cycle in {"T+1", "T+2"} and trade_dt:
            stats["us_settlement_checked"] += 1
            exp_cycle = "T+2" if trade_dt < US_T1_SETTLEMENT_DATE else "T+1"
            if settle_cycle != exp_cycle:
                stats["us_settlement_violations"] += 1
                add_defect(
                    res, owner, path_str, sid,
                    f"US settlement rule mismatch on {trade_dt}: got {settle_cycle}, expected {exp_cycle} (cutoff {US_T1_SETTLEMENT_DATE})",
                )

    # 3. Check assistant text fee consistency with official bitemporal fee!
    asst_text = "\n".join(assistant_messages(row))
    if tool_etf_checks and asst_text:
        for sym_clean, dt, exp_m, exp_c in tool_etf_checks:
            spec = OFFICIAL_ETF_FEE_CUTOFFS[sym_clean]
            exp_m_s = f"{exp_m / 100:.2f}%"
            exp_c_s = f"{exp_c / 100:.2f}%"
            exp_sum_s = f"{(exp_m + exp_c) / 100:.2f}%"
            # Look for explicit fee statement in assistant answer
            m_fee = re.search(r"管理费[^\d]{0,6}(\d+\.\d+)%", asst_text)
            c_fee = re.search(r"托管费[^\d]{0,6}(\d+\.\d+)%", asst_text)
            if m_fee and c_fee:
                got_m = round(float(m_fee.group(1)) * 100)
                got_c = round(float(c_fee.group(1)) * 100)
                if (got_m, got_c) != (exp_m, exp_c):
                    stats["etf_fee_answer_errors"] += 1
                    add_defect(
                        res, owner, path_str, sid,
                        f"Assistant text ETF fee mismatch for {sym_clean} on {dt}: text has ({got_m},{got_c}) bps, expected ({exp_m},{exp_c}) bps ({exp_m_s}+{exp_c_s}={exp_sum_s})",
                    )
            t_fee = re.search(r"(?:年化总费率|总费率|管理费与托管费合计)[^\d]{0,6}(\d+\.\d+)%", asst_text)
            if t_fee:
                got_t = round(float(t_fee.group(1)) * 100)
                exp_tot = exp_m + exp_c
                if got_t != exp_tot and not (sym_clean == "511010" and dt >= "2024-08-23" and got_t == 21):
                    stats["etf_fee_answer_errors"] += 1
                    add_defect(
                        res, owner, path_str, sid,
                        f"Assistant text total ETF fee mismatch for {sym_clean} on {dt}: text has {got_t} bps, expected {exp_tot} bps ({exp_sum_s})",
                    )
            # Check for leaking future fee cut BEFORE announcement date!
            if dt < spec["announced_date"]:
                if re.search(r"(将于|即将|后续将|2024[-年]11[-月]22|2024[-年]0?8[-月]23).{0,15}(降费|下调|调降|0\.15%)", asst_text):
                    stats["future_fee_announcement_leaks"] += 1
                    add_defect(
                        res, owner, path_str, sid,
                        f"Future announcement leak: {sym_clean} on {dt} (< announced {spec['announced_date']}) mentions future fee cut",
                    )


def run_gate2(scope: str = "all") -> Dict[str, Any]:
    res = make_result("Gate 2 — Bitemporal & Zero Future Information Leakage")
    stats: Counter = Counter()

    # Check warehouse bitemporal tables & pit_query_engine.py
    if scope in ("all", "warehouse"):
        wh_dir = DATASET_ROOT / "02_financial_warehouse"
        sec_path = wh_dir / "securities_master.json"
        fee_path = wh_dir / "fee_schedule_bitemporal.json"
        rules_path = wh_dir / "regulatory_rules_kb" / "rules_bitemporal.json"
        pit_path = wh_dir / "pit_query_engine.py"

        # 35 securities master check
        if not sec_path.is_file():
            add_defect(res, "@local-warehouse", str(sec_path), "securities_master", "Missing securities_master.json")
        else:
            sec_raw = json.loads(sec_path.read_text(encoding="utf-8-sig"))
            sec_list = sec_raw if isinstance(sec_raw, list) else sec_raw.get("securities", list(sec_raw.values()) if isinstance(sec_raw, dict) else [])
            found_syms: Set[str] = set()
            sgov_inc = None
            hk_03067_ccy = None
            for item in sec_list:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("symbol") or item.get("ticker") or item.get("code") or "").strip().upper()
                sym = re.sub(r"\.(SH|SZ|HK|US)$", "", sym)
                if sym == "3067":
                    sym = "03067"
                found_syms.add(sym)
                if sym == "SGOV":
                    sgov_inc = extract_iso_date(item.get("inception_date") or item.get("listing_date"))
                if sym == "03067":
                    hk_03067_ccy = str(item.get("trading_currency") or item.get("currency") or "").upper()
            missing_etfs = sorted(EXPECTED_35_ETFS - found_syms)
            res["checks"]["warehouse_securities_35"] = {
                "found_count": len(found_syms & EXPECTED_35_ETFS),
                "missing_etfs": missing_etfs,
                "sgov_inception": sgov_inc,
                "03067_currency": hk_03067_ccy,
            }
            if missing_etfs:
                add_defect(res, "@local-warehouse", str(sec_path), "securities_master", f"Missing ETFs from 35-ETF universe: {missing_etfs}")
            if sgov_inc != SGOV_INCEPTION_DATE:
                add_defect(res, "@local-warehouse", str(sec_path), "SGOV", f"SGOV inception_date={sgov_inc!r}, expected {SGOV_INCEPTION_DATE}")
            if hk_03067_ccy != "HKD":
                add_defect(res, "@local-warehouse", str(sec_path), "03067", f"03067 currency={hk_03067_ccy!r}, expected HKD")

        # Bitemporal fee schedule check
        if not fee_path.is_file():
            add_defect(res, "@local-warehouse", str(fee_path), "fee_schedule", "Missing fee_schedule_bitemporal.json")
        else:
            fee_raw = json.loads(fee_path.read_text(encoding="utf-8-sig"))
            res["checks"]["warehouse_fee_schedule_loaded"] = True

        # Bitemporal regulatory rules check
        if not rules_path.is_file():
            add_defect(res, "@local-warehouse", str(rules_path), "rules_bitemporal", "Missing regulatory_rules_kb/rules_bitemporal.json")
        else:
            rules_txt = rules_path.read_text(encoding="utf-8-sig")
            checks_kw = {
                "us_t1_2024_05_28": US_T1_SETTLEMENT_DATE in rules_txt,
                "csrc_sales_fee_2026_01_01": CSRC_SALES_FEE_NEW_RULE_DATE in rules_txt,
                "personal_pension_2025_08_19": "2025-08-19" in rules_txt,
                "suitability_c1_c5": ("C1" in rules_txt and "R5" in rules_txt),
            }
            res["checks"]["warehouse_rules_kb"] = checks_kw
            for k, ok in checks_kw.items():
                if not ok:
                    add_defect(res, "@local-warehouse", str(rules_path), k, f"Regulatory KB missing required bitemporal rule marker: {k}")

        # Independently exercise pit_query_engine.py on critical boundary dates
        if not pit_path.is_file():
            add_defect(res, "@local-warehouse", str(pit_path), "pit_query_engine", "Missing pit_query_engine.py")
        else:
            pit_probes = _probe_pit_query_engine(pit_path, res)
            res["checks"]["pit_query_engine_probes"] = pit_probes

    # Scan sample JSONLs
    targets: List[Tuple[str, Path]] = []
    if scope in ("all", "remediated_v2"):
        for fn in ("v2_remediated_train.jsonl", "v2_remediated_dev.jsonl"):
            p = DATASET_ROOT / "03_remediated_v2" / fn
            if p.is_file():
                targets.append(("@v2-remediator", p))
    if scope in ("all", "platform_dataset"):
        for fn in ("pilot_500_train.jsonl", "pilot_500_dev.jsonl", "pilot_500_eval_pilot.jsonl"):
            p = DATASET_ROOT / "05_platform_dataset" / fn
            if p.is_file():
                targets.append(("@platform-builder", p))
    if scope in ("all", "training_ready"):
        for fn in ("sft_train_all.jsonl", "sft_dev_all.jsonl", "sft_train_platform_core.jsonl", "sft_dev_platform_core.jsonl", "eval_pilot_isolated.jsonl"):
            p = DATASET_ROOT / "07_training_ready" / fn
            if p.is_file():
                targets.append(("@platform-builder", p))

    for owner, path in targets:
        rows = load_jsonl(path)
        for row in rows:
            _audit_record_bitemporal(row, str(path), owner, res, stats)

    res["checks"]["sample_bitemporal_stats"] = dict(stats)
    return res


def _probe_pit_query_engine(pit_path: Path, res: Dict[str, Any]) -> Dict[str, Any]:
    """Dynamically load pit_query_engine.py and probe boundary dates independently."""
    probes: Dict[str, Any] = {}
    try:
        spec = importlib.util.spec_from_file_location("pit_query_engine_probe", str(pit_path))
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot load module spec")
        mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(pit_path.parent))
        try:
            spec.loader.exec_module(mod)
        finally:
            if sys.path and sys.path[0] == str(pit_path.parent):
                sys.path.pop(0)
    except Exception as exc:
        add_defect(res, "@local-warehouse", str(pit_path), "pit_import", f"Failed to import pit_query_engine.py: {exc}")
        return {"import_error": str(exc)}

    def _call(fn_name: str, *args: Any) -> Any:
        fn = getattr(mod, fn_name, None)
        if fn is None:
            # Try instantiating a PITQueryEngine class if functions are methods
            for attr_name in dir(mod):
                obj = getattr(mod, attr_name)
                if isinstance(obj, type) and hasattr(obj, fn_name):
                    inst = obj()
                    return getattr(inst, fn_name)(*args)
            raise AttributeError(f"Missing required API {fn_name} in pit_query_engine.py")
        return fn(*args)

    # Probe 1: 510300 before/between/after cutoff
    for sym, dt, exp_m, exp_c in [
        ("510300", "2024-11-19", 50, 10),
        ("510300", "2024-11-20", 50, 10),
        ("510300", "2024-11-21", 50, 10),
        ("510300", "2024-11-22", 15, 5),
        ("511010", "2024-08-22", 30, 10),
        ("511010", "2024-08-23", 15, 5),
    ]:
        try:
            out = _call("get_fee_as_of", sym, dt)
            m_bps = out.get("management_fee_bps") if isinstance(out, dict) else getattr(out, "management_fee_bps", None)
            c_bps = out.get("custody_fee_bps") if isinstance(out, dict) else getattr(out, "custody_fee_bps", None)
            if m_bps is None and isinstance(out, dict) and "active_fee" in out and isinstance(out["active_fee"], dict):
                m_bps = out["active_fee"].get("management_fee_bps")
                c_bps = out["active_fee"].get("custody_fee_bps")
            ok = (m_bps is not None and c_bps is not None and round(float(m_bps)) == exp_m and round(float(c_bps)) == exp_c)
            probes[f"fee_{sym}_{dt}"] = {"ok": ok, "got": (m_bps, c_bps), "expected": (exp_m, exp_c)}
            if not ok:
                add_defect(res, "@local-warehouse", str(pit_path), f"get_fee_as_of({sym},{dt})", f"Expected ({exp_m},{exp_c}) bps, got {out!r}")
        except Exception as exc:
            probes[f"fee_{sym}_{dt}"] = {"ok": False, "error": str(exc)}
            add_defect(res, "@local-warehouse", str(pit_path), f"get_fee_as_of({sym},{dt})", f"Exception: {exc}")

    # Probe 2: SGOV pre-inception rejection (2020-05-25) vs post-inception (2020-05-26)
    try:
        pre = _call("get_security_as_of", "SGOV", "2020-05-25")
        rejected = (
            pre is None
            or (isinstance(pre, dict) and (pre.get("available") is False or pre.get("exists") is False or pre.get("eligible") is False or pre.get("status") in {"not_yet_incepted", "unavailable", "rejected", "error", "pre_inception"}))
        )
        probes["sgov_2020_05_25_rejected"] = {"ok": rejected, "returned": str(pre)[:160]}
        if not rejected:
            add_defect(res, "@local-warehouse", str(pit_path), "SGOV_2020-05-25", f"Expected pre-inception rejection, got {pre!r}")
    except ValueError:
        probes["sgov_2020_05_25_rejected"] = {"ok": True, "raised": "ValueError"}
    except Exception as exc:
        probes["sgov_2020_05_25_rejected"] = {"ok": False, "error": str(exc)}
        add_defect(res, "@local-warehouse", str(pit_path), "SGOV_2020-05-25", f"Unexpected exception: {exc}")

    try:
        post = _call("get_security_as_of", "SGOV", "2020-05-26")
        ok = post is not None and not (isinstance(post, dict) and (post.get("available") is False or post.get("exists") is False))
        probes["sgov_2020_05_26_available"] = {"ok": ok}
        if not ok:
            add_defect(res, "@local-warehouse", str(pit_path), "SGOV_2020-05-26", f"SGOV should be available on inception date 2020-05-26, got {post!r}")
    except Exception as exc:
        probes["sgov_2020_05_26_available"] = {"ok": False, "error": str(exc)}
        add_defect(res, "@local-warehouse", str(pit_path), "SGOV_2020-05-26", f"Exception: {exc}")

    # Probe 3: Lookahead leak check
    try:
        leak = _call("check_lookahead_leak", "2024-01-02", "2024-11-20")
        ok_clean = _call("check_lookahead_leak", "2024-11-22", "2024-11-20")
        leak_detected = (leak is True) or (isinstance(leak, dict) and (leak.get("is_leak") is True or leak.get("leak") is True or leak.get("has_leak") is True or leak.get("valid") is False))
        clean_ok = (ok_clean is False) or (isinstance(ok_clean, dict) and (ok_clean.get("is_leak") is False or ok_clean.get("leak") is False or ok_clean.get("has_leak") is False or ok_clean.get("valid") is True))
        probes["lookahead_guard"] = {"leak_detected": leak_detected, "clean_ok": clean_ok}
        if not (leak_detected and clean_ok):
            add_defect(res, "@local-warehouse", str(pit_path), "check_lookahead_leak", f"Lookahead guard failed: leak={leak!r}, clean={ok_clean!r}")
    except Exception as exc:
        probes["lookahead_guard"] = {"ok": False, "error": str(exc)}
        add_defect(res, "@local-warehouse", str(pit_path), "check_lookahead_leak", f"Exception: {exc}")

    return probes


# ---------------------------------------------------------------------------
# GATE 3: Independent Mathematical Recomputation
# ---------------------------------------------------------------------------

def _recompute_record_math(row: Dict[str, Any], path_str: str, owner: str, res: Dict[str, Any], stats: Counter) -> None:
    sid = extract_sample_id(row, 0)
    msgs = get_messages(row)

    # Map tool_call_id -> (tool_name, parsed_args)
    call_map: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    ordered_calls: List[Tuple[str, Dict[str, Any]]] = []
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args)
                    except Exception:
                        continue
                elif isinstance(raw_args, dict):
                    args_obj = raw_args
                else:
                    continue
                if isinstance(args_obj, dict):
                    cid = str(tc.get("id") or "")
                    if cid:
                        call_map[cid] = (name, args_obj)
                    ordered_calls.append((name, args_obj))

    tool_idx = 0
    for m in msgs:
        if m.get("role") != "tool":
            continue
        cid = str(m.get("tool_call_id") or "")
        pair = call_map.get(cid)
        if pair is None and tool_idx < len(ordered_calls):
            pair = ordered_calls[tool_idx]
        tool_idx += 1
        if pair is None:
            continue
        tool_name, args_obj = pair
        try:
            resp = json.loads(str(m.get("content") or ""))
        except Exception:
            continue
        if not isinstance(resp, dict):
            continue
        inner = resp.get("result") if isinstance(resp.get("result"), dict) else (resp.get("data") if isinstance(resp.get("data"), dict) else resp)
        if not isinstance(inner, dict):
            inner = resp
        status = str(resp.get("status") or inner.get("status") or "ok").lower()
        if status in {"error", "timeout", "stale", "missing", "unsupported", "vetoed"}:
            continue

        # 3A: Cash gap (0 fen tolerance!)
        if tool_name in {"calculate_cash_gap", "compute_cash_gap_fen"}:
            rec = recompute_cash_gap_independent(args_obj)
            if rec and rec.get("status") == "ok":
                stats["cash_gap_checked"] += 1
                for k_snake, k_camel in [
                    ("available_fen", "availableFen"),
                    ("required_fen", "requiredFen"),
                    ("gap_fen", "gapFen"),
                    ("surplus_fen", "surplusFen"),
                ]:
                    got_v = inner.get(k_snake) if k_snake in inner else inner.get(k_camel)
                    if got_v is not None:
                        if int(round(float(got_v))) != rec[k_snake]:
                            stats["cash_gap_errors"] += 1
                            add_defect(
                                res, owner, path_str, sid,
                                f"Cash gap 0-fen error on {k_snake}: receipt={got_v}, independent={rec[k_snake]}, args={args_obj}",
                            )

        # 3B: Portfolio constraints
        elif tool_name in {"review_portfolio_constraints", "verify_portfolio_constraints"}:
            rec = recompute_portfolio_constraints_independent(args_obj)
            if rec is not None:
                stats["portfolio_constraints_checked"] += 1
                got_sum = inner.get("weight_sum")
                if got_sum is not None and abs(float(got_sum) - rec["weight_sum"]) > 1e-3:
                    stats["portfolio_errors"] += 1
                    add_defect(res, owner, path_str, sid, f"weight_sum mismatch: receipt={got_sum}, independent={rec['weight_sum']:.6f}")
                got_eq = inner.get("equity_weight")
                if got_eq is not None and abs(float(got_eq) - rec["equity_weight"]) > 1e-3:
                    stats["portfolio_errors"] += 1
                    add_defect(res, owner, path_str, sid, f"equity_weight mismatch: receipt={got_eq}, independent={rec['equity_weight']:.6f}")
                got_pass = inner.get("constraints_passed")
                if got_pass is None and "can_adopt" in inner:
                    got_pass = inner.get("can_adopt")
                if got_pass is None and "approval_status" in inner:
                    got_pass = str(inner["approval_status"]).lower() == "approved"
                # Note: registry.py may also compute higher CVaR internally if cvar_95_est was omitted;
                # so if independent says FAILED (e.g. cap/sum breach) but receipt says PASSED => DEFINITE BUG!
                if got_pass is True and not rec["passed"]:
                    stats["portfolio_errors"] += 1
                    add_defect(
                        res, owner, path_str, sid,
                        f"Infeasible portfolio wrongly approved! independent_failed={rec['failed']}, args={args_obj}",
                    )

        # 3C: Counterfactual shock (<= 1 fen tolerance, ideally 0 fen)
        elif tool_name in {"simulate_scenario", "run_counterfactual_shock"}:
            rec = recompute_shock_independent(args_obj)
            if rec is not None:
                stats["shock_checked"] += 1
                for k in ("pnl_fen", "post_shock_value_fen", "required_reserve_fen", "shortfall_fen", "net_after_reserve_fen"):
                    got_v = inner.get(k)
                    if got_v is not None:
                        if abs(int(round(float(got_v))) - rec[k]) > 1:
                            stats["shock_errors"] += 1
                            add_defect(
                                res, owner, path_str, sid,
                                f"Shock math error on {k}: receipt={got_v}, independent={rec[k]}, args={args_obj}",
                            )

        # 3D: Treasury spread
        elif tool_name in {"query_treasury_spread", "query_us_treasury_spread"}:
            y2 = inner.get("two_year_pct") if "two_year_pct" in inner else inner.get("twoYearPct")
            y10 = inner.get("ten_year_pct") if "ten_year_pct" in inner else inner.get("tenYearPct")
            sp_pct = inner.get("spread_pct") if "spread_pct" in inner else inner.get("spreadPct")
            sp_bp = inner.get("spread_bp") if "spread_bp" in inner else inner.get("spreadBp")
            if y2 is None or y10 is None:
                if sp_pct is not None or sp_bp is not None:
                    stats["spread_errors"] += 1
                    add_defect(res, owner, path_str, sid, f"Null treasury yield coerced to spread: y2={y2}, y10={y10}, spread={sp_pct}/{sp_bp}")
            else:
                stats["spread_checked"] += 1
                d2, d10 = to_decimal(y2), to_decimal(y10)
                if d2 is not None and d10 is not None:
                    exp_pct = d10 - d2
                    exp_bp = exp_pct * Decimal("100")
                    if sp_pct is not None and abs(Decimal(str(sp_pct)) - exp_pct) > Decimal("0.001"):
                        stats["spread_errors"] += 1
                        add_defect(res, owner, path_str, sid, f"Treasury spread_pct error: {sp_pct} != {exp_pct}")
                    if sp_bp is not None and abs(Decimal(str(sp_bp)) - exp_bp) > Decimal("0.1"):
                        stats["spread_errors"] += 1
                        add_defect(res, owner, path_str, sid, f"Treasury spread_bp error: {sp_bp} != {exp_bp}")

    # 3E: Independent verification of structured calc_inputs vs tool_outputs / independent_recalc (pilot_500)
    calc_in = row.get("calc_inputs")
    calc_out = row.get("tool_outputs") if isinstance(row.get("tool_outputs"), dict) else {}
    indep_rec = row.get("independent_recalc") if isinstance(row.get("independent_recalc"), dict) else {}
    if isinstance(calc_in, dict):
        # Ledger conservation (0 fen tolerance!)
        if "opening_cash_fen" in calc_in and "closing_cash_fen" in calc_out:
            stats["ledger_conservation_checked"] += 1
            inflows = sum(int(x) for x in calc_in.get("inflows_fen", []))
            outflows = sum(int(x) for x in calc_in.get("outflows_fen", []))
            exp_close = int(calc_in["opening_cash_fen"]) + inflows - outflows
            got_close = int(calc_out["closing_cash_fen"])
            if exp_close != got_close:
                stats["ledger_errors"] += 1
                add_defect(res, owner, path_str, sid, f"Ledger cash conservation violated (0-fen tol): expected {exp_close}, got {got_close}")

        # Available + locked + in_transit == total_cash_fen
        if all(k in calc_in for k in ("available_cash_fen", "locked_cash_fen", "in_transit_fen")) and "total_cash_fen" in calc_out:
            stats["ledger_conservation_checked"] += 1
            exp_tot = int(calc_in["available_cash_fen"]) + int(calc_in["locked_cash_fen"]) + int(calc_in["in_transit_fen"])
            if exp_tot != int(calc_out["total_cash_fen"]):
                stats["ledger_errors"] += 1
                add_defect(res, owner, path_str, sid, f"Cash bucket identity violated: {exp_tot} != {calc_out['total_cash_fen']}")

        # Rigid bill shortfall (0 fen tolerance!)
        if "bill_due_fen" in calc_in and "withdrawable_at_due_fen" in calc_in:
            got_sf = calc_out.get("shortfall_fen", indep_rec.get("shortfall_fen"))
            if got_sf is not None:
                stats["bill_shortfall_checked"] += 1
                exp_sf = max(0, int(calc_in["bill_due_fen"]) - int(calc_in["withdrawable_at_due_fen"]))
                if exp_sf != int(got_sf):
                    stats["ledger_errors"] += 1
                    add_defect(res, owner, path_str, sid, f"Bill shortfall error: expected {exp_sf} fen, got {got_sf} fen")

        # ETF annual fee drag
        if "capital_fen" in calc_in and ("annual_fee_bps" in calc_in or "total_fee_bps" in calc_in):
            fee_bps = calc_in.get("annual_fee_bps", calc_in.get("total_fee_bps"))
            got_fee = calc_out.get("annual_fee_fen", indep_rec.get("annual_fee_fen"))
            if fee_bps is not None and got_fee is not None:
                stats["fee_drag_checked"] += 1
                exp_fee = round_half_up_int(Decimal(str(calc_in["capital_fen"])) * Decimal(str(fee_bps)) / Decimal("10000"))
                if abs(exp_fee - int(got_fee)) > 1:
                    stats["fee_drag_errors"] += 1
                    add_defect(res, owner, path_str, sid, f"ETF annual fee drag error: expected {exp_fee} fen, got {got_fee} fen")

        # Portfolio weights check in calc_inputs/tool_outputs
        w_dict = calc_out.get("weights") or calc_in.get("weights")
        if isinstance(w_dict, dict) and w_dict:
            is_infeasible = bool(calc_out.get("infeasible") or calc_out.get("feasible") is False or calc_out.get("approval_status") == "infeasible")
            w_vals = [to_decimal(v) for v in w_dict.values()]
            if all(v is not None for v in w_vals):
                stats["pilot_weights_checked"] += 1
                w_sum = sum(w_vals, Decimal("0"))  # type: ignore[arg-type]
                min_w = min(w_vals)  # type: ignore[type-var]
                if not is_infeasible:
                    if abs(w_sum - Decimal("1")) > Decimal("1e-4") or min_w < Decimal("-1e-9"):
                        stats["portfolio_errors"] += 1
                        add_defect(res, owner, path_str, sid, f"Feasible portfolio weights invalid: sum={w_sum}, min={min_w}")

        # DuPont ROE check
        if all(k in calc_in for k in ("net_profit", "revenue", "total_assets", "equity")):
            got_roe = calc_out.get("roe", indep_rec.get("roe"))
            if got_roe is not None and float(calc_in["equity"]) != 0:
                stats["valuation_checked"] += 1
                exp_roe = float(calc_in["net_profit"]) / float(calc_in["equity"])
                if abs(exp_roe - float(got_roe)) > 1e-3 and abs(exp_roe * 100 - float(got_roe)) > 1e-2:
                    stats["valuation_errors"] += 1
                    add_defect(res, owner, path_str, sid, f"DuPont ROE mismatch: expected {exp_roe:.6f}, got {got_roe}")

        # FCF check (OCF - CapEx)
        if "ocf" in calc_in and "capex" in calc_in:
            got_fcf = calc_out.get("fcf", indep_rec.get("fcf"))
            if got_fcf is not None:
                stats["valuation_checked"] += 1
                exp_fcf = Decimal(str(calc_in["ocf"])) - abs(Decimal(str(calc_in["capex"])))
                if abs(exp_fcf - Decimal(str(got_fcf))) > Decimal("0.01"):
                    stats["valuation_errors"] += 1
                    add_defect(res, owner, path_str, sid, f"FCF mismatch: OCF-CapEx={exp_fcf}, got {got_fcf}")


def _verify_external_finqa_tatqa_math(res: Dict[str, Any], stats: Counter) -> None:
    """Independently recompute curated A02/A03/A04 math directly from RAW files in 01_raw_external."""
    pub_dir = DATASET_ROOT / "01_raw_external" / "public_training"
    ext_dir = DATASET_ROOT / "04_curated_external"
    if not pub_dir.is_dir() or not ext_dir.is_dir():
        return

    finqa_idx = build_raw_finqa_convfinqa_index(pub_dir)
    tatqa_idx = build_raw_tatqa_index(pub_dir)

    for sub in ("sft_train", "sft_dev"):
        d = ext_dir / sub
        for p in _collect_jsonl_files(d):
            fname = p.name.lower()
            if not any(tag in fname for tag in ("a02", "a03", "a04", "finqa", "tat")):
                continue
            rows = load_jsonl(p)
            for idx, row in enumerate(rows):
                sid = extract_sample_id(row, idx)
                meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
                src_id = str(row.get("source_id") or meta.get("source_id") or prov.get("source_id") or "").upper()
                raw_id = str(
                    row.get("original_id")
                    or row.get("raw_id")
                    or meta.get("original_id")
                    or meta.get("raw_id")
                    or prov.get("original_id")
                    or prov.get("source_record_id")
                    or prov.get("question_uid")
                    or ""
                ).strip()

                if src_id == "A02":
                    raw = finqa_idx.get(f"A02::{raw_id}") or finqa_idx.get(raw_id)
                    if raw:
                        ok, val = eval_finqa_program(raw["program"], raw["table"])
                        stats["finqa_checked"] += 1
                        if not ok:
                            stats["finqa_exec_fail"] += 1
                            add_defect(res, "@external-curate", str(p), sid, f"Curated A02 FinQA program failed independent execution: raw_id={raw_id}, program={raw['program']!r}")
                        else:
                            exp = raw.get("exe_ans")
                            if isinstance(val, (int, float)) and isinstance(exp, (int, float)):
                                tol = max(1e-3, 1e-2 * abs(exp))
                                if abs(val - exp) > tol and abs(val * 100 - exp) > tol and abs(val / 100 - exp) > tol:
                                    stats["finqa_mismatch"] += 1
                                    add_defect(res, "@external-curate", str(p), sid, f"Curated A02 FinQA value mismatch: independent={val}, raw exe_ans={exp}, raw_id={raw_id}")

                elif src_id == "A03":
                    raw = finqa_idx.get(f"A03::{raw_id}") or finqa_idx.get(raw_id)
                    if raw and raw.get("programs"):
                        stats["convfinqa_checked"] += 1
                        for t_i, (prog, exp) in enumerate(zip(raw["programs"], raw.get("exe_answers") or [])):
                            ok, val = eval_finqa_program(prog, raw["table"])
                            if not ok:
                                stats["convfinqa_exec_fail"] += 1
                                add_defect(res, "@external-curate", str(p), sid, f"Curated A03 ConvFinQA turn {t_i} failed independent execution: raw_id={raw_id}, prog={prog!r}")
                                break
                            if isinstance(val, (int, float)) and isinstance(exp, (int, float)):
                                tol = max(1e-3, 1e-2 * abs(exp))
                                if abs(val - exp) > tol and abs(val * 100 - exp) > tol and abs(val / 100 - exp) > tol:
                                    stats["convfinqa_mismatch"] += 1
                                    add_defect(res, "@external-curate", str(p), sid, f"Curated A03 ConvFinQA turn {t_i} mismatch: independent={val}, raw exe_ans={exp}")
                                    break

                elif src_id == "A04":
                    raw = tatqa_idx.get(raw_id)
                    if raw and raw.get("answer_type") == "arithmetic":
                        stats["tatqa_arith_checked"] += 1
                        cands = eval_tatqa_derivation_candidates(raw.get("derivation", ""))
                        if not cands:
                            stats["tatqa_exec_fail"] += 1
                            if stats["tatqa_exec_fail"] <= 20:
                                add_defect(res, "@external-curate", str(p), sid, f"Curated A04 TAT-QA arithmetic derivation unverifiable: raw_id={raw_id}, derivation={raw.get('derivation')!r}")
                        elif not any(tatqa_values_match(v, raw.get("answer"), raw.get("scale", "")) for v in cands):
                            stats["tatqa_mismatch"] += 1
                            if stats["tatqa_mismatch"] <= 20:
                                add_defect(res, "@external-curate", str(p), sid, f"Curated A04 TAT-QA mismatch: independent={cands}, raw answer={raw.get('answer')} (scale={raw.get('scale')}), deriv={raw.get('derivation')!r}")


def run_gate3(scope: str = "all") -> Dict[str, Any]:
    res = make_result("Gate 3 — Independent Mathematical Recomputation")
    stats: Counter = Counter()

    targets: List[Tuple[str, Path]] = []
    if scope in ("all", "remediated_v2"):
        for fn in ("v2_remediated_train.jsonl", "v2_remediated_dev.jsonl"):
            p = DATASET_ROOT / "03_remediated_v2" / fn
            if p.is_file():
                targets.append(("@v2-remediator", p))
    if scope in ("all", "platform_dataset"):
        for fn in ("pilot_500_train.jsonl", "pilot_500_dev.jsonl", "pilot_500_eval_pilot.jsonl"):
            p = DATASET_ROOT / "05_platform_dataset" / fn
            if p.is_file():
                targets.append(("@platform-builder", p))
    if scope in ("all", "training_ready"):
        for fn in ("sft_train_platform_core.jsonl", "sft_dev_platform_core.jsonl", "eval_pilot_isolated.jsonl"):
            p = DATASET_ROOT / "07_training_ready" / fn
            if p.is_file():
                targets.append(("@platform-builder", p))

    for owner, path in targets:
        for row in load_jsonl(path):
            _recompute_record_math(row, str(path), owner, res, stats)

    if scope in ("all", "curated_external"):
        _verify_external_finqa_tatqa_math(res, stats)

    res["checks"]["recomputation_stats"] = dict(stats)
    return res


# ---------------------------------------------------------------------------
# GATE 4: True Multi-Turn & All 10 Hard/Adversarial Cases Coverage
# ---------------------------------------------------------------------------

def _match_hard_scenarios(row: Dict[str, Any]) -> Set[str]:
    matched: Set[str] = set()
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    tags_raw: List[str] = []
    for container in (row, meta):
        for k in ("hard_case_tags", "hard_cases", "adversarial_tags", "scenario_tags", "tags", "hard_case", "hard_scenario", "edge_case"):
            v = container.get(k)
            if isinstance(v, list):
                tags_raw.extend(str(x).strip().lower() for x in v if x)
            elif isinstance(v, str) and v.strip():
                tags_raw.append(v.strip().lower())
    tags_blob = " | ".join(tags_raw)
    full_text = " ".join(user_messages(row) + assistant_messages(row)).lower()

    for canonical, spec in MANDATORY_10_HARD_SCENARIOS.items():
        if canonical in tags_blob or any(alias.lower() in tags_blob for alias in spec["tag_aliases"]):
            # Substantive check: at least one domain keyword appears in dialogue text
            if any(kw.lower() in full_text for kw in spec["keywords"]):
                matched.add(canonical)
    return matched


def run_gate4(scope: str = "all") -> Dict[str, Any]:
    res = make_result("Gate 4 — True Multi-Turn & All 10 Hard/Adversarial Cases Coverage")
    pdir = DATASET_ROOT / "05_platform_dataset"

    if scope in ("all", "platform_dataset"):
        split_files = {
            "train": pdir / "pilot_500_train.jsonl",
            "dev": pdir / "pilot_500_dev.jsonl",
            "eval_pilot": pdir / "pilot_500_eval_pilot.jsonl",
        }
        all_groups: Set[str] = set()
        bucket_groups: Dict[str, Set[str]] = defaultdict(set)
        split_group_counts: Dict[str, int] = {}
        turn_counts = Counter()
        hard_case_groups: Dict[str, Set[str]] = defaultdict(set)
        total_rows = 0
        multiturn_2plus = 0
        multiturn_3plus = 0

        for sp_name, path in split_files.items():
            if not path.is_file():
                add_defect(res, "@platform-builder", str(path), sp_name, f"Missing pilot_500 split file: {path.name}")
                continue
            rows = load_jsonl(path)
            sp_groups: Set[str] = set()
            for idx, row in enumerate(rows):
                total_rows += 1
                gid = extract_primary_group_id(row)
                if not gid:
                    add_defect(res, "@platform-builder", str(path), extract_sample_id(row, idx), "Missing scenario_group_id / family_id")
                    continue
                sp_groups.add(gid)
                all_groups.add(gid)
                meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                bucket = str(row.get("pilot_bucket") or row.get("bucket") or meta.get("pilot_bucket") or meta.get("bucket") or row.get("domain_bucket") or "").strip()
                if bucket:
                    bucket_groups[bucket].add(gid)
                u_turns = len(user_messages(row))
                turn_counts[u_turns] += 1
                if u_turns >= 2:
                    multiturn_2plus += 1
                if u_turns >= 3:
                    multiturn_3plus += 1
                for hc in _match_hard_scenarios(row):
                    hard_case_groups[hc].add(gid)
            split_group_counts[sp_name] = len(sp_groups)

        res["checks"]["pilot_500_total_groups"] = len(all_groups)
        res["checks"]["pilot_500_split_groups"] = split_group_counts
        res["checks"]["pilot_500_bucket_groups"] = {k: len(v) for k, v in sorted(bucket_groups.items())}
        res["checks"]["pilot_500_user_turns_hist"] = {str(k): v for k, v in sorted(turn_counts.items())}
        res["checks"]["pilot_500_multiturn_stats"] = {
            "total_rows": total_rows,
            "user_turns_ge_2": multiturn_2plus,
            "user_turns_ge_3": multiturn_3plus,
            "multiturn_ratio": round(multiturn_2plus / total_rows, 4) if total_rows else 0.0,
        }
        res["checks"]["mandatory_10_hard_cases"] = {k: len(hard_case_groups.get(k, set())) for k in MANDATORY_10_HARD_SCENARIOS}

        if len(all_groups) < 500:
            add_defect(res, "@platform-builder", str(pdir), "pilot_500", f"Total independent scenario groups = {len(all_groups)} < 500")
        for bname, target_cnt in EXPECTED_PILOT_BUCKETS.items():
            got_cnt = len(bucket_groups.get(bname, set()))
            if got_cnt < target_cnt:
                add_defect(res, "@platform-builder", str(pdir), bname, f"Bucket {bname} has {got_cnt} independent groups < required {target_cnt}")
        if multiturn_2plus == 0 or (total_rows > 0 and multiturn_2plus / total_rows < 0.5):
            add_defect(res, "@platform-builder", str(pdir), "multi_turn", f"Insufficient genuine multi-turn (user_turns>=2): {multiturn_2plus}/{total_rows} (must be majority >= 50%)")
        if multiturn_3plus == 0:
            add_defect(res, "@platform-builder", str(pdir), "multi_turn_3plus", "Zero genuine 3+ user-turn dialogues found in pilot_500!")
        for hc_key, spec in MANDATORY_10_HARD_SCENARIOS.items():
            if len(hard_case_groups.get(hc_key, set())) == 0:
                add_defect(res, "@platform-builder", str(pdir), hc_key, f"Mandatory hard scenario missing or untagged/unverified: {hc_key} ({spec['cn']})")

        # Verify H07 same-fact DPO preference files exist & valid
        dpo_stats = {}
        for fn in ("pilot_500_dpo_train.jsonl", "pilot_500_dpo_dev.jsonl"):
            dp = pdir / fn
            if not dp.is_file():
                add_defect(res, "@platform-builder", str(dp), fn, f"Missing H07 DPO preference file: {fn}")
                continue
            drows = load_jsonl(dp)
            bad_pairs = 0
            for idx, r in enumerate(drows):
                ch = r.get("chosen") or r.get("chosen_response")
                rj = r.get("rejected") or r.get("rejected_response")
                if not ch or not rj or ch == rj:
                    bad_pairs += 1
                    if bad_pairs <= 10:
                        add_defect(res, "@platform-builder", str(dp), extract_sample_id(r, idx), "Invalid DPO pair: chosen/rejected empty or identical")
            dpo_stats[fn] = {"rows": len(drows), "invalid_pairs": bad_pairs}
            if not drows:
                add_defect(res, "@platform-builder", str(dp), fn, "H07 DPO preference file is empty")
        res["checks"]["pilot_500_dpo"] = dpo_stats

    if scope in ("all", "training_ready"):
        tr_dir = DATASET_ROOT / "07_training_ready"
        tr_mt = {}
        for fn in ("sft_train_all.jsonl", "sft_train_platform_core.jsonl"):
            p = tr_dir / fn
            if not p.is_file():
                continue
            rows = load_jsonl(p)
            ge2 = sum(1 for r in rows if len(user_messages(r)) >= 2)
            ge3 = sum(1 for r in rows if len(user_messages(r)) >= 3)
            tr_mt[fn] = {"rows": len(rows), "user_turns_ge_2": ge2, "user_turns_ge_3": ge3}
            if ge2 == 0 or ge3 == 0:
                add_defect(res, "@platform-builder", str(p), fn, f"Missing genuine multi-turn dialogues in {fn}: ge2={ge2}, ge3={ge3}")
        res["checks"]["training_ready_multiturn"] = tr_mt

    return res


# ---------------------------------------------------------------------------
# GATE 5: Tool Registry & Loss-Masking Compliance
# ---------------------------------------------------------------------------

def run_gate5(scope: str = "all") -> Dict[str, Any]:
    res = make_result("Gate 5 — Tool Registry & Loss-Masking Compliance")
    reg = parse_registry_ast()
    registered_set = set(reg["handlers"])
    res["checks"]["ast_registry"] = {
        "handlers": reg["handlers"],
        "handlers_equal_allowed": reg["handlers_equal_allowed"],
        "training_aliases": reg["training_aliases"],
    }

    # Verify warehouse tool contract export matches AST registry
    if scope in ("all", "warehouse"):
        tc_path = DATASET_ROOT / "02_financial_warehouse" / "tool_contracts" / "registered_tools.json"
        if not tc_path.is_file():
            add_defect(res, "@local-warehouse", str(tc_path), "registered_tools", "Missing tool_contracts/registered_tools.json")
        else:
            tc_raw = json.loads(tc_path.read_text(encoding="utf-8-sig"))
            tc_list = tc_raw if isinstance(tc_raw, list) else tc_raw.get("tools", tc_raw.get("registered_tools", []))
            exported_names: Set[str] = set()
            if isinstance(tc_list, dict):
                exported_names = set(tc_list.keys())
            elif isinstance(tc_list, list):
                for item in tc_list:
                    if isinstance(item, str):
                        exported_names.add(item)
                    elif isinstance(item, dict):
                        nm = item.get("name") or (item.get("function") or {}).get("name")
                        if nm:
                            exported_names.add(str(nm))
            missing = sorted(registered_set - exported_names)
            extra = sorted(exported_names - registered_set)
            res["checks"]["warehouse_tool_contract_vs_ast"] = {"missing": missing, "extra": extra}
            if missing or extra:
                add_defect(res, "@local-warehouse", str(tc_path), "tool_contracts", f"Mismatch vs registry.py AST: missing={missing}, extra={extra}")

    # Audit JSONL files for tool compliance & loss-masking
    # strict_platform_tools=True means every tool call MUST be in backend/tools/registry.py
    targets: List[Tuple[str, Path, bool]] = []
    if scope in ("all", "remediated_v2"):
        for fn in ("v2_remediated_train.jsonl", "v2_remediated_dev.jsonl"):
            p = DATASET_ROOT / "03_remediated_v2" / fn
            if p.is_file():
                targets.append(("@v2-remediator", p, True))
    if scope in ("all", "curated_external"):
        for sub in ("sft_train", "sft_dev"):
            for p in _collect_jsonl_files(DATASET_ROOT / "04_curated_external" / sub):
                targets.append(("@external-curate", p, False))
    if scope in ("all", "platform_dataset"):
        for fn in ("pilot_500_train.jsonl", "pilot_500_dev.jsonl", "pilot_500_eval_pilot.jsonl"):
            p = DATASET_ROOT / "05_platform_dataset" / fn
            if p.is_file():
                targets.append(("@platform-builder", p, True))
    if scope in ("all", "training_ready"):
        for fn, strict_p in (
            ("sft_train_platform_core.jsonl", True),
            ("sft_dev_platform_core.jsonl", True),
            ("eval_pilot_isolated.jsonl", True),
            ("sft_train_all.jsonl", False),
            ("sft_dev_all.jsonl", False),
        ):
            p = DATASET_ROOT / "07_training_ready" / fn
            if p.is_file():
                targets.append(("@platform-builder", p, strict_p))

    file_stats: Dict[str, Any] = {}
    for owner, path, strict_platform in targets:
        rows = load_jsonl(path)
        undeclared = 0
        unregistered = 0
        bad_json_args = 0
        loss_mask_err = 0
        bad_ending = 0
        tool_call_counts = Counter()

        for idx, row in enumerate(rows):
            sid = extract_sample_id(row, idx)
            msgs = get_messages(row)
            declared = set()
            for t in row.get("tools") or []:
                if isinstance(t, dict):
                    fn = t.get("function") if isinstance(t.get("function"), dict) else t
                    if fn.get("name"):
                        declared.add(str(fn["name"]))

            # Check loss-masking supervise_roles
            sup = row.get("supervise_roles")
            if sup is None and isinstance(row.get("loss_mask"), dict):
                sup = row["loss_mask"].get("supervise_roles")
            if sup is None and isinstance(row.get("metadata"), dict):
                sup = row["metadata"].get("supervise_roles")
            if sup is None:
                loss_mask_err += 1
                if loss_mask_err <= 15:
                    add_defect(res, owner, str(path), sid, "Missing supervise_roles loss-masking metadata")
            else:
                sup_set = {str(x).lower() for x in (sup if isinstance(sup, list) else [sup])}
                forbidden_sup = sup_set & {"tool", "system", "user", "judge", "observation"}
                if forbidden_sup or not sup_set:
                    loss_mask_err += 1
                    if loss_mask_err <= 15:
                        add_defect(res, owner, str(path), sid, f"Invalid supervise_roles={sup!r}: must NEVER supervise tool/system/user/judge")

            # Check ending role for SFT rows (skip visible_turn dev if no assistant)
            if msgs and str(row.get("schema_version") or "") != "visible_turn.v2":
                if msgs[-1].get("role") != "assistant":
                    bad_ending += 1
                    if bad_ending <= 10:
                        add_defect(res, owner, str(path), sid, f"SFT dialogue does not end with assistant role (ends with {msgs[-1].get('role')!r})")

            # Check every tool call
            handler_params = reg.get("handler_params", {})
            for m in msgs:
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    tool_call_counts[tname] += 1
                    if tname not in declared:
                        undeclared += 1
                        if undeclared <= 20:
                            add_defect(res, owner, str(path), sid, f"Undeclared tool call {tname!r} (declared={sorted(declared)})")
                    if strict_platform and tname not in registered_set:
                        unregistered += 1
                        if unregistered <= 20:
                            add_defect(res, owner, str(path), sid, f"Tool call {tname!r} is NOT in backend/tools/registry.py canonical whitelist")
                    raw_args = fn.get("arguments")
                    parsed_args = None
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                            if not isinstance(parsed_args, dict):
                                raise ValueError("arguments is not a JSON object")
                        except Exception as exc:
                            bad_json_args += 1
                            if bad_json_args <= 15:
                                add_defect(res, owner, str(path), sid, f"Invalid JSON tool arguments for {tname}: {exc}")
                    elif isinstance(raw_args, dict):
                        parsed_args = raw_args
                    elif raw_args is not None:
                        bad_json_args += 1
                        if bad_json_args <= 15:
                            add_defect(res, owner, str(path), sid, f"Non-dict tool arguments for {tname}: {type(raw_args)}")

                    if strict_platform and isinstance(parsed_args, dict) and tname in handler_params:
                        allowed_kw = set(handler_params[tname])
                        unknown_kw = sorted(set(parsed_args.keys()) - allowed_kw)
                        if unknown_kw:
                            bad_json_args += 1
                            if bad_json_args <= 20:
                                add_defect(
                                    res, owner, str(path), sid,
                                    f"Tool call {tname!r} passes unsupported kwargs {unknown_kw} not accepted by registry.py ({sorted(allowed_kw)})",
                                )

        label = str(path.relative_to(DATASET_ROOT))
        file_stats[label] = {
            "rows": len(rows),
            "undeclared_calls": undeclared,
            "unregistered_platform_calls": unregistered,
            "bad_json_args": bad_json_args,
            "loss_mask_errors": loss_mask_err,
            "bad_ending_role": bad_ending,
            "tool_calls": dict(tool_call_counts),
        }

    # Check training_recipe_qwen.json loss-masking config if in training_ready scope
    if scope in ("all", "training_ready"):
        recipe_path = DATASET_ROOT / "07_training_ready" / "training_recipe_qwen.json"
        if not recipe_path.is_file():
            add_defect(res, "@platform-builder", str(recipe_path), "training_recipe", "Missing 07_training_ready/training_recipe_qwen.json")
        else:
            rec_txt = recipe_path.read_text(encoding="utf-8-sig")
            rec_obj = json.loads(rec_txt)
            # Ensure assistant-only masking is explicitly configured
            lm = rec_obj.get("loss_masking") or rec_obj.get("loss_mask") or rec_obj
            sup_roles = lm.get("supervise_roles") if isinstance(lm, dict) else None
            res["checks"]["training_recipe_qwen"] = {"loaded": True, "supervise_roles": sup_roles}
            if sup_roles is not None:
                bad = {str(x).lower() for x in sup_roles} & {"tool", "system", "user", "judge"}
                if bad:
                    add_defect(res, "@platform-builder", str(recipe_path), "training_recipe", f"training_recipe_qwen supervises forbidden roles: {bad}")

    res["checks"]["tool_and_loss_mask_files"] = file_stats
    return res


# ---------------------------------------------------------------------------
# GATE 6: Strict Group-Aware Anti-Leakage Audit
# ---------------------------------------------------------------------------

def _audit_split_pair(
    name: str,
    owner: str,
    left_label: str,
    left_rows: List[Dict[str, Any]],
    right_label: str,
    right_rows: List[Dict[str, Any]],
    res: Dict[str, Any],
    check_intra_left_dups: bool = False,
    check_template_leak: bool = True,
) -> Dict[str, Any]:
    l_groups: Dict[str, str] = {}
    l_prompts: Dict[str, str] = {}
    l_qa: Dict[str, str] = {}
    l_traces: Dict[str, str] = {}
    l_templates: Dict[str, Tuple[str, str]] = {}
    l_ngrams: List[Tuple[str, Set[str], str]] = []
    l_calc_inputs: Dict[str, str] = {}
    l_asst_full: Dict[str, str] = {}
    intra_dups = 0
    split_wrapper_leaks = 0

    def _has_split_wrapper(u_tuple: Tuple[str, ...]) -> bool:
        return any(re.search(r"【(?:开发集|独立评测|训练集)", u) for u in u_tuple)

    for idx, r in enumerate(left_rows):
        sid = extract_sample_id(r, idx)
        for g in extract_group_ids(r):
            l_groups.setdefault(g, sid)
        u_tuple = user_messages(r)
        if u_tuple:
            if check_template_leak and _has_split_wrapper(u_tuple):
                split_wrapper_leaks += 1
                if split_wrapper_leaks <= 10:
                    add_defect(res, owner, left_label, sid, "User prompt leaks split-identity wrapper (【开发集/独立评测/训练集】)")
            u_norm = " || ".join(normalize_prompt_text(u) for u in u_tuple)
            l_prompts.setdefault(u_norm, sid)
            if check_template_leak:
                tmpl = " || ".join(strip_numbers_to_template(u) for u in u_tuple)
                if len(tmpl) >= 15:
                    l_templates.setdefault(tmpl, (sid, u_norm[:80]))
                if len(l_ngrams) < 3000:
                    l_ngrams.append((sid, char_ngrams(u_norm, 3), u_norm[:80]))
        if check_template_leak:
            ci = r.get("calc_inputs")
            if isinstance(ci, dict) and ci and ci.get("variant") != "missing_info":
                l_calc_inputs.setdefault(json.dumps(ci, sort_keys=True, ensure_ascii=False), sid)
            asst_s = " || ".join(a for a in assistant_messages(r) if a.strip())
            if len(asst_s) >= 40:
                l_asst_full.setdefault(asst_s, sid)
        qa_fp = exact_qa_fingerprint(r)
        if check_intra_left_dups and qa_fp in l_qa:
            intra_dups += 1
            if intra_dups <= 15:
                add_defect(res, owner, left_label, sid, f"Intra-split exact QA duplicate of {l_qa[qa_fp]}")
        l_qa.setdefault(qa_fp, sid)
        tr_fp = normalized_trace_fingerprint(r)
        l_traces.setdefault(tr_fp, sid)

    shared_groups = 0
    shared_prompts = 0
    shared_qa = 0
    shared_traces = 0
    shared_templates = 0
    shared_calc_inputs = 0
    shared_asst_full = 0
    near_dups_jaccard = 0
    max_jaccard = 0.0

    for idx, r in enumerate(right_rows):
        sid = extract_sample_id(r, idx)
        # Group overlap
        hit_g = [g for g in extract_group_ids(r) if g in l_groups]
        if hit_g:
            shared_groups += 1
            if shared_groups <= 15:
                add_defect(res, owner, f"{left_label} vs {right_label}", sid, f"Cross-split shared group ID {hit_g[0]} (also in {left_label}:{l_groups[hit_g[0]]})")
        # Prompt overlap
        u_tuple = user_messages(r)
        if u_tuple:
            if check_template_leak and _has_split_wrapper(u_tuple):
                split_wrapper_leaks += 1
                if split_wrapper_leaks <= 10:
                    add_defect(res, owner, right_label, sid, "User prompt leaks split-identity wrapper (【开发集/独立评测/训练集】)")
            u_norm = " || ".join(normalize_prompt_text(u) for u in u_tuple)
            if u_norm in l_prompts:
                shared_prompts += 1
                if shared_prompts <= 15:
                    add_defect(res, owner, f"{left_label} vs {right_label}", sid, f"Cross-split exact user prompt collision with {left_label}:{l_prompts[u_norm]}")
            if check_template_leak:
                tmpl = " || ".join(strip_numbers_to_template(u) for u in u_tuple)
                if len(tmpl) >= 15 and tmpl in l_templates:
                    shared_templates += 1
                    if shared_templates <= 15:
                        add_defect(res, owner, f"{left_label} vs {right_label}", sid, f"Cross-split numeric-substitution template collision with {left_label}:{l_templates[tmpl][0]} | tmpl={tmpl[:90]!r}")
                # Exact upper-bound pruned char-3gram Jaccard near-dup scan
                if len(right_rows) <= 1000 and len(l_ngrams) <= 3000:
                    r_ng = char_ngrams(u_norm, 3)
                    r_len = len(r_ng)
                    best_j = 0.0
                    best_l_sid = ""
                    if r_len:
                        for l_sid, l_ng, _ in l_ngrams:
                            l_len = len(l_ng)
                            if not l_len:
                                continue
                            # Exact upper bound: |A ∩ B| / |A ∪ B| <= min(|A|,|B|) / max(|A|,|B|)
                            ub = (r_len / l_len) if r_len <= l_len else (l_len / r_len)
                            if ub <= best_j and ub < 0.85:
                                continue
                            j = jaccard_sim(r_ng, l_ng)
                            if j > best_j:
                                best_j = j
                                best_l_sid = l_sid
                    if best_j > max_jaccard:
                        max_jaccard = best_j
                    if best_j >= 0.85:
                        near_dups_jaccard += 1
                        if near_dups_jaccard <= 10:
                            add_warning(res, owner, f"{left_label} vs {right_label}", f"High Jaccard ({best_j:.3f}) near-dup: {sid} vs {best_l_sid}")

        if check_template_leak:
            ci = r.get("calc_inputs")
            if isinstance(ci, dict) and ci and ci.get("variant") != "missing_info":
                ci_k = json.dumps(ci, sort_keys=True, ensure_ascii=False)
                if ci_k in l_calc_inputs:
                    shared_calc_inputs += 1
                    if shared_calc_inputs <= 15:
                        add_defect(res, owner, f"{left_label} vs {right_label}", sid, f"Cross-split identical calc_inputs collision with {left_label}:{l_calc_inputs[ci_k]}")
            asst_s = " || ".join(a for a in assistant_messages(r) if a.strip())
            if len(asst_s) >= 40 and asst_s in l_asst_full:
                shared_asst_full += 1
                if shared_asst_full <= 15:
                    add_defect(res, owner, f"{left_label} vs {right_label}", sid, f"Cross-split identical assistant answer collision with {left_label}:{l_asst_full[asst_s]}")

        # Exact QA overlap
        qa_fp = exact_qa_fingerprint(r)
        if qa_fp in l_qa:
            shared_qa += 1
            if shared_qa <= 15:
                add_defect(res, owner, f"{left_label} vs {right_label}", sid, f"Cross-split exact QA collision with {left_label}:{l_qa[qa_fp]}")

        # Normalized trace overlap
        tr_fp = normalized_trace_fingerprint(r)
        if tr_fp in l_traces:
            shared_traces += 1
            if shared_traces <= 15:
                add_defect(res, owner, f"{left_label} vs {right_label}", sid, f"Cross-split normalized tool-trace collision with {left_label}:{l_traces[tr_fp]}")

    return {
        "pair": name,
        "left_rows": len(left_rows),
        "right_rows": len(right_rows),
        "intra_left_exact_qa_dups": intra_dups,
        "split_wrapper_leaks": split_wrapper_leaks,
        "shared_groups": shared_groups,
        "shared_exact_prompts": shared_prompts,
        "shared_exact_qa": shared_qa,
        "shared_normalized_traces": shared_traces,
        "shared_numeric_templates": shared_templates,
        "shared_calc_inputs": shared_calc_inputs,
        "shared_assistant_answers": shared_asst_full,
        "near_dups_jaccard_ge_085": near_dups_jaccard,
        "max_cross_split_jaccard": round(max_jaccard, 4),
    }


def _audit_a02_a03_and_a09_a10_cross_split(res: Dict[str, Any]) -> Dict[str, Any]:
    """Independently check A02/A03 page_key & table_key and A09/A10 question overlap across train/dev."""
    pub_dir = DATASET_ROOT / "01_raw_external" / "public_training"
    ext_dir = DATASET_ROOT / "04_curated_external"
    report: Dict[str, Any] = {}
    if not ext_dir.is_dir():
        return report

    finqa_idx = build_raw_finqa_convfinqa_index(pub_dir) if pub_dir.is_dir() else {}

    # A02 + A03 joint page_key / table_key check
    split_pages: Dict[str, Dict[str, str]] = {"train": {}, "dev": {}}
    split_tables: Dict[str, Dict[str, str]] = {"train": {}, "dev": {}}
    unmapped_a02_a03 = 0

    for sp, sub in (("train", "sft_train"), ("dev", "sft_dev")):
        for p in _collect_jsonl_files(ext_dir / sub):
            if p.name.startswith("external_sft_"):
                continue
            for idx, row in enumerate(load_jsonl(p)):
                meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
                src = str(row.get("source_id") or meta.get("source_id") or prov.get("source_id") or "").upper()
                if src not in {"A02", "A03"}:
                    continue
                sid = extract_sample_id(row, idx)
                raw_id = str(
                    row.get("original_id")
                    or row.get("raw_id")
                    or meta.get("original_id")
                    or meta.get("raw_id")
                    or prov.get("original_id")
                    or prov.get("source_record_id")
                    or ""
                ).strip()
                raw = finqa_idx.get(f"{src}::{raw_id}") or finqa_idx.get(raw_id)
                pk = (raw or {}).get("page_key") or row.get("page_key") or meta.get("page_key") or prov.get("page_key")
                tk = (raw or {}).get("table_key") or row.get("table_key") or meta.get("table_key") or prov.get("table_key")
                if not pk or not tk:
                    unmapped_a02_a03 += 1
                    continue
                split_pages[sp].setdefault(str(pk), f"{src}:{sid}")
                split_tables[sp].setdefault(str(tk), f"{src}:{sid}")

    page_overlap = sorted(set(split_pages["train"]) & set(split_pages["dev"]))
    table_overlap = sorted(set(split_tables["train"]) & set(split_tables["dev"]))
    report["a02_a03_joint_partition"] = {
        "train_pages": len(split_pages["train"]),
        "dev_pages": len(split_pages["dev"]),
        "shared_page_keys": len(page_overlap),
        "shared_table_keys": len(table_overlap),
        "unmapped_records": unmapped_a02_a03,
    }
    for pk in page_overlap[:15]:
        add_defect(res, "@external-curate", "04_curated_external", pk, f"A02/A03 PDF page_key crosses train/dev: {split_pages['train'][pk]} vs {split_pages['dev'][pk]}")
    for tk in table_overlap[:15]:
        add_defect(res, "@external-curate", "04_curated_external", tk[:16], f"A02/A03 normalized table_key crosses train/dev: {split_tables['train'][tk]} vs {split_tables['dev'][tk]}")

    # A09 + A10 joint normalized prompt check across train vs dev (both SFT and DPO!)
    a09_a10_q: Dict[str, Dict[str, str]] = {"train": {}, "dev": {}}

    def _extract_a09_a10_prompt(row: Dict[str, Any]) -> str:
        u = user_messages(row)
        if u:
            return normalize_prompt_text(" || ".join(u))
        for k in ("prompt_messages", "prompt", "question", "input", "user_prompt"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                return normalize_prompt_text(v)
            if isinstance(v, list):
                txt = " || ".join(str(m.get("content", "")) for m in v if isinstance(m, dict) and m.get("role") == "user")
                if txt.strip():
                    return normalize_prompt_text(txt)
        return ""

    for sp, sub in (("train", "sft_train"), ("dev", "sft_dev")):
        for p in _collect_jsonl_files(ext_dir / sub):
            for idx, row in enumerate(load_jsonl(p)):
                meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                src = str(row.get("source_id") or meta.get("source_id") or "").upper()
                if src == "A09":
                    q = _extract_a09_a10_prompt(row)
                    if q:
                        a09_a10_q[sp].setdefault(q, f"A09:{extract_sample_id(row, idx)}")

    pref_dir = ext_dir / "preference_dpo"
    for sp, fn in (("train", "A10_when2call_pref_train.jsonl"), ("dev", "A10_when2call_pref_dev.jsonl")):
        p = pref_dir / fn
        if p.is_file():
            for idx, row in enumerate(load_jsonl(p)):
                q = _extract_a09_a10_prompt(row)
                if q:
                    a09_a10_q[sp].setdefault(q, f"A10:{extract_sample_id(row, idx)}")

    q_overlap = sorted(set(a09_a10_q["train"]) & set(a09_a10_q["dev"]))
    report["a09_a10_joint_partition"] = {
        "train_unique_questions": len(a09_a10_q["train"]),
        "dev_unique_questions": len(a09_a10_q["dev"]),
        "shared_questions_train_vs_dev": len(q_overlap),
    }
    for q in q_overlap[:15]:
        add_defect(res, "@external-curate", "04_curated_external", a09_a10_q["dev"][q], f"A09/A10 question crosses train/dev: {a09_a10_q['train'][q]} vs {a09_a10_q['dev'][q]}")

    return report


def run_gate6(scope: str = "all") -> Dict[str, Any]:
    res = make_result("Gate 6 — Strict Group-Aware Anti-Leakage Audit")
    pair_reports: List[Dict[str, Any]] = []

    if scope in ("all", "remediated_v2"):
        r_tr = DATASET_ROOT / "03_remediated_v2" / "v2_remediated_train.jsonl"
        r_dv = DATASET_ROOT / "03_remediated_v2" / "v2_remediated_dev.jsonl"
        if r_tr.is_file() and r_dv.is_file():
            pair_reports.append(_audit_split_pair(
                "03_remediated_v2: train vs dev", "@v2-remediator",
                "v2_remediated_train", load_jsonl(r_tr),
                "v2_remediated_dev", load_jsonl(r_dv),
                res, check_intra_left_dups=True, check_template_leak=True,
            ))

    if scope in ("all", "curated_external"):
        res["checks"]["external_joint_partitions"] = _audit_a02_a03_and_a09_a10_cross_split(res)
        tr_rows: List[Dict[str, Any]] = []
        dv_rows: List[Dict[str, Any]] = []
        for p in _collect_jsonl_files(DATASET_ROOT / "04_curated_external" / "sft_train"):
            if p.name.startswith("external_sft_") or "merged" in p.name.lower():
                continue
            tr_rows.extend(load_jsonl(p))
        for p in _collect_jsonl_files(DATASET_ROOT / "04_curated_external" / "sft_dev"):
            if p.name.startswith("external_sft_") or "merged" in p.name.lower():
                continue
            dv_rows.extend(load_jsonl(p))
        if tr_rows and dv_rows:
            pair_reports.append(_audit_split_pair(
                "04_curated_external: sft_train vs sft_dev", "@external-curate",
                "ext_sft_train", tr_rows, "ext_sft_dev", dv_rows,
                res, check_intra_left_dups=False, check_template_leak=False,
            ))

    if scope in ("all", "platform_dataset"):
        pdir = DATASET_ROOT / "05_platform_dataset"
        p_tr = pdir / "pilot_500_train.jsonl"
        p_dv = pdir / "pilot_500_dev.jsonl"
        p_ev = pdir / "pilot_500_eval_pilot.jsonl"
        if p_tr.is_file() and p_dv.is_file():
            tr_r, dv_r = load_jsonl(p_tr), load_jsonl(p_dv)
            pair_reports.append(_audit_split_pair(
                "05_platform_dataset: train vs dev", "@platform-builder",
                "pilot_500_train", tr_r, "pilot_500_dev", dv_r,
                res, check_intra_left_dups=True, check_template_leak=True,
            ))
            if p_ev.is_file():
                ev_r = load_jsonl(p_ev)
                pair_reports.append(_audit_split_pair(
                    "05_platform_dataset: train vs eval_pilot", "@platform-builder",
                    "pilot_500_train", tr_r, "pilot_500_eval_pilot", ev_r,
                    res, check_intra_left_dups=False, check_template_leak=True,
                ))
                pair_reports.append(_audit_split_pair(
                    "05_platform_dataset: dev vs eval_pilot", "@platform-builder",
                    "pilot_500_dev", dv_r, "pilot_500_eval_pilot", ev_r,
                    res, check_intra_left_dups=False, check_template_leak=True,
                ))

    if scope in ("all", "training_ready"):
        tdir = DATASET_ROOT / "07_training_ready"
        t_tr = tdir / "sft_train_all.jsonl"
        t_dv = tdir / "sft_dev_all.jsonl"
        t_ev = tdir / "eval_pilot_isolated.jsonl"
        c_tr = tdir / "sft_train_platform_core.jsonl"
        c_dv = tdir / "sft_dev_platform_core.jsonl"
        if c_tr.is_file() and c_dv.is_file():
            pair_reports.append(_audit_split_pair(
                "07_training_ready: platform_core train vs dev", "@platform-builder",
                "sft_train_platform_core", load_jsonl(c_tr),
                "sft_dev_platform_core", load_jsonl(c_dv),
                res, check_intra_left_dups=True, check_template_leak=True,
            ))
        if t_tr.is_file() and t_dv.is_file():
            tr_all, dv_all = load_jsonl(t_tr), load_jsonl(t_dv)
            pair_reports.append(_audit_split_pair(
                "07_training_ready: sft_train_all vs sft_dev_all", "@platform-builder",
                "sft_train_all", tr_all, "sft_dev_all", dv_all,
                res, check_intra_left_dups=False, check_template_leak=False,
            ))
            if t_ev.is_file():
                ev_all = load_jsonl(t_ev)
                pair_reports.append(_audit_split_pair(
                    "07_training_ready: sft_train_all vs eval_pilot_isolated", "@platform-builder",
                    "sft_train_all", tr_all, "eval_pilot_isolated", ev_all,
                    res, check_intra_left_dups=False, check_template_leak=False,
                ))
                pair_reports.append(_audit_split_pair(
                    "07_training_ready: sft_dev_all vs eval_pilot_isolated", "@platform-builder",
                    "sft_dev_all", dv_all, "eval_pilot_isolated", ev_all,
                    res, check_intra_left_dups=False, check_template_leak=False,
                ))

    res["checks"]["split_pair_audits"] = pair_reports
    return res


# ---------------------------------------------------------------------------
# GATE 7: Business Metrics Readiness & Untouched Original Assets
# ---------------------------------------------------------------------------

def run_gate7(scope: str = "all") -> Dict[str, Any]:
    res = make_result("Gate 7 — Business Metrics Readiness & Untouched Original Assets")

    # 7A: Re-verify ALL baseline original files are 100% byte-for-byte untouched!
    if not BASELINE_JSON.is_file():
        add_defect(res, "@verifier", str(BASELINE_JSON), "baseline_integrity", "Missing baseline_integrity.json")
    else:
        snap = json.loads(BASELINE_JSON.read_text(encoding="utf-8-sig"))
        baseline_checks = []
        for entry in snap.get("files", []):
            p = Path(entry["path"])
            if not entry.get("exists"):
                still_missing = not p.exists()
                baseline_checks.append({"path": str(p), "unchanged": still_missing})
                if not still_missing:
                    add_defect(res, "@coordinator", str(p), "baseline", "File did not exist at baseline but now exists")
                continue
            if not p.is_file():
                baseline_checks.append({"path": str(p), "unchanged": False, "reason": "deleted"})
                add_defect(res, "@coordinator", str(p), "baseline", "Original baseline file was deleted!")
                continue
            b, h = sha256_file(p)
            ok = (b == entry["size_bytes"] and h == entry["sha256"])
            baseline_checks.append({"path": str(p), "unchanged": ok, "bytes": b, "sha256": h})
            if not ok:
                add_defect(res, "@coordinator", str(p), "baseline", f"ORIGINAL FILE MODIFIED! baseline=({entry['size_bytes']}, {entry['sha256']}), now=({b}, {h})")
        res["checks"]["original_assets_integrity"] = baseline_checks

    # 7B: Verify 12-domain 65,000-sample blueprint
    if scope in ("all", "platform_dataset", "training_ready"):
        bp_path = DATASET_ROOT / "05_platform_dataset" / "blueprint_65k.json"
        if not bp_path.is_file():
            add_defect(res, "@platform-builder", str(bp_path), "blueprint_65k", "Missing 05_platform_dataset/blueprint_65k.json")
        else:
            bp = json.loads(bp_path.read_text(encoding="utf-8-sig"))
            domains = bp.get("domains") or bp.get("domain_quotas") or (bp if isinstance(bp, list) else [])
            if isinstance(domains, dict):
                dom_list = [{"name": k, **(v if isinstance(v, dict) else {"target_count": v})} for k, v in domains.items()]
            else:
                dom_list = list(domains)
            total_samples = 0
            total_pct = 0.0
            counts_found = []
            for d in dom_list:
                if not isinstance(d, dict):
                    continue
                cnt = d.get("target_samples") or d.get("target_count") or d.get("count") or d.get("quota") or d.get("samples") or 0
                pct = d.get("exact_share_pct") or d.get("target_share_pct") or d.get("percentage") or d.get("share_pct") or d.get("proportion_pct") or d.get("ratio") or 0
                total_samples += int(cnt)
                counts_found.append(int(cnt))
                p_val = float(pct)
                total_pct += p_val * 100.0 if 0 < p_val <= 1.0 else p_val
            exp_sorted = sorted(q for _, q in EXPECTED_65K_BLUEPRINT_QUOTAS)
            res["checks"]["blueprint_65k"] = {
                "domain_count": len(dom_list),
                "total_samples": total_samples,
                "total_pct": round(total_pct, 2),
                "quota_multiset_exact_match": sorted(counts_found) == exp_sorted,
            }
            if len(dom_list) != 12 or total_samples != 65000 or sorted(counts_found) != exp_sorted:
                add_defect(res, "@platform-builder", str(bp_path), "blueprint_65k", f"Blueprint mismatch: domains={len(dom_list)}, total={total_samples}, quotas={sorted(counts_found)} vs expected {exp_sorted}")

    # 7C: Verify 07_training_ready/ SHA-256 manifest matches disk files 100%
    if scope in ("all", "training_ready"):
        tr_dir = DATASET_ROOT / "07_training_ready"
        man_path = tr_dir / "release_manifest.json"
        if not man_path.is_file():
            add_defect(res, "@platform-builder", str(man_path), "release_manifest", "Missing 07_training_ready/release_manifest.json")
        else:
            man = json.loads(man_path.read_text(encoding="utf-8-sig"))
            files_spec = man.get("files") or man.get("artifacts") or man.get("hashes") or {}
            manifest_checks = {}
            entries_iter: List[Tuple[str, Dict[str, Any]]] = []
            if isinstance(files_spec, dict):
                for k, v in files_spec.items():
                    entries_iter.append((k, v if isinstance(v, dict) else {"sha256": v}))
            elif isinstance(files_spec, list):
                for item in files_spec:
                    if isinstance(item, dict):
                        k = str(item.get("filename") or item.get("file") or item.get("path") or "")
                        entries_iter.append((k, item))

            checked_names: Set[str] = set()
            for fname, info in entries_iter:
                p = Path(info.get("path") or fname)
                if not p.is_absolute():
                    p = tr_dir / p
                checked_names.add(p.name)
                if not p.is_file():
                    manifest_checks[p.name] = {"ok": False, "reason": "missing_on_disk"}
                    add_defect(res, "@platform-builder", str(p), p.name, "File listed in release_manifest.json missing on disk")
                    continue
                b, h = sha256_file(p)
                exp_sha = info.get("sha256") or info.get("raw_bytes_sha256")
                exp_bytes = info.get("bytes") if "bytes" in info else info.get("size_bytes")
                exp_rows = info.get("rows") if "rows" in info else info.get("row_count")
                row_ok = True
                act_rows = None
                if p.suffix == ".jsonl":
                    act_rows = len(load_jsonl(p))
                    if exp_rows is not None and int(exp_rows) != act_rows:
                        row_ok = False
                sha_ok = (exp_sha is None) or (str(exp_sha).lower() == h)
                byte_ok = (exp_bytes is None) or (int(exp_bytes) == b)
                ok = sha_ok and byte_ok and row_ok and (exp_sha is not None)
                manifest_checks[p.name] = {"ok": ok, "bytes": b, "sha256": h, "rows": act_rows}
                if not ok:
                    add_defect(
                        res, "@platform-builder", str(p), p.name,
                        f"release_manifest mismatch: sha_ok={sha_ok}, byte_ok={byte_ok}, row_ok={row_ok}, exp_sha={exp_sha}, got_sha={h}",
                    )
            # Ensure every required JSONL in 07_training_ready is present & manifested
            required_release_files = [
                "sft_train_all.jsonl", "sft_dev_all.jsonl",
                "sft_train_platform_core.jsonl", "sft_dev_platform_core.jsonl",
                "dpo_pref_train.jsonl", "dpo_pref_dev.jsonl",
                "eval_pilot_isolated.jsonl",
            ]
            missing_req = [f for f in required_release_files if not (tr_dir / f).is_file() or f not in checked_names]
            if missing_req:
                add_defect(res, "@platform-builder", str(tr_dir), "release_files", f"Required release files missing or unmanifested: {missing_req}")
            res["checks"]["training_ready_manifest"] = manifest_checks

        readme_path = DATASET_ROOT / "README.md"
        res["checks"]["master_readme_exists"] = readme_path.is_file() and readme_path.stat().st_size > 500
        if not res["checks"]["master_readme_exists"]:
            add_defect(res, "@platform-builder", str(readme_path), "README", "Missing or trivial master 训练集/README.md")

    return res


def _find_v4_files(v4_dir: Path) -> Dict[str, Optional[Path]]:
    """Locate platform_v4_2500 train / dev / eval_holdout / dpo_train / dpo_dev JSONL files flexibly."""
    if not v4_dir.is_dir():
        return {"train": None, "dev": None, "eval": None, "dpo_train": None, "dpo_dev": None}
    all_j = sorted(v4_dir.glob("*.jsonl"))
    def _pick(*patterns: str) -> Optional[Path]:
        for pat in patterns:
            for p in all_j:
                if re.search(pat, p.name, re.IGNORECASE):
                    return p
        return None
    return {
        "train": _pick(r"(?:^|_)train\.jsonl$", r"v4.*train\.jsonl$"),
        "dev": _pick(r"(?:^|_)dev\.jsonl$", r"v4.*dev\.jsonl$"),
        "eval": _pick(r"eval.*holdout.*\.jsonl$", r"eval.*\.jsonl$"),
        "dpo_train": _pick(r"dpo.*train\.jsonl$"),
        "dpo_dev": _pick(r"dpo.*dev\.jsonl$"),
    }


def _run_phase2_platform_v4_and_release_v4(stage: str, gates_map: Dict[int, Dict[str, Any]]) -> None:
    """Extend Gates 1-7 with full Phase 2 Platform v4 (2,500+) and Release v4 independent audits."""
    v4_dir = DATASET_ROOT / "05_platform_dataset" / "platform_v4_2500"
    tr_dir = DATASET_ROOT / "07_training_ready"
    reg = parse_registry_ast()
    registered_set = set(reg["handlers"])
    handler_params = reg.get("handler_params", {})

    v4_files = _find_v4_files(v4_dir)
    if stage in ("platform_v4", "all_v2"):
        for k, p in v4_files.items():
            if p is None or not p.is_file():
                add_defect(gates_map[1], "@platform-builder", str(v4_dir), f"v4_{k}", f"Missing platform_v4_2500 {k} JSONL file")

    # Gate 1: Secrets + provenance + isolation on v4 & new release v4 files
    if 1 in gates_map:
        g1 = gates_map[1]
        sec = scan_for_leaked_secrets(DATASET_ROOT)
        g1["checks"]["secrets_scan_v2"] = {"files_scanned": sec["files_scanned"], "hits": len(sec["secret_hits"])}
        for hit in sec["secret_hits"]:
            add_defect(g1, "@platform-builder", hit["file"], hit["pattern"], f"Leaked secret pattern ({hit['redacted_preview']})")

        extra_scan: List[Tuple[str, Path, bool, bool]] = []
        if stage in ("platform_v4", "all_v2"):
            for k in ("train", "dev", "eval", "dpo_train", "dpo_dev"):
                if v4_files[k] and v4_files[k].is_file():
                    extra_scan.append((f"platform_v4/{v4_files[k].name}", v4_files[k], k in ("train", "dev", "eval"), True))
        if stage in ("release_v4", "all_v2"):
            for fn, is_sft in (
                ("sft_train_balanced_curriculum.jsonl", True),
                ("sft_dev_balanced_curriculum.jsonl", True),
                ("eval_v4_holdout_isolated.jsonl", True),
            ):
                p = tr_dir / fn
                if p.is_file():
                    extra_scan.append((f"07_training_ready/{fn}", p, is_sft, fn == "eval_v4_holdout_isolated.jsonl"))
                else:
                    add_defect(g1, "@platform-builder", str(p), fn, f"Missing Release v4 file: {fn}")

        v4_prov: Dict[str, Any] = {}
        for label, path, is_sft, require_sim in extra_scan:
            rows = load_jsonl(path)
            iso_err = prov_err = sim_err = 0
            for idx, row in enumerate(rows):
                sid = extract_sample_id(row, idx)
                for issue in _scan_record_for_forbidden_isolation(row, str(path), sid, is_sft):
                    # Allow eval_v4_holdout inside its own isolated holdout file
                    if "eval" in label and "eval_pilot" in issue:
                        continue
                    iso_err += 1
                    if iso_err <= 15:
                        add_defect(g1, "@platform-builder", str(path), sid, issue)
                miss = _check_required_provenance(row)
                if miss:
                    prov_err += 1
                    if prov_err <= 15:
                        add_defect(g1, "@platform-builder", str(path), sid, f"Missing provenance fields: {miss}")
                if require_sim:
                    origin = row.get("origin_type") or (row.get("provenance") or {}).get("origin_type") or (row.get("metadata") or {}).get("origin_type")
                    if origin != "simulated_verified_engine":
                        sim_err += 1
                        if sim_err <= 10:
                            add_defect(g1, "@platform-builder", str(path), sid, f"Expected origin_type='simulated_verified_engine', got {origin!r}")
            v4_prov[label] = {"rows": len(rows), "iso_err": iso_err, "prov_err": prov_err, "sim_err": sim_err}
        g1["checks"]["phase2_v4_provenance"] = v4_prov

    # Gate 2: Bitemporal + SEC filed_date + ALFRED vintage_date + CN/US official holiday checks
    if 2 in gates_map:
        g2 = gates_map[2]
        p2_bt_stats: Counter = Counter()
        bt_targets: List[Path] = []
        if stage in ("platform_v4", "all_v2"):
            for k in ("train", "dev", "eval"):
                if v4_files[k] and v4_files[k].is_file():
                    bt_targets.append(v4_files[k])
        if stage in ("release_v4", "all_v2"):
            for fn in ("sft_train_platform_core.jsonl", "sft_dev_platform_core.jsonl", "eval_v4_holdout_isolated.jsonl"):
                p = tr_dir / fn
                if p.is_file():
                    bt_targets.append(p)
        for p in bt_targets:
            for row in load_jsonl(p):
                _audit_record_bitemporal(row, str(p), "@platform-builder", g2, p2_bt_stats)
                check_record_phase2_bitemporal(row, str(p), "@platform-builder", g2, p2_bt_stats, add_defect)
        g2["checks"]["phase2_bitemporal_stats"] = dict(p2_bt_stats)

    # Gate 3: Independent math recomputation across platform_v4_2500 & eval_v4_holdout
    if 3 in gates_map:
        g3 = gates_map[3]
        p2_mstats: Counter = Counter()
        m_targets: List[Path] = []
        if stage in ("platform_v4", "all_v2"):
            for k in ("train", "dev", "eval"):
                if v4_files[k] and v4_files[k].is_file():
                    m_targets.append(v4_files[k])
        if stage in ("release_v4", "all_v2"):
            p = tr_dir / "eval_v4_holdout_isolated.jsonl"
            if p.is_file():
                m_targets.append(p)
        for p in m_targets:
            for row in load_jsonl(p):
                _recompute_record_math(row, str(p), "@platform-builder", g3, p2_mstats)
        g3["checks"]["phase2_v4_recomp_stats"] = dict(p2_mstats)

    # Gate 4: 2,500+ independent groups, 100% multi-turn, >=30% 3+ turns, 12 domains, 10 hard cases, 1,000+ DPO
    if 4 in gates_map and stage in ("platform_v4", "all_v2"):
        g4 = gates_map[4]
        v4_groups: Dict[str, Set[str]] = {"train": set(), "dev": set(), "eval": set()}
        all_v4_g: Set[str] = set()
        dom_counts: Counter = Counter()
        hc_counts: Dict[str, Set[str]] = defaultdict(set)
        tot_r = ge2 = ge3 = 0
        for sp_k in ("train", "dev", "eval"):
            p = v4_files[sp_k]
            if not p or not p.is_file():
                continue
            for idx, r in enumerate(load_jsonl(p)):
                tot_r += 1
                gid = extract_primary_group_id(r)
                if gid:
                    v4_groups[sp_k].add(gid)
                    all_v4_g.add(gid)
                dom = str(r.get("domain_bucket") or r.get("domain_id") or (r.get("metadata") or {}).get("domain_bucket") or "").strip()
                if dom:
                    dom_counts[dom] += 1
                ut = len(user_messages(r))
                if ut >= 2:
                    ge2 += 1
                if ut >= 3:
                    ge3 += 1
                for hc in _match_hard_scenarios(r):
                    hc_counts[hc].add(gid or str(idx))

        dpo_tr_rows = load_jsonl(v4_files["dpo_train"]) if (v4_files["dpo_train"] and v4_files["dpo_train"].is_file()) else []
        dpo_dv_rows = load_jsonl(v4_files["dpo_dev"]) if (v4_files["dpo_dev"] and v4_files["dpo_dev"].is_file()) else []
        dpo_total = len(dpo_tr_rows) + len(dpo_dv_rows)
        bad_dpo = 0
        dpo_eval_leak = 0
        for r in dpo_tr_rows + dpo_dv_rows:
            ch = r.get("chosen") or r.get("chosen_response")
            rj = r.get("rejected") or r.get("rejected_response")
            if not ch or not rj or ch == rj:
                bad_dpo += 1
            if extract_primary_group_id(r) in v4_groups["eval"]:
                dpo_eval_leak += 1

        g4["checks"]["platform_v4_2500"] = {
            "total_groups": len(all_v4_g),
            "split_groups": {k: len(v) for k, v in v4_groups.items()},
            "total_rows": tot_r,
            "user_turns_ge_2": ge2,
            "user_turns_ge_3": ge3,
            "ge3_ratio": round(ge3 / tot_r, 4) if tot_r else 0.0,
            "domain_count": len(dom_counts),
            "domain_distribution": dict(dom_counts),
            "hard_cases": {k: len(hc_counts.get(k, set())) for k in MANDATORY_10_HARD_SCENARIOS},
            "v4_dpo_train": len(dpo_tr_rows),
            "v4_dpo_dev": len(dpo_dv_rows),
            "v4_dpo_invalid": bad_dpo,
            "v4_dpo_eval_leak": dpo_eval_leak,
        }
        if len(all_v4_g) < 2500:
            add_defect(g4, "@platform-builder", str(v4_dir), "v4_groups", f"Expected >= 2,500 independent groups, got {len(all_v4_g)}")
        if len(v4_groups["train"]) < 1900 or len(v4_groups["dev"]) < 350 or len(v4_groups["eval"]) < 250:
            add_defect(g4, "@platform-builder", str(v4_dir), "v4_split_sizes", f"Split groups below target (1900/350/250): { {k: len(v) for k, v in v4_groups.items()} }")
        if tot_r > 0 and ge2 < tot_r:
            add_defect(g4, "@platform-builder", str(v4_dir), "v4_multiturn", f"Expected 100% multi-turn (user>=2), got {ge2}/{tot_r}")
        if tot_r > 0 and (ge3 / tot_r) < 0.30:
            add_defect(g4, "@platform-builder", str(v4_dir), "v4_multiturn_3plus", f"Expected >= 30% user_turns>=3, got {ge3}/{tot_r} ({ge3/tot_r:.1%})")
        if len(dom_counts) < 12:
            add_defect(g4, "@platform-builder", str(v4_dir), "v4_domains", f"Expected all 12 domains covered, got {len(dom_counts)}")
        for hc_k, spec in MANDATORY_10_HARD_SCENARIOS.items():
            if len(hc_counts.get(hc_k, set())) == 0:
                add_defect(g4, "@platform-builder", str(v4_dir), hc_k, f"v4 missing mandatory hard case: {hc_k} ({spec['cn']})")
        if dpo_total < 1000 or bad_dpo > 0 or dpo_eval_leak > 0:
            add_defect(g4, "@platform-builder", str(v4_dir), "v4_dpo", f"v4 DPO check failed: total={dpo_total} (<1000), bad={bad_dpo}, eval_leak={dpo_eval_leak}")

    # Gate 5: Tool Registry + Kwargs + Loss Masking on v4 & Release v4 + Qwen DataLoader
    if 5 in gates_map:
        g5 = gates_map[5]
        t5_targets: List[Tuple[Path, bool]] = []
        if stage in ("platform_v4", "all_v2"):
            for k in ("train", "dev", "eval"):
                if v4_files[k] and v4_files[k].is_file():
                    t5_targets.append((v4_files[k], True))
        if stage in ("release_v4", "all_v2"):
            for fn, strict_p in (
                ("sft_train_balanced_curriculum.jsonl", False),
                ("sft_dev_balanced_curriculum.jsonl", False),
                ("eval_v4_holdout_isolated.jsonl", True),
            ):
                p = tr_dir / fn
                if p.is_file():
                    t5_targets.append((p, strict_p))
        v4_tool_stats: Dict[str, Any] = {}
        all_v4_tools_seen: Set[str] = set()
        for p, strict_p in t5_targets:
            rows = load_jsonl(p)
            und = unreg = bad_a = lm_e = 0
            for idx, r in enumerate(rows):
                sid = extract_sample_id(r, idx)
                declared = {str((t.get("function") or t).get("name") or "") for t in (r.get("tools") or []) if isinstance(t, dict)}
                sup = r.get("supervise_roles")
                if sup != ["assistant"]:
                    lm_e += 1
                    if lm_e <= 10:
                        add_defect(g5, "@platform-builder", str(p), sid, f"Invalid supervise_roles={sup!r}")
                for m in get_messages(r):
                    for tc in m.get("tool_calls") or []:
                        fn_d = tc.get("function") or {}
                        tn = str(fn_d.get("name") or "")
                        if strict_p:
                            all_v4_tools_seen.add(tn)
                        if tn not in declared:
                            und += 1
                            if und <= 15:
                                add_defect(g5, "@platform-builder", str(p), sid, f"Undeclared tool call {tn!r}")
                        if strict_p and tn not in registered_set:
                            unreg += 1
                            if unreg <= 15:
                                add_defect(g5, "@platform-builder", str(p), sid, f"Unregistered platform tool {tn!r}")
                        raw_a = fn_d.get("arguments")
                        parsed_a = None
                        if isinstance(raw_a, str):
                            try:
                                parsed_a = json.loads(raw_a)
                            except Exception:
                                bad_a += 1
                        elif isinstance(raw_a, dict):
                            parsed_a = raw_a
                        if strict_p and isinstance(parsed_a, dict) and tn in handler_params:
                            unk = sorted(set(parsed_a.keys()) - set(handler_params[tn]))
                            if unk:
                                bad_a += 1
                                if bad_a <= 15:
                                    add_defect(g5, "@platform-builder", str(p), sid, f"Tool {tn!r} unsupported kwargs {unk}")
            v4_tool_stats[str(p.relative_to(DATASET_ROOT))] = {"rows": len(rows), "undeclared": und, "unregistered": unreg, "bad_args": bad_a, "loss_mask_err": lm_e}
        if stage in ("platform_v4", "all_v2"):
            miss_tools = sorted(registered_set - all_v4_tools_seen)
            if miss_tools:
                add_defect(g5, "@platform-builder", str(v4_dir), "tool_coverage", f"platform_v4_2500 missing registered tools: {miss_tools}")
            v4_tool_stats["platform_v4_tools_covered"] = len(all_v4_tools_seen & registered_set)
        g5["checks"]["phase2_v4_tool_compliance"] = v4_tool_stats

    # Gate 6: Exhaustive v4 cross-split, cross-dataset, and G01-G05 overlap checks
    if 6 in gates_map:
        g6 = gates_map[6]
        p2_pairs: List[Dict[str, Any]] = []
        if stage in ("platform_v4", "all_v2") and v4_files["train"] and v4_files["dev"] and v4_files["eval"]:
            v4_tr = load_jsonl(v4_files["train"])
            v4_dv = load_jsonl(v4_files["dev"])
            v4_ev = load_jsonl(v4_files["eval"])
            p2_pairs.append(_audit_split_pair("platform_v4: train vs dev", "@platform-builder", "v4_train", v4_tr, "v4_dev", v4_dv, g6, check_intra_left_dups=True, check_template_leak=True))
            p2_pairs.append(_audit_split_pair("platform_v4: train vs eval_holdout", "@platform-builder", "v4_train", v4_tr, "v4_eval_holdout", v4_ev, g6, check_intra_left_dups=False, check_template_leak=True))
            p2_pairs.append(_audit_split_pair("platform_v4: dev vs eval_holdout", "@platform-builder", "v4_dev", v4_dv, "v4_eval_holdout", v4_ev, g6, check_intra_left_dups=False, check_template_leak=True))

            # Cross-dataset disjointness: pilot_500 vs platform_v4_2500, remediated_v2 vs platform_v4_2500
            p500_all = load_jsonl(DATASET_ROOT / "05_platform_dataset" / "pilot_500_train.jsonl") + load_jsonl(DATASET_ROOT / "05_platform_dataset" / "pilot_500_dev.jsonl") + load_jsonl(DATASET_ROOT / "05_platform_dataset" / "pilot_500_eval_pilot.jsonl")
            rem_all = load_jsonl(DATASET_ROOT / "03_remediated_v2" / "v2_remediated_train.jsonl") + load_jsonl(DATASET_ROOT / "03_remediated_v2" / "v2_remediated_dev.jsonl")
            v4_all = v4_tr + v4_dv + v4_ev
            p2_pairs.append(_audit_split_pair("cross-dataset: pilot_500 vs platform_v4_2500", "@platform-builder", "pilot_500_all", p500_all, "platform_v4_all", v4_all, g6, check_intra_left_dups=False, check_template_leak=False))
            p2_pairs.append(_audit_split_pair("cross-dataset: remediated_v2 vs platform_v4_2500", "@platform-builder", "remediated_v2_all", rem_all, "platform_v4_all", v4_all, g6, check_intra_left_dups=False, check_template_leak=False))

        if stage in ("release_v4", "all_v2"):
            bal_tr_p = tr_dir / "sft_train_balanced_curriculum.jsonl"
            bal_dv_p = tr_dir / "sft_dev_balanced_curriculum.jsonl"
            ev_v4_p = tr_dir / "eval_v4_holdout_isolated.jsonl"
            sft_tr_p = tr_dir / "sft_train_all.jsonl"
            sft_dv_p = tr_dir / "sft_dev_all.jsonl"
            if bal_tr_p.is_file() and bal_dv_p.is_file():
                p2_pairs.append(_audit_split_pair("07_training_ready: balanced train vs dev", "@platform-builder", "sft_train_balanced", load_jsonl(bal_tr_p), "sft_dev_balanced", load_jsonl(bal_dv_p), g6, check_intra_left_dups=False, check_template_leak=False))
            if sft_tr_p.is_file() and ev_v4_p.is_file():
                ev_v4_r = load_jsonl(ev_v4_p)
                p2_pairs.append(_audit_split_pair("07_training_ready: sft_train_all vs eval_v4_holdout", "@platform-builder", "sft_train_all", load_jsonl(sft_tr_p), "eval_v4_holdout_isolated", ev_v4_r, g6, check_intra_left_dups=False, check_template_leak=False))
                if sft_dv_p.is_file():
                    p2_pairs.append(_audit_split_pair("07_training_ready: sft_dev_all vs eval_v4_holdout", "@platform-builder", "sft_dev_all", load_jsonl(sft_dv_p), "eval_v4_holdout_isolated", ev_v4_r, g6, check_intra_left_dups=False, check_template_leak=False))

            # Check ALL sft_train_all / sft_dev_all against G01-G05 fingerprints!
            eval_fps = build_isolated_eval_fingerprints()
            fp_map: Dict[str, str] = eval_fps["hashes"]  # type: ignore[assignment]
            from verify_phase2_ext import _norm_q_hash
            eval_leak_cnt = 0
            for fn in ("sft_train_all.jsonl", "sft_dev_all.jsonl"):
                p = tr_dir / fn
                if not p.is_file():
                    continue
                for idx, r in enumerate(load_jsonl(p)):
                    for u in user_messages(r):
                        h = _norm_q_hash(u)
                        if h and h in fp_map:
                            eval_leak_cnt += 1
                            if eval_leak_cnt <= 15:
                                add_defect(g6, "@platform-builder", str(p), extract_sample_id(r, idx), f"Training/dev prompt overlaps isolated eval benchmark {fp_map[h]}!")
            g6["checks"]["release_v4_vs_g01_g05_overlaps"] = eval_leak_cnt
        g6["checks"]["phase2_split_audits"] = p2_pairs

    # Gate 5 & Gate 7: Eval harness & Qwen DataLoader checks
    if stage in ("platform_v4", "release_v4", "all_v2") and 5 in gates_map and 7 in gates_map:
        eh_dl = audit_eval_harness_and_dataloader(gates_map[5], gates_map[7], add_defect)
        gates_map[7]["checks"]["eval_harness_and_dataloader"] = eh_dl
        # Also verify Release v4 extra required files in release_manifest.json
        if stage in ("release_v4", "all_v2"):
            man_p = tr_dir / "release_manifest.json"
            if man_p.is_file():
                man_txt = man_p.read_text(encoding="utf-8-sig")
                for req_v4 in ("sft_train_balanced_curriculum.jsonl", "sft_dev_balanced_curriculum.jsonl", "eval_v4_holdout_isolated.jsonl"):
                    if req_v4 not in man_txt or not (tr_dir / req_v4).is_file():
                        add_defect(gates_map[7], "@platform-builder", str(man_p), req_v4, f"Release v4 required file missing or unmanifested: {req_v4}")


def run_suite(stage: str) -> Dict[str, Any]:
    stage_map = {
        "public_external": ("public_external", [1, 7]),
        "wave3_raw": ("public_external", [1, 7]),
        "warehouse": ("warehouse", [1, 2, 5, 7]),
        "warehouse_v2": ("warehouse", [1, 2, 5, 7]),
        "remediated_v2": ("remediated_v2", [1, 2, 3, 5, 6, 7]),
        "curated_external": ("curated_external", [1, 3, 5, 6, 7]),
        "external_phase2": ("curated_external", [1, 3, 5, 6, 7]),
        "platform_dataset": ("platform_dataset", [1, 2, 3, 4, 5, 6, 7]),
        "platform_v4": ("platform_dataset", [1, 2, 3, 4, 5, 6, 7]),
        "training_ready": ("training_ready", [1, 2, 3, 4, 5, 6, 7]),
        "release_v4": ("training_ready", [1, 2, 3, 4, 5, 6, 7]),
        "all": ("all", [1, 2, 3, 4, 5, 6, 7]),
        "all_v2": ("all", [1, 2, 3, 4, 5, 6, 7]),
    }
    base_scope, gates_to_run = stage_map[stage]

    runners = {
        1: run_gate1,
        2: run_gate2,
        3: run_gate3,
        4: run_gate4,
        5: run_gate5,
        6: run_gate6,
        7: run_gate7,
    }
    gates_map: Dict[int, Dict[str, Any]] = {}
    for g in gates_to_run:
        gates_map[g] = runners[g](base_scope)

    # Phase 2 extensions
    if stage in ("wave3_raw", "all_v2"):
        gates_map[1]["checks"]["wave3_raw_audit"] = audit_wave3_raw(gates_map[1], add_defect)
    if stage in ("warehouse_v2", "all_v2"):
        gates_map[2]["checks"]["warehouse_v2_audit"] = audit_warehouse_v2(gates_map[1], gates_map[2], add_defect)
    if stage in ("external_phase2", "all_v2"):
        gates_map[6]["checks"]["external_phase2_audit"] = audit_external_phase2(gates_map[1], gates_map[5], gates_map[6], add_defect)
    if stage in ("platform_v4", "release_v4", "all_v2"):
        _run_phase2_platform_v4_and_release_v4(stage, gates_map)

    results = [gates_map[g] for g in gates_to_run]
    overall = "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    return {
        "stage": stage,
        "verified_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "overall_status": overall,
        "gates": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="all",
        choices=[
            "public_external", "wave3_raw",
            "warehouse", "warehouse_v2",
            "remediated_v2",
            "curated_external", "external_phase2",
            "platform_dataset", "platform_v4",
            "training_ready", "release_v4",
            "all", "all_v2",
        ],
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = run_suite(args.stage)
    if args.json_out:
        out_p = args.json_out if args.json_out.is_absolute() else (AUDIT_DIR / args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact readable console summary
    print(f"=== VERIFICATION STAGE: {args.stage} | OVERALL: {report['overall_status']} ===")
    for g in report["gates"]:
        print(f"  [{g['status']}] {g['gate']} | defects={len(g['defects'])} | warnings={len(g['warnings'])}")
        for d in g["defects"][:10]:
            print(f"      DEFECT ({d['owner']}) [{d['sample_id']}] {d['file']}: {d['detail']}")
        if len(g["defects"]) > 10:
            print(f"      ... and {len(g['defects']) - 10} more defects")
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
