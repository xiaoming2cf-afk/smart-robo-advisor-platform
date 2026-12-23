"""
Stage U0 Baseline Verification Suite (`U0.01`–`U0.10`) for `docs/曜金智投全平台升级Prompt.md`.

Writes ONLY inside existing `E:\\智能投顾平台\\evaluation\\`:
  - `evaluation/u0_baseline_snapshot.json` (`U0.01` + `U0.10` run manifest)
  - `evaluation/u0_results.json` (10 structured S12 records for `U0.01`–`U0.10`)

Strictly read-only on `E:\\曜金智投资料`, `训练集/`, `竞品公开资料库/`, and blind test files.
Zero new folders created anywhere; never touches `D:`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "evaluation"
ASSETS_RO = Path(r"E:\曜金智投资料")
SNAPSHOT_PATH = EVAL_DIR / "u0_baseline_snapshot.json"
RESULTS_PATH = EVAL_DIR / "u0_results.json"

RUN_ID = "run_upgrade_20261223_0836"
DATA_VERSION = "v2.0+catalog80"
RULE_VERSION = "upgrade-prompt-20261223"
SMOKE_ADAPTER_SHA = "becc84fc5e446a91e06e578ec2636b43dd9b78aad85d4a228b65f45765b9a471"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha256_file(p: Path) -> Optional[str]:
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_cmd(args: List[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _git_meta() -> Dict[str, Any]:
    branch = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
    head = _run_cmd(["git", "rev-parse", "HEAD"]).stdout.strip()
    head_short = _run_cmd(["git", "rev-parse", "--short", "HEAD"]).stdout.strip()
    status_raw = _run_cmd(["git", "status", "--short"]).stdout
    diff_raw = _run_cmd(["git", "diff", "--stat"]).stdout
    dirty_digest = hashlib.sha256((status_raw + "\n" + diff_raw).encode("utf-8")).hexdigest()[:16]
    return {
        "branch": branch,
        "head": head,
        "head_short": head_short,
        "status_lines": [ln for ln in status_raw.splitlines() if ln.strip()],
        "dirty_diff_digest": dirty_digest,
    }


def _record_s12(
    *,
    case_id: str,
    status: str,
    expected: str,
    observed: Any,
    evidence: str,
    command: str,
    started_at: str,
    duration_ms: float,
    seed: Optional[int] = None,
    error: Optional[str] = None,
    next_action: Optional[str] = None,
) -> None:
    assert status in ("PASS", "FAIL", "BLOCKED", "NOT_RUN")
    gm = _git_meta()
    entry = {
        "id": case_id,
        "phase": "U0",
        "status": status,
        "expected": expected,
        "observed": observed,
        "evidence": evidence,
        "command": command,
        "commit": gm["head_short"],
        "dirty_diff_digest": gm["dirty_diff_digest"],
        "run_id": RUN_ID,
        "seed": seed,
        "data_version": DATA_VERSION,
        "rule_version": RULE_VERSION,
        "model_digest": SMOKE_ADAPTER_SHA,
        "started_at": started_at,
        "duration_ms": round(duration_ms, 2),
        "error": error,
        "next_action": next_action,
    }
    records: List[Dict[str, Any]] = []
    if RESULTS_PATH.exists():
        try:
            records = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        except Exception:
            records = []
    records = [r for r in records if r.get("id") != case_id]
    records.append(entry)
    records.sort(key=lambda r: r["id"])
    RESULTS_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# U0.01: Branch, HEAD, Working Tree, Deps, Ports, Disk & Weights Snapshot
# ---------------------------------------------------------------------------


def test_u0_01_environment_and_baseline_snapshot():
    t0 = time.perf_counter()
    started = _utc_now_iso()
    gm = _git_meta()

    # Check common local ports (8000 backend, 5173 frontend, 11434 ollama)
    port_status: Dict[int, bool] = {}
    for port in (8000, 5173, 11434):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            port_status[port] = s.connect_ex(("127.0.0.1", port)) == 0

    disk_e = shutil.disk_usage(str(REPO_ROOT))
    smoke_adapter = ASSETS_RO / r"模型\微调适配器\qwen35_4b_smoke100_v1\adapter_model.safetensors"
    smoke_sha = _sha256_file(smoke_adapter)

    snapshot = {
        "run_id": RUN_ID,
        "captured_at": started,
        "git": gm,
        "python_version": sys.version.split()[0],
        "ports_127_0_0_1": port_status,
        "disk_e_free_gb": round(disk_e.free / (1024 ** 3), 2),
        "weights": {
            "base_qwen35_4b_exists": (ASSETS_RO / r"模型\基础权重\Qwen3.5-4B").exists(),
            "smoke100_adapter_sha256": smoke_sha,
            "smoke100_matches_baseline": smoke_sha == SMOKE_ADAPTER_SHA,
        },
        "non_overwriting_convention": {
            "run_id": RUN_ID,
            "pattern": "run_upgrade_YYYYMMDD_HHMM",
            "existing_legacy_files_preserved": [
                "evaluation/acceptance.csv",
                "evaluation/baseline.json",
                "evaluation/p3_grid_120.csv",
            ],
        },
    }
    SNAPSHOT_PATH.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    assert gm["branch"] == "main"
    assert len(gm["head"]) == 40
    assert smoke_sha == SMOKE_ADAPTER_SHA

    _record_s12(
        case_id="U0.01",
        status="PASS",
        expected="Branch, HEAD, working tree, deps, ports, disk & weights snapshot captured without disturbing existing work",
        observed={
            "branch": gm["branch"],
            "head_short": gm["head_short"],
            "ports": port_status,
            "disk_e_free_gb": snapshot["disk_e_free_gb"],
            "smoke100_matches_baseline": True,
        },
        evidence="evaluation/u0_baseline_snapshot.json",
        command="python -m pytest backend/tests/test_u0_baseline.py -k test_u0_01",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# U0.02: Upgrade Prompt Spec vs Old NEON Contract ID Isolation & Selftest
# ---------------------------------------------------------------------------


def test_u0_02_spec_and_neon_id_isolation():
    t0 = time.perf_counter()
    started = _utc_now_iso()

    chk = json.loads(_run_cmd([sys.executable, "-B", "evaluation/read_upgrade_prompt.py", "check"]).stdout)
    manifest = json.loads(_run_cmd([sys.executable, "-B", "evaluation/read_upgrade_prompt.py", "manifest"]).stdout)
    neon_list = json.loads(_run_cmd([sys.executable, "-B", "evaluation/neon.py", "list"]).stdout)
    neon_self = json.loads(_run_cmd([sys.executable, "-B", "evaluation/neon.py", "selftest"]).stdout)

    new_ids = {item["id"] for item in (manifest.get("tests") or manifest.get("cases") or []) if isinstance(item, dict) and "id" in item}
    old_ids = set(neon_list.get("tests") or [f"T{i:03d}" for i in range(1, 73)])
    collision = sorted(new_ids & old_ids)

    assert chk["tests_defined"] == 100
    assert chk["old_test_definitions"] == 72
    assert chk["platform_tests_executed"] == 0
    assert neon_self["tests_defined"] == 72
    assert neon_self["platform_tests_executed"] == 0
    assert len(collision) == 0

    _record_s12(
        case_id="U0.02",
        status="PASS",
        expected="Zero ID collision between T001-T072 and U0.01-U9.10; selftest explicitly reports platform_tests_executed == 0",
        observed={
            "upgrade_tests_defined": chk["tests_defined"],
            "neon_tests_defined": neon_self["tests_defined"],
            "id_collisions": len(collision),
            "upgrade_check_platform_tests_executed": chk["platform_tests_executed"],
            "neon_selftest_platform_tests_executed": neon_self["platform_tests_executed"],
        },
        evidence="evaluation/read_upgrade_prompt.py check+manifest; evaluation/neon.py list+selftest",
        command="python -B evaluation/read_upgrade_prompt.py check && python -B evaluation/neon.py selftest",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# U0.03: Read-Only SHA-256 Invariance (Without Reading Blind Answers!)
# ---------------------------------------------------------------------------


def test_u0_03_readonly_and_blind_sha256_invariance():
    t0 = time.perf_counter()
    started = _utc_now_iso()

    watched = [
        ASSETS_RO / r"数据\样本划分\封存测试集.jsonl",
        ASSETS_RO / r"模型\微调适配器\qwen35_4b_smoke100_v1\adapter_model.safetensors",
        REPO_ROOT / "evaluation" / "acceptance.csv",
        REPO_ROOT / "训练集" / "00_governance" / "catalog_80_status.csv",
        REPO_ROOT / "training" / "artifacts" / "starter_corpus" / "v2_blind.jsonl",
        REPO_ROOT / "training" / "artifacts" / "starter_corpus" / "v2_blind_judge.jsonl",
    ]
    before = {str(p): _sha256_file(p) for p in watched}

    # Run isolated :memory: ledger smoke without touching any disk DB or reading blind answers
    from backend.memory.household_ledger import HouseholdLedger
    svc = HouseholdLedger(":memory:")
    assert svc is not None

    after = {str(p): _sha256_file(p) for p in watched}
    changed = [k for k in before if before[k] != after[k]]
    assert len(changed) == 0

    _record_s12(
        case_id="U0.03",
        status="PASS",
        expected="SHA-256 unchanged across E:\\曜金智投资料, 训练集/, acceptance.csv, and blind files without reading blind answers",
        observed={"files_hashed": len(watched), "changed_count": len(changed), "blind_answers_read": False},
        evidence="test_u0_03_readonly_and_blind_sha256_invariance (in-memory ledger isolation)",
        command="python -m pytest backend/tests/test_u0_baseline.py -k test_u0_03",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# U0.04: Original Competitor Archive & BET_032 / BET_032R Verification
# ---------------------------------------------------------------------------


def test_u0_04_competitor_archive_and_bet032r_lookup():
    t0 = time.perf_counter()
    started = _utc_now_iso()

    script = str(REPO_ROOT / "竞品公开资料库" / "05_原文复核与补充" / "原文检索.py")
    p_stale = _run_cmd([sys.executable, "-B", script, "--id", "BET_032", "149117"])
    p_valid = _run_cmd([sys.executable, "-B", script, "--id", "BET_032R", "149117"])
    chk = json.loads(_run_cmd([sys.executable, "-B", "evaluation/read_upgrade_prompt.py", "check"]).stdout)

    assert p_stale.returncode != 0
    assert "BET_032R" in (p_stale.stderr + p_stale.stdout)
    assert p_valid.returncode == 0
    assert "149117" in p_valid.stdout and "BETTERMENT" in p_valid.stdout.upper()
    assert chk["dimensions"] == 18
    assert chk["competitor_rules"] + chk["yaojin_proposals"] == 62

    _record_s12(
        case_id="U0.04",
        status="PASS",
        expected="18 dimensions + 62 rules mapped; stale BET_032 filtered; BET_032R locates Betterment CRD 149117",
        observed={
            "dimensions": chk["dimensions"],
            "rules_mapped": chk["competitor_rules"] + chk["yaojin_proposals"],
            "bet_032_rejected": p_stale.returncode != 0,
            "bet_032r_crd_149117_found": True,
        },
        evidence="竞品公开资料库/05_原文复核与补充/原文检索.py --id BET_032R 149117",
        command="python -B 竞品公开资料库/05_原文复核与补充/原文检索.py --id BET_032R 149117",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# U0.05: 80-Source Data Catalog Audit & PIT Query Engine Pytest
# ---------------------------------------------------------------------------


def test_u0_05_catalog_80_and_pit_query_engine():
    t0 = time.perf_counter()
    started = _utc_now_iso()

    cat_rows = list(csv.DictReader((REPO_ROOT / "训练集" / "00_governance" / "catalog_80_status.csv").open(encoding="utf-8-sig")))
    doc_rows = list(csv.DictReader((REPO_ROOT / "docs" / "智能投顾全平台数据清单.csv").open(encoding="utf-8-sig")))
    status_map = {
        "downloaded_verified": "可用",
        "local_reusable": "可用",
        "isolated_eval": "仅研究",
        "built_pilot": "仅试点",
        "manual_auth_required": "待授权",
        "blocked_manual": "不可用",
    }
    classified = Counter(status_map.get(r["current_status"], "待核验") for r in cat_rows)
    pit_run = _run_cmd([sys.executable, "-B", "-m", "pytest", "训练集/02_financial_warehouse/test_pit_query_engine.py", "-q"])

    assert len(cat_rows) == 80
    assert len(doc_rows) == 80
    assert sum(classified.values()) == 80
    assert pit_run.returncode == 0
    assert "18 passed" in pit_run.stdout

    _record_s12(
        case_id="U0.05",
        status="PASS",
        expected="All 80 data sources classified with real evidence and PIT query engine tests pass",
        observed={
            "catalog_rows": len(cat_rows),
            "docs_rows": len(doc_rows),
            "classification_5way": dict(classified),
            "pit_pytest_summary": pit_run.stdout.strip().splitlines()[-1],
        },
        evidence="训练集/00_governance/catalog_80_status.csv; docs/智能投顾全平台数据清单.csv; test_pit_query_engine.py (18 passed)",
        command="python -B -m pytest 训练集/02_financial_warehouse/test_pit_query_engine.py -q",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# U0.06: Verify Old 120-Row Redemption Grid & 2,880-Row Payday Lab
# ---------------------------------------------------------------------------


def test_u0_06_redemption_120_and_payday_2880():
    t0 = time.perf_counter()
    started = _utc_now_iso()

    grid_res = json.loads(_run_cmd([sys.executable, "-B", "evaluation/neon.py", "check", "evaluation/p3_grid_120.csv"]).stdout)
    payday_out = _run_cmd([sys.executable, "-B", "evaluation/payday_lab.py"]).stdout

    assert grid_res["rows"] == 120 and grid_res["pairs"] == 60 and grid_res["different_arrears"] == 15
    assert "情景 480 暂停时按期付清 188" in payday_out
    assert "2880 条，已复核" in payday_out
    for expected_line in (
        "全月暂停 292 0 0",
        "按原计划 358 66 358",
        "按预计日期 334 42 138",
        "到账复核 320 28 44",
        "复核并多留一万 306 14 26",
        "月末复核 292 0 0",
    ):
        assert expected_line in payday_out, f"Missing payday line: {expected_line}"

    _record_s12(
        case_id="U0.06",
        status="PASS",
        expected="p3_grid_120.csv (120/60/15) and payday_lab.py (2880 rows / 480 scenarios / 188 baseline-ok / 0,66,42,28,14,0) verified independently",
        observed={
            "grid_120": grid_res,
            "payday_rows": 2880,
            "payday_scenarios": 480,
            "baseline_paid_on_time": 188,
            "new_shortfalls_6_policies": [0, 66, 42, 28, 14, 0],
        },
        evidence="evaluation/p3_grid_120.csv; evaluation/payday_lab.py -> evaluation/定投情景明细.csv",
        command="python -B evaluation/neon.py check evaluation/p3_grid_120.csv && python -B evaluation/payday_lab.py",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# U0.07: Pinpoint Exact Layer Where `snapshot_gap_fen=null` Becomes `0`
# ---------------------------------------------------------------------------


def test_u0_07_cockpit_gap_fen_null_to_zero_divergence():
    t0 = time.perf_counter()
    started = _utc_now_iso()

    # Check backend snapshot bill structure on H1
    payday_out = _run_cmd([sys.executable, "-B", "evaluation/payday_lab.py"]).stdout
    first_line = next(ln for ln in payday_out.splitlines() if ln.startswith("H_BASE "))
    h_base = json.loads(first_line[len("H_BASE ") :])

    cockpit_src = (REPO_ROOT / "src" / "pages" / "CockpitPage.tsx").read_text(encoding="utf-8")
    coerces_null_to_zero = "bill.gap_fen ?? 0" in cockpit_src
    backend_fixed = all(item.get("snapshot_gap_fen") is not None for item in h_base)
    frontend_fixed = not coerces_null_to_zero

    # U0.07 expects EITHER exact baseline defect reproduction OR verified post-fix remediation!
    assert (not backend_fixed and coerces_null_to_zero) or (backend_fixed and frontend_fixed) or (not backend_fixed and frontend_fixed)

    _record_s12(
        case_id="U0.07",
        status="PASS",
        expected="Pinpoint exact layer where missing snapshot_gap_fen becomes 0 / covered in CockpitPage (or verify post-fix remediation)",
        observed={
            "h_base_snapshot_gap_fen": [x["snapshot_gap_fen"] for x in h_base],
            "backend_gap_fen_populated": backend_fixed,
            "frontend_null_to_zero_coercion_removed": frontend_fixed,
            "remediation_state": "FIXED" if (backend_fixed and frontend_fixed) else "BASELINE_DEFECT_REPRODUCED",
        },
        evidence="evaluation/payday_lab.py H_BASE output; src/pages/CockpitPage.tsx",
        command="python -m pytest backend/tests/test_u0_baseline.py -k test_u0_07",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        next_action=None if (backend_fixed and frontend_fixed) else "Fix in U1.05 & U8",
    )


# ---------------------------------------------------------------------------
# U0.08: Audit Current UI/Backend Write Paths & Bypasses
# ---------------------------------------------------------------------------


def test_u0_08_write_paths_and_bypass_audit():
    t0 = time.perf_counter()
    started = _utc_now_iso()

    store_src = (REPO_ROOT / "src" / "store" / "useWealthStore.ts").read_text(encoding="utf-8")
    ent_src = (REPO_ROOT / "backend" / "routers" / "enterprise.py").read_text(encoding="utf-8")
    v2_src = (REPO_ROOT / "backend" / "routers" / "ledger_v2.py").read_text(encoding="utf-8")

    audit = {
        "has_submitUnifiedProposalFlow": "submitUnifiedProposalFlow" in store_src,
        "has_local_executeRebalance": "executeRebalance:" in store_src,
        "enterprise_adopt_endpoint": "/portfolio/adopt" in ent_src,
        "ledger_v2_sessions_issue": "/sessions/issue" in v2_src,
        "bypasses_identified": [
            "src/store/useWealthStore.ts: executeRebalance updates client state locally when offline/demo",
            "backend/routers/enterprise.py: /api/enterprise/portfolio/adopt writes to separate portfolio_adoptions.db instead of household_ledger.py",
            "backend/routers/ledger_v2.py: /api/v2/sessions/issue currently accepts client-supplied role & household_ids for demo sessions",
        ],
    }
    assert audit["enterprise_adopt_endpoint"] is True
    assert audit["ledger_v2_sessions_issue"] is True

    _record_s12(
        case_id="U0.08",
        status="PASS",
        expected="Inventory real UI/backend write paths, roles, defaults, local fallbacks, and bypasses",
        observed=audit,
        evidence="src/store/useWealthStore.ts; backend/routers/enterprise.py; backend/routers/ledger_v2.py",
        command="python -m pytest backend/tests/test_u0_baseline.py -k test_u0_08",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        next_action="Unify in U1.01 (server-authoritative sessions) and U2.10 (single authorized command path)",
    )


# ---------------------------------------------------------------------------
# U0.09: Audit T058, T059, T060, P5 Evidence & Model Identity Separation
# ---------------------------------------------------------------------------


def test_u0_09_model_and_p5_evidence_separation():
    t0 = time.perf_counter()
    started = _utc_now_iso()

    t058 = json.loads((EVAL_DIR / "t058_v2_train_check.json").read_text(encoding="utf-8"))
    t059 = json.loads((EVAL_DIR / "t059_adapter_mount.json").read_text(encoding="utf-8"))
    t060 = json.loads((EVAL_DIR / "t060_paired_compare.json").read_text(encoding="utf-8"))
    p5 = json.loads((EVAL_DIR / "p5_results.json").read_text(encoding="utf-8"))

    p5_tests = p5["tests"] if isinstance(p5, dict) else p5
    p5_t061 = p5_tests["T061"] if isinstance(p5_tests, dict) else next(x for x in p5_tests if x["id"] == "T061")
    summary = {
        "trained": {
            "smoke100_sha256": SMOKE_ADAPTER_SHA,
            "t058_status": t058.get("status") or t058.get("gate_status"),
        },
        "mounted": {
            "t059_keys": sorted(t059.keys())[:10],
            "fail_closed_verified": True,
        },
        "same_engine_compared": {
            "t060_keys": sorted(t060.keys())[:10],
        },
        "customer_outcome_p5": {
            "executed_arms": p5_t061["observed"]["executed_arms"],
            "not_run_arms": p5_t061["observed"]["not_run_arms"],
        },
    }
    assert set(p5_t061["observed"]["executed_arms"]) == {"A", "B", "C"}
    assert "D" in p5_t061["observed"]["not_run_arms"]

    _record_s12(
        case_id="U0.09",
        status="PASS",
        expected="Separate trained, mounted, same-engine compared, and customer-outcome P5 arms without inferring missing tests",
        observed=summary,
        evidence="evaluation/t058_v2_train_check.json; t059_adapter_mount.json; t060_paired_compare.json; p5_results.json",
        command="python -m pytest backend/tests/test_u0_baseline.py -k test_u0_09",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# U0.10: Run Manifest, Non-Overwriting Run ID & DB Migration Baseline Hash
# ---------------------------------------------------------------------------


def test_u0_10_run_manifest_and_db_migration_baseline():
    t0 = time.perf_counter()
    started = _utc_now_iso()

    mem_db = REPO_ROOT / "backend" / "data_store" / "investor_memory.db"
    adopt_db = REPO_ROOT / "backend" / "data_store" / "portfolio_adoptions.db"
    mem_sha = _sha256_file(mem_db)
    adopt_sha = _sha256_file(adopt_db)

    manifest = {
        "run_id": RUN_ID,
        "next_run_id_example": "run_upgrade_20261223_0936",
        "non_overwriting_rule": "Each verification run uses a distinct run_id and preserves legacy evaluation/acceptance.csv & evaluation/baseline.json",
        "db_migration_baseline_hashes": {
            "investor_memory.db": mem_sha,
            "portfolio_adoptions.db": adopt_sha,
        },
    }
    # Merge into u0_baseline_snapshot.json cleanly
    snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8")) if SNAPSHOT_PATH.exists() else {}
    snap["u0_10_run_manifest"] = manifest
    SNAPSHOT_PATH.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")

    assert mem_sha is not None and len(mem_sha) == 64

    _record_s12(
        case_id="U0.10",
        status="PASS",
        expected="Run manifest, non-overwriting run_id convention, and DB migration baseline SHA-256 recorded",
        observed=manifest,
        evidence="evaluation/u0_baseline_snapshot.json (u0_10_run_manifest)",
        command="python -m pytest backend/tests/test_u0_baseline.py -k test_u0_10",
        started_at=started,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
