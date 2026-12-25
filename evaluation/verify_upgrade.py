"""
Aurelia Wealth · 曜金智投 — Unified Platform Upgrade Acceptance Runner (`evaluation/verify_upgrade.py`).

Implements S12 unified verification entry point:
  - Parses authoritative 100 upgrade IDs (`U0.01`–`U9.10`) dynamically from `docs/曜金智投全平台升级Prompt.md` (read-only).
  - Supports `--stage U0..U9`, `--id U3.04`, `--all`, `--resume`, `--include-legacy`, `--skip-ui`,
    `--out evaluation/upgrade_acceptance.json`, `--csv evaluation/upgrade_acceptance.csv`.
  - Runs real stage test suites, aggregates stage result JSONs, builds `U9.09` dynamically on full/U9 runs,
    normalizes every record to all 18 mandatory S12 fields, enforces `{PASS, FAIL, BLOCKED, NOT_RUN}`,
    redacts any accidental token/secret patterns, and separates `upgrade_u0_u9`, `legacy_t001_t072`,
    and `category_tables` (`legacy_tests`, `simulation`, `real_data_pit`, `human_study`,
    `external_models`, `production_brokerage`).

Strictly read-only on `docs/曜金智投全平台升级Prompt.md`, `evaluation/read_upgrade_prompt.py`,
`evaluation/neon.py`, `evaluation/acceptance.csv`, and external assets. Never creates new folders.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "evaluation"
PROMPT_MD = REPO_ROOT / "docs" / "曜金智投全平台升级Prompt.md"

ALLOWED_STATUSES: Set[str] = {"PASS", "FAIL", "BLOCKED", "NOT_RUN"}
S12_FIELDS: Tuple[str, ...] = (
    "id",
    "phase",
    "status",
    "expected",
    "observed",
    "evidence",
    "command",
    "commit",
    "dirty_diff_digest",
    "run_id",
    "seed",
    "data_version",
    "rule_version",
    "model_digest",
    "started_at",
    "duration_ms",
    "error",
    "next_action",
)

DEFAULT_DATA_VERSION = "v2.0+catalog80"
DEFAULT_RULE_VERSION = "upgrade-prompt-20261223"
DEFAULT_MODEL_DIGEST = "becc84fc5e446a91e06e578ec2636b43dd9b78aad85d4a228b65f45765b9a471"

_SECRET_REDACT_RES = (
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgh[opsu]_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{25,}\b"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{20,}"),
)

# Stage -> (runner_key, command_list, result_json_files, is_ui)
STAGE_RUNNERS: Dict[str, List[Dict[str, Any]]] = {
    "U0": [
        {
            "key": "test_u0_baseline",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u0_baseline.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u0_baseline.py",
            "results": [EVAL_DIR / "u0_results.json"],
            "is_ui": False,
        }
    ],
    "U1": [
        {
            "key": "test_u1_u2_core",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u1_u2_core.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u1_u2_core.py",
            "results": [EVAL_DIR / "u1_u2_results.json"],
            "is_ui": False,
        }
    ],
    "U2": [
        {
            "key": "test_u1_u2_core",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u1_u2_core.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u1_u2_core.py",
            "results": [EVAL_DIR / "u1_u2_results.json"],
            "is_ui": False,
        }
    ],
    "U3": [
        {
            "key": "test_u3_u4_wealth",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u3_u4_wealth.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u3_u4_wealth.py",
            "results": [EVAL_DIR / "u3_u4_results.json"],
            "is_ui": False,
        }
    ],
    "U4": [
        {
            "key": "test_u3_u4_wealth",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u3_u4_wealth.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u3_u4_wealth.py",
            "results": [EVAL_DIR / "u3_u4_results.json"],
            "is_ui": False,
        }
    ],
    "U5": [
        {
            "key": "test_u5_u6_family_biz",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u5_u6_family_biz.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u5_u6_family_biz.py",
            "results": [EVAL_DIR / "u5_u6_results.json"],
            "is_ui": False,
        }
    ],
    "U6": [
        {
            "key": "test_u5_u6_family_biz",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u5_u6_family_biz.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u5_u6_family_biz.py",
            "results": [EVAL_DIR / "u5_u6_results.json"],
            "is_ui": False,
        }
    ],
    "U7": [
        {
            "key": "test_u7_evidence_ai_models",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u7_evidence_ai_models.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u7_evidence_ai_models.py",
            "results": [EVAL_DIR / "u7_results.json"],
            "is_ui": False,
        }
    ],
    "U8": [
        {
            "key": "visual_u8",
            "cmd": [sys.executable, "-B", "scripts/visual_u8.py"],
            "file_check": REPO_ROOT / "scripts" / "visual_u8.py",
            "results": [EVAL_DIR / "u8_results.json"],
            "is_ui": True,
        }
    ],
    "U9": [
        {
            "key": "test_platform_v2_api",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_platform_v2_api.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_platform_v2_api.py",
            "results": [],
            "is_ui": False,
        },
        {
            "key": "s12_perf_benchmark",
            "cmd": [sys.executable, "-B", "evaluation/perf_benchmark.py"],
            "file_check": EVAL_DIR / "perf_benchmark.py",
            "results": [],
            "is_ui": False,
        },
        {
            "key": "test_u9_experiments",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u9_experiments.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u9_experiments.py",
            "results": [EVAL_DIR / "u9_part1_results.json"],
            "is_ui": False,
        },
        {
            "key": "test_u9_final_delivery",
            "cmd": [sys.executable, "-B", "-m", "pytest", "backend/tests/test_u9_final_delivery.py", "-q"],
            "file_check": REPO_ROOT / "backend" / "tests" / "test_u9_final_delivery.py",
            "results": [EVAL_DIR / "u9_part2_results.json"],
            "is_ui": False,
        },
    ],
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _redact(val: Any) -> Any:
    if isinstance(val, str):
        s = val
        for rx in _SECRET_REDACT_RES:
            s = rx.sub("[REDACTED]", s)
        return s
    if isinstance(val, dict):
        return {k: _redact(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_redact(v) for v in val]
    return val


def _run_subprocess(cmd: Sequence[str], timeout: int = 300) -> Tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(
        list(cmd),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, p.stdout, p.stderr, dt_ms


def get_git_identity() -> Dict[str, str]:
    _, head_out, _, _ = _run_subprocess(["git", "rev-parse", "HEAD"], timeout=15)
    _, short_out, _, _ = _run_subprocess(["git", "rev-parse", "--short", "HEAD"], timeout=15)
    _, branch_out, _, _ = _run_subprocess(["git", "rev-parse", "--abbrev-ref", "HEAD"], timeout=15)
    _, st_out, _, _ = _run_subprocess(["git", "status", "--short"], timeout=15)
    _, diff_out, _, _ = _run_subprocess(["git", "diff"], timeout=30)
    digest = hashlib.sha256((st_out + "\n" + diff_out).encode("utf-8", errors="replace")).hexdigest()
    return {
        "branch": branch_out.strip(),
        "commit": head_out.strip(),
        "commit_short": short_out.strip(),
        "dirty_diff_digest": digest,
    }


def parse_authoritative_100_ids(prompt_path: Path = PROMPT_MD) -> List[Dict[str, str]]:
    """Dynamically parses all 100 upgrade test IDs (U0.01–U9.10) from the upgrade prompt markdown."""
    text = prompt_path.read_text(encoding="utf-8")
    row_re = re.compile(r"^\|\s*(U[0-9]\.\d{2})\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", re.MULTILINE)
    seen: Set[str] = set()
    items: List[Dict[str, str]] = []
    for m in row_re.finditer(text):
        cid = m.group(1).strip()
        if cid in seen:
            raise ValueError(f"Duplicate upgrade ID detected in prompt: {cid}")
        seen.add(cid)
        items.append(
            {
                "id": cid,
                "phase": cid.split(".")[0],
                "action": m.group(2).strip(),
                "expected": m.group(3).strip(),
            }
        )
    if len(items) != 100:
        raise ValueError(f"Expected exactly 100 authoritative upgrade IDs (U0.01–U9.10), found {len(items)}")
    return items


def _is_current(record: Dict[str, Any], started: str) -> bool:
    """Runners write both fractional offsets and second-precision UTC timestamps."""
    try:
        stamp = datetime.fromisoformat(record["started_at"].replace("Z", "+00:00"))
        return datetime.fromisoformat(started.replace("Z", "+00:00")) <= stamp <= datetime.now(timezone.utc)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _performance_passed(runner: Dict[str, Any], summary: Any, started: str) -> bool:
    required = {"cold_start_ok", "health_p95_ok", "snapshot_p95_ok",
                "calendar_p95_ok", "concurrent_idempotency_ok"}
    if not isinstance(summary, dict):
        return False
    checks = summary.get("checks")
    return (
        runner.get("skipped") is False and runner.get("returncode") == 0
        and summary.get("status") == "PASS" and _is_current(summary, started)
        and isinstance(checks, dict) and required.issubset(checks)
        and all(value is True for value in checks.values())
    )


def _extract_records_from_json(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict) and "id" in r]
    if isinstance(data, dict):
        for key in ("records", "tests", "items", "results"):
            val = data.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict) and "id" in r]
            if isinstance(val, dict):
                out: List[Dict[str, Any]] = []
                for k, v in val.items():
                    if isinstance(v, dict):
                        row = dict(v)
                        row.setdefault("id", k)
                        out.append(row)
                return out
    return []


def _normalize_s12_record(
    spec_item: Dict[str, str],
    raw: Optional[Dict[str, Any]],
    *,
    git_meta: Dict[str, str],
    run_id: str,
    started_at: str,
    default_cmd: Optional[str] = None,
    forced_status: Optional[str] = None,
    forced_error: Optional[str] = None,
) -> Dict[str, Any]:
    raw = raw or {}
    status = forced_status or str(raw.get("status") or "NOT_RUN").upper()
    if status not in ALLOWED_STATUSES:
        status = "FAIL"

    rec: Dict[str, Any] = {
        "id": spec_item["id"],
        "phase": str(raw.get("phase") or raw.get("stage") or spec_item["phase"]),
        "status": status,
        "expected": raw.get("expected") or spec_item["expected"],
        "observed": _redact(raw.get("observed")),
        "evidence": _redact(raw.get("evidence")),
        "command": raw.get("command") or default_cmd,
        "commit": raw.get("commit") or git_meta["commit_short"],
        "dirty_diff_digest": raw.get("dirty_diff_digest") or git_meta["dirty_diff_digest"][:16],
        "run_id": raw.get("run_id") or run_id,
        "seed": raw.get("seed"),
        "data_version": raw.get("data_version") or DEFAULT_DATA_VERSION,
        "rule_version": raw.get("rule_version") or DEFAULT_RULE_VERSION,
        "model_digest": raw.get("model_digest") or DEFAULT_MODEL_DIGEST,
        "started_at": raw.get("started_at") or started_at,
        "duration_ms": raw.get("duration_ms") if raw.get("duration_ms") is not None else 0.0,
        "error": _redact(forced_error if forced_error is not None else raw.get("error")),
        "next_action": _redact(raw.get("next_action")),
    }
    return rec


def load_legacy_t001_t072() -> Dict[str, Any]:
    """Reads legacy P0–P6 `T001`–`T072` summary from `evaluation/acceptance.csv` & `acceptance_summary.json`."""
    acc_csv = EVAL_DIR / "acceptance.csv"
    acc_sum = EVAL_DIR / "acceptance_summary.json"
    rows: List[Dict[str, str]] = []
    if acc_csv.exists():
        with acc_csv.open(encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    counts = dict(Counter(r.get("status", "UNKNOWN") for r in rows))
    summary_json = json.loads(acc_sum.read_text(encoding="utf-8")) if acc_sum.exists() else {}
    return {
        "source_csv": str(acc_csv),
        "source_summary_json": str(acc_sum),
        "total": len(rows),
        "status_counts": counts,
        "all_evidence_paths_exist": summary_json.get("all_evidence_paths_exist"),
    }


def build_category_tables(
    records: List[Dict[str, Any]],
    legacy_summary: Dict[str, Any],
) -> Dict[str, Any]:
    by_id = {r["id"]: r for r in records}

    def _subset_counts(ids: Sequence[str]) -> Dict[str, Any]:
        sub = [by_id[i] for i in ids if i in by_id]
        return {
            "total": len(sub),
            "status_counts": dict(Counter(r["status"] for r in sub)),
        }

    sim_ids = [r["id"] for r in records if r["phase"] in ("U3", "U4", "U5", "U6")] + ["U0.06"]
    pit_ids = ["U0.04", "U0.05", "U7.01", "U7.02", "U7.08"]

    return {
        "legacy_tests": {
            "scope": "T001–T072 (NEON P0–P6 legacy contract)",
            **legacy_summary,
        },
        "simulation": {
            "scope": "Deterministic & Monte Carlo simulations (p3_grid_120, payday_lab 2880, U3–U6)",
            **_subset_counts(sim_ids),
        },
        "real_data_pit": {
            "scope": "PIT warehouse, 80-source catalog, BET_032R original PDFs, parser anomaly quarantine",
            **_subset_counts(pit_ids),
        },
        "human_study": {
            "scope": "Human advisor & real client crossover protocol (Arms G0/G1)",
            "status": "NOT_RUN",
            "recruited_participants": 0,
            "protocol_evidence": "evaluation/p5_human_protocol.json",
        },
        "external_models": {
            "scope": "External cloud LLM comparison arms (Arms D/E/F)",
            "status": "NOT_RUN",
            "external_llm_dependency": 0,
            "reason": "Air-gapped local Qwen3.5-4B policy; no external cloud API keys/calls executed.",
        },
        "production_brokerage": {
            "scope": "Live brokerage execution & real bank transfers",
            "brokerage_connected": False,
            "status": "NOT_RUN",
            "reason": "Simulated ledger & execution receipts only per S00 delivery scope.",
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Aurelia Wealth Unified Upgrade Acceptance Runner (U0–U9)")
    parser.add_argument("--stage", action="append", default=[], help="Stage(s) to run, e.g. --stage U0,U1,U2")
    parser.add_argument("--id", dest="ids", action="append", default=[], help="Specific test ID(s), e.g. --id U3.04")
    parser.add_argument("--all", action="store_true", help="Run all stages U0–U9")
    parser.add_argument("--resume", action="store_true", help="Skip stages already PASS in existing --out JSON")
    parser.add_argument("--include-legacy", action="store_true", default=True, help="Include legacy T001–T072 summary")
    parser.add_argument("--no-include-legacy", dest="include_legacy", action="store_false")
    parser.add_argument("--skip-ui", action="store_true", help="Skip Playwright UI runner (scripts/visual_u8.py)")
    parser.add_argument("--run-id", type=str, default=None, help="Explicit run_id (defaults to run_upgrade_YYYYMMDD_HHMM)")
    parser.add_argument("--out", type=str, default=str(EVAL_DIR / "upgrade_acceptance.json"))
    parser.add_argument("--csv", dest="csv_out", type=str, default=str(EVAL_DIR / "upgrade_acceptance.csv"))
    args = parser.parse_args(argv)

    run_started = _utc_now_iso()
    run_id = args.run_id or datetime.now(timezone.utc).strftime("run_upgrade_%Y%m%d_%H%M")
    git_meta = get_git_identity()
    spec_items = parse_authoritative_100_ids(PROMPT_MD)
    valid_stages = [f"U{i}" for i in range(10)]

    # Determine selected stages
    selected_stages: Set[str] = set()
    if args.all:
        selected_stages.update(valid_stages)
    for raw_st in args.stage:
        for tok in raw_st.split(","):
            st = tok.strip().upper()
            if st:
                if st not in valid_stages:
                    parser.error(f"Unknown stage '{st}'. Expected one of {valid_stages}")
                selected_stages.add(st)
    for raw_id in args.ids:
        cid = raw_id.strip().upper()
        st = cid.split(".")[0]
        if st not in valid_stages:
            parser.error(f"Unknown ID '{cid}'")
        selected_stages.add(st)

    # Load previous results if --resume
    out_path = Path(args.out)
    csv_path = Path(args.csv_out)
    prev_by_id: Dict[str, Dict[str, Any]] = {}
    if args.resume and out_path.exists():
        try:
            prev_doc = json.loads(out_path.read_text(encoding="utf-8"))
            for r in prev_doc.get("records", []):
                if isinstance(r, dict) and "id" in r:
                    prev_by_id[r["id"]] = r
        except Exception:
            pass

    # Execute unique runners for selected stages
    runner_exec_log: Dict[str, Dict[str, Any]] = {}
    for st in sorted(selected_stages, key=lambda x: int(x[1:])):
        if args.resume and st != "U9":
            st_ids = [it["id"] for it in spec_items if it["phase"] == st]
            if st_ids and all(prev_by_id.get(i, {}).get("status") == "PASS" for i in st_ids):
                continue
        for runner in STAGE_RUNNERS.get(st, []):
            rkey = runner["key"]
            if rkey in runner_exec_log:
                continue
            if runner["is_ui"] and args.skip_ui:
                runner_exec_log[rkey] = {
                    "skipped": True,
                    "reason": "--skip-ui specified",
                    "returncode": None,
                    "duration_ms": 0.0,
                }
                continue
            if not runner["file_check"].exists():
                runner_exec_log[rkey] = {
                    "skipped": True,
                    "reason": f"Runner file not present: {runner['file_check'].name}",
                    "returncode": None,
                    "duration_ms": 0.0,
                }
                continue
            runner_started = _utc_now_iso()
            rc, out_s, err_s, dt_ms = _run_subprocess(runner["cmd"], timeout=360)
            runner_exec_log[rkey] = {
                "started_at": runner_started,
                "skipped": False,
                "returncode": rc,
                "duration_ms": round(dt_ms, 2),
                "command": " ".join(runner["cmd"]),
                "stdout_tail": _redact(out_s.strip().splitlines()[-3:]) if out_s.strip() else [],
                "stderr_tail": _redact(err_s.strip().splitlines()[-3:]) if err_s.strip() else [],
            }

    # Collect raw records from all stage result JSONs ONLY for selected stages (or preserved PASS rows on --resume)
    collected_raw: Dict[str, Dict[str, Any]] = {}
    if args.resume:
        for k, v in prev_by_id.items():
            if v.get("status") == "PASS":
                collected_raw[k] = v

    for st in sorted(selected_stages, key=lambda x: int(x[1:])):
        if any(r["key"] in runner_exec_log for r in STAGE_RUNNERS.get(st, [])):
            collected_raw = {k: v for k, v in collected_raw.items() if not k.startswith(st + ".")}
        for runner in STAGE_RUNNERS.get(st, []):
            info = runner_exec_log.get(runner["key"])
            if info is None:
                # Only --resume can supply an already complete stage.
                continue
            if info.get("skipped"):
                continue
            for res_file in runner["results"]:
                for rec in _extract_records_from_json(res_file):
                    if rec["id"].startswith(st + ".") and _is_current(rec, info["started_at"]):
                        collected_raw[rec["id"]] = rec

    # Load optional S12 performance benchmark summary
    perf_summary: Optional[Dict[str, Any]] = None
    perf_path = EVAL_DIR / "s12_perf_benchmark.json"
    if perf_path.exists():
        try:
            perf_summary = json.loads(perf_path.read_text(encoding="utf-8"))
        except Exception:
            perf_summary = {"error": "failed to parse s12_perf_benchmark.json"}

    # Build U9.09 dynamically when U9 is selected (or --all), enforcing strict S12 completeness!
    legacy_summary = load_legacy_t001_t072() if args.include_legacy else {"total": 0, "status_counts": {}}
    if "U9" in selected_stages:
        exec_runs = [v for v in runner_exec_log.values() if not v.get("skipped")]
        all_rc_ok = all(v.get("returncode") == 0 for v in exec_runs)
        u0_u8_pass = sum(
            1
            for k, v in collected_raw.items()
            if k[:2] in {f"U{i}" for i in range(9)} and v.get("status") == "PASS"
        )
        u9_other_pass = sum(
            1
            for k, v in collected_raw.items()
            if k.startswith("U9.") and k != "U9.09" and v.get("status") == "PASS"
        )
        legacy_pass = legacy_summary.get("status_counts", {}).get("PASS", 0)

        # Strict S12 completeness audit across all 99 non-U9.09 records
        s12_violations: List[Dict[str, Any]] = []
        for item in spec_items:
            cid = item["id"]
            if cid == "U9.09":
                continue
            raw_r = collected_raw.get(cid)
            if raw_r is None:
                s12_violations.append({"id": cid, "issue": "missing_record"})
                continue
            missing_keys = [f for f in S12_FIELDS if f not in raw_r]
            empty_cmd = not str(raw_r.get("command") or "").strip()
            empty_ev = not str(raw_r.get("evidence") or "").strip()
            if missing_keys or empty_cmd or empty_ev:
                s12_violations.append(
                    {
                        "id": cid,
                        "missing_keys": missing_keys,
                        "empty_command": empty_cmd,
                        "empty_evidence": empty_ev,
                    }
                )

        s12_complete = len(s12_violations) == 0
        # U9 requires a successful benchmark from this invocation. The
        # benchmark reports status/checks, and has no all_passed field.
        perf_runner = runner_exec_log.get("s12_perf_benchmark", {})
        perf_ok = _performance_passed(perf_runner, perf_summary, perf_runner.get("started_at", run_started))
        u909_ok = all_rc_ok and (u0_u8_pass == 90) and (u9_other_pass == 9) and (legacy_pass == 72) and s12_complete and perf_ok
        u909_error = None
        if not s12_complete:
            u909_error = f"S12 completeness violations on {len(s12_violations)} record(s)"
        elif not perf_ok:
            u909_error = "S12 performance benchmark targets failed"
        elif not all_rc_ok:
            u909_error = "One or more runners exited non-zero"
        elif not u909_ok:
            u909_error = f"Incomplete results: U0-U8 {u0_u8_pass}/90, U9 {u9_other_pass}/9, legacy {legacy_pass}/72"
        collected_raw["U9.09"] = {
            "id": "U9.09",
            "phase": "U9",
            "status": "PASS" if u909_ok else "FAIL",
            "observed": {
                "executed_runners": len(exec_runs),
                "all_runners_exit_0": all_rc_ok,
                "u0_u8_passed": u0_u8_pass,
                "u9_other_passed": u9_other_pass,
                "legacy_t001_t072": legacy_summary.get("status_counts"),
                "s12_completeness_ok": s12_complete,
                "s12_violations_count": len(s12_violations),
                "s12_violations_sample": s12_violations[:5],
                "s12_perf_benchmark_ok": perf_ok,
            },
            "evidence": str(out_path),
            "command": " ".join(sys.argv),
            "started_at": run_started,
            "duration_ms": round(sum(float(v.get("duration_ms", 0.0)) for v in exec_runs), 2),
            "error": u909_error,
        }

    # Normalize all 100 authoritative IDs to strict S12 schema
    final_records: List[Dict[str, Any]] = []
    for item in spec_items:
        cid = item["id"]
        st = item["phase"]
        raw = collected_raw.get(cid)
        if st not in selected_stages and cid not in prev_by_id:
            rec = _normalize_s12_record(
                item,
                None,
                git_meta=git_meta,
                run_id=run_id,
                started_at=run_started,
                forced_status="NOT_RUN",
                forced_error=None,
            )
            rec["next_action"] = f"Run with --stage {st} or --all"
        elif raw is None:
            rec = _normalize_s12_record(
                item,
                None,
                git_meta=git_meta,
                run_id=run_id,
                started_at=run_started,
                forced_status="NOT_RUN",
                forced_error=None,
            )
        else:
            rec = _normalize_s12_record(
                item,
                raw,
                git_meta=git_meta,
                run_id=run_id,
                started_at=run_started,
            )
        final_records.append(rec)

    # Per-stage summary
    per_stage: Dict[str, Dict[str, int]] = {}
    for st in valid_stages:
        st_recs = [r for r in final_records if r["phase"] == st]
        per_stage[st] = dict(Counter(r["status"] for r in st_recs))

    overall_counts = dict(Counter(r["status"] for r in final_records))
    report = {
        "schema": "upgrade_acceptance.v1",
        "run_id": run_id,
        "generated_at": _utc_now_iso(),
        "git": git_meta,
        "selected_stages": sorted(selected_stages, key=lambda x: int(x[1:])),
        "skip_ui": bool(args.skip_ui),
        "upgrade_u0_u9": {
            "total": len(final_records),
            "status_counts": overall_counts,
            "by_stage": per_stage,
        },
        "legacy_t001_t072": legacy_summary,
        "s12_perf_benchmark": perf_summary,
        "category_tables": build_category_tables(final_records, legacy_summary),
        "runner_executions": runner_exec_log,
        "records": final_records,
    }

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write CSV with exact 18 S12 columns
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(S12_FIELDS))
        writer.writeheader()
        for r in final_records:
            row_out = {}
            for col in S12_FIELDS:
                val = r.get(col)
                if isinstance(val, (dict, list)):
                    row_out[col] = json.dumps(val, ensure_ascii=False)
                elif val is None:
                    row_out[col] = ""
                else:
                    row_out[col] = str(val)
            writer.writerow(row_out)

    print(
        json.dumps(
            {
                "run_id": run_id,
                "out_json": str(out_path),
                "out_csv": str(csv_path),
                "upgrade_u0_u9": report["upgrade_u0_u9"],
                "legacy_t001_t072": legacy_summary.get("status_counts"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    has_fail = any(
        r["phase"] in selected_stages and r["status"] != "PASS"
        and not (r["phase"] == "U8" and args.skip_ui)
        for r in final_records
    ) or any(v.get("returncode") != 0 and v.get("reason") != "--skip-ui specified"
             for v in runner_exec_log.values())
    return 1 if has_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
