"""
Phase P6 Backend Verification Suite (`T069`, `T070`, `T071`):
  - T069: Resumable SQLite job runner (QUEUED -> RUNNING <-> PAUSED -> SUCCEEDED | FAILED | CANCELLED)
          with per-item checkpoint, heartbeat, simulated mid-batch crash + restart recovery,
          targeted cancel, and 0 duplicate scorings / 0 duplicate trades.
  - T070: Isolated DB migration & rollback drill on a `:memory:` copy of `investor_memory.db`
          with event/journal replay verification and 0 mutation to original disk files.
  - T071: Security, secrets, raw PII, and outbound LLM isolation scan across `dist/`,
          `evaluation/`, `src/services/`, and `backend/agents/`.

Writes ONLY `evaluation/p6_backend_results.json` inside `E:\\智能投顾平台`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from backend.memory.job_recovery import (
    ResumableJobStore,
    SimulatedWorkerCrash,
    run_migration_and_rollback_drill,
    scan_security_and_pii_isolation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_DB = REPO_ROOT / "backend" / "data_store" / "investor_memory.db"
ASSETS_RO = Path(r"E:\曜金智投资料")
P6_RESULTS_PATH = REPO_ROOT / "evaluation" / "p6_backend_results.json"


def _write_p6_result(entry: Dict[str, Any]) -> None:
    items: List[Dict[str, Any]] = []
    if P6_RESULTS_PATH.exists():
        try:
            items = json.loads(P6_RESULTS_PATH.read_text(encoding="utf-8"))
        except Exception:
            items = []
    items = [it for it in items if it.get("id") != entry["id"]]
    items.append(entry)
    items.sort(key=lambda x: x["id"])
    P6_RESULTS_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# T069: Checkpoint Pause, Crash/Restart Recovery & Targeted Cancel
# ---------------------------------------------------------------------------


def test_t069_checkpoint_pause_crash_recovery_and_cancel():
    store = ResumableJobStore(":memory:")
    try:
        items = [f"item-{i:02d}" for i in range(10)]
        executed_counts: Dict[str, int] = {}

        def _handler(seq: int, key: str, rng) -> Dict[str, Any]:
            executed_counts[key] = executed_counts.get(key, 0) + 1
            return {"seq": seq, "key": key, "score_bps": rng.randint(10, 99), "trade_id": f"tr-{seq:02d}"}

        # Create primary job + independent second job (to prove cancel isolates only target job)
        j1 = store.create_job("job-batch-01", job_type="scoring_and_trade", input_version="v2.0", total_items=10, rng_seed=202612)
        j2 = store.create_job("job-cancel-02", job_type="scoring_and_trade", input_version="v2.0", total_items=6, rng_seed=202699)
        assert j1["status"] == "QUEUED"
        assert j2["status"] == "QUEUED"

        # 1. Run job 1 and pause after seq=2 (3 items committed: 0, 1, 2)
        paused = store.run_or_resume("job-batch-01", items, _handler, worker_id="worker-A", stop_after_seq=2)
        assert paused["status"] == "PAUSED"
        assert paused["completed_items"] == 3
        assert paused["last_committed_seq"] == 2
        assert paused["heartbeat_at"] is not None

        # 2. Resume job 1 with worker-B and simulate mid-batch worker crash at seq=6!
        with pytest.raises(SimulatedWorkerCrash):
            store.run_or_resume("job-batch-01", items, _handler, worker_id="worker-B", crash_at_seq=6)

        after_crash = store.get_job("job-batch-01")
        assert after_crash["status"] == "RUNNING"  # worker died mid-batch
        assert after_crash["completed_items"] == 6  # items 0..5 committed cleanly
        assert after_crash["last_committed_seq"] == 5

        # 3. Restart recovery with worker-C -> finishes items 6..9 without duplicating 0..5!
        finished = store.run_or_resume("job-batch-01", items, _handler, worker_id="worker-C")
        assert finished["status"] == "SUCCEEDED"
        assert finished["completed_items"] == 10
        assert finished["last_committed_seq"] == 9

        # Prove ZERO duplicate scorings / ZERO duplicate trades across pause + crash + restart!
        assert len(executed_counts) == 10
        assert all(cnt == 1 for cnt in executed_counts.values())
        committed = store.list_committed_items("job-batch-01")
        assert len(committed) == 10
        assert [c["item_seq"] for c in committed] == list(range(10))

        # 4. Run job 2 partially then cancel -> only job 2 stops, job 1 unaffected!
        j2_exec: List[int] = []
        store.run_or_resume("job-cancel-02", items[:6], lambda s, k, r: (j2_exec.append(s) or {"seq": s}), worker_id="worker-D", stop_after_seq=1)
        cancelled = store.cancel_job("job-cancel-02", reason="operator_cancel")
        assert cancelled["status"] == "CANCELLED"
        # Attempting to resume a cancelled job is a no-op (does not process remaining items)
        still_cancelled = store.run_or_resume("job-cancel-02", items[:6], lambda s, k, r: (j2_exec.append(s) or {"seq": s}), worker_id="worker-E")
        assert still_cancelled["status"] == "CANCELLED"
        assert j2_exec == [0, 1]
        assert store.get_job("job-batch-01")["status"] == "SUCCEEDED"

        events = store.list_events("job-batch-01")
        ev_types = [e["event_type"] for e in events]
        assert "JOB_PAUSED" in ev_types
        assert "WORKER_CRASH_SIMULATED" in ev_types
        assert "JOB_RESUMED" in ev_types
        assert "JOB_SUCCEEDED" in ev_types

        _write_p6_result(
            {
                "id": "T069",
                "status": "PASS",
                "observed": "Verified QUEUED->RUNNING->PAUSED->CRASH(seq=6)->RESUMED->SUCCEEDED on 10-item batch (duplicate_executions=0, committed_items=10, heartbeats & checkpoints recorded) plus isolated CANCELLED job (stopped at seq=1 without affecting job-batch-01).",
                "evidence": "E:\\智能投顾平台\\backend\\memory\\job_recovery.py, E:\\智能投顾平台\\backend\\tests\\test_p6_recovery_and_security.py",
            }
        )
    finally:
        store.close()


# ---------------------------------------------------------------------------
# T070: Isolated DB Migration & Rollback Drill
# ---------------------------------------------------------------------------


def test_t070_db_migration_and_rollback_drill():
    assert LEGACY_DB.exists(), f"Missing legacy DB: {LEGACY_DB}"
    ro_files = [
        ASSETS_RO / r"数据\样本划分\训练集.jsonl",
        ASSETS_RO / r"模型\微调适配器\qwen35_4b_smoke100_v1\adapter_model.safetensors",
    ]
    res = run_migration_and_rollback_drill(LEGACY_DB, read_only_check_files=[p for p in ro_files if p.exists()])
    assert res["legacy_tables_preserved"] is True
    assert res["replay_match"] is True
    assert res["journal_balanced"] is True
    assert res["rollback_exact_match"] is True
    assert res["originals_untouched"] is True
    assert res["gate_passed"] is True

    _write_p6_result(
        {
            "id": "T070",
            "status": "PASS",
            "observed": f"Isolated :memory: backup & migration of investor_memory.db succeeded: legacy_tables_preserved=True, replayed_seqs={res['replayed_event_seqs']}, replayed_cash_fen={res['replayed_cash_fen']}, journal_balanced=True, rollback_exact_match=True, originals_untouched=True (SHA-256 unchanged: {res['after_legacy_sha256'][:16]}...).",
            "evidence": "E:\\智能投顾平台\\backend\\memory\\job_recovery.py, E:\\智能投顾平台\\backend\\tests\\test_p6_recovery_and_security.py",
        }
    )


# ---------------------------------------------------------------------------
# T071: Security, Secrets & PII Isolation Scan
# ---------------------------------------------------------------------------


def test_t071_security_secrets_and_pii_isolation_scan():
    res = scan_security_and_pii_isolation(REPO_ROOT)
    assert res["files_scanned"] >= 10
    assert res["secret_findings_count"] == 0, res["secret_findings"]
    assert res["pii_findings_count"] == 0, res["pii_findings"]
    assert res["unauthorized_outbound_llm_count"] == 0, res["unauthorized_outbound_llm"]
    assert res["loopback_only_enforced"] is True
    assert res["gate_passed"] is True

    _write_p6_result(
        {
            "id": "T071",
            "status": "PASS",
            "observed": f"Scanned {res['files_scanned']} files across dist/, evaluation/, src/services/, backend/agents/: secret_findings=0, raw_pii_findings=0, unauthorized_outbound_llm=0, loopback_only_enforced=True.",
            "evidence": "E:\\智能投顾平台\\backend\\memory\\job_recovery.py, E:\\智能投顾平台\\backend\\tests\\test_p6_recovery_and_security.py",
        }
    )
