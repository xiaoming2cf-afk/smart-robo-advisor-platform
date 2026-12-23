"""
Phase P6 Final Delivery Verification (`T072` & Complete 72-Item `acceptance.csv`).

Verifies:
  1. Clean `:memory:` DB startup (`/api/v2/capabilities`), full customer flow replay for
     H1, H5, H6, and T+1 Delayed Settlement Overdue -> Cured (`T022`), full JSON export,
     and clean-DB restore/rebuild with 4/4 identical SHA-256 digests (`evaluation/t072_clean_replay.json`).
  2. `evaluation/acceptance.csv` has exact 72 rows `T001..T072` with columns
     `id,phase,topic,status,observed,evidence`.
  3. Every status is strictly in `{"PASS", "FAIL", "BLOCKED", "NOT_RUN"}` (zero custom strings!).
  4. Honest scientific reporting: `T058`, `T059`, `T060` remain `BLOCKED` with both passed local
     evidence and exact GPU venv / 20W RTX 4060 blockers recorded.
  5. Every referenced evidence file path across all 72 items exists on disk inside `E:\智能投顾平台`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from evaluation.build_acceptance import (
    ALLOWED_STATUSES,
    EVAL_DIR,
    REPO_ROOT,
    _extract_file_paths,
    build_acceptance_artifacts,
)


def test_t072_clean_db_replay_and_72_item_acceptance_delivery() -> None:
    summary = build_acceptance_artifacts()

    # 1. Verify T072 clean replay artifact
    t072_path = EVAL_DIR / "t072_clean_replay.json"
    assert t072_path.exists()
    t072 = json.loads(t072_path.read_text(encoding="utf-8"))
    assert t072["id"] == "T072"
    assert t072["status"] == "PASS"
    assert t072["startup_capabilities"]["brokerage_connected"] is False
    assert t072["all_restores_digest_exact_match"] is True
    assert set(t072["scenarios"].keys()) == {"H1", "H5", "H6", "T022_overdue_cured"}
    assert t072["scenarios"]["H1"]["gross_fen"] == 7_007_007
    assert t072["scenarios"]["H1"]["fee_fen"] == 7_007
    assert t072["scenarios"]["H5"]["old_proposal_superseded_status"] == 409
    assert t072["scenarios"]["H5"]["new_net_gap_fen"] == 1_000_000
    assert t072["scenarios"]["H6"]["free_cash_after_bill_fen"] == 6_000_000
    assert t072["scenarios"]["T022_overdue_cured"]["due_state"] == "OVERDUE"
    assert t072["scenarios"]["T022_overdue_cured"]["cured_state"] == "CURED"
    assert t072["scenarios"]["T022_overdue_cured"]["original_due_shortfall_fen"] == 7_000_000

    # 2. Verify acceptance.csv exact 72 rows T001..T072 and strict columns
    csv_path = EVAL_DIR / "acceptance.csv"
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["id", "phase", "topic", "status", "observed", "evidence"]
        rows = list(reader)

    assert len(rows) == 72
    assert [r["id"] for r in rows] == [f"T{i:03d}" for i in range(1, 73)]

    # 3. Verify every status strictly in {PASS, FAIL, BLOCKED, NOT_RUN} & honest blockers
    by_id = {r["id"]: r for r in rows}
    for r in rows:
        assert r["status"] in ALLOWED_STATUSES, f"Invalid status on {r['id']}: {r['status']}"
        assert r["observed"].strip(), f"Empty observed on {r['id']}"
        assert r["evidence"].strip(), f"Empty evidence on {r['id']}"
        paths = _extract_file_paths(r["evidence"])
        assert len(paths) >= 1, f"No paths on {r['id']}"
        for rel in paths:
            full = REPO_ROOT / rel
            assert full.exists(), f"Missing evidence file {rel} referenced by {r['id']}"

    for blocked_id in ("T058", "T059", "T060"):
        assert by_id[blocked_id]["status"] == "BLOCKED"
        assert "gpu_train" in by_id[blocked_id]["observed"] or "GPU venv" in by_id[blocked_id]["observed"]

    # 4. Verify acceptance_summary.json matches CSV totals identically
    summary_path = EVAL_DIR / "acceptance_summary.json"
    assert summary_path.exists()
    disk_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert disk_summary["total"] == 72
    assert disk_summary["all_evidence_paths_exist"] is True
    assert disk_summary["missing_evidence_paths"] == []
    assert disk_summary["status_counts"] == summary["status_counts"]
    assert sum(disk_summary["status_counts"].values()) == 72
    assert disk_summary["status_counts"]["BLOCKED"] == 3
    assert disk_summary["status_counts"]["FAIL"] == 0
    assert disk_summary["status_counts"]["NOT_RUN"] == 0
    assert disk_summary["status_counts"]["PASS"] == 69
