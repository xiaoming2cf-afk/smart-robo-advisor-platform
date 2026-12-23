"""
Phase P4 Models & Runtime Verification Suite (T056, T058, T059, T060).

Strictly read-only against E:\\曜金智投资料 and D:\\自己的ai\\models\\text\\ollama.
Creates zero folders and writes zero files outside E:\\智能投顾平台.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.agents.local_runtime import EXPECTED_QWEN35_DIGEST
from backend.agents.model_registry import (
    AdapterNotFoundError,
    DigestMismatchError,
    ModelMountController,
    list_registered_adapters,
    resolve_adapter,
    verify_base_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "evaluation"


def test_t056_base_model_live_log_complete():
    log_path = EVAL_DIR / "t056_base_model_log.jsonl"
    assert log_path.exists(), f"Missing {log_path}"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 9  # 8 turns (H1-H4 x1 + H5-H6 x2) + 1 summary record

    summary = rows[-1]
    assert summary["record_type"] == "summary"
    assert summary["task_id"] == "T056"
    assert summary["engine"] == "ollama_q4_k_m"
    assert summary["model_digest"] == EXPECTED_QWEN35_DIGEST
    assert summary["total_cases"] == 6
    assert summary["failure_denominator"] == 6

    turns = rows[:-1]
    case_ids = {t["case_id"] for t in turns}
    assert case_ids == {"H1", "H2", "H3", "H4", "H5", "H6"}
    for t in turns:
        for req_key in (
            "model_name",
            "model_digest",
            "execution_mode",
            "latency_ms",
            "tool_calls",
            "first_raw_answer",
            "final_answer",
            "program_fixed",
        ):
            assert req_key in t
        assert t["model_digest"] == EXPECTED_QWEN35_DIGEST
        assert t["model_available"] is True


def test_t058_v2_train_check_honest_blocked():
    path = EVAL_DIR / "t058_v2_train_check.json"
    assert path.exists(), f"Missing {path}"
    rep = json.loads(path.read_text(encoding="utf-8"))
    assert rep["task_id"] == "T058"
    assert rep["status"] == "BLOCKED"
    assert rep["dry_validation_status"] == "PASS"
    assert rep["corpus_audit"]["v2_train_count"] == 1200
    assert rep["corpus_audit"]["v2_dev_count"] == 300
    assert rep["corpus_audit"]["blind_blocked_for_training"] is True
    assert rep["corpus_audit"]["dev_blocked_for_training"] is True
    assert rep["corpus_audit"]["judge_field_leak_count"] == 0
    assert rep["corpus_audit"]["think_tag_leak_count"] == 0
    assert rep["corpus_audit"]["fits_2048_context_without_truncation"] is True
    assert rep["existing_smoke100_resume_state_readonly"]["untouched_readonly"] is True
    assert rep["existing_smoke100_resume_state_readonly"]["adapter_safetensors_sha256"] == (
        "becc84fc5e446a91e06e578ec2636b43dd9b78aad85d4a228b65f45765b9a471"
    )
    assert len(rep["blocked_reasons"]) >= 1
    assert "offline_restore_command_requires_user_approval" in rep


def test_t059_registry_fail_closed_and_digests():
    base_info = verify_base_model()
    assert base_info["base_model_id"] == "Qwen/Qwen3.5-4B"
    assert base_info["base_manifest_sha256"] == (
        "2e39a468cd6255a1ec35a5eba4590daa7670840990f85ec9ae8de3a1c27d56a1"
    )

    adapters = list_registered_adapters()
    assert any(a["name"] == "qwen35_4b_smoke100_v1" and a["available"] is True for a in adapters)

    ctrl = ModelMountController()
    assert ctrl.current_status().mode == "base"

    # Nonexistent adapter MUST fail loudly with zero silent fallback
    with pytest.raises(AdapterNotFoundError):
        ctrl.validate_and_record_mount("nonexistent_adapter_v999")
    assert ctrl.current_status().mode == "base"

    # Wrong expected digest MUST fail loudly
    with pytest.raises(DigestMismatchError):
        ctrl.validate_and_record_mount("qwen35_4b_smoke100_v1", expected_sha256="0" * 64)

    # Real registered adapter mounts with verifiable SHA-256
    res = ctrl.validate_and_record_mount("qwen35_4b_smoke100_v1")
    assert res is not None
    assert res.adapter_safetensors_sha256 == "becc84fc5e446a91e06e578ec2636b43dd9b78aad85d4a228b65f45765b9a471"
    assert ctrl.current_status().mode == "adapter"

    # Rollback cleanly returns to base
    ctrl.rollback_to_base()
    assert ctrl.current_status().mode == "base"
    assert ctrl.current_status().adapter_ref is None
    assert resolve_adapter("base") is None

    # Saved report check
    rep = json.loads((EVAL_DIR / "t059_adapter_mount.json").read_text(encoding="utf-8"))
    assert rep["task_id"] == "T059"
    assert rep["nonexistent_adapter_rejection"]["rejected_loudly"] is True
    assert rep["digest_mismatch_rejection"]["rejected_loudly"] is True
    assert rep["ollama_runtime_verification"]["digest_matches_expected"] is True
    assert rep["hf_peft_live_gpu_swap_status"] == "BLOCKED"


def test_t060_paired_compare_separates_arms_and_honest_blocked():
    path = EVAL_DIR / "t060_paired_compare.json"
    assert path.exists(), f"Missing {path}"
    rep = json.loads(path.read_text(encoding="utf-8"))
    assert rep["task_id"] == "T060"
    assert rep["protocol"]["blind_test_touched"] is False
    assert rep["arms"]["arm_c_hf_nf4_smoke100"]["status"] == "BLOCKED"
    assert rep["arms"]["arm_a_deterministic_rules_tools"]["total_cases"] == 6
    assert rep["arms"]["arm_a_deterministic_rules_tools"]["passed"] == 6
    assert rep["arms"]["arm_b_live_ollama_qwen35_base_tools"]["total_cases"] == 6
    assert "raw_model_pass_before_validator" in rep["arms"]["arm_b_live_ollama_qwen35_base_tools"]
    assert "final_pass_after_validator_guard" in rep["arms"]["arm_b_live_ollama_qwen35_base_tools"]
    assert "guard_intercepted_turns" in rep["arms"]["arm_b_live_ollama_qwen35_base_tools"]
    assert len(rep["paired_cases"]) == 6
