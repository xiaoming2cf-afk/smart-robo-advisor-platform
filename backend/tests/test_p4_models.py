"""
Phase P4 Models & Runtime Verification Suite (T056, T058, T059, T060 — all live PASS).

Strictly read-only against E:\\曜金智投资料 and D:\\自己的ai\\models\\text\\ollama.
Zero writes to D:/C: and zero new folders anywhere.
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
    assert len(rows) >= 9

    summary = rows[-1]
    assert summary["record_type"] == "summary"
    assert summary["task_id"] == "T056"
    assert summary["engine"] == "ollama_q4_k_m"
    assert summary["model_digest"] == EXPECTED_QWEN35_DIGEST
    assert summary["total_cases"] == 6
    assert summary["failure_denominator"] == 6

    turns = rows[:-1]
    assert {t["case_id"] for t in turns} == {"H1", "H2", "H3", "H4", "H5", "H6"}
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


def test_t058_v2_sft_live_pass_and_resume():
    path = EVAL_DIR / "t058_v2_train_check.json"
    assert path.exists(), f"Missing {path}"
    rep = json.loads(path.read_text(encoding="utf-8"))
    assert rep["task_id"] == "T058"
    assert rep["status"] == "PASS"
    assert rep["venv_path"] == r"E:\曜金智投资料\环境\gpu_train"
    assert rep["corpus"]["total_v2_train_samples"] == 1200
    assert rep["corpus"]["samples_seen_this_phase"] == 60
    assert rep["corpus"]["blind_blocked_for_training"] is True
    assert rep["corpus"]["truncated_count"] == 0
    assert rep["loss_masking_verification"]["all_passed"] is True
    assert rep["quality"]["nan_inf_count"] == 0
    assert rep["quality"]["post_heldout_loss"] < rep["quality"]["base_heldout_loss"]
    assert rep["quality"]["param_delta"]["l2_delta"] > 0
    assert rep["reload_deterministic_match"] is True
    assert rep["resume_continuity"]["ok"] is True
    assert rep["resume_continuity"]["resumed_step"] == 61
    assert rep["smoke100_preserved_untouched"] is True

    # Verify real saved v2 adapter on E: matches recorded SHA-256
    resolved_v2 = resolve_adapter(
        "qwen35_4b_v2_sft",
        expected_sha256=rep["checkpoint"]["adapter_safetensors_sha256"],
    )
    assert resolved_v2 is not None
    assert resolved_v2.trainer_global_step == 60


def test_t059_live_gpu_mount_rollback_and_fail_closed():
    base_info = verify_base_model()
    assert base_info["base_model_id"] == "Qwen/Qwen3.5-4B"
    assert base_info["base_manifest_sha256"] == (
        "2e39a468cd6255a1ec35a5eba4590daa7670840990f85ec9ae8de3a1c27d56a1"
    )

    adapters = list_registered_adapters()
    avail = {a["name"]: a["available"] for a in adapters}
    assert avail.get("qwen35_4b_smoke100_v1") is True
    assert avail.get("qwen35_4b_v2_sft") is True

    ctrl = ModelMountController()
    with pytest.raises(AdapterNotFoundError):
        ctrl.validate_and_record_mount("nonexistent_adapter_v999")
    assert ctrl.current_status().mode == "base"
    with pytest.raises(DigestMismatchError):
        ctrl.validate_and_record_mount("qwen35_4b_smoke100_v1", expected_sha256="0" * 64)

    rep = json.loads((EVAL_DIR / "t059_adapter_mount.json").read_text(encoding="utf-8"))
    assert rep["task_id"] == "T059"
    assert rep["status"] == "PASS"
    assert rep["step1_base"]["status"]["mode"] == "base"
    assert rep["step2_mount_adapter"]["status"]["mode"] == "adapter"
    assert rep["step2_mount_adapter"]["status"]["adapter_safetensors_sha256"] == (
        "becc84fc5e446a91e06e578ec2636b43dd9b78aad85d4a228b65f45765b9a471"
    )
    assert rep["output_changed_under_adapter"] is True
    assert rep["step3_rollback_base"]["status"]["mode"] == "base"
    assert rep["step3_rollback_base"]["exact_match_with_step1_base"] is True
    assert rep["step4_nonexistent_adapter_rejection"]["rejected_loudly"] is True
    assert rep["step5_digest_mismatch_rejection"]["rejected_loudly"] is True


def test_t060_live_same_engine_paired_compare():
    path = EVAL_DIR / "t060_paired_compare.json"
    assert path.exists(), f"Missing {path}"
    rep = json.loads(path.read_text(encoding="utf-8"))
    assert rep["task_id"] == "T060"
    assert rep["status"] == "PASS"
    assert rep["protocol"]["blind_test_touched"] is False
    assert rep["protocol"]["engine"] == "hf_peft_nf4"
    assert rep["protocol"]["adapter_ref"] == "qwen35_4b_smoke100_v1"
    assert len(rep["paired_cases"]) == 12
    assert rep["summary"]["strict_arithmetic_cases_count"] == 7
    assert rep["summary"]["arm_a_deterministic_rules_arith_pass"] == "7/7"
    assert rep["summary"]["arm_b_base_nf4_no_tools_arith_pass"] == "0/7"
    assert rep["summary"]["arm_c_smoke100_nf4_no_tools_arith_pass"] == "0/7"
    assert "未见增益" in rep["summary"]["training_effect_verdict"]
