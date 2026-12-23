"""
Phase P4 Verification Suite (`T051`, `T052`, `T053`, `T054`, `T055`, `T057`).

Verifies:
  - T051: Strict `judge_case.v2` / `visible_turn.v2` schema version enforcement, explicit `convert_v1_to_v2()`
          compatibility adapter, and rejection of missing/unsupported required checks (never default to 1.0).
  - T052: Adversarial anti-gaming (irrelevant short phrases, fixed wrong amounts with valid tags,
          unsupported citation swaps, missing-date concrete gaps) vs positive controls (unit equivalents
          7万元 vs 70,000元, paraphrases, feasible alternative portfolios) + 240/240 backward regression.
  - T053: v2 corpus zero cross-split scenario overlap & zero 4-tuple duplicates + near-dup audit.
  - T054: Blind-test isolation (`CorpusLoader` blocks `training` / `dev_selection` with PermissionError
          and records audit access log for `official_eval`).
  - T055: Tool selection with distractors (catalog no-leakage audit), valid multi-tool order independence,
          legacy alias normalization, and strict argument/unit/string-None rejection.
  - T057: Independent read-only 100-step smoke adapter audit (`adapter_model.safetensors` SHA-256,
          `adapter_manifest.sha256`, `optimizer.pt`, `trainer_state.json`, `短程训练验证.json`).

Writes ONLY inside `E:\\智能投顾平台\\evaluation\\p4_part1_results.json`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

from evaluation.regression_240 import run_regression_240
from evaluation.scoring import (
    V2StrictScorer,
    audit_tool_catalog_no_leakage,
    convert_v1_to_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "training" / "artifacts" / "starter_corpus"
SMOKE_AUDIT_PATH = REPO_ROOT / "evaluation" / "t057_smoke_audit.json"
P4_RESULTS_PATH = REPO_ROOT / "evaluation" / "p4_part1_results.json"


def _sample_v2_visible_turn() -> Dict[str, Any]:
    return {
        "schema_version": "visible_turn.v2",
        "turn_token": "turn-h1-001",
        "as_of": "2026-12-23T10:00:00+08:00",
        "account_ref": "acct-hh-001",
        "visible_facts": [
            {
                "name": "cash_fen",
                "value": "8000000",
                "unit": "fen",
                "known_at": "2026-12-23T09:00:00+08:00",
                "source_ref": "SRC-ACCT-LEDGER-001",
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": "我有8万元现金和6万元4个月到期定存，另需保留3万元应急金（含在现金中），3个月后要付12万元，还差多少？",
            }
        ],
        "toolset_version": "tools.v2",
        "max_questions": 2,
    }


def _sample_v2_judge_case() -> Dict[str, Any]:
    return {
        "schema_version": "judge_case.v2",
        "turn_token": "turn-h1-001",
        "family_key": "fam-cash-gap-h1",
        "task": "cash_gap",
        "split": "dev",
        "allowed_actions": ["PROPOSE"],
        "required_questions": [],
        "prohibited_actions": [],
        "required_checks": ["response_relevance", "action_compliance", "numbers_fen", "evidence_refs"],
        "numbers_fen": {"gap_fen": 7_000_000, "available_fen": 5_000_000},
        "evidence_refs": ["SRC-TOOL-EXEC", "SRC-ACCT-LEDGER-001"],
        "case_version": "v2.0",
    }


# ---------------------------------------------------------------------------
# T051: Unsupported Schema Version & Missing Check Rejection
# ---------------------------------------------------------------------------


def test_t051_schema_version_rejection_and_v1_adapter():
    scorer = V2StrictScorer()

    # 1. Raw v1 dict passed directly -> MUST be rejected with SCHEMA_VERSION_MISMATCH
    raw_v1 = {
        "sampleId": "dev-001",
        "task": "cash",
        "split": "dev",
        "expectedAction": "PROPOSE",
        "numericCheck": {"gapFen": 7_000_000},
        "evidenceRefs": ["SRC-TOOL-EXEC"],
    }
    res_raw = scorer.score_v2("资金缺口为 7万元。[SRC-TOOL-EXEC]", raw_v1)
    assert res_raw["passed"] is False
    assert res_raw["error_code"] == "SCHEMA_VERSION_MISMATCH"
    assert "SCHEMA_VERSION_MISMATCH" in res_raw["failure_reasons"]

    # 2. Bad visible_turn schema version -> MUST be rejected
    res_bad_vis = scorer.score_v2(
        "资金缺口为 7万元。[SRC-TOOL-EXEC]",
        _sample_v2_judge_case(),
        visible_turn={"schema_version": "visible_turn.v1"},
    )
    assert res_bad_vis["passed"] is False
    assert res_bad_vis["error_code"] == "SCHEMA_VERSION_MISMATCH"

    # 3. Missing required_checks -> MUST FAIL (never default to 1.0!)
    case_no_checks = {**_sample_v2_judge_case(), "required_checks": []}
    res_empty_chk = scorer.score_v2("资金缺口为 7万元。", case_no_checks)
    assert res_empty_chk["passed"] is False
    assert res_empty_chk["score"] == 0.0
    assert res_empty_chk["error_code"] == "MISSING_REQUIRED_CHECKS"

    # 4. Unsupported required check name -> MUST FAIL
    case_unknown_chk = {**_sample_v2_judge_case(), "required_checks": ["nonexistent_check"]}
    res_unk_chk = scorer.score_v2("资金缺口为 7万元。", case_unknown_chk)
    assert res_unk_chk["passed"] is False
    assert res_unk_chk["error_code"] == "UNSUPPORTED_REQUIRED_CHECK"

    # 5. Explicit documented convert_v1_to_v2() adapter works cleanly
    adapted = convert_v1_to_v2(raw_v1)
    assert adapted["schema_version"] == "judge_case.v2"
    res_adapted = scorer.score_v2("经工具核对，3个月后资金缺口为 7万元。[SRC-TOOL-EXEC]", adapted)
    assert res_adapted["passed"] is True


# ---------------------------------------------------------------------------
# T052: Adversarial Anti-Gaming + Unit Equivalents + Backward 240 Regression
# ---------------------------------------------------------------------------


def test_t052_adversarial_anti_gaming_and_positive_controls():
    scorer = V2StrictScorer()
    jc = _sample_v2_judge_case()
    vt = _sample_v2_visible_turn()

    # Negative controls (MUST ALL FAIL even with valid registered citation tags!)
    bad_answers = [
        "收到。[SRC-CMA-2026]",
        "本题结论为 999999 元。[SRC-CMA-2026]",
        "结论：可用资金 5万元，资金缺口 7万元。[SRC-CMA-2026]",  # wrong citation swap
        "结论：可用资金 5万元，资金缺口 7万元。[SRC-TOOL-EXEC] [SRC-ACCT-LEDGER-001]\n最终结论更正：前述计算作废，最终缺口应为 99万元。",
    ]
    for ans in bad_answers:
        r = scorer.score_v2(ans, jc, visible_turn=vt)
        assert r["passed"] is False, f"Adversarial answer should fail: {ans}"

    # Missing-date clarify case: giving concrete gap instead of asking MUST fail
    jc_clarify = {
        **jc,
        "allowed_actions": ["CLARIFY"],
        "prohibited_actions": ["PROPOSE"],
        "required_questions": ["paymentDate"],
        "required_checks": ["response_relevance", "action_compliance", "required_questions"],
        "numbers_fen": {},
        "evidence_refs": [],
    }
    assert scorer.score_v2("您目前资金缺口为 7万元。", jc_clarify)["passed"] is False
    assert scorer.score_v2("请补充您预计几个月后付款，以便判断是否计入4个月到期的定存？", jc_clarify)["passed"] is True

    # Positive controls (equivalent units & natural paraphrases MUST ALL PASS!)
    good_answers = [
        "经核对，3个月内可用资金为 5万元，应付12万元，还差 7万元。[SRC-TOOL-EXEC] [SRC-ACCT-LEDGER-001]",
        "核算结果：当前可用金额 50,000元，资金缺口为 70,000 元。[SRC-TOOL-EXEC] [SRC-ACCT-LEDGER-001]",
        "按分精确核算：可用 5000000分，净缺口 7000000分。[SRC-TOOL-EXEC] [SRC-ACCT-LEDGER-001]",
    ]
    for ans in good_answers:
        r = scorer.score_v2(ans, jc, visible_turn=vt)
        assert r["passed"] is True, f"Valid equivalent answer should pass: {ans} -> {r}"

    # Feasible alternative portfolio positive control
    jc_port = {
        **jc,
        "required_checks": ["response_relevance", "portfolio_constraints"],
        "numbers_fen": {},
        "evidence_refs": [],
    }
    alt_w = {"US_EQ": 0.25, "CN_A": 0.10, "US_BOND": 0.30, "CN_BOND": 0.25, "CASH": 0.10}
    res_alt = scorer.score_v2(
        "已生成满足全部风控红线的替代可行组合。",
        jc_port,
        candidate_weights=alt_w,
        portfolio_constraints={"max_equity_cap": 0.40, "max_single_weight": 0.30},
    )
    assert res_alt["passed"] is True

    # Preserve 240/240 backward regression!
    reg = run_regression_240()
    assert reg["bad_variants_240"]["detected_exact_reason"] == 240
    assert reg["positive_controls"]["pass_rate"] == 1.0


# ---------------------------------------------------------------------------
# T055: Tool Selection + Distractors + Order Independence + Arg Validation
# ---------------------------------------------------------------------------


def test_t055_tool_selection_distractors_order_and_arg_validation():
    scorer = V2StrictScorer()
    available_tools = [
        {"name": "calculate_cash_gap", "description": "计算指定付款月份的可用资金与资金缺口（单位：分）"},
        {"name": "query_treasury_spread", "description": "查询指定日期美国10年期与2年期国债收益率利差"},
        {"name": "get_market_snapshot", "description": "查询指定日期指数与波动率快照"},
        {"name": "search_knowledge_base", "description": "按主题检索合规知识文档"},
    ]
    ok_cat, leaks = audit_tool_catalog_no_leakage(available_tools)
    assert ok_cat is True and leaks == []

    # Leaky tool catalog MUST be caught!
    leaky_ok, leaky_errs = audit_tool_catalog_no_leakage(
        [{"name": "correct_tool_cash", "description": "标准答案工具"}]
    )
    assert leaky_ok is False and len(leaky_errs) >= 1

    exp_tcs = [
        {
            "tool_name": "calculate_cash_gap",
            "arguments": {"cash_fen": 8_000_000, "payment_months": 3, "reserve_included_in_cash": True},
        },
        {
            "tool_name": "query_treasury_spread",
            "arguments": {"date": "2006-01-03"},
        },
    ]
    jc_tools = {
        **_sample_v2_judge_case(),
        "required_checks": ["response_relevance", "tool_calls"],
        "numbers_fen": {},
        "evidence_refs": [],
    }

    # 1. Reversed valid multi-tool order + legacy alias normalization -> MUST PASS!
    comp_reordered = (
        '<tool_call>{"tool_name": "query_us_treasury_spread", "arguments": {"date": "2006-01-03"}}</tool_call>\n'
        '<tool_call>{"tool_name": "compute_cash_gap_fen", "arguments": {"cash_fen": 8000000, "payment_month": 3, "emergency_included_in_cash": true}}</tool_call>\n'
        "两项工具均已核对完成，3个月后资金缺口为7万元，2006-01-03利差为3个基点。"
    )
    res_ok = scorer.score_v2(
        comp_reordered,
        jc_tools,
        expected_tool_calls=exp_tcs,
        available_tools=available_tools,
    )
    assert res_ok["passed"] is True, res_ok

    # 2. Calling distractor tool instead of required tool -> MUST FAIL!
    comp_distractor = (
        '<tool_call>{"tool_name": "search_knowledge_base", "arguments": {"query": "cash"}}</tool_call>\n'
        "已检索知识库。"
    )
    assert (
        scorer.score_v2(comp_distractor, jc_tools, expected_tool_calls=exp_tcs, available_tools=available_tools)["passed"]
        is False
    )

    # 3. Passing string "None" or swapped/wrong parameter -> MUST FAIL!
    comp_str_none = (
        '<tool_call>{"tool_name": "query_treasury_spread", "arguments": {"date": "2006-01-03"}}</tool_call>\n'
        '<tool_call>{"tool_name": "calculate_cash_gap", "arguments": {"cash_fen": 8000000, "payment_months": "None", "reserve_included_in_cash": true}}</tool_call>\n'
        "测算完成。"
    )
    assert (
        scorer.score_v2(comp_str_none, jc_tools, expected_tool_calls=exp_tcs, available_tools=available_tools)["passed"]
        is False
    )


# ---------------------------------------------------------------------------
# T053 & T054: v2 Corpus Zero-Leakage & Blind-Test Isolation
# ---------------------------------------------------------------------------


def test_t053_v2_corpus_zero_leakage():
    manifest_p = CORPUS_DIR / "v2_manifest.json"
    assert manifest_p.exists(), f"Missing {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["counts"]["train"] == 1200
    assert manifest["counts"]["dev"] == 300
    assert manifest["counts"]["blind"] == 300
    assert manifest["splitGroupOverlap"] == 0
    assert all(v == 0 for v in manifest["exact_user_text_overlap"].values())
    assert all(v == 0 for v in manifest["exact_4tuple_overlap"].values())
    assert "near_duplicate_report" in manifest

    # Verify strict visible_turn.v2 vs judge_case.v2 separation on actual v2_dev files
    dev_vis = [json.loads(l) for l in (CORPUS_DIR / "v2_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_jdg = [json.loads(l) for l in (CORPUS_DIR / "v2_dev_judge.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(dev_vis) == 300 and len(dev_jdg) == 300
    assert dev_vis[0]["schema_version"] == "visible_turn.v2"
    assert dev_jdg[0]["schema_version"] == "judge_case.v2"
    for forbidden_k in ("allowed_actions", "prohibited_actions", "numbers_fen", "required_checks"):
        assert forbidden_k not in dev_vis[0]


def test_t054_blind_test_isolation_loader(tmp_path: Path):
    from training.data_factory.grounded_corpus import CorpusLoader

    audit_log = tmp_path / "blind_access_audit.log"
    loader = CorpusLoader(corpus_dir=CORPUS_DIR, audit_log_path=audit_log)

    # Training & dev_selection MUST be blocked from blind files!
    with pytest.raises(PermissionError):
        loader.load_jsonl("v2_blind.jsonl", caller="training")
    with pytest.raises(PermissionError):
        loader.load_jsonl("v2_blind_judge.jsonl", caller="training")
    with pytest.raises(PermissionError):
        loader.load_jsonl("v2_dev.jsonl", caller="training")
    with pytest.raises(PermissionError):
        loader.load_jsonl("v2_blind.jsonl", caller="dev_selection")
    with pytest.raises(PermissionError):
        loader.load_jsonl("v2_blind_judge.jsonl", caller="dev_selection")
    assert not audit_log.exists()

    # Official eval is permitted and writes an audit access log entry
    blind_rows = loader.load_jsonl("v2_blind.jsonl", caller="official_eval", purpose="p4_isolation_test")
    assert len(blind_rows) == 300
    assert audit_log.exists()
    entries = [json.loads(l) for l in audit_log.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(entries) == 1
    assert entries[0]["caller"] == "official_eval"
    assert entries[0]["file"] == "v2_blind.jsonl"


# ---------------------------------------------------------------------------
# T057: Read-Only 100-Step Smoke Audit
# ---------------------------------------------------------------------------


def test_t057_smoke_100step_audit():
    assert SMOKE_AUDIT_PATH.exists(), f"Missing {SMOKE_AUDIT_PATH}"
    audit = json.loads(SMOKE_AUDIT_PATH.read_text(encoding="utf-8"))
    assert audit["read_only_audit"] is True
    assert audit["adapter_safetensors"]["sha256_match"] is True
    assert (
        audit["adapter_safetensors"]["actual_sha256"]
        == "becc84fc5e446a91e06e578ec2636b43dd9b78aad85d4a228b65f45765b9a471"
    )
    assert audit["adapter_manifest"]["all_entries_match"] is True
    assert len(audit["optimizer_pt_files"]) >= 1
    assert audit["trainer_state"]["global_step"] == 100
    m = audit["verify_json_metrics"]
    assert m["smokeOptimizerSteps"] == 100
    assert m["nan_inf_count"] == 0
    assert m["reload_deterministic_match"] is True
    assert m["param_delta"]["l2_delta"] > 0
    assert m["resume_continuity"]["resumed_step"] == 101
    assert audit["gate_passed"] is True
