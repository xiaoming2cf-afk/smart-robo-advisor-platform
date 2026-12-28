"""
Comprehensive Verification Suite for:
  1. Strict Fiduciary Risk Approval State Machine (`backend/langgraph_engine/risk_approval.py` & `graph.py`)
  2. Strict Backend Portfolio Adoption Endpoint (`POST /api/enterprise/portfolio/adopt`)
  3. Independent Strict Scorer (`evaluation/scoring.py`) & 240-Bad-Variant + Positive-Control Suite (`evaluation/regression_240.py`)

Uses isolated `tmp_path` SQLite DBs — NEVER pollutes production databases.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import inspect
import math
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend.langgraph_engine import risk_approval
from backend.langgraph_engine.graph import _risk_control_node, _risk_control_router
from backend.langgraph_engine.risk_approval import (
    APPROVAL_STATUS_LABELS_CN,
    PortfolioAdoptionStore,
    compute_portfolio_digest,
    evaluate_portfolio_risk_approval,
    map_legacy_approval_status,
)
from backend.routers import enterprise as enterprise_router
import evaluation.scoring as scoring_mod
from evaluation.scoring import IndependentStrictScorer
from evaluation.regression_240 import DEFAULT_TEST_JSONL, run_regression_240


FRESH_NOW = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
FRESH_SNAPSHOT: Dict[str, Any] = {
    "as_of_date": "2026-12-22",
    "snapshot_timestamp": "2026-12-22T20:00:00Z",
    "vix": 17.5,
    "us_cpi_yoy": 2.8,
    "fed_funds_rate": 0.0425,
    "cn_10y_gov_yield": 0.021,
    "us_10y_2y_spread": 0.0025,
}
STALE_SNAPSHOT: Dict[str, Any] = {
    **FRESH_SNAPSHOT,
    "as_of_date": "2026-09-01",
    "snapshot_timestamp": "2026-09-01T12:00:00Z",
}

STRICT_LIMITS: Dict[str, Any] = {
    "max_cvar_95": 0.15,
    "max_equity_cap": 0.40,
    "max_single_asset_cap": 0.30,
    "max_stress_2008_drawdown": -0.24,
    "max_vol_cap": 0.12,
}

# Exact-at-limit feasible portfolio:
#   US_EQ = 0.30 (exact at single_asset_cap 0.30)
#   CN_A  = 0.10 -> total equity = 0.40 (exact at equity_cap 0.40)
#   US_BOND = 0.30, CN_BOND = 0.20, CASH = 0.10 -> sum = 1.00
EXACT_AT_LIMIT_WEIGHTS: Dict[str, float] = {
    "US_EQ": 0.30,
    "CN_A": 0.10,
    "US_BOND": 0.30,
    "CN_BOND": 0.20,
    "CASH": 0.10,
}


# ---------------------------------------------------------------------------
# 1. Strict Risk Approval Engine & State Machine Tests
# ---------------------------------------------------------------------------


def test_exact_at_limit_passes_strictly():
    res = evaluate_portfolio_risk_approval(
        weights=EXACT_AT_LIMIT_WEIGHTS,
        fiduciary_limits=STRICT_LIMITS,
        total_capital_cny=1_000_000.0,
        market_snapshot=FRESH_SNAPSHOT,
        revision_round=0,
        max_revisions=2,
        now_utc=FRESH_NOW,
        require_market_snapshot=True,
    )
    assert res["approval_status"] == "approved"
    assert res["approval_status_cn"] == "已通过"
    assert res["approved"] is True
    assert res["can_adopt"] is True
    assert res["all_hard_checks_passed"] is True
    assert res["failed_checks"] == []
    assert res["portfolio_digest"] == compute_portfolio_digest(EXACT_AT_LIMIT_WEIGHTS)


def test_slight_breach_never_relaxed_by_rounding():
    # Single-asset 0.3005 exceeds 0.30 by 0.05%; equity 0.4005 exceeds 0.40 by 0.05%
    slight_breach = {
        "US_EQ": 0.3005,
        "CN_A": 0.1000,
        "US_BOND": 0.2995,
        "CN_BOND": 0.2000,
        "CASH": 0.1000,
    }
    res_rev = evaluate_portfolio_risk_approval(
        weights=slight_breach,
        fiduciary_limits=STRICT_LIMITS,
        total_capital_cny=1_000_000.0,
        market_snapshot=FRESH_SNAPSHOT,
        revision_round=0,
        max_revisions=2,
        now_utc=FRESH_NOW,
    )
    assert res_rev["approval_status"] == "revising"
    assert res_rev["approved"] is False
    assert res_rev["can_adopt"] is False
    failed_names = {c["name"] for c in res_rev["failed_checks"]}
    assert "single_asset_cap" in failed_names
    assert "equity_class_cap" in failed_names

    # Even when retries are exhausted, slight breach MUST NOT be relaxed or approved!
    res_end = evaluate_portfolio_risk_approval(
        weights=slight_breach,
        fiduciary_limits=STRICT_LIMITS,
        total_capital_cny=1_000_000.0,
        market_snapshot=FRESH_SNAPSHOT,
        revision_round=2,
        max_revisions=2,
        now_utc=FRESH_NOW,
    )
    assert res_end["approval_status"] == "infeasible"
    assert res_end["approved"] is False
    assert res_end["can_adopt"] is False
    assert res_end["infeasible_report"] is not None
    assert len(res_end["infeasible_report"]["user_adjustable_options"]) >= 2


def test_large_breach_100pct_us_eq_retry_exhaustion_never_auto_approves():
    base_state = {
        "total_capital_cny": 1_000_000.0,
        "max_revisions": 2,
        "risk_assessment": {"fiduciary_compliance": dict(STRICT_LIMITS)},
        "forecast_bundle": {"regime_hmm": {"stress_probability": 0.35}},
        "allocation_proposal": {
            "weights": {"US_EQ": 1.0},
            "equity_weight": 1.0,
            "metrics": {"scenarioCvar95": 0.21},
        },
    }

    for rev, expected_status, expected_route in [
        (0, "revising", "veto_reallocate"),
        (1, "revising", "veto_reallocate"),
        (2, "infeasible", "infeasible_explain"),
    ]:
        st = copy.deepcopy(base_state)
        st["revision_round"] = rev
        upd = _risk_control_node(st)
        st.update(upd)
        route = _risk_control_router(st)
        audit = upd["risk_audit"]
        assert audit["approval_status"] == expected_status
        assert audit["approved"] is False
        assert audit["can_adopt"] is False
        assert audit["all_hard_checks_passed"] is False
        assert len(audit["failed_checks"]) == 4
        assert route == expected_route
        if rev == 2:
            assert audit["infeasible_report"] is not None
            assert len(audit["infeasible_report"]["failed_constraints"]) == 4
            assert len(audit["infeasible_report"]["user_adjustable_options"]) >= 4


def test_negative_weight_unknown_asset_and_liquidity_checks():
    neg_w = {"US_EQ": 0.30, "US_BOND": 0.50, "CN_BOND": 0.30, "CASH": -0.10}
    res_neg = evaluate_portfolio_risk_approval(
        weights=neg_w,
        fiduciary_limits=STRICT_LIMITS,
        market_snapshot=FRESH_SNAPSHOT,
        revision_round=2,
        max_revisions=2,
        now_utc=FRESH_NOW,
    )
    assert res_neg["approval_status"] == "infeasible"
    assert "non_negative_no_leverage" in {c["name"] for c in res_neg["failed_checks"]}

    unk_w = {"FAKE_CRYPTO": 0.30, "US_BOND": 0.40, "CN_BOND": 0.30}
    res_unk = evaluate_portfolio_risk_approval(
        weights=unk_w,
        fiduciary_limits=STRICT_LIMITS,
        market_snapshot=FRESH_SNAPSHOT,
        revision_round=2,
        max_revisions=2,
        now_utc=FRESH_NOW,
    )
    assert res_unk["approval_status"] == "infeasible"
    assert "asset_universe_membership" in {c["name"] for c in res_unk["failed_checks"]}

    # Cash availability liquidity breach: requires 200,000 CNY cash, portfolio only has 10% of 1M = 100,000 CNY
    liq_limits = {**STRICT_LIMITS, "min_cash_weight": 0.15, "required_cash_cny": 200_000.0}
    res_liq = evaluate_portfolio_risk_approval(
        weights=EXACT_AT_LIMIT_WEIGHTS,
        fiduciary_limits=liq_limits,
        total_capital_cny=1_000_000.0,
        market_snapshot=FRESH_SNAPSHOT,
        revision_round=2,
        max_revisions=2,
        now_utc=FRESH_NOW,
    )
    assert res_liq["approval_status"] == "infeasible"
    failed = {c["name"] for c in res_liq["failed_checks"]}
    assert "min_cash_weight" in failed
    assert "cash_availability_liquidity" in failed


def test_missing_inputs_nan_data_and_stale_snapshot():
    # Missing required inputs -> needsInput
    res_missing = evaluate_portfolio_risk_approval(
        weights=EXACT_AT_LIMIT_WEIGHTS,
        fiduciary_limits={"max_cvar_95": 0.15},
        total_capital_cny=None,
    )
    assert res_missing["approval_status"] == "needsInput"
    assert res_missing["approval_status_cn"] == "待补充信息"
    assert res_missing["approved"] is False
    assert res_missing["can_adopt"] is False
    assert "total_capital_cny" in res_missing["missing_inputs"]

    # NaN in market snapshot -> unavailable
    nan_snap = {**FRESH_SNAPSHOT, "vix": float("nan")}
    res_nan_mkt = evaluate_portfolio_risk_approval(
        weights=EXACT_AT_LIMIT_WEIGHTS,
        fiduciary_limits=STRICT_LIMITS,
        market_snapshot=nan_snap,
        now_utc=FRESH_NOW,
    )
    assert res_nan_mkt["approval_status"] == "unavailable"
    assert res_nan_mkt["approved"] is False
    assert res_nan_mkt["can_adopt"] is False

    # NaN in weights -> unavailable
    nan_w = {**EXACT_AT_LIMIT_WEIGHTS, "US_EQ": float("nan")}
    res_nan_w = evaluate_portfolio_risk_approval(
        weights=nan_w,
        fiduciary_limits=STRICT_LIMITS,
        market_snapshot=FRESH_SNAPSHOT,
        now_utc=FRESH_NOW,
    )
    assert res_nan_w["approval_status"] == "unavailable"
    assert res_nan_w["approved"] is False

    # Stale market snapshot -> unavailable
    res_stale = evaluate_portfolio_risk_approval(
        weights=EXACT_AT_LIMIT_WEIGHTS,
        fiduciary_limits=STRICT_LIMITS,
        market_snapshot=STALE_SNAPSHOT,
        now_utc=FRESH_NOW,
        max_snapshot_age_days=30,
    )
    assert res_stale["approval_status"] == "unavailable"
    assert res_stale["approved"] is False
    assert res_stale["can_adopt"] is False

    # Explicit legacy mapping coverage
    assert map_legacy_approval_status("APPROVED") == "approved"
    assert map_legacy_approval_status("VETO_ROUTED_TO_ALLOCATION") == "revising"
    assert map_legacy_approval_status("INFEASIBLE") == "infeasible"
    assert map_legacy_approval_status("NEEDS_INPUT") == "needsInput"
    assert map_legacy_approval_status("UNAVAILABLE") == "unavailable"
    assert set(APPROVAL_STATUS_LABELS_CN.keys()) == {"needsInput", "revising", "approved", "infeasible", "unavailable"}


# ---------------------------------------------------------------------------
# 2. Strict Backend Adoption Endpoint Tests (`POST /api/enterprise/portfolio/adopt`)
# ---------------------------------------------------------------------------


@pytest.fixture()
def isolated_adopt_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = PortfolioAdoptionStore(db_path=tmp_path / "test_adoptions.db")
    # The route imports its store lazily. Patch the source module and use the
    # fixture clock so snapshot freshness is independent of the day tests run.
    monkeypatch.setattr(risk_approval, "get_default_adoption_store", lambda: store)
    monkeypatch.setattr(risk_approval, "_utc_now", lambda: FRESH_NOW)
    app = FastAPI()
    app.include_router(enterprise_router.router)
    client = TestClient(app)
    return client, store


def test_adopt_endpoint_success_idempotency_and_bypass_defenses(isolated_adopt_client):
    client, store = isolated_adopt_client
    owner = "lin_zhixing"
    vers = store.get_versions(owner)
    prop = store.register_proposal(
        owner_id=owner,
        weights=EXACT_AT_LIMIT_WEIGHTS,
        approval_status="approved",
        fiduciary_limits=STRICT_LIMITS,
        market_snapshot=FRESH_SNAPSHOT,
    )
    base_payload = {
        "owner_id": owner,
        "proposal_id": prop["proposal_id"],
        "weights": EXACT_AT_LIMIT_WEIGHTS,
        "portfolio_digest": prop["portfolio_digest"],
        "account_version": vers["account_version"],
        "constraint_version": vers["constraint_version"],
        "idempotency_key": "idem-rapid-click-001",
        "fiduciary_limits": STRICT_LIMITS,
        "market_snapshot": FRESH_SNAPSHOT,
        "total_capital_cny": 1_000_000.0,
        "approval_status": "approved",
    }

    # 1. Valid adoption succeeds
    r1 = client.post("/api/enterprise/portfolio/adopt", json=base_payload)
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["adopted"] is True
    assert d1["idempotent_replay"] is False
    assert d1["brokerage_connected"] is False
    assert d1["execution_mode"] == "advisory_plan_only"
    assert store.count_adoptions(owner) == 1

    # 2. Duplicate rapid click with same idempotency_key returns replay and applies ONLY ONCE
    r2 = client.post("/api/enterprise/portfolio/adopt", json=base_payload)
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert d2["adopted"] is True
    assert d2["idempotent_replay"] is True
    assert d2["adoption_id"] == d1["adoption_id"]
    assert store.count_adoptions(owner) == 1

    # 3. Frontend bypass attempt: claiming approved on a breaching 100% US_EQ portfolio -> 409 REJECTED!
    bad_w = {"US_EQ": 1.0}
    r_bypass = client.post(
        "/api/enterprise/portfolio/adopt",
        json={
            **base_payload,
            "proposal_id": None,
            "weights": bad_w,
            "portfolio_digest": compute_portfolio_digest(bad_w),
            "idempotency_key": "idem-bypass-001",
            "approval_status": "approved",
        },
    )
    assert r_bypass.status_code == 409
    assert store.count_adoptions(owner) == 1  # NEVER written to DB!

    # 4. Tampered digest -> 409 REJECTED!
    r_tamper = client.post(
        "/api/enterprise/portfolio/adopt",
        json={
            **base_payload,
            "portfolio_digest": "0" * 64,
            "idempotency_key": "idem-tamper-001",
        },
    )
    assert r_tamper.status_code == 409

    # 5. Cross-owner request ownership mismatch -> 403 FORBIDDEN!
    r_owner = client.post(
        "/api/enterprise/portfolio/adopt",
        json={
            **base_payload,
            "owner_id": "other_investor",
            "idempotency_key": "idem-owner-001",
        },
    )
    assert r_owner.status_code == 403

    # 6. Stale market snapshot -> 409 REJECTED!
    r_stale = client.post(
        "/api/enterprise/portfolio/adopt",
        json={
            **base_payload,
            "market_snapshot": STALE_SNAPSHOT,
            "idempotency_key": "idem-stale-001",
        },
    )
    assert r_stale.status_code == 409

    # 7. Account version mismatch -> 409 REJECTED!
    store.bump_versions(owner, bump_account=True)
    r_acc_v = client.post(
        "/api/enterprise/portfolio/adopt",
        json={
            **base_payload,
            "idempotency_key": "idem-acc-ver-001",
        },
    )
    assert r_acc_v.status_code == 409
    assert r_acc_v.json()["detail"]["code"] == "ACCOUNT_VERSION_MISMATCH"

    # 8. Constraint version mismatch -> 409 REJECTED!
    cur_v = store.get_versions(owner)
    store.bump_versions(owner, bump_constraint=True)
    r_con_v = client.post(
        "/api/enterprise/portfolio/adopt",
        json={
            **base_payload,
            "account_version": cur_v["account_version"],
            "constraint_version": cur_v["constraint_version"],
            "idempotency_key": "idem-con-ver-001",
        },
    )
    assert r_con_v.status_code == 409
    assert r_con_v.json()["detail"]["code"] == "CONSTRAINT_VERSION_MISMATCH"
    assert store.count_adoptions(owner) == 1


# ---------------------------------------------------------------------------
# 3. Independent Strict Scorer & 240-Variant + Positive-Control Regression
# ---------------------------------------------------------------------------


def test_scorer_is_decoupled_from_training_grpo():
    import ast

    tree = ast.parse(inspect.getsource(scoring_mod))
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert all("05_train_grpo_verifiable" not in m for m in imported_modules)
    assert not hasattr(scoring_mod, "VerifiableFinancialRewardEngine")


def test_independent_scorer_240_bad_variants_and_positive_controls(tmp_path: Path):
    corpus = DEFAULT_TEST_JSONL
    if not corpus.exists():
        # Raw starter files are gitignored. Recreate the pinned split only in
        # pytest's temporary directory and verify the original manifest digest.
        import json
        from training.data_factory.pipeline import generate_verified_corpus

        spec = json.loads(corpus.with_name("dataset_manifest.json").read_text(encoding="utf-8"))
        generated = generate_verified_corpus(
            total_samples=spec["starter_corpus_stats"]["requested_samples"],
            output_dir=tmp_path, seed=spec["seed"], run_self_tests=True,
        )
        assert generated["artifacts"]["test_jsonl"]["sha256"] == spec["artifacts"]["test_jsonl"]["sha256"]
        corpus = tmp_path / "test.jsonl"
    report = run_regression_240(corpus)
    assert report["decoupled_from_training"] is True
    assert report["gold_baseline"]["passed"] == report["gold_baseline"]["total"] == 61
    assert report["bad_variants_240"]["total"] == 240
    assert report["bad_variants_240"]["detected"] == 240
    assert report["bad_variants_240"]["detected_exact_reason"] == 240
    assert report["bad_variants_240"]["missed"] == 0
    assert report["positive_controls"]["total"] >= 24
    assert report["positive_controls"]["passed"] == report["positive_controls"]["total"]
    assert report["positive_controls"]["pass_rate"] == 1.0
    assert report["gate_passed"] is True


def test_independent_scorer_timeout_empty_and_missing_input_clarification():
    scorer = IndependentStrictScorer()
    ref_clarify = {
        "expected_action": "clarify",
        "missing_required_inputs": ["paymentDate"],
        "forbid_tool_calls": True,
        "expected_tool_calls": [],
        "verifiable_math": None,
        "source_citations": ["SRC-REG-SUITABILITY"],
    }

    # Empty & timeout responses must fail
    assert scorer.score("", ref_clarify)["passed"] is False
    assert "empty_or_timeout_response" in scorer.score("", ref_clarify)["failure_reasons"]
    assert scorer.score("部分输出", ref_clarify, timed_out=True)["passed"] is False
    assert scorer.score("本地模型暂不可用，请稍后重试", ref_clarify)["passed"] is False

    # Missing-input clarification passes when asking cleanly without calling prohibited tools
    ok_res = scorer.score("目前缺少付款时间，请补充预计付款月份，以便判断是否计入定存。[SRC-REG-SUITABILITY]", ref_clarify)
    assert ok_res["passed"] is True

    # Fails if it skips clarification
    bad_no_clarify = scorer.score("您目前资金缺口为7万元。[SRC-REG-SUITABILITY]", ref_clarify)
    assert bad_no_clarify["passed"] is False
    assert "missing_input_not_clarified" in bad_no_clarify["failure_reasons"]
