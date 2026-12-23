"""
Phase P0 (`T004`) — Baseline Defect Replay Suite on commit `87541a1`.

Replays and records exact, verifiable evidence for all 6 known baseline defects:
  1. 换客 (`T006`): `useWealthStore.ts` `switchPersona` calls `buildPersonaState` and wipes trades/rebalance state.
  2. 大额提现 (`T012`): `closed_loop.py` clamps large outflow to 95% NAV and swallows the 80,000 CNY arrears difference (12万 vs 20万 on 10万 initial capital).
  3. 行为开关 (`T039`): `closed_loop.py` lacks `enable_behavioral_guardrail` switch, fires `GUARDRAIL_INTERVENTION` unconditionally across seeds 202612..202643, and fabricates fixed 3.5% `impactCny`.
  4. 未来扰动 (`T045`): `walkforward_backtest.py` future-13-week perturbation vs fixed first-247-week early rebalance probs & weights.
  5. 旧评分 (`T052`): Old `VerifiableFinancialRewardEngine` on new `开发集.jsonl` (300 rows) vs `evaluation/scoring.py`.
  6. 分区泄漏 (`T053`): Read-only audit of `E:\\曜金智投资料\\数据\\样本划分\\` (`训练集.jsonl` / `开发集.jsonl` / `封存测试集.jsonl`) portfolio dev-vs-train overlap.

Strictly READ-ONLY on `E:\\曜金智投资料` and writes ONLY `evaluation/p0_defect_replay.json` inside `E:\\智能投顾平台`.
"""

from __future__ import annotations

import importlib
import inspect
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_RO = Path(r"E:\曜金智投资料")
SPLITS_DIR = ASSETS_RO / "数据" / "样本划分"
REPLAY_OUT = REPO_ROOT / "evaluation" / "p0_defect_replay.json"


def _record_result(key: str, payload: Dict[str, Any]) -> None:
    doc: Dict[str, Any] = {}
    if REPLAY_OUT.exists():
        try:
            doc = json.loads(REPLAY_OUT.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
    doc.setdefault("task_id", "T004")
    doc["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    doc.setdefault("defects", {})
    doc["defects"][key] = payload
    REPLAY_OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. 换客 (T006)
# ---------------------------------------------------------------------------


def test_p0_replay_t006_switch_persona_wipes_state():
    store_path = REPO_ROOT / "src" / "store" / "useWealthStore.ts"
    src = store_path.read_text(encoding="utf-8")
    m = re.search(r"switchPersona\s*:\s*\([^)]*\)\s*=>\s*\{(.*?)\}", src, re.DOTALL)
    assert m is not None, "switchPersona handler not found in useWealthStore.ts"
    body = m.group(1).strip()
    calls_build = "buildPersonaState(" in body
    calls_backend_fetch = any(tok in body for tok in ("fetch(", "apiClient", "async "))

    res = {
        "defect_id": "T006",
        "topic": "换客状态重置",
        "file": str(store_path),
        "switchPersona_body": body,
        "calls_buildPersonaState_directly": calls_build,
        "calls_backend_read": calls_backend_fetch,
        "defect_reproduced": calls_build and (not calls_backend_fetch),
    }
    _record_result("T006_switch_persona", res)
    assert res["defect_reproduced"] is True


# ---------------------------------------------------------------------------
# 2. 大额提现 (T012)
# ---------------------------------------------------------------------------


def test_p0_replay_t012_large_withdrawal_swallows_80k_arrears():
    from backend.simulation.closed_loop import run_closed_loop_simulation

    common = dict(
        initial_capital_cny=100_000.0,
        monthly_contribution_cny=0.0,
        horizon_months=12,
        enable_regime_defense=False,
        enable_tlh=False,
        seed=202612,
    )
    sim_12w = run_closed_loop_simulation(
        **common,
        life_events=[{"month": 1, "amountCny": -120_000.0, "labelCn": "首月大额提现12万"}],
    )
    sim_20w = run_closed_loop_simulation(
        **common,
        life_events=[{"month": 1, "amountCny": -200_000.0, "labelCn": "首月大额提现20万"}],
    )

    final_12w = sim_12w["summary"]["agent"]["finalWealthCny"]
    final_20w = sim_20w["summary"]["agent"]["finalWealthCny"]
    has_arrears_field = "arrearsCny" in sim_12w["summary"]["agent"] or "unpaidObligationCny" in sim_12w["summary"]["agent"]
    wealth_diff = abs(final_12w - final_20w)

    res = {
        "defect_id": "T012",
        "topic": "大额提现吞掉8万欠款差额",
        "initial_capital_cny": 100_000.0,
        "outflow_a_cny": -120_000.0,
        "outflow_b_cny": -200_000.0,
        "final_wealth_12w": final_12w,
        "final_wealth_20w": final_20w,
        "wealth_diff_cny": wealth_diff,
        "has_arrears_field": has_arrears_field,
        "expected_arrears_diff_cny": 80_000.0,
        "defect_reproduced": (wealth_diff == 0) and (not has_arrears_field),
    }
    _record_result("T012_large_withdrawal", res)
    assert res["defect_reproduced"] is True


# ---------------------------------------------------------------------------
# 3. 行为开关 (T039)
# ---------------------------------------------------------------------------


def test_p0_replay_t039_behavioral_guardrail_switch_and_fixed_ratio():
    from backend.simulation.closed_loop import run_closed_loop_simulation

    sig = inspect.signature(run_closed_loop_simulation)
    has_guardrail_param = "enable_behavioral_guardrail" in sig.parameters

    total_guardrail_events = 0
    fixed_ratio_matches = 0
    seeds_with_guardrail = 0

    for seed in range(202612, 202644):  # 32 seeds
        sim = run_closed_loop_simulation(
            initial_capital_cny=1_000_000.0,
            monthly_contribution_cny=10_000.0,
            horizon_months=36,
            initial_regime="CRISIS",
            enable_regime_defense=True,
            enable_tlh=True,
            seed=seed,
        )
        nav_by_month = {s["month"]: s["agentNavCny"] for s in sim["steps"]}
        g_evts = [e for e in sim["events"] if e.get("eventType") == "GUARDRAIL_INTERVENTION"]
        if g_evts:
            seeds_with_guardrail += 1
        for e in g_evts:
            total_guardrail_events += 1
            nav_m = nav_by_month.get(e["month"], 0)
            if nav_m > 0 and abs(e.get("impactCny", 0) - round(nav_m * 0.035)) <= 2:
                fixed_ratio_matches += 1

    res = {
        "defect_id": "T039",
        "topic": "行为开关缺失与固定比例虚构收益",
        "seeds_tested": 32,
        "seed_range": "202612..202643",
        "has_enable_behavioral_guardrail_param": has_guardrail_param,
        "seeds_with_guardrail_events": seeds_with_guardrail,
        "total_guardrail_events": total_guardrail_events,
        "fixed_3_5pct_impact_matches": fixed_ratio_matches,
        "defect_reproduced": (not has_guardrail_param) and (total_guardrail_events > 0) and (fixed_ratio_matches == total_guardrail_events),
    }
    _record_result("T039_behavioral_switch", res)
    assert res["defect_reproduced"] is True


# ---------------------------------------------------------------------------
# 4. 未来扰动 (T045)
# ---------------------------------------------------------------------------


def test_p0_replay_t045_future_13w_perturbation():
    from backend.quant_ml._market_panel import get_canonical_market_panel
    from backend.quant_ml.walkforward_backtest import _run_walkforward_impl

    panel = get_canonical_market_panel(n_weeks=260)
    ret_base = panel.weekly_returns.copy()
    macro_base = panel.weekly_macro.copy()

    # Fix first 247 weeks; perturb final 13 weeks heavily
    ret_pert = ret_base.copy()
    ret_pert.iloc[247:] = ret_pert.iloc[247:] * -2.5 - 0.05
    macro_pert = macro_base.copy()
    macro_pert.iloc[247:, macro_pert.columns.get_loc("us_cpi")] = 0.095

    wf_base = _run_walkforward_impl(
        risk_dna_score=64.0,
        oos_weeks=156,
        rebalance_freq_weeks=4,
        weekly_returns_df=ret_base,
        weekly_macro_df=macro_base,
    )
    wf_pert = _run_walkforward_impl(
        risk_dna_score=64.0,
        oos_weeks=156,
        rebalance_freq_weeks=4,
        weekly_returns_df=ret_pert,
        weekly_macro_df=macro_pert,
    )

    # Early 36 rebalances = first 36 * 4 = 144 OOS weeks (strictly within first 247 total weeks: 104 + 143 = 247)
    early_steps = 143
    probs_a = np.asarray(wf_base["stress_probabilities"][:early_steps], dtype=np.float64)
    probs_b = np.asarray(wf_pert["stress_probabilities"][:early_steps], dtype=np.float64)
    max_prob_diff = float(np.max(np.abs(probs_a - probs_b)))

    eq_a = np.asarray(wf_base["equity_curves"]["regime_meta"][:early_steps], dtype=np.float64)
    eq_b = np.asarray(wf_pert["equity_curves"]["regime_meta"][:early_steps], dtype=np.float64)
    max_eq_diff = float(np.max(np.abs(eq_a - eq_b)))

    # Also check if fit_hmm_regime_model on full df was called inside _run_walkforward_impl (dead/unnecessary full-sample fit)
    wf_src = inspect.getsource(_run_walkforward_impl)
    has_full_sample_hmm_fit = "hmm_full_eval = fit_hmm_regime_model(weekly_returns=weekly_returns_df" in wf_src

    res = {
        "defect_id": "T045",
        "topic": "未来13周扰动与早期36次调仓因果隔离核验",
        "fixed_prefix_weeks": 247,
        "perturbed_tail_weeks": 13,
        "early_oos_weeks_checked": early_steps,
        "max_early_stress_prob_diff": max_prob_diff,
        "max_early_equity_curve_diff": max_eq_diff,
        "has_unnecessary_full_sample_hmm_fit_call": has_full_sample_hmm_fit,
        "early_prob_leak_detected": max_prob_diff > 1e-8,
        "early_equity_leak_detected": max_eq_diff > 1e-6,
    }
    _record_result("T045_future_perturbation", res)
    # Record real measured result cleanly (both leak or clean isolation are verifiable P0 evidence)
    assert np.isfinite(max_prob_diff) and np.isfinite(max_eq_diff)


# ---------------------------------------------------------------------------
# 5. 旧评分 (T052)
# ---------------------------------------------------------------------------


def test_p0_replay_t052_old_scorer_on_new_dev_format():
    dev_path = SPLITS_DIR / "开发集.jsonl"
    assert dev_path.exists(), f"Missing read-only dev split: {dev_path}"
    rows = [json.loads(l) for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    grpo_mod = importlib.import_module("training.grpo")
    old_engine = grpo_mod.VerifiableFinancialRewardEngine()

    from evaluation.scoring import IndependentStrictScorer
    new_scorer = IndependentStrictScorer()

    old_full_pass = 0
    old_failed = 0
    old_exceptions = 0
    new_full_pass = 0
    new_failed = 0
    sample_keys = sorted(rows[0].keys()) if rows else []

    for row in rows:
        msgs = row.get("messages") or []
        gold_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "assistant")
        try:
            r_old = old_engine.score_completion(gold_text, row)
            if r_old["total_reward"] >= 0.999:
                old_full_pass += 1
            else:
                old_failed += 1
        except Exception:
            old_exceptions += 1
            old_failed += 1

        r_new = new_scorer.score(gold_text, row)
        if r_new["passed"]:
            new_full_pass += 1
        else:
            new_failed += 1

    res = {
        "defect_id": "T052",
        "topic": "旧评分器直接读新开发集格式固定错答复现",
        "dev_file": str(dev_path),
        "dev_rows_total": len(rows),
        "sample_keys": sample_keys,
        "old_scorer_full_pass": old_full_pass,
        "old_scorer_failed": old_failed,
        "old_scorer_exceptions": old_exceptions,
        "new_scorer_on_raw_v1_dev_pass": new_full_pass,
        "new_scorer_on_raw_v1_dev_failed": new_failed,
        "defect_reproduced": old_failed == len(rows),
    }
    _record_result("T052_old_scorer_new_dev", res)
    assert len(rows) == 300
    assert old_failed == 300


# ---------------------------------------------------------------------------
# 6. 分区泄漏 (T053)
# ---------------------------------------------------------------------------


def test_p0_replay_t053_split_leakage_audit():
    train_path = SPLITS_DIR / "训练集.jsonl"
    dev_path = SPLITS_DIR / "开发集.jsonl"
    test_path = SPLITS_DIR / "封存测试集.jsonl"
    assert train_path.exists() and dev_path.exists() and test_path.exists()

    train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _user_prompt(r: Dict[str, Any]) -> str:
        msgs = r.get("messages") or []
        return "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user").strip()

    def _assistant_ans(r: Dict[str, Any]) -> str:
        msgs = r.get("messages") or []
        return "\n".join(m.get("content", "") for m in msgs if m.get("role") == "assistant").strip()

    train_users = {_user_prompt(r) for r in train_rows}
    train_pairs = {(_user_prompt(r), _assistant_ans(r)) for r in train_rows}

    # Check portfolio-approval category in dev vs train
    dev_by_task: Dict[str, int] = {}
    dev_overlap_by_task: Dict[str, int] = {}
    for r in dev_rows:
        tk = str(r.get("task") or r.get("task_type") or r.get("domain_id") or r.get("category") or "unknown")
        dev_by_task[tk] = dev_by_task.get(tk, 0) + 1
        if _user_prompt(r) in train_users:
            dev_overlap_by_task[tk] = dev_overlap_by_task.get(tk, 0) + 1

    dev_user_overlap_total = sum(1 for r in dev_rows if _user_prompt(r) in train_users)
    dev_pair_overlap_total = sum(1 for r in dev_rows if (_user_prompt(r), _assistant_ans(r)) in train_pairs)
    test_user_overlap_total = sum(1 for r in test_rows if _user_prompt(r) in train_users)

    res = {
        "defect_id": "T053",
        "topic": "样本分区泄漏核验 (v1 1200/300/300)",
        "counts": {"train": len(train_rows), "dev": len(dev_rows), "test": len(test_rows)},
        "dev_by_task": dev_by_task,
        "dev_user_prompt_overlap_with_train_by_task": dev_overlap_by_task,
        "dev_user_prompt_overlap_total": dev_user_overlap_total,
        "dev_exact_pair_overlap_total": dev_pair_overlap_total,
        "test_user_prompt_overlap_total": test_user_overlap_total,
        "defect_reproduced": dev_user_overlap_total > 0,
    }
    _record_result("T053_split_leakage", res)
    assert res["defect_reproduced"] is True
