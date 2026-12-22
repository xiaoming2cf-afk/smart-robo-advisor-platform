"""
Comprehensive Verification Suite for Aurelia Wealth Quantitative ML & LangGraph Suite:
  1. Bayesian Risk Estimator + LightGBM Behavioral Panic/FOMO Profiler + Fiduciary Min-Cap
  2. 4-State Gaussian HMM + Strictly Causal Hamilton Markov-Switching Regime Detector
  3. Purged Time-Series CV (Zero-Leakage) Elastic Net + LightGBM Return Predictor (RankIC / ICIR)
  4. GARCH(1,1) + HAR-RV Volatility & Engle DCC-GARCH(1,1) + Ledoit-Wolf PSD Covariance
  5. CVXPY Exact Rockafellar-Uryasev Hard-CVaR + Black-Litterman + HRP + Regime Meta-Allocator
  6. Point-in-Time 156-Week Out-of-Sample Walk-Forward Backtester + Deflated Sharpe Ratio (DSR)
  7. LangGraph Cyclic StateGraph Orchestrator (Parallel RAG||Warehouse + VETO Loop + Qwen3.5-4B Local Adapter)
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from backend.data_universe import ASSET_IDS, COVARIANCE_MATRIX, EQUITY_INDICES, MAX_WEIGHTS, MIN_WEIGHTS
from backend.quant_ml.risk_profile_ml import (
    assess_investor_risk_ml,
    compute_bayesian_risk_posterior,
    predict_behavioral_propensity,
)
from backend.quant_ml.regime_hmm import (
    detect_market_regime_hmm,
    fit_hmm_regime_model,
)
from backend.quant_ml.return_forecast import (
    PurgedTimeSeriesCV,
    forecast_asset_returns_ml,
)
from backend.quant_ml.vol_corr_models import (
    estimate_vol_and_dcc_covariance,
)
from backend.quant_ml.portfolio_cvxpy_hrp import (
    solve_bl_cvxpy_cvar,
    solve_hrp_allocation,
    solve_regime_meta_allocation,
)
from backend.quant_ml.walkforward_backtest import (
    compute_deflated_sharpe_ratio,
    run_walkforward_backtest,
)
from backend.langgraph_engine.graph import (
    QwenLocalAdapter,
    build_advisory_state_graph,
    run_advisory_graph,
    verify_explanation_grounding,
)


# ---------------------------------------------------------------------------
# 1. Bayesian Risk Model + LightGBM Behavioral Profiler
# ---------------------------------------------------------------------------

def test_bayesian_risk_posterior_and_uncertainty_shrinkage():
    base_profile = {
        "age": 34,
        "investable_assets_cny": 2_480_000.0,
        "annual_income_cny": 820_000.0,
        "liabilities_cny": 450_000.0,
        "liquid_reserve_months": 12.0,
        "investment_horizon_years": 15.0,
        "income_stability": 0.85,
    }
    no_ev = compute_bayesian_risk_posterior(base_profile)
    with_ev = compute_bayesian_risk_posterior(
        {
            **base_profile,
            "drawdown_tolerance_pct": 0.22,
            "loss_aversion_score": 2.4,
            "volatility_comfort_score": 70.0,
            "experience_years": 8.0,
            "past_drawdown_reactions": [
                {"drawdown_pct": 0.18, "action": "hold"},
                {"drawdown_pct": 0.24, "action": "buy_more"},
            ],
        }
    )

    assert no_ev["observation_count"] == 0
    assert with_ev["observation_count"] == 6
    # Adding behavioral evidence strictly shrinks posterior uncertainty
    assert with_ev["posterior_std"] < no_ev["posterior_std"]
    assert with_ev["uncertainty_shrinkage_pct"] > 35.0
    ci_low, ci_high = with_ev["credible_interval_90"]
    assert 1.0 <= ci_low < with_ev["posterior_mean"] < ci_high <= 100.0


def test_lightgbm_behavioral_profiler_and_fiduciary_min_cap():
    calm_profile = {
        "age": 32,
        "investable_assets_cny": 3_000_000.0,
        "liabilities_cny": 200_000.0,
        "liquid_reserve_months": 18.0,
        "investment_horizon_years": 18.0,
        "experience_years": 10.0,
        "loss_aversion_score": 2.0,
        "drawdown_tolerance_pct": 0.28,
        "past_drawdown_reactions": [{"drawdown_pct": 0.20, "action": "buy_more"}],
        "past_chase_ratio": 0.10,
        "income_stability": 0.90,
    }
    panic_profile = {
        "age": 48,
        "investable_assets_cny": 600_000.0,
        "liabilities_cny": 500_000.0,
        "liquid_reserve_months": 2.0,
        "investment_horizon_years": 2.0,
        "experience_years": 1.0,
        "loss_aversion_score": 4.6,
        "drawdown_tolerance_pct": 0.08,
        "past_drawdown_reactions": [
            {"drawdown_pct": 0.12, "action": "panic_sell"},
            {"drawdown_pct": 0.10, "action": "panic_sell"},
        ],
        "past_chase_ratio": 0.80,
        "income_stability": 0.40,
    }

    calm_res = assess_investor_risk_ml(calm_profile)
    panic_res = assess_investor_risk_ml(panic_profile)

    assert "lightgbm" in calm_res["behavioral_ml"]["model_backend"].lower()
    assert calm_res["behavioral_ml"]["validation_metrics"]["panic_val_auc"] >= 0.80
    assert calm_res["behavioral_ml"]["validation_metrics"]["fomo_val_auc"] >= 0.78

    # Panic-prone investor must have strictly higher panic prob and stricter fiduciary ceiling
    assert panic_res["behavioral_ml"]["panic_sell_probability"] > calm_res["behavioral_ml"]["panic_sell_probability"] + 0.30
    assert panic_res["behavioral_ml"]["fomo_chase_probability"] > calm_res["behavioral_ml"]["fomo_chase_probability"] + 0.20
    assert len(panic_res["behavioral_ml"]["panic_feature_contributions"]) == 10

    # Hard Fiduciary Min-Cap ceiling must enforce <= every cap candidate
    fid_p = panic_res["fiduciary_compliance"]
    assert fid_p["final_risk_score"] <= min(fid_p["min_cap_candidates"].values()) + 1e-6
    assert fid_p["final_risk_score"] < calm_res["fiduciary_compliance"]["final_risk_score"]
    assert fid_p["risk_tier"] in ("C1", "C2")


# ---------------------------------------------------------------------------
# 2. Gaussian HMM + Hamilton Markov Switching Regime Detector
# ---------------------------------------------------------------------------

def test_hmm_4state_regime_detector_and_hamilton_filter():
    res = detect_market_regime_hmm(include_timeline=True)
    assert "hmmlearn" in res["model_backend"].lower()
    assert res["regimes"] == ["EXPANSION", "STAGFLATION", "CRISIS", "RECOVERY"]
    assert res["current_regime"] in res["regimes"]

    probs = res["filtered_probabilities"]
    assert abs(sum(probs.values()) - 1.0) < 1e-4
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    assert abs(res["stress_probability"] - (probs["STAGFLATION"] + probs["CRISIS"])) < 1e-4

    # Transition matrix must be 4x4 row-stochastic
    P = np.asarray(res["transition_matrix"], dtype=np.float64)
    assert P.shape == (4, 4)
    assert np.all(P >= 0.0)
    assert np.allclose(np.sum(P, axis=1), 1.0, atol=1e-4)

    # Expected regime durations > 1 week
    for reg, dur in res["expected_regime_durations_weeks"].items():
        assert dur >= 1.0

    # Economic separation: CRISIS mean eq return must be lower than EXPANSION/RECOVERY
    diag = res["state_diagnostics"]
    assert diag["CRISIS"]["mean_eq_return_ann"] < diag["EXPANSION"]["mean_eq_return_ann"]
    assert diag["CRISIS"]["mean_realized_vol_ann"] > diag["EXPANSION"]["mean_realized_vol_ann"]
    assert res["fit_metrics"]["causal_filter_verified"] is True
    assert len(res["timeline"]) >= 200


# ---------------------------------------------------------------------------
# 3. Purged Walk-Forward Elastic Net + LightGBM Return Predictor
# ---------------------------------------------------------------------------

def test_purged_cv_strict_zero_leakage_and_return_forecast():
    # Direct unit test of PurgedTimeSeriesCV gap invariant
    times = np.repeat(np.arange(180), 10)
    cv = PurgedTimeSeriesCV(n_splits=5, purge_gap=4, embargo_gap=4, min_train_periods=60)
    folds = cv.split(times)
    assert len(folds) == 5
    for f in folds:
        assert int(np.max(f.train_time_indices)) + 8 <= int(np.min(f.test_time_indices))
        assert len(np.intersect1d(f.train_row_indices, f.test_row_indices)) == 0

    res = forecast_asset_returns_ml(n_splits=5, purge_gap=4, embargo_gap=4)
    assert res["purged_cv"]["zero_leakage_verified"] is True
    assert "ElasticNet" in res["models"]["linear_backend"]
    assert "lightgbm" in res["models"]["tree_backend"].lower()

    ens_m = res["oos_metrics"]["ensemble"]
    assert ens_m["rank_ic"] > 0.05
    assert ens_m["icir_annualized"] > 0.35
    assert ens_m["n_periods"] >= 50
    assert len(res["feature_importances"]) == 10
    assert abs(sum(f["importance"] for f in res["feature_importances"]) - 1.0) < 0.02

    # All 10 ETFs forecasted with conservative BL shrinkage bounds
    assert len(res["forecasts"]) == 10
    for f in res["forecasts"]:
        assert -0.045 <= f["mlAlphaAnnual"] <= 0.045
        assert 0.01 <= f["shrunkExpectedReturn"] <= 0.20
    assert len(res["bl_views"]) >= 1


# ---------------------------------------------------------------------------
# 4. GARCH(1,1) + HAR-RV Volatility & DCC-GARCH Dynamic Correlation
# ---------------------------------------------------------------------------

def test_garch_har_rv_and_dcc_garch_psd_covariance():
    res = estimate_vol_and_dcc_covariance()
    assert "arch" in res["model_backends"]["garch"].lower()
    assert len(res["asset_volatilities"]) == 10
    assert len(res["har_rv_models"]) == 10

    for item in res["asset_volatilities"]:
        assert 0.0 < item["persistence"] < 1.0
        assert item["blended_vol_ann"] > 0.002

    # DCC parameters stationary & positive
    dcc = res["dcc_parameters"]
    assert 0.0 < dcc["a"] < 0.30
    assert 0.50 < dcc["b"] < 0.99
    assert dcc["a"] + dcc["b"] < 0.995
    assert 0.0 <= dcc["ledoit_wolf_resid_shrinkage"] <= 1.0

    # Strict Positive Definite Covariance verified via Cholesky & eigenvalues
    cov = np.asarray(res["dynamic_covariance_matrix"], dtype=np.float64)
    corr = np.asarray(res["dynamic_correlation_matrix"], dtype=np.float64)
    assert cov.shape == (10, 10)
    assert corr.shape == (10, 10)
    assert np.allclose(cov, cov.T, atol=1e-6)
    assert np.allclose(np.diag(corr), 1.0, atol=1e-4)
    eigvals = np.linalg.eigvalsh(cov)
    assert float(np.min(eigvals)) > 0.0
    chol = np.linalg.cholesky(cov)
    assert chol.shape == (10, 10)
    assert res["psd_diagnostics"]["is_positive_definite"] is True
    assert len(res["dynamic_correlation_series"]) >= 50


# ---------------------------------------------------------------------------
# 5. CVXPY Hard-CVaR + Black-Litterman + HRP + Regime Meta-Allocator
# ---------------------------------------------------------------------------

def test_cvxpy_hard_cvar_100pct_satisfaction_across_risk_tiers():
    # Test C2 Conservative, C3 Balanced, C4 Growth tiers — 100% hard constraint satisfaction!
    for score, eq_cap, cvar_cap in [(35.0, 0.42, 0.115), (58.0, 0.62, 0.165), (72.0, 0.78, 0.225)]:
        res = solve_bl_cvxpy_cvar(
            risk_dna_score=score,
            max_equity_cap=eq_cap,
            max_cvar_95=cvar_cap,
            turnover_penalty_bps=15.0,
        )
        assert "cvxpy" in res["solver"].lower()
        assert res["hard_constraints_satisfied"] is True
        assert res["hard_constraint_satisfaction_rate"] == 1.0

        w = np.array([res["weights"][aid] for aid in ASSET_IDS], dtype=np.float64)
        assert abs(float(np.sum(w)) - 1.0) < 1e-4
        assert np.all(w >= MIN_WEIGHTS - 1e-4)
        assert np.all(w <= MAX_WEIGHTS + 1e-4)
        assert float(np.sum(w[list(EQUITY_INDICES)])) <= eq_cap + 1e-3
        assert res["metrics"]["scenarioCvar95"] <= cvar_cap + 1e-3


def test_hrp_exact_clustering_and_regime_meta_allocator():
    hrp = solve_hrp_allocation(cov=COVARIANCE_MATRIX)
    assert len(hrp["cluster_order"]) == 10
    assert set(hrp["cluster_order_ids"]) == set(ASSET_IDS)
    assert len(hrp["dendrogram_merges"]) == 9
    w_hrp = np.array([hrp["weights"][aid] for aid in ASSET_IDS], dtype=np.float64)
    assert abs(float(np.sum(w_hrp)) - 1.0) < 1e-5
    assert np.all(w_hrp > 0.0)

    # Regime Meta-Allocator increases HRP share as stress probability rises
    low_stress = solve_regime_meta_allocation(risk_dna_score=64.0, regime_stress_prob=0.10, max_cvar_95=0.19)
    high_stress = solve_regime_meta_allocation(risk_dna_score=64.0, regime_stress_prob=0.85, max_cvar_95=0.19)

    assert low_stress["hard_constraints_satisfied"] is True
    assert high_stress["hard_constraints_satisfied"] is True
    assert high_stress["blend_weights"]["hrp"] > low_stress["blend_weights"]["hrp"] + 0.35
    # Higher stress tilts more defensive (lower or equal volatility & equity)
    assert high_stress["metrics"]["volatility"] <= low_stress["metrics"]["volatility"] + 0.01


# ---------------------------------------------------------------------------
# 6. Strict Point-in-Time 156-Week Out-of-Sample Walk-Forward Backtest + DSR
# ---------------------------------------------------------------------------

def test_walkforward_backtest_156w_and_deflated_sharpe():
    bt = run_walkforward_backtest(risk_dna_score=64.0, oos_weeks=156, rebalance_freq_weeks=4)
    cfg = bt["config"]
    assert cfg["oos_weeks"] == 156
    assert cfg["anti_lookahead_verified"] is True
    assert cfg["hard_cvar_compliance_rate"] == 1.0
    assert len(bt["dates"]) == 156
    assert len(bt["strategies"]) == 4

    strat_ids = {s["strategy_id"] for s in bt["strategies"]}
    assert strat_ids == {"regime_meta", "bl_cvxpy", "hrp", "benchmark_6040"}

    for s in bt["strategies"]:
        sid = s["strategy_id"]
        assert len(bt["equity_curves"][sid]) == 156
        assert len(bt["underwater_drawdowns"][sid]) == 156
        assert len(bt["rolling_sharpe_26w"][sid]) == 156
        assert 0.0 <= s["deflated_sharpe_ratio"] <= 1.0
        assert s["annualized_volatility"] > 0.01
        assert s["max_drawdown"] <= 0.0
        assert s["total_tx_cost_bps"] > 0.0

    # Unit sanity on DSR monotonicity (higher Sharpe -> higher DSR)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.015, 156)
    dsr_low = compute_deflated_sharpe_ratio(noise + 0.0005, n_trials=4)["dsr"]
    dsr_high = compute_deflated_sharpe_ratio(noise + 0.0040, n_trials=4)["dsr"]
    assert dsr_high > dsr_low


# ---------------------------------------------------------------------------
# 7. LangGraph Cyclic StateGraph Orchestrator + Qwen3.5-4B Local Adapter
# ---------------------------------------------------------------------------

def test_qwen_local_adapter_blocks_external_cloud_urls():
    with pytest.raises(ValueError, match="forbids external endpoints"):
        QwenLocalAdapter(base_url="https://api.openai.com/v1")
    adapter = QwenLocalAdapter(base_url="http://127.0.0.1:8080/v1", mode="deterministic")
    assert adapter.model_name == "Qwen/Qwen3.5-4B"


def test_langgraph_stategraph_standard_and_cyclic_veto_loop():
    compiled, runtime_name = build_advisory_state_graph()
    assert "langgraph.stategraph" in runtime_name.lower()
    assert compiled is not None

    # A. Standard end-to-end run (parallel RAG + Warehouse + Quant + Hard Risk Audit + Grounded Explanation)
    res_std = run_advisory_graph(
        persona_id="affluent-growth",
        simulate_initial_veto=False,
        persist_memory=False,
        qwen_mode="deterministic",
    )
    assert res_std["external_llm_dependency"] == 0
    assert res_std["risk_audit"]["all_hard_checks_passed"] is True
    assert res_std["risk_audit"]["hard_constraint_satisfaction_rate"] == 1.0
    assert res_std["allocation"]["hard_constraints_satisfied"] is True

    nodes_visited = [step["node"] for step in res_std["execution_trace"]]
    for required_node in (
        "InvestorProfileNode",
        "KnowledgeRAGNode",
        "MarketWarehouseNode",
        "ForecastEngineNode",
        "AllocationEngineNode",
        "RiskControlNode",
        "DecisionExplanationNode",
        "FeedbackMemoryNode",
    ):
        assert required_node in nodes_visited

    # Zero-hallucination & 100% [SRC-xxxx] citation traceability verification
    grounding = res_std["decision_explanation"]["grounding_audit"]
    assert grounding["fabricated_figures_count"] == 0
    assert grounding["invalid_citations"] == []
    assert grounding["citation_traceability_rate"] == 1.0
    assert grounding["zero_hallucination_passed"] is True
    assert len(grounding["citations_found"]) >= 3

    # B. Cyclic VETO -> AllocationEngineNode -> RiskControlNode -> APPROVED remediation run
    res_veto = run_advisory_graph(
        persona_id="retirement-preservation",
        simulate_initial_veto=True,
        max_revisions=2,
        persist_memory=False,
        qwen_mode="deterministic",
    )
    assert res_veto["veto_triggered"] is True
    assert res_veto["revision_rounds_executed"] >= 2
    assert len(res_veto["veto_history"]) >= 1
    assert res_veto["veto_history"][0]["decision"] == "VETO"
    # After cyclic remediation, final portfolio MUST satisfy 100% of hard fiduciary constraints!
    assert res_veto["risk_audit"]["all_hard_checks_passed"] is True
    assert res_veto["risk_audit"]["hard_constraint_satisfaction_rate"] == 1.0
    assert res_veto["decision_explanation"]["grounding_audit"]["zero_hallucination_passed"] is True
    assert res_veto["decision_explanation"]["external_llm_dependency"] == 0
