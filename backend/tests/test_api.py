"""
Comprehensive Pytest + FastAPI TestClient verification suite for Aurelia Wealth backend.

Verifies:
  1. GET /api/health returns 200 with exact schema & active engine flags
  2. Universe & SPD integrity (10 ETFs exact match with frontend, Cholesky min diag ~0.475)
  3. POST /api/quant/optimize across MVO, Black-Litterman, Risk Parity (weights sum to 1, bounds respected, frontier sorted)
  4. POST /api/simulation/montecarlo 5,000-path vectorized normal & Student-t fat tails (monotonic percentiles, determinism)
  5. POST /api/simulation/closed-loop 3-track Markov+GARCH+Student-t comparator (reproducibility, shock injection, life events, alpha attribution, events logged)
  6. POST /api/agents/committee/run verifies 5-agent state machine, real tool calls, AND real VETO -> Round 2 SLSQP constrained revision -> Round 3 APPROVED!
  7. POST /api/agents/committee/stream verifies SSE wire protocol (`session_start`, `agent_thinking`, `tool_call`, `agent_step`, `consensus`, `done`)
  8. POST /api/agents/chat verifies live portfolio-grounded responses & actionable cards across intents
"""

from __future__ import annotations

import json
import math
import numpy as np
from fastapi.testclient import TestClient

from backend.data_universe import (
    ASSET_IDS,
    ASSETS,
    CLIENT_PERSONAS,
    CORRELATION_MATRIX,
    COVARIANCE_CHOLESKY,
    MAX_WEIGHTS,
    MIN_WEIGHTS,
)
from backend.main import app

client = TestClient(app)


def test_universe_spd_and_frontend_parity() -> None:
    assert len(ASSETS) == 10
    assert [a.ticker for a in ASSETS] == [
        "VOO",
        "QQQ",
        "510300",
        "3067",
        "IEFA",
        "TLT",
        "511010",
        "GLD",
        "VNQ",
        "SGOV",
    ]
    eigvals = np.linalg.eigvalsh(CORRELATION_MATRIX)
    assert float(np.min(eigvals)) > 0.08
    chol_corr = np.linalg.cholesky(CORRELATION_MATRIX)
    assert abs(float(np.min(np.diag(chol_corr))) - 0.475) < 0.002
    assert COVARIANCE_CHOLESKY.shape == (10, 10)


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "aurelia-quant-agent-sim-backend"
    for key in (
        "scipyQuant",
        "agentCouncil",
        "markovGarchSim",
        "duckdbWarehouse",
        "hybridRag",
        "quantMlCvxpy",
        "langgraphOrchestrator",
        "pdfReportParser",
        "sqliteMemory",
    ):
        assert data["engines"][key] is True
    assert set(data["llmProvidersConfigured"].keys()) == {"openai", "gemini", "deepseek"}


def test_quant_optimize_all_three_engines() -> None:
    # 1. Markowitz MVO
    r_mvo = client.post(
        "/api/quant/optimize",
        json={"engine": "mvo", "riskScore": 64, "l2Reg": 0.008, "frontierPoints": 35},
    )
    assert r_mvo.status_code == 200
    d_mvo = r_mvo.json()
    w = d_mvo["weights"]
    assert abs(sum(w.values()) - 1.0) < 1e-4
    for i, aid in enumerate(ASSET_IDS):
        assert MIN_WEIGHTS[i] - 1e-4 <= w[aid] <= MAX_WEIGHTS[i] + 1e-4
    assert len(d_mvo["frontier"]) == 35
    vols = [pt["volatility"] for pt in d_mvo["frontier"]]
    assert vols == sorted(vols)
    assert abs(d_mvo["minVarMetrics"]["volatility"] - 0.021693) < 1e-3
    assert abs(d_mvo["maxSharpeMetrics"]["sharpe"] - 0.5949) < 2e-3
    assert len(d_mvo["riskContributions"]) == 10
    assert abs(sum(x["riskContributionPct"] for x in d_mvo["riskContributions"]) - 1.0) < 1e-3

    # 2. Black-Litterman
    r_bl = client.post(
        "/api/quant/optimize",
        json={
            "engine": "black-litterman",
            "riskScore": 58,
            "blViews": [
                {
                    "id": "ai-view",
                    "enabled": True,
                    "type": "relative",
                    "longAssets": [{"assetId": "US_TECH", "weight": 1.0}],
                    "shortAssets": [{"assetId": "US_EQ", "weight": 1.0}],
                    "expectedDelta": 0.025,
                    "confidence": 0.70,
                }
            ],
        },
    )
    assert r_bl.status_code == 200
    d_bl = r_bl.json()
    assert abs(sum(d_bl["weights"].values()) - 1.0) < 1e-4
    assert d_bl["activeViewCount"] == 1
    assert d_bl["posteriorReturns"]["US_TECH"] > d_bl["equilibriumReturns"]["US_TECH"]

    # 3. Risk Parity (ERC)
    r_rp = client.post("/api/quant/optimize", json={"engine": "risk-parity", "riskScore": 45})
    assert r_rp.status_code == 200
    d_rp = r_rp.json()
    assert abs(sum(d_rp["weights"].values()) - 1.0) < 1e-4
    assert d_rp["metrics"]["diversificationRatio"] > 1.3
    assert d_rp["solverMeta"]["converged"] is True


def test_montecarlo_5000_paths_normal_and_fat_tail() -> None:
    target_w = CLIENT_PERSONAS["affluent-growth"]["seededTargetWeights"]
    payload = {
        "weights": target_w,
        "initialCapital": 2480000,
        "monthlyContribution": 25000,
        "horizonYears": 12,
        "goalAmount": 9000000,
        "inflationRate": 0.025,
        "realTerms": False,
        "fatTailMode": False,
        "numPaths": 5000,
        "seed": 20261222,
    }
    r1 = client.post("/api/simulation/montecarlo", json=payload)
    r2 = client.post("/api/simulation/montecarlo", json=payload)
    assert r1.status_code == 200
    d1 = r1.json()
    d2 = r2.json()
    # Deterministic seed reproducibility
    assert d1["medianFinalWealth"] == d2["medianFinalWealth"]
    assert d1["p10FinalWealth"] == d2["p10FinalWealth"]
    assert d1["numPaths"] == 5000
    assert len(d1["yearlyPercentiles"]) == 13
    assert len(d1["samplePaths"]) == 14
    assert len(d1["finalDistributionBins"]) == 24
    assert d1["p10FinalWealth"] < d1["medianFinalWealth"] < d1["p90FinalWealth"]
    assert 0.0 <= d1["goalAchievementProbability"] <= 100.0

    # Fat-tail Student-t mode should widen lower tail (lower P10 or lower CVaR)
    r_fat = client.post("/api/simulation/montecarlo", json={**payload, "fatTailMode": True})
    assert r_fat.status_code == 200
    d_fat = r_fat.json()
    assert d_fat["fatTailMode"] is True
    assert d_fat["p10FinalWealth"] < d1["p10FinalWealth"]


def test_closed_loop_simulation_markov_garch_and_comparator() -> None:
    payload = {
        "initialCapitalCny": 2480000,
        "monthlyContributionCny": 20000,
        "horizonMonths": 60,
        "targetWeights": CLIENT_PERSONAS["affluent-growth"]["seededTargetWeights"],
        "riskScore": 64,
        "driftThreshold": 0.035,
        "enableRegimeDefense": True,
        "enableTlh": True,
        "marginalTaxRate": 0.20,
        "fatTailDf": 5,
        "initialRegime": "EXPANSION",
        "injectShock": {
            "enabled": True,
            "stepMonth": 18,
            "regime": "CRISIS",
            "durationMonths": 6,
        },
        "lifeEvents": [
            {"month": 12, "labelCn": "年度奖金注入", "amountCny": 180000},
            {"month": 36, "labelCn": "子女教育阶段支出", "amountCny": -250000},
        ],
        "seed": 202612,
    }
    r1 = client.post("/api/simulation/closed-loop", json=payload)
    r2 = client.post("/api/simulation/closed-loop", json=payload)
    assert r1.status_code == 200
    d1 = r1.json()
    d2 = r2.json()

    # Exact deterministic reproducibility
    assert d1["summary"] == d2["summary"]
    assert d1["attribution"] == d2["attribution"]
    assert len(d1["steps"]) == 60
    assert sum(d1["regimeBreakdown"].values()) == 60
    # Shock injection forced months 18..23 (indices 17..22) into CRISIS
    for m_idx in range(17, 23):
        assert d1["steps"][m_idx]["regime"] == "CRISIS"
    assert d1["regimeBreakdown"]["CRISIS"] >= 6

    # Verify events were triggered across tracks (regime defense, life events, etc.)
    event_types = {e["eventType"] for e in d1["events"]}
    assert "LIFE_EVENT_CASHFLOW" in event_types
    assert "REGIME_DERISK" in event_types
    assert "REGIME_RERISK" in event_types

    # Verify realistic cost deduction & non-trivial summary statistics
    agent_s = d1["summary"]["agent"]
    bh_s = d1["summary"]["buyHold"]
    panic_s = d1["summary"]["panicInvestor"]
    assert agent_s["totalExecutionCostCny"] > 0
    assert agent_s["finalWealthCny"] > 0 and bh_s["finalWealthCny"] > 0 and panic_s["finalWealthCny"] > 0
    # Under a 6-month crisis shock, Agent max drawdown should be shallower than passive Buy & Hold
    assert agent_s["maxDrawdown"] > bh_s["maxDrawdown"]
    # Attribution fields present and finite
    for key in (
        "rebalanceAlphaBps",
        "tlhTaxAlphaBps",
        "regimeProtectionBps",
        "executionCostBps",
        "netAgentAlphaBps",
        "behavioralSavingsCny",
    ):
        assert isinstance(d1["attribution"][key], int)


def test_agent_committee_run_triggers_real_veto_and_revision() -> None:
    payload = {
        "personaId": "affluent-growth",
        "riskScore": 64,
        "totalCapitalCny": 2480000,
        "currentWeights": CLIENT_PERSONAS["affluent-growth"]["seededCurrentWeights"],
        "targetWeights": CLIENT_PERSONAS["affluent-growth"]["seededTargetWeights"],
        "macroScenario": "stagflation",
        "userPrompt": "当前美股科技超配且市场担忧滞胀反复，请投决会审议我的配置方案并提出再平衡与节税建议。",
        "forceStrictRiskAudit": True,
        "marginalTaxRate": 0.20,
        "llmConfig": {"provider": "none"},
    }
    resp = client.post("/api/agents/committee/run", json=payload)
    assert resp.status_code == 200
    d = resp.json()

    assert d["mode"] == "deterministic-quant"
    assert d["vetoTriggered"] is True
    assert d["revisionCount"] == 1
    assert d["regimeAssessment"]["dominantRegime"] == "STAGFLATION"
    assert abs(sum(d["regimeAssessment"]["probabilities"].values()) - 1.0) < 1e-3

    # Verify full 7-step VETO debate trace: Macro -> Quant -> Risk(VETO) -> Quant(Revision) -> Risk(APPROVED) -> Exec -> CIO
    agent_seq = [s["agentId"] for s in d["steps"]]
    assert agent_seq == [
        "macro-agent",
        "quant-agent",
        "risk-agent",
        "quant-agent",
        "risk-agent",
        "execution-agent",
        "cio-agent",
    ]
    assert d["steps"][2]["verdict"] == "VETO"
    assert len(d["steps"][2]["vetoReasonsCn"]) >= 1
    assert len(d["steps"][2]["bindingConstraints"]) >= 1
    assert d["steps"][4]["verdict"] in ("APPROVED", "APPROVED_WITH_CONDITIONS")

    # Verify every step executed real tools and has zero raw LaTeX or nested bold-backtick markup
    for step in d["steps"]:
        assert len(step["toolCalls"]) >= 1
        assert "**`" not in step["reasoningCn"]
        assert "$" not in step["reasoningCn"]

    # Verify final consensus weights, clean narrative, & ticket
    fc = d["finalConsensus"]
    assert "**`" not in fc["executiveSummaryCn"]
    assert "$" not in fc["executiveSummaryCn"]
    assert abs(sum(fc["recommendedWeights"].values()) - 1.0) < 1e-4
    # Revised volatility should be lower than initial candidate volatility
    init_vol = d["steps"][1]["toolCalls"][0]["outputs"]["volatility"]
    final_vol = fc["postMetrics"]["volatility"]
    assert final_vol <= init_vol
    assert fc["executionSummary"]["tlhTaxSavingsCny"] > 0
    assert fc["executableTicket"]["actionType"] == "APPLY_COUNCIL_ALLOCATION"


def test_agent_committee_non_veto_path_for_conservative_profile() -> None:
    payload = {
        "personaId": "retirement-preservation",
        "riskScore": 39,
        "totalCapitalCny": 4200000,
        "currentWeights": CLIENT_PERSONAS["retirement-preservation"]["seededCurrentWeights"],
        "macroScenario": "crisis_defense",
        "userPrompt": "以低波稳健养老为核心，请审议全天候风险平价配置。",
        "forceStrictRiskAudit": False,
        "llmConfig": {"provider": "none"},
    }
    resp = client.post("/api/agents/committee/run", json=payload)
    assert resp.status_code == 200
    d = resp.json()
    assert d["vetoTriggered"] is False
    assert d["revisionCount"] == 0
    assert [s["agentId"] for s in d["steps"]] == [
        "macro-agent",
        "quant-agent",
        "risk-agent",
        "execution-agent",
        "cio-agent",
    ]


def test_agent_committee_sse_streaming() -> None:
    payload = {
        "personaId": "affluent-growth",
        "riskScore": 64,
        "totalCapitalCny": 2480000,
        "macroScenario": "stagflation",
        "userPrompt": "请实时流式召开 5-Agent 投决会并展示工具调用与风控否决过程。",
        "forceStrictRiskAudit": True,
        "streamDelayMs": 0,
        "llmConfig": {"provider": "none"},
    }
    events = []
    with client.stream("POST", "/api/agents/committee/stream", json=payload) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        current_event = None
        for line in resp.iter_lines():
            if line.startswith("event: "):
                current_event = line[len("event: ") :].strip()
            elif line.startswith("data: ") and current_event:
                data = json.loads(line[len("data: ") :])
                events.append((current_event, data))
                current_event = None

    event_names = [e[0] for e in events]
    assert event_names[0] == "session_start"
    assert event_names[-1] == "done"
    assert "agent_thinking" in event_names
    assert "tool_call" in event_names
    assert "agent_step" in event_names
    assert "consensus" in event_names

    agent_steps = [data for name, data in events if name == "agent_step"]
    assert len(agent_steps) == 7
    assert any(s.get("verdict") == "VETO" for s in agent_steps)


def test_agents_chat_live_portfolio_grounding() -> None:
    for msg, expected_action in [
        ("帮我检查一下有没有可以做税务亏损收割 TLH 的持仓？", "HARVEST_TAX_LOSS"),
        ("如果 2008 金融危机或滞胀重演，我的组合会回撤多少？", "APPLY_RISK_PARITY"),
        ("我现在组合漂移严重吗？要不要再平衡调仓？", "APPLY_REBALANCE"),
        ("请对我的整体组合做一次全面诊断。", "APPLY_REBALANCE"),
    ]:
        # Test exact frontend `query` field name from src/types/agentsSim.ts
        resp = client.post(
            "/api/agents/chat",
            json={
                "query": msg,
                "personaId": "affluent-growth",
                "riskScore": 64,
                "totalCapitalCny": 2480000,
                "activeEngine": "mvo",
                "llmConfig": {"provider": "none"},
            },
        )
        assert resp.status_code == 200
        d = resp.json()
        assert d["role"] == "assistant"
        assert len(d["summaryCn"]) > 15
        assert len(d["contentCn"]) > 40
        assert len(d["metrics"]) == 4
        assert any(a["type"] == expected_action for a in d["actions"])


def test_quant_optimize_with_min_defensive_constraint() -> None:
    resp = client.post(
        "/api/quant/optimize",
        json={
            "engine": "mvo",
            "riskScore": 75,
            "constraints": {"maxSingleWeight": 0.30, "minDefensiveWeight": 0.40},
        },
    )
    assert resp.status_code == 200
    w = resp.json()["weights"]
    def_w = w["US_BOND"] + w["CN_BOND"] + w["GOLD"] + w["CASH"]
    assert def_w >= 0.395
    assert max(w.values()) <= 0.305
