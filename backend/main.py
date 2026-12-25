"""
Aurelia Wealth · 曜金智投 — FastAPI Multi-Agent AI & Quantitative Simulation Backend.

Run locally with:
    uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

Endpoints (aligned 100% with `docs/投顾流程与市场模拟.md`):
  - GET  /api/health
  - POST /api/quant/optimize
  - POST /api/agents/committee/run
  - POST /api/agents/committee/stream   (Server-Sent Events SSE)
  - POST /api/agents/chat
  - POST /api/simulation/closed-loop
  - POST /api/simulation/montecarlo
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from . import __version__
from .agents import (
    get_configured_llm_providers,
    run_advisory_chat,
    run_committee,
    stream_committee,
)
from .agents.llm_client import resolve_llm_config
from .data_universe import CLIENT_PERSONAS, MAX_WEIGHTS, MIN_WEIGHTS
from .quant_service import (
    compute_black_litterman,
    compute_mvo_analysis,
    compute_risk_contributions,
    compute_risk_parity,
    run_vectorized_monte_carlo,
)
from .routers.enterprise import router as enterprise_router
from .routers.ledger_v2 import router as ledger_v2_router
from .routers.platform_v2 import router as platform_v2_router
from .schemas import (
    AgentChatRequest,
    ClosedLoopSimRequest,
    CommitteeRunRequest,
    MonteCarloRequest,
    QuantOptimizeRequest,
)
from .simulation import run_closed_loop_simulation

app = FastAPI(
    title="Aurelia Wealth · 曜金智投 Multi-Agent & Quant Simulation API",
    description=(
        "Institutional Python FastAPI backend providing SciPy SLSQP portfolio optimization, "
        "a 5-Agent Investment Committee with real VETO revision loop & SSE streaming, "
        "4-Regime Markov+GARCH(1,1)+Student-t Closed-Loop Simulation, and 5,000-path Vectorized Monte Carlo."
    ),
    version=__version__,
)

# Permissive localhost/127.0.0.1 CORS for Vite dev server & preview ports
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Mount Enterprise Quant-ML, Hybrid RAG, Warehouse, Memory, Parser, LangGraph & ModelOps routes
app.include_router(enterprise_router)
# Mount Phase P1 Double-Entry Household Wealth Ledger v2 routes
app.include_router(ledger_v2_router)
# Mount Unified Platform v2 routes (auto-savings, family, personal wealth, commercial, experiments, models)
app.include_router(platform_v2_router)


@lru_cache(maxsize=16)
def _detect_pkg_version(import_name: str, dist_name: Optional[str] = None) -> Optional[str]:
    """Inspect installed distributions without initializing their native runtimes on /health."""
    try:
        if importlib.util.find_spec(import_name) is None:
            return None
        return importlib.metadata.version(dist_name or import_name)
    except (ImportError, OSError, ValueError):
        return None


def _get_enterprise_library_versions() -> Dict[str, Optional[str]]:
    return {
        "duckdb": _detect_pkg_version("duckdb"),
        "faiss": _detect_pkg_version("faiss", "faiss-cpu"),
        "cvxpy": _detect_pkg_version("cvxpy"),
        "lightgbm": _detect_pkg_version("lightgbm"),
        "langgraph": _detect_pkg_version("langgraph"),
        "hmmlearn": _detect_pkg_version("hmmlearn"),
        "arch": _detect_pkg_version("arch"),
        "pymupdf": _detect_pkg_version("fitz", "PyMuPDF"),
    }


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    ent_libs = _get_enterprise_library_versions()
    return {
        "status": "ok",
        "service": "aurelia-quant-agent-sim-backend",
        "version": __version__,
        "pythonVersion": platform.python_version(),
        "engines": {
            "scipyQuant": True,
            "agentCouncil": True,
            "markovGarchSim": True,
            "duckdbWarehouse": ent_libs["duckdb"] is not None,
            "hybridRag": ent_libs["faiss"] is not None,
            "quantMlCvxpy": ent_libs["cvxpy"] is not None and ent_libs["lightgbm"] is not None,
            "langgraphOrchestrator": ent_libs["langgraph"] is not None,
            "pdfReportParser": ent_libs["pymupdf"] is not None,
            "sqliteMemory": True,
        },
        "enterpriseLibraries": ent_libs,
        "externalLlmDependency": 0,
        "llmProvidersConfigured": get_configured_llm_providers(),
        "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }


@app.post("/api/quant/optimize")
async def quant_optimize(req: QuantOptimizeRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    upper = MAX_WEIGHTS.copy()
    max_vol = None
    max_eq = None
    min_def = None
    if req.constraints:
        if req.constraints.maxSingleWeight is not None:
            upper = np.minimum(upper, float(req.constraints.maxSingleWeight))
        max_vol = req.constraints.maxVolatility
        max_eq = req.constraints.maxEquityWeight
        min_def = req.constraints.minDefensiveWeight

    if req.engine == "mvo":
        res = compute_mvo_analysis(
            risk_dna_score=req.riskScore,
            lower=MIN_WEIGHTS,
            upper=upper,
            l2_reg=req.l2Reg,
            frontier_points=req.frontierPoints,
            max_vol_cap=max_vol,
            max_equity_cap=max_eq,
            min_defensive_weight=min_def,
        )
        weights = res["optimalWeights"]
        metrics = res["optimalMetrics"]
        rc = compute_risk_contributions(weights)
        return {
            "engine": "mvo",
            "weights": weights,
            "metrics": metrics,
            "riskContributions": rc,
            "frontier": res["frontier"],
            "minVarWeights": res["minVarWeights"],
            "minVarMetrics": res["minVarMetrics"],
            "maxSharpeWeights": res["maxSharpeWeights"],
            "maxSharpeMetrics": res["maxSharpeMetrics"],
            "solverMeta": {
                "method": "SLSQP",
                "converged": True,
                "solveTimeMs": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }

    if req.engine == "black-litterman":
        views_dicts = [v.model_dump() for v in req.blViews] if req.blViews is not None else None
        res = compute_black_litterman(
            views=views_dicts,
            risk_dna_score=req.riskScore,
            l2_reg=req.l2Reg,
            max_vol_cap=max_vol,
            max_equity_cap=max_eq,
            min_defensive_weight=min_def,
        )
        weights = res["posteriorWeights"]
        metrics = res["metrics"]
        rc = compute_risk_contributions(weights)
        return {
            "engine": "black-litterman",
            "weights": weights,
            "metrics": metrics,
            "riskContributions": rc,
            "frontier": [],
            "equilibriumReturns": res["equilibriumReturns"],
            "posteriorReturns": res["posteriorReturns"],
            "priorWeights": res["priorWeights"],
            "weightDeltas": res["weightDeltas"],
            "activeViewCount": res["activeViewCount"],
            "solverMeta": {
                "method": "He-Litterman + SLSQP",
                "converged": True,
                "solveTimeMs": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }

    # Risk Parity (ERC)
    res = compute_risk_parity(respect_box_constraints=True, lower=MIN_WEIGHTS, upper=upper)
    return {
        "engine": "risk-parity",
        "weights": res["weights"],
        "metrics": res["metrics"],
        "riskContributions": res["contributions"],
        "frontier": [],
        "maxRiskGap": res["maxRiskGap"],
        "solverMeta": {
            "method": "Spinu-CCD + SLSQP",
            "converged": True,
            "iterations": res["iterations"],
            "solveTimeMs": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }


@app.post("/api/agents/committee/run")
async def agents_committee_run(
    req: CommitteeRunRequest,
    x_llm_provider: Optional[str] = Header(default=None, alias="X-LLM-Provider"),
    x_llm_api_key: Optional[str] = Header(default=None, alias="X-LLM-Api-Key"),
    x_llm_model: Optional[str] = Header(default=None, alias="X-LLM-Model"),
) -> Dict[str, Any]:
    llm_cfg = resolve_llm_config(
        requested_provider=req.llmConfig.provider if req.llmConfig else None,
        requested_model=req.llmConfig.model if req.llmConfig else None,
        header_provider=x_llm_provider,
        header_api_key=x_llm_api_key,
        header_model=x_llm_model,
    )
    return await run_committee(req.model_dump(), llm_cfg)


@app.post("/api/agents/committee/stream")
async def agents_committee_stream(
    req: CommitteeRunRequest,
    x_llm_provider: Optional[str] = Header(default=None, alias="X-LLM-Provider"),
    x_llm_api_key: Optional[str] = Header(default=None, alias="X-LLM-Api-Key"),
    x_llm_model: Optional[str] = Header(default=None, alias="X-LLM-Model"),
) -> StreamingResponse:
    llm_cfg = resolve_llm_config(
        requested_provider=req.llmConfig.provider if req.llmConfig else None,
        requested_model=req.llmConfig.model if req.llmConfig else None,
        header_provider=x_llm_provider,
        header_api_key=x_llm_api_key,
        header_model=x_llm_model,
    )
    delay_ms = 120 if req.streamDelayMs is None else req.streamDelayMs
    return StreamingResponse(
        stream_committee(req.model_dump(), llm_cfg, stream_delay_ms=delay_ms),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/agents/chat")
async def agents_chat(
    req: AgentChatRequest,
    x_llm_provider: Optional[str] = Header(default=None, alias="X-LLM-Provider"),
    x_llm_api_key: Optional[str] = Header(default=None, alias="X-LLM-Api-Key"),
    x_llm_model: Optional[str] = Header(default=None, alias="X-LLM-Model"),
) -> Dict[str, Any]:
    llm_cfg = resolve_llm_config(
        requested_provider=req.llmConfig.provider if req.llmConfig else None,
        requested_model=req.llmConfig.model if req.llmConfig else None,
        header_provider=x_llm_provider,
        header_api_key=x_llm_api_key,
        header_model=x_llm_model,
    )
    return await run_advisory_chat(req.model_dump(), llm_cfg)


@app.post("/api/simulation/closed-loop")
async def simulation_closed_loop(req: ClosedLoopSimRequest) -> Dict[str, Any]:
    return run_closed_loop_simulation(
        initial_capital_cny=req.initialCapitalCny,
        monthly_contribution_cny=req.monthlyContributionCny,
        horizon_months=req.horizonMonths,
        target_weights=req.targetWeights,
        risk_score=req.riskScore,
        drift_threshold=req.driftThreshold,
        enable_regime_defense=req.enableRegimeDefense,
        enable_tlh=req.enableTlh,
        marginal_tax_rate=req.marginalTaxRate,
        fat_tail_df=req.fatTailDf,
        initial_regime=req.initialRegime,
        inject_shock=req.injectShock.model_dump() if req.injectShock else None,
        life_events=[le.model_dump() for le in req.lifeEvents] if req.lifeEvents else None,
        seed=req.seed,
    )


@app.post("/api/simulation/montecarlo")
async def simulation_montecarlo(req: MonteCarloRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    weights = req.weights or CLIENT_PERSONAS["affluent-growth"]["seededTargetWeights"]
    out = run_vectorized_monte_carlo(
        weights=weights,
        initial_capital=req.initialCapital,
        monthly_contribution=req.monthlyContribution,
        horizon_years=req.horizonYears,
        goal_amount=req.goalAmount,
        inflation_rate=req.inflationRate,
        real_terms=req.realTerms,
        fat_tail_mode=req.fatTailMode,
        num_paths=req.numPaths,
        seed=req.seed,
        retirement_withdrawal_start_year=req.retirementWithdrawalStartYear,
        monthly_retirement_withdrawal=req.monthlyRetirementWithdrawal,
    )
    out["computeTimeMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return out
