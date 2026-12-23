"""
Aurelia Wealth · 曜金智投 — Pydantic v2 API Request & Response Contracts.
Strictly aligned with `docs/投顾流程与市场模拟.md` Section 4.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class BLAssetLeg(BaseModel):
    assetId: str
    weight: float = Field(default=1.0, ge=0.0, le=1.0)


class BLViewInput(BaseModel):
    id: str = "custom-view"
    nameCn: Optional[str] = None
    enabled: bool = True
    type: Literal["absolute", "relative"] = "absolute"
    longAssets: List[BLAssetLeg] = Field(default_factory=list)
    shortAssets: Optional[List[BLAssetLeg]] = None
    expectedDelta: float = Field(default=0.02, ge=-0.20, le=0.20)
    confidence: float = Field(default=0.65, ge=0.05, le=0.98)


class OptimizeConstraints(BaseModel):
    maxSingleWeight: Optional[float] = Field(default=None, ge=0.10, le=1.0)
    maxVolatility: Optional[float] = Field(default=None, ge=0.02, le=0.50)
    maxEquityWeight: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    minDefensiveWeight: Optional[float] = Field(default=None, ge=0.0, le=0.95)


class QuantOptimizeRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    engine: Literal["mvo", "black-litterman", "risk-parity"] = "mvo"
    riskScore: float = Field(default=64.0, ge=1.0, le=100.0)
    l2Reg: float = Field(default=0.008, ge=0.0, le=0.20)
    frontierPoints: int = Field(default=38, ge=15, le=60)
    blViews: Optional[List[BLViewInput]] = None
    constraints: Optional[OptimizeConstraints] = None


class TaxLotInput(BaseModel):
    lotId: str = "lot-1"
    assetId: str
    ticker: Optional[str] = None
    costBasisCny: float = Field(ge=0.0)
    currentValueCny: float = Field(ge=0.0)


class LLMConfigInput(BaseModel):
    provider: Literal["none", "openai", "gemini", "deepseek"] = "none"
    model: Optional[str] = None


class CommitteeRunRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    personaId: str = "affluent-growth"
    riskScore: float = Field(default=64.0, ge=1.0, le=100.0)
    totalCapitalCny: float = Field(default=2480000.0, ge=10000.0)
    currentWeights: Optional[Dict[str, float]] = None
    targetWeights: Optional[Dict[str, float]] = None
    macroScenario: Literal["auto", "ai_boom", "stagflation", "rate_cut", "crisis_defense"] = "auto"
    userPrompt: str = "当前美股科技超配且市场担忧滞胀反复，请投决会审议我的配置方案并提出再平衡与节税建议。"
    forceStrictRiskAudit: bool = True
    marginalTaxRate: float = Field(default=0.20, ge=0.05, le=0.45)
    taxLots: Optional[List[TaxLotInput]] = None
    llmConfig: Optional[LLMConfigInput] = None
    streamDelayMs: Optional[int] = Field(default=None, ge=0, le=1000)


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AgentChatRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    query: Optional[str] = Field(default=None, max_length=2000)
    message: Optional[str] = Field(default=None, max_length=2000)
    messages: Optional[List[ChatHistoryMessage]] = None
    history: Optional[List[ChatHistoryMessage]] = None
    personaId: str = "affluent-growth"
    riskScore: float = Field(default=64.0, ge=1.0, le=100.0)
    totalCapitalCny: float = Field(default=2480000.0, ge=10000.0)
    activeEngine: Literal["mvo", "black-litterman", "risk-parity"] = "mvo"
    currentWeights: Optional[Dict[str, float]] = None
    targetWeights: Optional[Dict[str, float]] = None
    marginalTaxRate: float = Field(default=0.20, ge=0.05, le=0.45)
    monthlyContributionCny: Optional[float] = None
    harvestedTaxTotal: Optional[float] = None
    blViews: Optional[List[Dict[str, Any]]] = None
    llmConfig: Optional[LLMConfigInput] = None
    treasuryFixture: Optional[Dict[str, Any]] = None
    treasuryFixtures: Optional[Dict[str, Dict[str, Any]]] = None
    ollamaBaseUrl: Optional[str] = None
    ollamaModel: Optional[str] = None


class ShockInjectionInput(BaseModel):
    enabled: bool = False
    stepMonth: int = Field(default=18, ge=2, le=160)
    regime: Literal["CRISIS", "STAGFLATION"] = "CRISIS"
    durationMonths: int = Field(default=6, ge=1, le=24)


class LifeEventInput(BaseModel):
    month: int = Field(ge=1, le=180)
    labelCn: str = "阶段性现金流"
    amountCny: float


class ClosedLoopSimRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    initialCapitalCny: float = Field(default=2480000.0, ge=10000.0)
    monthlyContributionCny: float = Field(default=20000.0, ge=0.0)
    horizonMonths: int = Field(default=60, ge=12, le=180)
    targetWeights: Optional[Dict[str, float]] = None
    riskScore: float = Field(default=64.0, ge=1.0, le=100.0)
    driftThreshold: float = Field(default=0.035, ge=0.01, le=0.20)
    enableRegimeDefense: bool = True
    enableTlh: bool = True
    marginalTaxRate: float = Field(default=0.20, ge=0.05, le=0.45)
    fatTailDf: int = Field(default=5, ge=3, le=30)
    initialRegime: Literal["EXPANSION", "STAGFLATION", "CRISIS", "RECOVERY"] = "EXPANSION"
    injectShock: Optional[ShockInjectionInput] = None
    lifeEvents: Optional[List[LifeEventInput]] = None
    seed: int = 202612


class MonteCarloRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    weights: Optional[Dict[str, float]] = None
    initialCapital: float = Field(default=2480000.0, ge=1000.0)
    monthlyContribution: float = Field(default=25000.0, ge=0.0)
    horizonYears: int = Field(default=12, ge=1, le=35)
    goalAmount: float = Field(default=6500000.0, ge=0.0)
    inflationRate: float = Field(default=0.025, ge=0.0, le=0.15)
    realTerms: bool = False
    fatTailMode: bool = False
    retirementWithdrawalStartYear: Optional[int] = None
    monthlyRetirementWithdrawal: float = Field(default=0.0, ge=0.0)
    numPaths: int = Field(default=5000, ge=200, le=10000)
    seed: int = 20261222
