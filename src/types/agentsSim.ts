/**
 * Aurelia Wealth · 曜金智投 — Multi-Agent Investment Committee & Dynamic Simulation Type Contracts
 *
 * Strictly aligned with `docs/投顾流程与市场模拟.md` and the FastAPI backend
 * (`/api/health`, `/api/quant/optimize`, `/api/agents/committee/*`, `/api/agents/chat`,
 * `/api/simulation/closed-loop`, `/api/simulation/montecarlo`).
 */

import type {
  AssetId,
  BlackLittermanView,
  CopilotActionCard,
  CopilotMetricBadge,
  FrontierPoint,
  MonteCarloParams,
  MonteCarloResult,
  PersonaId,
  PortfolioMetrics,
  RiskContributionItem,
  StrategyEngine,
  WeightMap,
} from './wealth';

export type EngineSource = 'python-backend' | 'local-quant';

export type AgentRole =
  | 'macro-agent'
  | 'quant-agent'
  | 'risk-agent'
  | 'execution-agent'
  | 'cio-agent';

export type CouncilAgentId = AgentRole;

export type AgentStance =
  | 'BULLISH'
  | 'NEUTRAL'
  | 'DEFENSIVE'
  | 'BEAR_CHALLENGE'
  | 'CONSENSUS';

export type AuditVerdict = 'APPROVED' | 'VETO' | 'APPROVED_WITH_CONDITIONS';

export type MarketRegime = 'EXPANSION' | 'STAGFLATION' | 'CRISIS' | 'RECOVERY';

export type MacroScenarioPreset =
  | 'auto'
  | 'ai_boom'
  | 'stagflation'
  | 'rate_cut'
  | 'crisis_defense';

export type LlmProvider = 'none' | 'openai' | 'gemini' | 'deepseek';

export interface ByokLlmConfig {
  provider: LlmProvider;
  apiKey?: string;
  model?: string | null;
}

export interface HealthResponse {
  status: 'ok' | 'offline';
  service: string;
  version: string;
  pythonVersion?: string;
  engines: {
    scipyQuant: boolean;
    agentCouncil: boolean;
    markovGarchSim: boolean;
  };
  llmProvidersConfigured: {
    openai: boolean;
    gemini: boolean;
    deepseek: boolean;
  };
  timestamp: string;
  engineSource: EngineSource;
}

export interface QuantOptimizeRequest {
  engine: StrategyEngine;
  riskScore: number;
  l2Reg?: number;
  frontierPoints?: number;
  blViews?: Array<{
    id: string;
    enabled: boolean;
    type: 'absolute' | 'relative';
    longAssets: Array<{ assetId: AssetId; weight: number }>;
    shortAssets?: Array<{ assetId: AssetId; weight: number }>;
    expectedDelta: number;
    confidence: number;
  }>;
  constraints?: {
    maxSingleWeight?: number;
    maxVolatility?: number | null;
    minDefensiveWeight?: number;
  };
}

export interface QuantOptimizeResponse {
  engine: StrategyEngine;
  weights: WeightMap;
  metrics: PortfolioMetrics;
  riskContributions: RiskContributionItem[];
  frontier?: FrontierPoint[];
  solverMeta: {
    method: string;
    converged: boolean;
    solveTimeMs: number;
  };
  engineSource: EngineSource;
}

export interface AgentToolCall {
  callId: string;
  toolName: string;
  inputs: Record<string, unknown>;
  outputs: Record<string, unknown>;
  durationMs: number;
  status: 'ok' | 'warning' | 'breach';
}

export interface AgentStepEvent {
  stepIndex: number;
  round: number;
  agentId: AgentRole;
  agentNameCn: string;
  agentRoleEn: string;
  timestamp: string;
  stance: AgentStance;
  headlineCn: string;
  reasoningCn: string;
  keyMetrics: CopilotMetricBadge[];
  toolCalls: AgentToolCall[];
  verdict?: AuditVerdict;
  vetoReasonsCn?: string[];
  bindingConstraints?: Record<string, number>;
  candidateWeights?: WeightMap;
}

export interface RegimeAssessment {
  dominantRegime: MarketRegime;
  probabilities: Record<MarketRegime, number>;
}

export interface CommitteeTaxLotInput {
  lotId: string;
  assetId: AssetId;
  ticker: string;
  costBasisCny: number;
  currentValueCny: number;
}

export interface CommitteeRunRequest {
  personaId: PersonaId;
  riskScore: number;
  totalCapitalCny: number;
  currentWeights: WeightMap;
  targetWeights: WeightMap;
  macroScenario: MacroScenarioPreset;
  userPrompt: string;
  forceStrictRiskAudit?: boolean;
  marginalTaxRate?: number;
  taxLots?: CommitteeTaxLotInput[];
  llmConfig?: {
    provider: LlmProvider;
    model?: string | null;
  };
}

export interface CommitteeTlhSwap {
  assetId: AssetId;
  sellTicker: string;
  buyTicker: string;
  estimatedTaxSavedCny: number;
}

export interface CommitteeConsensus {
  verdict: AuditVerdict;
  memoTitleCn: string;
  executiveSummaryCn: string;
  bullVsBearSummaryCn: string;
  recommendedEngine: StrategyEngine;
  recommendedWeights: WeightMap;
  preMetrics: PortfolioMetrics;
  postMetrics: PortfolioMetrics;
  executionSummary: {
    orderCount: number;
    totalTurnoverCny: number;
    estimatedSlippageBps: number;
    estimatedCostCny: number;
    tlhTaxSavingsCny: number;
  };
  executableTicket: {
    ticketId: string;
    actionType: 'APPLY_COUNCIL_ALLOCATION';
    labelCn: string;
    targetWeights: WeightMap;
    tlhSwaps: CommitteeTlhSwap[];
  };
}

export interface CommitteeRunResponse {
  sessionId: string;
  mode: 'deterministic-quant' | 'llm-enhanced';
  llmProvider?: string | null;
  startedAt: string;
  completedAt: string;
  totalDurationMs: number;
  vetoTriggered: boolean;
  revisionCount: number;
  regimeAssessment: RegimeAssessment;
  steps: AgentStepEvent[];
  finalConsensus: CommitteeConsensus;
  engineSource: EngineSource;
}

export type CommitteeStreamEvent =
  | {
      type: 'session_start';
      data: {
        sessionId: string;
        regimeAssessment: RegimeAssessment;
        mode: 'deterministic-quant' | 'llm-enhanced';
        engineSource: EngineSource;
      };
    }
  | {
      type: 'agent_thinking';
      data: {
        agentId: AgentRole;
        agentNameCn: string;
        round: number;
        statusCn: string;
      };
    }
  | {
      type: 'tool_call';
      data: {
        agentId: AgentRole;
        round: number;
        toolCall: AgentToolCall;
      };
    }
  | {
      type: 'agent_step';
      data: AgentStepEvent;
    }
  | {
      type: 'consensus';
      data: CommitteeConsensus;
    }
  | {
      type: 'done';
      data: {
        sessionId: string;
        totalDurationMs: number;
        vetoTriggered: boolean;
        revisionCount: number;
        engineSource: EngineSource;
      };
    };

export interface AgentChatHistoryItem {
  role: 'user' | 'assistant';
  content: string;
}

export interface AgentChatRequest {
  query: string;
  preferBusinessReview?: boolean;
  messages?: AgentChatHistoryItem[];
  personaId: PersonaId;
  riskScore: number;
  totalCapitalCny: number;
  activeEngine: StrategyEngine;
  currentWeights: WeightMap;
  targetWeights: WeightMap;
  marginalTaxRate?: number;
  blViews?: BlackLittermanView[];
  monthlyContributionCny?: number;
  harvestedTaxTotal?: number;
}

export interface AgentChatResponse {
  id: string;
  requestId?: string;
  timestamp: string;
  summaryCn: string;
  contentCn: string;
  metrics: CopilotMetricBadge[];
  methodologyNoteCn?: string;
  actions: CopilotActionCard[];
  executionMode: 'local_model' | 'validator_intercepted' | 'model_unavailable' | 'rules';
  answerSource?: 'business_rules';
  businessReview?: {
    policy: string;
    sourceTurns: number[];
    state: Record<string, unknown>;
  };
  executionBadgeCn: string;
  modelName?: string;
  modelAvailable: boolean;
  toolReceipts?: Array<Record<string, unknown>>;
  evidenceIds?: string[];
  validatorIssues?: string[];
  latencyMs?: number;
  error?: string | null;
  engineSource: EngineSource;
}

export interface ShockInjectionConfig {
  enabled: boolean;
  stepMonth: number;
  regime: 'CRISIS' | 'STAGFLATION';
  durationMonths: number;
}

export interface SimLifeEvent {
  month: number;
  labelCn: string;
  amountCny: number;
}

export interface ClosedLoopRequest {
  initialCapitalCny: number;
  monthlyContributionCny: number;
  horizonMonths: number;
  targetWeights: WeightMap;
  riskScore: number;
  driftThreshold: number;
  enableRegimeDefense: boolean;
  enableTlh: boolean;
  marginalTaxRate: number;
  fatTailDf?: number;
  initialRegime?: MarketRegime;
  injectShock?: ShockInjectionConfig;
  lifeEvents?: SimLifeEvent[];
  seed: number;
}

export interface ClosedLoopStep {
  month: number;
  dateLabel: string;
  regime: MarketRegime;
  marketVolatilityAnn: number;
  agentNavCny: number;
  buyHoldNavCny: number;
  panicNavCny: number;
  agentDrawdown: number;
  buyHoldDrawdown: number;
  panicDrawdown: number;
  agentDrift: number;
  buyHoldDrift: number;
  agentWeights: WeightMap;
  cumulativeTaxSavedCny: number;
  cumulativeCostCny: number;
}

export type SimEventType =
  | 'REGIME_DERISK'
  | 'REGIME_RERISK'
  | 'DRIFT_REBALANCE'
  | 'TLH_HARVEST'
  | 'PANIC_SELL'
  | 'FOMO_REENTRY'
  | 'GUARDRAIL_INTERVENTION'
  | 'LIFE_EVENT_CASHFLOW';

export interface SimEvent {
  id: string;
  month: number;
  dateLabel: string;
  track: 'agent' | 'panic' | 'cashflow';
  eventType: SimEventType;
  titleCn: string;
  detailCn: string;
  impactCny: number;
  tone: 'gold' | 'emerald' | 'crimson' | 'sapphire';
}

export interface SimTrackSummary {
  finalWealthCny: number;
  cagr: number;
  volatility: number;
  sharpe: number;
  maxDrawdown: number;
  totalTurnoverCny: number;
  totalTaxSavedCny: number;
  totalExecutionCostCny: number;
}

export interface AlphaAttribution {
  rebalanceAlphaBps: number;
  tlhTaxAlphaBps: number;
  regimeProtectionBps: number;
  executionCostBps: number;
  netAgentAlphaBps: number;
  behavioralSavingsCny: number;
}

export interface ClosedLoopResponse {
  simId: string;
  seed: number;
  horizonMonths: number;
  steps: ClosedLoopStep[];
  events: SimEvent[];
  summary: {
    agent: SimTrackSummary;
    buyHold: SimTrackSummary;
    panicInvestor: SimTrackSummary;
  };
  attribution: AlphaAttribution;
  regimeBreakdown: Record<MarketRegime, number>;
  engineSource: EngineSource;
}

export interface MonteCarloApiRequest {
  weights: WeightMap;
  params: MonteCarloParams;
}

export interface MonteCarloApiResponse extends MonteCarloResult {
  numPaths: number;
  computeTimeMs: number;
  engineSource: EngineSource;
}
