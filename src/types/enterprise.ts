/**
 * Aurelia Wealth · 曜金智投 — Enterprise AI, Quant ML & ModelOps TypeScript Contracts
 *
 * Strictly aligned with:
 *   - `docs/本地模型训练与部署方案.md`
 *   - Backend `/api/enterprise/*` FastAPI router (DuckDB/Parquet, BM25+FAISS Hybrid RAG,
 *     SQLite WAL Memory/DPO, PyMuPDF+OCR Financial Report Parser, Quant ML Stack,
 *     LangGraph StateGraph, and Qwen3.5-4B ModelOps + 10-KPI Evaluation Benchmark).
 */

import type { MarketRegime } from './agentsSim';
import type { AssetId, PersonaId, RiskTierCode, WeightMap } from './wealth';

export type EnterpriseSource = 'python-backend' | 'local-snapshot';

// ============================================================================
// 1. DuckDB + Parquet Financial Data Warehouse & SHA-256 Provenance
// ============================================================================

export interface WarehouseTableInfo {
  tableName: string;
  format: string;
  rowCount: number;
  partitionSpec: string;
  sha256: string;
  status: 'VERIFIED' | 'TAMPERED';
}

export interface WarehouseProvenanceRecord {
  sourceId: string;
  tableName: string;
  asOfDate: string;
  sha256: string;
  verified: boolean;
}

export interface WarehouseLatestMacro {
  usCpiYoy: number;
  fedFundsRate: number;
  us10yYield: number;
  us10y2ySpread: number;
  cn10yYield: number;
  cnPmi: number;
  vix: number;
  goldSpotUsd: number;
  sentimentIndex: number;
  macroRegime: MarketRegime;
  sourceId: string;
}

export interface WarehouseSummaryResponse {
  source: EnterpriseSource;
  engine: string;
  duckdbVersion: string;
  pyarrowVersion: string;
  asOfDate: string;
  traceabilityRate: number;
  untrackedSourceCount: number;
  totalMarketRows: number;
  totalMacroRows: number;
  tables: WarehouseTableInfo[];
  latestMacro: WarehouseLatestMacro;
  provenanceRecords: WarehouseProvenanceRecord[];
}

// ============================================================================
// 2. Hybrid Financial Knowledge Base (BM25 + FAISS/BGE-M3 + RRF)
// ============================================================================

export interface RagSearchRequest {
  query: string;
  top_k?: number;
  category?: string | null;
}

export interface RagChunkResult {
  docId: string;
  citationTag: string;
  title: string;
  category: string;
  authority: string;
  asOfDate: string;
  sha256: string;
  content: string;
  bm25Score: number;
  vectorScore: number;
  rrfScore: number;
}

export interface RagSearchResponse {
  source: EnterpriseSource;
  query: string;
  vectorBackend: string;
  activeRetriever: string;
  bgem3Loaded: boolean;
  denseEncoder?: string;
  fallbackReason?: string | null;
  docCount: number;
  latencyMs: number;
  results: RagChunkResult[];
}

export interface RagIngestRequest {
  title: string;
  category: string;
  authority: string;
  content: string;
}

export interface RagIngestResponse {
  source: EnterpriseSource;
  docId: string;
  citationTag: string;
  sha256: string;
  totalDocCount: number;
  status: 'ingested';
}

// ============================================================================
// 3. SQLite WAL Long-Term Investor Memory & Feedback-to-DPO Loop
// ============================================================================

export interface MemoryPosteriorEntry {
  id: number;
  timestamp: string;
  priorMean: number;
  posteriorMean: number;
  credibleLow: number;
  credibleHigh: number;
  triggerEventCn: string;
}

export interface AdvisoryMemoryItem {
  id: number;
  timestamp: string;
  category: string;
  summaryCn: string;
  citationTag?: string;
}

export interface InvestorMemoryResponse {
  source: EnterpriseSource;
  personaId: string;
  nameCn: string;
  riskTier: RiskTierCode;
  totalAssetsCny: number;
  totalLiabilitiesCny: number;
  netWorthCny: number;
  liquidityMonths: number;
  marginalTaxRate: number;
  riskDnaScore: number;
  feedbackCount: number;
  dpoExportCount: number;
  walModeEnabled: boolean;
  posteriorHistory: MemoryPosteriorEntry[];
  advisoryMemories: AdvisoryMemoryItem[];
}

export interface MemoryFeedbackRequest {
  persona_id: string;
  rating: number | 'positive' | 'negative' | 'correction';
  prompt: string;
  original_response: string;
  correction: string;
}

export interface MemoryFeedbackResponse {
  source: EnterpriseSource;
  feedbackId: number;
  dpoPairGenerated: boolean;
  dpoExportCount: number;
  totalFeedbackCount: number;
  dpoPreview: {
    prompt: string;
    chosen: string;
    rejected: string;
  };
  status: 'recorded' | 'offline_failed';
  errorCn?: string;
}

// ============================================================================
// 4. PyMuPDF + OCR Financial Report Parser & Accounting Identity Gate
// ============================================================================

export interface ReportSampleSummary {
  sampleId: string;
  companyCn: string;
  ticker: string;
  period: string;
  currency: string;
  descriptionCn: string;
  previewText: string;
}

export interface ReportSamplesResponse {
  source: EnterpriseSource;
  samples: ReportSampleSummary[];
}

export interface ReportAnalyzeRequest {
  sample_id?: string;
  text?: string;
}

export interface ReportMetricItem {
  key: string;
  labelCn: string;
  value: number | null;
  unit: string;
  formatted: string;
  verified: boolean;
}

export interface AccountingIdentityCheck {
  ruleId: string;
  nameCn: string;
  passed: boolean;
  expectedFormulaCn: string;
  actualDetailCn: string;
  diffPct?: number;
}

export type ReportInputSourceKind = 'uploaded_file' | 'pasted_text' | 'builtin_demo';

export interface ReportAnalyzeResponse {
  source: EnterpriseSource;
  reportTitle: string;
  extractorEngine: string;
  inputSourceKind: ReportInputSourceKind;
  ocrTriggered: boolean;
  allIdentitiesPassed: boolean;
  identityErrorPct: number;
  metrics: ReportMetricItem[];
  identityChecks: AccountingIdentityCheck[];
  rawWarnings: string[];
}

// ============================================================================
// 5. Quant ML Lab (Bayesian+LGBM, Causal HMM, Purged CV, GARCH/DCC, CVXPY/HRP, 156W WF)
// ============================================================================

export interface QuantMlRunRequest {
  risk_tier?: RiskTierCode;
  max_cvar?: number;
  persona_id?: PersonaId | string;
}

export interface ShapBehavioralDriver {
  featureKey: string;
  featureCn: string;
  impact: number;
  direction: 'increases-risk' | 'reduces-risk';
}

export interface BayesianRiskProfileMl {
  personaId: string;
  priorMean: number;
  priorStd: number;
  posteriorMean: number;
  posteriorStd: number;
  credibleInterval90: [number, number];
  uncertaintyShrinkagePct: number;
  recommendedTier: RiskTierCode;
  fiduciaryCapTriggered: boolean;
  panicSellProb: number;
  fomoChaseProb: number;
  panicModelAuc: number;
  fomoModelAuc: number;
  brierScore: number;
  shapDrivers: ShapBehavioralDriver[];
}

export interface HmmTimelinePoint {
  week: number;
  date: string;
  EXPANSION: number;
  STAGFLATION: number;
  CRISIS: number;
  RECOVERY: number;
  dominant: MarketRegime;
}

export interface HmmRegimeAnalysis {
  currentRegime: MarketRegime;
  causalFilterVerified: boolean;
  currentProbabilities: Record<MarketRegime, number>;
  stressProbability: number;
  expectedDurationWeeks: Record<MarketRegime, number>;
  transitionMatrix: number[][];
  timeline: HmmTimelinePoint[];
}

export interface AssetReturnForecastItem {
  assetId: AssetId;
  ticker: string;
  nameCn: string;
  elasticNetReturn: number;
  lgbmReturn: number;
  ensembleReturn: number;
  blShrunkReturn: number;
  cmaPriorReturn: number;
}

export interface FeatureImportanceItem {
  featureKey: string;
  labelCn: string;
  importance: number;
}

export interface ReturnForecastMl {
  cvSplits: number;
  purgeGapWeeks: number;
  embargoGapWeeks: number;
  zeroLeakageVerified: boolean;
  ensembleRankIc: number;
  ensembleIcir: number;
  elasticNetRankIc: number;
  lgbmRankIc: number;
  oosWeeksEvaluated: number;
  assetForecasts: AssetReturnForecastItem[];
  featureImportances: FeatureImportanceItem[];
}

export interface AssetVolForecastItem {
  assetId: AssetId;
  ticker: string;
  nameCn: string;
  garch11Vol: number;
  harRvVol: number;
  blendedVol: number;
  realizedVol: number;
}

export interface VolCorrModelsMl {
  dccA: number;
  dccB: number;
  dccPersistence: number;
  ledoitWolfShrinkage: number;
  minEigenvalue: number;
  psdVerified: boolean;
  assetVolForecasts: AssetVolForecastItem[];
  dccCorrelationMatrix: number[][];
}

export type QuantMlStrategyId = 'regime_meta' | 'bl_cvxpy' | 'hrp' | 'benchmark_6040';

export interface StrategyAllocationSnapshot {
  strategyId: QuantMlStrategyId;
  nameCn: string;
  weights: WeightMap;
  expectedReturn: number;
  volatility: number;
  sharpe: number;
  /** Signed 95% CVaR (negative decimal, e.g. -0.092 = -9.2% tail loss) */
  cvar95: number;
  /** Hard 95% CVaR ceiling (negative decimal, e.g. -0.12 = max -12% loss) */
  cvarLimit: number;
  hardConstraintsPassed: boolean;
}

export interface PortfolioCvxpyHrpResult {
  solverName: string;
  riskTier: RiskTierCode;
  maxCvarLimit: number;
  constraintSatisfactionRate: number;
  allHardConstraintsPassed: boolean;
  hrpClusterOrder: AssetId[];
  hrpClusterGroups: Array<{ clusterNameCn: string; assets: AssetId[] }>;
  strategies: Record<QuantMlStrategyId, StrategyAllocationSnapshot>;
  recommendedMetaWeights: WeightMap;
}

export interface WalkForwardPoint {
  week: number;
  date: string;
  regime_meta: number;
  bl_cvxpy: number;
  hrp: number;
  benchmark_6040: number;
  metaDrawdown: number;
  benchDrawdown: number;
}

export interface WalkForwardStrategyStats {
  strategyId: QuantMlStrategyId;
  nameCn: string;
  annualReturn: number;
  annualVolatility: number;
  sharpe: number;
  sortino: number;
  deflatedSharpeRatio: number;
  maxDrawdown: number;
  calmar: number;
  annualTurnover: number;
  costDragBps: number;
  cvarComplianceRate: number;
}

export interface WalkForwardBacktestResult {
  horizonWeeks: number;
  rebalanceCount: number;
  pointInTimeVerified: boolean;
  series: WalkForwardPoint[];
  scorecard: WalkForwardStrategyStats[];
}

export interface QuantMlOverviewResponse {
  source: EnterpriseSource;
  computedAt: string;
  computeTimeMs: number;
  stackVersions: {
    cvxpy: string;
    solver: string;
    lightgbm: string;
    hmmlearn: string;
    arch: string;
    scikitLearn: string;
  };
  riskProfileMl: BayesianRiskProfileMl;
  hmmRegime: HmmRegimeAnalysis;
  returnForecast: ReturnForecastMl;
  volCorr: VolCorrModelsMl;
  allocation: PortfolioCvxpyHrpResult;
  walkForward: WalkForwardBacktestResult;
}

// ============================================================================
// 6. LangGraph StateGraph Orchestration & Grounding Verification
// ============================================================================

export interface LangGraphRunRequest {
  persona_id: string;
  query: string;
  strict_audit?: boolean;
}

export interface LangGraphNodeTrace {
  nodeId: string;
  nodeNameCn: string;
  phase: string;
  status: 'ok' | 'veto' | 'remediated';
  durationMs: number;
  summaryCn: string;
  outputs: Record<string, unknown>;
}

export type ApprovalStatus =
  | 'needsInput'
  | 'revising'
  | 'approved'
  | 'infeasible'
  | 'unavailable';

export interface FailedConstraintItem {
  checkId: string;
  ruleCn?: string;
  detailCn?: string;
  actual?: unknown;
  limit?: unknown;
}

export interface UserAdjustableOption {
  optionId: string;
  labelCn: string;
  descriptionCn: string;
  suggestedChange?: string;
}

export interface InfeasibleReport {
  reasonCn: string;
  failedConstraints: FailedConstraintItem[];
  userAdjustableOptions: UserAdjustableOption[];
}

export interface LangGraphRunResponse {
  source: EnterpriseSource;
  runId: string;
  personaId: string;
  query: string;
  approvalStatus: ApprovalStatus;
  approvalStatusCn: string;
  canAdopt: boolean;
  portfolioDigest?: string;
  accountVersion: number;
  constraintVersion: number;
  fiduciaryLimits?: Record<string, unknown>;
  marketSnapshot?: Record<string, unknown>;
  infeasibleReport?: InfeasibleReport | null;
  vetoTriggered: boolean;
  remediationRounds: number;
  totalDurationMs: number;
  externalLlmDependency: number;
  adapterMode: string;
  localEndpoint: string;
  fabricatedFiguresCount: number;
  citationsVerifiedRate: number;
  citations: string[];
  finalAnswerCn: string;
  recommendedWeights: WeightMap;
  nodes: LangGraphNodeTrace[];
}

export interface PortfolioAdoptRequest {
  owner_id: string;
  proposal_id?: string;
  weights: WeightMap;
  portfolio_digest: string;
  account_version: number;
  constraint_version: number;
  idempotency_key: string;
  fiduciary_limits: Record<string, unknown>;
  market_snapshot?: Record<string, unknown>;
  total_capital_cny?: number;
  approval_status?: ApprovalStatus;
}

export interface PortfolioAdoptResponse {
  ok: boolean;
  adopted: boolean;
  brokerageConnected: boolean;
  adoptionId?: string;
  approvalStatus?: ApprovalStatus;
  messageCn: string;
  errorCode?: string;
  httpStatus?: number;
}

// ============================================================================
// 7. ModelOps, Qwen3.5-4B Training, 65K Data Factory, 20-Dir & 10-KPI Status
// ============================================================================

export interface ModelOpsDomainBudget {
  domainId: string;
  domainName: string;
  starterCount: number;
  targetTotal: number;
  targetTrain: number;
  targetVal: number;
  targetTest: number;
  sharePct: number;
}

export interface ModelOpsLicenseEntry {
  dataset: string;
  license: string;
  commercialAllowed: boolean;
  evalOnlyFirewall: boolean;
  starterCount: number;
  planned65k: number;
}

export interface ModelOpsRoadmapPhase {
  phase: string;
  titleCn: string;
  milestoneCn: string;
  exitGateCn: string;
  status: 'completed' | 'ready-for-gpu' | 'in-progress';
}

export interface ModelOpsDirectoryEntry {
  index: number;
  dirName: string;
  enSlug: string;
  purposeCn: string;
  phaseOwner: string;
  storageTier: string;
  subdirectories: string[];
  governancePolicy: string;
}

export interface ModelOpsKpiItem {
  id: string;
  name: string;
  metric: string;
  measured: number;
  measuredDisplay: string;
  targetDisplay: string;
  evidence: string;
  status: 'PASS' | 'FAIL';
  passed: boolean;
}

export interface ModelOpsStatusResponse {
  source: EnterpriseSource;
  lockedBaseModel: string;
  externalLlmDependency: number;
  airgappedLocalOnly: boolean;
  gpuProfile: {
    gpuName: string;
    vramTotalGb: number;
    vramFreeGb: number;
    driverVersion: string;
    cudaVersion: string;
    computeCapability: string;
    bf16HardwareCapable: boolean;
    torchVersion: string;
    cudaAvailable: boolean;
    localProfileId: string;
    productionProfileId: string;
    smokePeakVramGb: number;
    smokeVramCeilingGb: number;
    remediationSteps: string[];
  };
  smokeTrain: {
    stepsCompleted: number;
    initialLoss: number;
    finalLoss: number;
    lossDescentPct: number;
    maxGradNorm: number;
    nanInfEvents: number;
    passed: boolean;
    lossTrajectory: Array<{ step: number; loss: number; gradNorm: number }>;
  };
  grpoAudit: {
    valSamplesAudited: number;
    groupSizeG: number;
    klBeta: number;
    meanGoldReward: number;
    meanCorruptedReward: number;
    discriminationMargin: number;
    passed: boolean;
  };
  quantExport: {
    targetFormats: string[];
    toolSchemaCount: number;
    unifiedRouterSha256: string;
    driftGatePassed: boolean;
    vllmServeCmd: string;
    llamaCppServeCmd: string;
  };
  datasetFactory: {
    targetTotal: number;
    targetSplits: { train: number; val: number; test: number };
    starterSplits: { train: number; val: number; test: number; total: number };
    mathVerificationRate: number;
    zeroLeakagePassed: boolean;
    leakageEvents: number;
    finmcpFirewallIntact: boolean;
    domains: ModelOpsDomainBudget[];
    licenseGovernance: ModelOpsLicenseEntry[];
  };
  roadmap11Phases: ModelOpsRoadmapPhase[];
  layout20Dirs: {
    targetRoot: string;
    provisioningCommand: string;
    directoryCount: number;
    totalSubdirectories: number;
    directories: ModelOpsDirectoryEntry[];
  };
  eval10Kpi: {
    reportDate?: string;
    overallBadge: string;
    passedKpis: number;
    totalKpis: number;
    testSamplesEvaluated: number;
    soakIterations: number;
    soakP50Ms: number;
    soakP95Ms: number;
    soakThroughputIps: number;
    kpis: ModelOpsKpiItem[];
  };
}
