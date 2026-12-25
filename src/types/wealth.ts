/**
 * Aurelia Wealth · 曜金智投 — Unified TypeScript Domain & Quantitative Finance Types
 * Strict single-source-of-truth contracts shared across quant engine, store, UI shell, and visualizations.
 */

export type ThemeMode = 'dark' | 'light';
export type CurrencyCode = 'CNY' | 'USD';

export type PageId =
  | 'cockpit'
  | 'risk-dna'
  | 'portfolio-lab'
  | 'agent-council'
  | 'simulation'
  | 'quant-ml'
  | 'rebalance'
  | 'assets'
  | 'copilot'
  | 'model-ops';

export type StrategyEngine = 'mvo' | 'black-litterman' | 'risk-parity';

export type AssetId =
  | 'US_EQ'
  | 'US_TECH'
  | 'CN_A'
  | 'HK_TECH'
  | 'DEV_INTL'
  | 'US_BOND'
  | 'CN_BOND'
  | 'GOLD'
  | 'REITS'
  | 'CASH';

export type AssetCategory = 'equity' | 'fixed-income' | 'alternatives' | 'cash';

export type WeightMap = Record<AssetId, number>;

export interface TlhSubstitute {
  ticker: string;
  nameCn: string;
  nameEn: string;
  correlation: number;
  issuer: string;
}

export interface AssetDefinition {
  id: AssetId;
  index: number;
  ticker: string;
  secondaryTicker?: string;
  nameCn: string;
  nameEn: string;
  shortNameCn: string;
  assetClassCn: string;
  assetClassEn: string;
  category: AssetCategory;
  regionCn: string;
  currency: 'USD' | 'CNY' | 'HKD';
  /** Chart & 3D constellation semantic color in Obsidian Dark mode */
  colorDark: string;
  /** Chart & 3D constellation semantic color in Alabaster Light mode */
  colorLight: string;
  /** Forward Capital Market Assumption (CMA) expected nominal annual return */
  expectedReturn: number;
  /** Forward CMA annual volatility (standard deviation) */
  volatility: number;
  /** Annual dividend or coupon yield */
  dividendYield: number;
  /** Total Expense Ratio (annual fee, decimal) */
  ter: number;
  /** Box constraint lower bound */
  minWeight: number;
  /** Box constraint upper bound */
  maxWeight: number;
  /** Global equilibrium market-cap proxy weight (sums to 1.0) */
  marketCapWeight: number;
  /** MSCI-style ESG rating score (0–100) */
  esgScore: number;
  /** Reference ETF unit price in CNY equivalent for order share estimation */
  unitPriceCny: number;
  /** Primary IRS/wash-sale-safe substitute ETF (r > 0.94, different index/issuer) */
  tlhSubstitute: TlhSubstitute;
  /** Additional substitute tickers */
  tlhAlternatives: string[];
  /** Institutional portfolio role description */
  roleDescriptionCn: string;
  /** 1-year weekly normalized price sparkline (base ~100) */
  sparkline1Y: number[];
}

export interface TaxLot {
  id: string;
  assetId: AssetId;
  ticker: string;
  acquiredDate: string;
  shares: number;
  costBasisCny: number;
  currentValueCny: number;
  unrealizedPnlCny: number;
  unrealizedPnlPct: number;
  holdingDays: number;
  harvested?: boolean;
  washSaleLockedUntil?: string;
  substitutedWith?: string;
}

export type RiskTierCode = 'C1' | 'C2' | 'C3' | 'C4' | 'C5';

export interface RiskDnaAnswers {
  /** 投资期限: 1 (1-3年), 2 (3-5年), 3 (5-10年), 4 (10年以上) */
  horizon: 1 | 2 | 3 | 4;
  /** 应急备用金充裕度: 1 (<3月), 2 (3-6月), 3 (6-12月), 4 (12月+) */
  liquidity: 1 | 2 | 3 | 4;
  /** 收入与现金流稳定性: 1 (波动大) -> 4 (极稳健高结余) */
  incomeStability: 1 | 2 | 3 | 4;
  /** 本次投资占家庭金融净资产比例: 1 (>75%), 2 (50-75%), 3 (25-50%), 4 (<25%) */
  wealthRatio: 1 | 2 | 3 | 4;
  /** 季度浮亏18%时的行为反应: 1 (全部清仓), 2 (减仓一半), 3 (持有观望), 4 (纪律补仓) */
  drawdownReaction: 1 | 2 | 3 | 4;
  /** 年度收益-回撤舒适点: 1 (+8%/-4%), 2 (+15%/-10%), 3 (+24%/-18%), 4 (+35%/-28%) */
  returnDrawdownChoice: 1 | 2 | 3 | 4;
  /** 历史牛熊投资经验: 1 (新手) -> 4 (完整周期机构级经验) */
  cycleExperience: 1 | 2 | 3 | 4;
  /** 全球跨资产分散认知: 1 (仅本土固收) -> 4 (全球多资产对冲配置) */
  globalDiversification: 1 | 2 | 3 | 4;
}

export interface RiskRadarDimension {
  key: string;
  labelCn: string;
  labelEn: string;
  score: number;
}

export interface RiskDnaResult {
  score: number;
  capacityScore: number;
  toleranceScore: number;
  guardrailTriggered: boolean;
  guardrailMessageCn?: string;
  tierCode: RiskTierCode;
  tierNameCn: string;
  tierNameEn: string;
  riskAversionGamma: number;
  lossAversionLambda: number;
  targetVolRange: [number, number];
  maxDrawdownTolerance: number;
  radarDimensions: RiskRadarDimension[];
  behavioralTags: string[];
  recommendedWeights: WeightMap;
}

export type PersonaId =
  | 'affluent-growth'
  | 'hnw-private'
  | 'retirement-preservation'
  | 'nextgen-global';

export interface FinancialGoal {
  id: string;
  nameCn: string;
  category: 'retirement' | 'education' | 'housing' | 'wealth' | 'legacy';
  targetAmountCny: number;
  currentAllocatedCny: number;
  monthlyContributionCny: number;
  horizonYears: number;
  priority: 'essential' | 'important' | 'aspirational';
}

export interface ClientPersona {
  id: PersonaId;
  nameCn: string;
  age: number;
  titleCn: string;
  segmentCn: string;
  segmentEn: string;
  taglineCn: string;
  avatarInitials: string;
  defaultCapitalCny: number;
  monthlyContributionCny: number;
  preferredEngine: StrategyEngine;
  riskDnaAnswers: RiskDnaAnswers;
  seededCurrentWeights: WeightMap;
  seededTargetWeights: WeightMap;
  goals: FinancialGoal[];
  painPointsCn: string[];
  behavioralBiasesCn: string[];
}

export interface PortfolioMetrics {
  /** Net expected annual return after weighted TER */
  expectedReturn: number;
  /** Gross expected annual return before TER */
  grossExpectedReturn: number;
  /** Annualized portfolio volatility */
  volatility: number;
  /** Sharpe Ratio = (expectedReturn - riskFreeRate) / volatility */
  sharpe: number;
  /** Sortino Ratio using downside deviation */
  sortino: number;
  /** 1-year parametric 95% Value-at-Risk loss magnitude (positive decimal, e.g. 0.12 = 12% loss) */
  var95: number;
  /** 1-year parametric 95% Conditional VaR / Expected Shortfall loss magnitude */
  cvar95: number;
  /** Diversification Ratio = (w^T sigma) / sigma_p >= 1.0 */
  diversificationRatio: number;
  /** Portfolio weighted Total Expense Ratio */
  weightedTer: number;
  /** Portfolio weighted annual dividend/coupon yield */
  dividendYield: number;
  /** Portfolio weighted ESG score (0–100) */
  weightedEsg: number;
}

export interface FrontierPoint {
  volatility: number;
  expectedReturn: number;
  sharpe: number;
  gamma: number;
  weights: WeightMap;
}

export interface MvoResult {
  optimalWeights: WeightMap;
  optimalMetrics: PortfolioMetrics;
  minVarWeights: WeightMap;
  minVarMetrics: PortfolioMetrics;
  maxSharpeWeights: WeightMap;
  maxSharpeMetrics: PortfolioMetrics;
  frontier: FrontierPoint[];
  randomPortfolios: Array<{
    volatility: number;
    expectedReturn: number;
    sharpe: number;
  }>;
}

export interface BlackLittermanView {
  id: string;
  nameCn: string;
  nameEn: string;
  descriptionCn: string;
  enabled: boolean;
  type: 'absolute' | 'relative';
  /** Positive leg assets & pick-row weights (sum to 1) */
  longAssets: Array<{ assetId: AssetId; weight: number }>;
  /** Optional negative leg for relative outperformance views (sum to 1) */
  shortAssets?: Array<{ assetId: AssetId; weight: number }>;
  /**
   * User macro view tilt in annualized decimal return:
   * - For absolute views: shift relative to equilibrium implied return (P * Pi + expectedDelta)
   * - For relative views: expected outperformance of long leg over short leg (Q = expectedDelta)
   */
  expectedDelta: number;
  /** View confidence c_k in [0.20, 0.90] used in He-Litterman Omega scaling */
  confidence: number;
  minDelta: number;
  maxDelta: number;
}

export interface BlackLittermanResult {
  /** Implied equilibrium total returns (Pi + rf) */
  equilibriumReturns: Record<AssetId, number>;
  /** Posterior expected total returns (mu_BL + rf) */
  posteriorReturns: Record<AssetId, number>;
  /** Implied equilibrium excess returns Pi */
  equilibriumExcess: Record<AssetId, number>;
  /** Posterior excess returns */
  posteriorExcess: Record<AssetId, number>;
  /** Posterior 10x10 covariance matrix Sigma_BL */
  posteriorCov: number[][];
  priorWeights: WeightMap;
  posteriorWeights: WeightMap;
  weightDeltas: Record<AssetId, number>;
  metrics: PortfolioMetrics;
  activeViewCount: number;
}

export interface RiskContributionItem {
  assetId: AssetId;
  weight: number;
  marginalRiskContribution: number;
  riskContribution: number;
  /** Fraction of total portfolio volatility contributed by this asset (sums to 1.0) */
  riskContributionPct: number;
}

export interface RiskParityResult {
  weights: WeightMap;
  metrics: PortfolioMetrics;
  contributions: RiskContributionItem[];
  iterations: number;
  maxRiskGap: number;
}

export interface MonteCarloParams {
  initialCapital: number;
  monthlyContribution: number;
  horizonYears: number;
  goalAmount: number;
  inflationRate: number;
  realTerms: boolean;
  fatTailMode: boolean;
  retirementWithdrawalStartYear?: number | null;
  monthlyRetirementWithdrawal?: number;
  numPaths: number;
  seed: number;
}

export interface MonteCarloYearPoint {
  year: number;
  p10: number;
  p25: number;
  p50: number;
  p75: number;
  p90: number;
  totalContributed: number;
}

export interface HistogramBin {
  minVal: number;
  maxVal: number;
  midVal: number;
  count: number;
  frequency: number;
}

export interface MonteCarloResult {
  yearlyPercentiles: MonteCarloYearPoint[];
  /** Representative individual paths (length = horizonYears + 1) */
  samplePaths: number[][];
  finalDistributionBins: HistogramBin[];
  /** Probability of reaching goalAmount at horizon (0–100) */
  goalAchievementProbability: number;
  medianFinalWealth: number;
  p10FinalWealth: number;
  p90FinalWealth: number;
  totalPrincipalContributed: number;
  /** Additional monthly CNY needed to bring success probability to 85% (0 if already >= 85%) */
  suggestedExtraMonthlyFor85Pct: number;
  simulatedSortino: number;
}

export type StressScenarioId =
  | 'GFC_2008'
  | 'CN_2015'
  | 'COVID_2020'
  | 'HIKE_2022'
  | 'STAGFLATION'
  | 'AI_BOOM';

export interface StressScenario {
  id: StressScenarioId;
  nameCn: string;
  nameEn: string;
  periodLabel: string;
  category: 'historical' | 'macro-forward';
  descriptionCn: string;
  shocks: Record<AssetId, number>;
  benchmark6040Shock: number;
  csi300Shock: number;
  recoveryMonths: number;
  recoveryLabelCn: string;
}

export interface StressAssetContribution {
  assetId: AssetId;
  weight: number;
  assetShock: number;
  contribution: number;
}

export interface StressScenarioResult {
  scenario: StressScenario;
  portfolioReturn: number;
  benchmark6040Return: number;
  csi300Return: number;
  defensiveAlphaVs6040: number;
  defensiveAlphaBps: number;
  estimatedPnlCny: number;
  contributions: StressAssetContribution[];
  worstContributor: StressAssetContribution;
  bestContributor: StressAssetContribution;
}

export type DriftStatus = 'healthy' | 'mild' | 'action-required';

export interface AssetDriftItem {
  assetId: AssetId;
  currentWeight: number;
  targetWeight: number;
  absoluteDrift: number;
  relativeDrift: number;
  currentValueCny: number;
  targetValueCny: number;
  exceedsThreshold: boolean;
}

export type RebalanceMode = 'full' | 'cash-inflow';

export interface RebalanceOrder {
  assetId: AssetId;
  ticker: string;
  nameCn: string;
  action: 'BUY' | 'SELL';
  amountCny: number;
  estimatedShares: number;
  estimatedFeeCny: number;
  preWeight: number;
  postWeight: number;
  driftBefore: number;
}

export interface TlhOpportunity {
  lotId: string;
  assetId: AssetId;
  ticker: string;
  nameCn: string;
  costBasisCny: number;
  currentValueCny: number;
  /** Positive loss magnitude in CNY */
  unrealizedLossCny: number;
  /** Negative return percentage */
  unrealizedLossPct: number;
  estimatedTaxSavingsCny: number;
  substitute: TlhSubstitute;
  washSaleWindowDays: number;
  isLocked: boolean;
  lockedUntil?: string;
}

export interface RebalancePlan {
  mode: RebalanceMode;
  cashInflowCny: number;
  drifts: AssetDriftItem[];
  totalDrift: number;
  maxAbsDrift: number;
  breachedCount: number;
  status: DriftStatus;
  orders: RebalanceOrder[];
  totalTurnoverCny: number;
  totalEstimatedFeeCny: number;
  postRebalanceWeights: WeightMap;
  preMetrics: PortfolioMetrics;
  postMetrics: PortfolioMetrics;
  sharpeImprovement: number;
  tlhOpportunities: TlhOpportunity[];
  totalHarvestableLossCny: number;
  totalEstimatedTaxAlphaCny: number;
  tenYearFeeSavingsCny: number;
}

export type LedgerTransactionType =
  | 'INITIAL_ALLOCATION'
  | 'REBALANCE_BUY'
  | 'REBALANCE_SELL'
  | 'TLH_HARVEST'
  | 'CASH_INFLOW';

export interface LedgerTransaction {
  id: string;
  timestamp: string;
  type: LedgerTransactionType;
  assetId: AssetId;
  ticker: string;
  substituteTicker?: string;
  amountCny: number;
  shares: number;
  feeCny: number;
  taxSavedCny?: number;
  noteCn: string;
  status: 'EXECUTED_PAPER';
}

export interface HistoricalNavPoint {
  /** YYYY-MM-DD formatted date for TradingView Lightweight Charts v5 */
  time: string;
  portfolioNav: number;
  portfolioValueCny: number;
  csi300Nav: number;
  sp500Nav: number;
  benchmark6040Nav: number;
  /** Non-positive drawdown fraction (0 at peak, e.g. -0.072 = -7.2%) */
  drawdownPct: number;
}

export type CopilotActionType =
  | 'APPLY_REBALANCE'
  | 'APPLY_BL_OPTIMAL'
  | 'APPLY_RISK_PARITY'
  | 'HARVEST_TAX_LOSS'
  | 'NAVIGATE_SIMULATION'
  | 'SWITCH_DEFENSIVE'
  | 'BOOST_MONTHLY_SIP';

export interface CopilotActionCard {
  id: string;
  type: CopilotActionType;
  labelCn: string;
  descriptionCn: string;
  impactBadgeCn: string;
  payload?: Record<string, unknown>;
  executed?: boolean;
  candidateOnly?: boolean;
  requiresReviewAndChoice?: boolean;
  evidenceId?: string | null;
}

export interface CopilotMetricBadge {
  labelCn: string;
  value: string;
  tone: 'gold' | 'emerald' | 'crimson' | 'sapphire' | 'neutral';
}

export type CopilotExecutionMode =
  | 'local_model'
  | 'validator_intercepted'
  | 'rules'
  | 'model_unavailable';

export interface CopilotToolReceipt {
  callId: string;
  requestId: string;
  toolName: string;
  arguments: Record<string, unknown>;
  status: 'ok' | 'missing' | 'error';
  data?: Record<string, unknown>;
  missingFields?: string[];
  evidenceId?: string | null;
  displayFormula?: string | null;
  displaySummaryCn?: string | null;
  error?: string | null;
  durationMs?: number;
}

export interface CopilotMessage {
  reviewedInputs?: string[];
  id: string;
  role: 'user' | 'assistant';
  timestamp: string;
  summaryCn?: string;
  contentCn: string;
  metrics?: CopilotMetricBadge[];
  methodologyNoteCn?: string;
  actions?: CopilotActionCard[];
  executionMode?: CopilotExecutionMode;
  executionBadgeCn?: string;
  modelName?: string;
  modelAvailable?: boolean;
  toolReceipts?: CopilotToolReceipt[];
  evidenceIds?: string[];
  error?: string | null;
}

export interface CopilotLiveContext {
  persona: ClientPersona;
  totalCapital: number;
  activeEngine: StrategyEngine;
  riskDna: RiskDnaResult;
  currentWeights: WeightMap;
  targetWeights: WeightMap;
  currentMetrics: PortfolioMetrics;
  targetMetrics: PortfolioMetrics;
  rebalancePlan: RebalancePlan;
  stressResults: StressScenarioResult[];
  monteCarlo: MonteCarloResult;
  blViews: BlackLittermanView[];
  blResult: BlackLittermanResult;
  riskParityResult: RiskParityResult;
  harvestedTaxTotal: number;
  monthlyContribution: number;
}
