/**
 * Aurelia Wealth · 曜金智投 — Unified Reactive Wealth State Store (Zustand v5)
 *
 * Single source of truth across all 7 platform views:
 *   Cockpit · Risk DNA · Portfolio Lab · Monte Carlo & Stress · Rebalance & TLH · Asset Universe · AI Copilot
 *
 * All derived quantitative snapshots (`currentMetrics`, `targetMetrics`, `mvoResult`, `blResult`,
 * `riskParityResult`, `monteCarloResult`, `stressResults`, `rebalancePlan`) are atomically updated
 * on state transitions so React 19 selectors stay referentially stable with zero unnecessary re-renders.
 */

import { create } from 'zustand';
import {
  ASSETS,
  ASSET_MAP,
  DEFAULT_BL_VIEWS,
  PERSONA_MAP,
  TRANSACTION_FEE_RATE,
  buildInitialLedger,
  buildSeededTaxLots,
} from '../data/assets';
import {
  DEFAULT_DRIFT_THRESHOLD,
  DEFAULT_MARGINAL_TAX_RATE,
  computeBlackLitterman,
  computeMvoAnalysis,
  computePortfolioMetrics,
  computeRebalancePlan,
  computeRiskParity,
  createInitialCopilotWelcomeMessage,
  evaluateRiskDna,
  runAllStressTests,
  runMonteCarloSimulation,
} from '../quant';
import { sendAgentChatApi } from '../services/apiClient';
import {
  createHouseholdApi,
  createProposalApi,
  getAccountSnapshotApi,
  issueSessionApi,
  listHouseholdsApi,
  recordClientChoiceApi,
  reviewProposalOptionApi,
  type AccountScope,
  type ComputeSourceMode,
  type CreateHouseholdPayload,
  type DemoStartingPointId,
  type LedgerAccountSnapshot,
  type LedgerHouseholdSummary,
  type PortalRole,
} from '../services/ledgerApi';
import type {
  BlackLittermanResult,
  BlackLittermanView,
  CopilotActionCard,
  CopilotLiveContext,
  CopilotMessage,
  CurrencyCode,
  FinancialGoal,
  LedgerTransaction,
  MonteCarloParams,
  MonteCarloResult,
  MvoResult,
  PageId,
  PersonaId,
  PortfolioMetrics,
  RebalanceMode,
  RebalancePlan,
  RiskDnaAnswers,
  RiskDnaResult,
  RiskParityResult,
  StrategyEngine,
  StressScenarioId,
  StressScenarioResult,
  TaxLot,
  ThemeMode,
  WeightMap,
} from '../types/wealth';

function applyThemeToDocument(theme: ThemeMode): void {
  if (typeof document !== 'undefined') {
    document.documentElement.setAttribute('data-theme', theme);
    try { localStorage.setItem('aurelia-appearance', theme); } catch { /* Storage may be disabled. */ }
  }
}

function addDaysIso(days: number): string {
  const d = new Date();
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

function makeTxId(prefix: string, seq: number): string {
  const stamp = new Date().toISOString().slice(0, 10).replace(/-/g, '');
  const rand = Math.floor(100 + Math.random() * 900);
  return `${prefix}-${stamp}-${String(seq).padStart(2, '0')}${rand}`;
}

function cloneDefaultBlViews(): BlackLittermanView[] {
  return DEFAULT_BL_VIEWS.map((v) => ({
    ...v,
    longAssets: v.longAssets.map((l) => ({ ...l })),
    shortAssets: v.shortAssets ? v.shortAssets.map((s) => ({ ...s })) : undefined,
  }));
}

function buildPersonaMcParams(personaId: PersonaId): MonteCarloParams {
  const persona = PERSONA_MAP[personaId];
  const primaryGoal = persona.goals[0];
  const isRetirement = personaId === 'retirement-preservation';
  return {
    initialCapital: persona.defaultCapitalCny,
    monthlyContribution: persona.monthlyContributionCny,
    horizonYears: primaryGoal ? Math.max(5, primaryGoal.horizonYears) : 10,
    goalAmount: primaryGoal
      ? Math.max(persona.defaultCapitalCny * 1.8, primaryGoal.targetAmountCny)
      : Math.round(persona.defaultCapitalCny * 2.5),
    inflationRate: 0.025,
    realTerms: isRetirement,
    fatTailMode: false,
    retirementWithdrawalStartYear: isRetirement ? 6 : null,
    monthlyRetirementWithdrawal: isRetirement ? 22000 : 0,
    numPaths: 1200,
    seed: 20261222,
  };
}

export interface WealthStoreState {
  // UI Shell & Navigation
  theme: ThemeMode;
  currency: CurrencyCode;
  activePage: PageId;
  copilotOpen: boolean;
  commandOpen: boolean;
  backendConnected: boolean;

  // P2/U8 Three-Tier Portal, Scope, Shared Household Ledger, Auto-Savings & Honest Compute Source
  portalRole: PortalRole;
  accountScope: AccountScope;
  activeDemoSeed: DemoStartingPointId;
  autoSavingsPlan: {
    enabled: boolean;
    monthlyAmountCny: number;
    nextRunDate: string;
    paused: boolean;
    skippedNext: boolean;
    inFlightAmountCny: number;
    catchUpAllowed: boolean;
  };
  sessionToken: string | null;
  activeHouseholdId: string | null;
  activeAccountId: string | null;
  households: LedgerHouseholdSummary[];
  accountSnapshot: LedgerAccountSnapshot | null;
  clockAt: string;
  computeSource: ComputeSourceMode;
  lastRunId: string | null;
  selectedBillId: string | null;
  simulationInitialTab: 'closed-loop' | 'monte-carlo' | 'stress';
  activeGoalVersion: number;
  activeGoalId: string | null;

  // Client Profile & Strategy
  activePersonaId: PersonaId;
  activeEngine: StrategyEngine;
  totalCapital: number;
  monthlyContribution: number;
  currentWeights: WeightMap;
  targetWeights: WeightMap;
  holdingsLots: TaxLot[];

  // Behavioral Risk DNA & Multi-Goal Funding
  riskDnaAnswers: RiskDnaAnswers;
  riskDnaResult: RiskDnaResult;
  riskDnaOverrideScore: number | null;
  effectiveRiskScore: number;
  goals: FinancialGoal[];

  // Quant Engine Parameters
  blViews: BlackLittermanView[];
  mcParams: MonteCarloParams;
  rebalanceMode: RebalanceMode;
  rebalanceCashInflow: number;
  driftThreshold: number;
  marginalTaxRate: number;
  selectedStressScenarioId: StressScenarioId;

  // Execution Ledger & Tax Alpha Tracking
  ledgerTransactions: LedgerTransaction[];
  harvestedTaxTotal: number;
  lastRebalancedAt: string | null;

  // AI Copilot Thread
  copilotMessages: CopilotMessage[];
  copilotLoading: boolean;

  // Live Derived Quantitative Snapshots (kept atomically synchronized)
  currentMetrics: PortfolioMetrics;
  targetMetrics: PortfolioMetrics;
  mvoResult: MvoResult;
  blResult: BlackLittermanResult;
  riskParityResult: RiskParityResult;
  monteCarloResult: MonteCarloResult;
  stressResults: StressScenarioResult[];
  rebalancePlan: RebalancePlan;

  // Actions
  toggleTheme: () => void;
  setTheme: (theme: ThemeMode) => void;
  toggleCurrency: () => void;
  setCurrency: (currency: CurrencyCode) => void;
  setActivePage: (page: PageId) => void;
  setCopilotOpen: (open: boolean) => void;
  toggleCopilot: () => void;
  setCommandOpen: (open: boolean) => void;
  toggleCommand: () => void;
  setBackendConnected: (connected: boolean) => void;
  setPortalRole: (role: PortalRole) => void;
  setAccountScope: (scope: AccountScope) => void;
  applyDemoStartingPoint: (seedId: DemoStartingPointId) => void;
  pauseAutoSavingsPlan: () => void;
  skipNextAutoSavings: () => void;
  resumeAutoSavingsPlan: () => void;
  setComputeSource: (source: ComputeSourceMode, runId?: string | null) => void;
  initLedgerSession: (role?: PortalRole) => Promise<boolean>;
  refreshAccountSnapshot: (accountId?: string) => Promise<LedgerAccountSnapshot | null>;
  createHousehold: (payload: CreateHouseholdPayload) => Promise<{
    ok: boolean;
    accountId?: string;
    messageCn: string;
    requestId: string;
  }>;
  selectBillForAction: (billId: string | null, targetPage?: PageId) => void;
  setSimulationInitialTab: (tab: 'closed-loop' | 'monte-carlo' | 'stress') => void;
  navigateToGoalSimulation: (goalId: string) => void;
  submitUnifiedProposalFlow: (params?: {
    billId?: string;
    optionId?: string;
    decision?: 'ACCEPT' | 'PARTIAL' | 'DEFER' | 'DECLINE' | 'HUMAN';
    reason?: string;
  }) => Promise<{
    ok: boolean;
    proposalId?: string;
    reviewId?: string;
    choiceId?: string;
    requestId: string;
    messageCn: string;
  }>;

  switchPersona: (personaId: PersonaId) => void;
  resetDemoPersona: (personaId?: PersonaId) => void;
  setActiveEngine: (engine: StrategyEngine) => void;
  setRiskDnaOverrideScore: (score: number | null) => void;
  applyTargetWeights: (weights: WeightMap, engine?: StrategyEngine) => void;
  setTotalCapital: (capital: number) => void;

  setRebalanceMode: (mode: RebalanceMode) => void;
  setRebalanceCashInflow: (amount: number) => void;
  setDriftThreshold: (threshold: number) => void;
  setMarginalTaxRate: (rate: number) => void;
  executeRebalance: (
    modeOverride?: RebalanceMode,
    cashInflowOverride?: number
  ) => { executedOrders: number; rejectedOrders: number; newTotalDrift: number };
  executeTlhHarvest: (lotId?: string) => { harvestedCount: number; taxSavedCny: number };

  updateRiskDna: (
    partialAnswers: Partial<RiskDnaAnswers>,
    applyRecommendedTarget?: boolean
  ) => void;
  addGoal: (goal: Omit<FinancialGoal, 'id'>) => void;
  updateGoal: (goalId: string, patch: Partial<FinancialGoal>) => void;
  removeGoal: (goalId: string) => void;

  updateBlView: (
    viewId: string,
    patch: Partial<Pick<BlackLittermanView, 'enabled' | 'expectedDelta' | 'confidence'>>
  ) => void;
  resetBlViews: () => void;

  updateMcParams: (patch: Partial<MonteCarloParams>) => void;
  resampleMonteCarlo: () => void;
  setSelectedStressScenario: (scenarioId: StressScenarioId) => void;

  sendCopilotMessage: (text: string) => Promise<void>;
  executeCopilotAction: (action: CopilotActionCard) => void;
  clearCopilotHistory: () => void;
}

function buildCopilotContext(state: {
  activePersonaId: PersonaId;
  totalCapital: number;
  activeEngine: StrategyEngine;
  riskDnaResult: RiskDnaResult;
  currentWeights: WeightMap;
  targetWeights: WeightMap;
  currentMetrics: PortfolioMetrics;
  targetMetrics: PortfolioMetrics;
  rebalancePlan: RebalancePlan;
  stressResults: StressScenarioResult[];
  monteCarloResult: MonteCarloResult;
  blViews: BlackLittermanView[];
  blResult: BlackLittermanResult;
  riskParityResult: RiskParityResult;
  harvestedTaxTotal: number;
  monthlyContribution: number;
}): CopilotLiveContext {
  return {
    persona: PERSONA_MAP[state.activePersonaId],
    totalCapital: state.totalCapital,
    activeEngine: state.activeEngine,
    riskDna: state.riskDnaResult,
    currentWeights: state.currentWeights,
    targetWeights: state.targetWeights,
    currentMetrics: state.currentMetrics,
    targetMetrics: state.targetMetrics,
    rebalancePlan: state.rebalancePlan,
    stressResults: state.stressResults,
    monteCarlo: state.monteCarloResult,
    blViews: state.blViews,
    blResult: state.blResult,
    riskParityResult: state.riskParityResult,
    harvestedTaxTotal: state.harvestedTaxTotal,
    monthlyContribution: state.monthlyContribution,
  };
}

function buildPersonaState(personaId: PersonaId) {
  const persona = PERSONA_MAP[personaId];
  const totalCapital = persona.defaultCapitalCny;
  const monthlyContribution = persona.monthlyContributionCny;
  const currentWeights: WeightMap = { ...persona.seededCurrentWeights };
  const targetWeights: WeightMap = { ...persona.seededTargetWeights };
  const holdingsLots = buildSeededTaxLots(currentWeights, totalCapital, personaId);
  const riskDnaAnswers: RiskDnaAnswers = { ...persona.riskDnaAnswers };
  const riskDnaResult = evaluateRiskDna(riskDnaAnswers);
  const effectiveRiskScore = riskDnaResult.score;
  const goals: FinancialGoal[] = persona.goals.map((g) => ({ ...g }));
  const blViews = cloneDefaultBlViews();
  const mcParams = buildPersonaMcParams(personaId);
  const ledgerTransactions = buildInitialLedger(currentWeights, totalCapital, persona.nameCn);

  const currentMetrics = computePortfolioMetrics(currentWeights);
  const targetMetrics = computePortfolioMetrics(targetWeights);
  const mvoResult = computeMvoAnalysis({ riskDnaScore: effectiveRiskScore });
  const blResult = computeBlackLitterman({ views: blViews, riskDnaScore: effectiveRiskScore });
  const riskParityResult = computeRiskParity({ respectBoxConstraints: true });
  const stressResults = runAllStressTests(currentWeights, totalCapital);
  const rebalancePlan = computeRebalancePlan({
    currentWeights,
    targetWeights,
    totalCapital,
    taxLots: holdingsLots,
    mode: 'full',
    cashInflowCny: 50000,
    driftThreshold: DEFAULT_DRIFT_THRESHOLD,
    marginalTaxRate: DEFAULT_MARGINAL_TAX_RATE,
  });
  const monteCarloResult = runMonteCarloSimulation(targetWeights, mcParams);

  const copilotContext = buildCopilotContext({
    activePersonaId: personaId,
    totalCapital,
    activeEngine: persona.preferredEngine,
    riskDnaResult,
    currentWeights,
    targetWeights,
    currentMetrics,
    targetMetrics,
    rebalancePlan,
    stressResults,
    monteCarloResult,
    blViews,
    blResult,
    riskParityResult,
    harvestedTaxTotal: 0,
    monthlyContribution,
  });

  const copilotMessages: CopilotMessage[] = [
    createInitialCopilotWelcomeMessage(copilotContext),
  ];

  return {
    activePersonaId: personaId,
    activeEngine: persona.preferredEngine,
    totalCapital,
    monthlyContribution,
    currentWeights,
    targetWeights,
    holdingsLots,
    riskDnaAnswers,
    riskDnaResult,
    riskDnaOverrideScore: null as number | null,
    effectiveRiskScore,
    goals,
    blViews,
    mcParams,
    rebalanceMode: 'full' as RebalanceMode,
    rebalanceCashInflow: 50000,
    driftThreshold: DEFAULT_DRIFT_THRESHOLD,
    marginalTaxRate: DEFAULT_MARGINAL_TAX_RATE,
    selectedStressScenarioId: 'GFC_2008' as StressScenarioId,
    ledgerTransactions,
    harvestedTaxTotal: 0,
    lastRebalancedAt: null as string | null,
    copilotMessages,
    currentMetrics,
    targetMetrics,
    mvoResult,
    blResult,
    riskParityResult,
    monteCarloResult,
    stressResults,
    rebalancePlan,
  };
}

const initialPersonaState = buildPersonaState('affluent-growth');
const initialTheme: ThemeMode =
  typeof document !== 'undefined' && document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
applyThemeToDocument(initialTheme);

type PersonaSlice = ReturnType<typeof buildPersonaState>;
const personaStateCache: Partial<Record<PersonaId, PersonaSlice>> = {
  'affluent-growth': initialPersonaState,
};
// T030: Monotonic request sequence for in-flight Copilot calls — invalidated immediately on household switch
let activeChatReqSeq = 0;
// U8: Monotonic session sequence — prevents stale role tokens from querying cross-role accounts (403)
let activeSessionSeq = 0;

function extractPersonaSlice(state: WealthStoreState): PersonaSlice {
  return {
    activePersonaId: state.activePersonaId,
    activeEngine: state.activeEngine,
    totalCapital: state.totalCapital,
    monthlyContribution: state.monthlyContribution,
    currentWeights: state.currentWeights,
    targetWeights: state.targetWeights,
    holdingsLots: state.holdingsLots,
    riskDnaAnswers: state.riskDnaAnswers,
    riskDnaResult: state.riskDnaResult,
    riskDnaOverrideScore: state.riskDnaOverrideScore,
    effectiveRiskScore: state.effectiveRiskScore,
    goals: state.goals,
    blViews: state.blViews,
    mcParams: state.mcParams,
    rebalanceMode: state.rebalanceMode,
    rebalanceCashInflow: state.rebalanceCashInflow,
    driftThreshold: state.driftThreshold,
    marginalTaxRate: state.marginalTaxRate,
    selectedStressScenarioId: state.selectedStressScenarioId,
    ledgerTransactions: state.ledgerTransactions,
    harvestedTaxTotal: state.harvestedTaxTotal,
    lastRebalancedAt: state.lastRebalancedAt,
    copilotMessages: state.copilotMessages,
    currentMetrics: state.currentMetrics,
    targetMetrics: state.targetMetrics,
    mvoResult: state.mvoResult,
    blResult: state.blResult,
    riskParityResult: state.riskParityResult,
    monteCarloResult: state.monteCarloResult,
    stressResults: state.stressResults,
    rebalancePlan: state.rebalancePlan,
  };
}

export const useWealthStore = create<WealthStoreState>((set, get) => ({
  theme: initialTheme,
  currency: 'CNY',
  activePage: 'cockpit',
  copilotOpen: false,
  commandOpen: false,
  backendConnected: false,
  copilotLoading: false,

  // P2/U8 Three-Tier & Shared Ledger defaults
  portalRole: 'researcher',
  accountScope: 'personal',
  activeDemoSeed: 'lin_zhixing',
  autoSavingsPlan: {
    enabled: true,
    monthlyAmountCny: initialPersonaState.monthlyContribution,
    nextRunDate: '2026-04-15',
    paused: false,
    skippedNext: false,
    inFlightAmountCny: 0,
    catchUpAllowed: false,
  },
  sessionToken: null,
  activeHouseholdId: null,
  activeAccountId: null,
  households: [],
  accountSnapshot: null,
  clockAt: '2026-04-01T09:30:00+08:00',
  computeSource: 'local_preview',
  lastRunId: null,
  selectedBillId: null,
  simulationInitialTab: 'closed-loop',
  activeGoalVersion: 1,
  activeGoalId: initialPersonaState.goals[0]?.id ?? null,

  ...initialPersonaState,

  toggleTheme: () =>
    set((state) => {
      const next: ThemeMode = state.theme === 'dark' ? 'light' : 'dark';
      applyThemeToDocument(next);
      return { theme: next };
    }),

  setTheme: (theme) => {
    applyThemeToDocument(theme);
    set({ theme });
  },

  toggleCurrency: () =>
    set((state) => ({
      currency: state.currency === 'CNY' ? 'USD' : 'CNY',
    })),

  setCurrency: (currency) => set({ currency }),

  setActivePage: (activePage) => set({ activePage }),

  setCopilotOpen: (copilotOpen) => set({ copilotOpen }),

  toggleCopilot: () => set((state) => ({ copilotOpen: !state.copilotOpen })),

  setCommandOpen: (commandOpen) => set({ commandOpen }),

  toggleCommand: () => set((state) => ({ commandOpen: !state.commandOpen })),

  setBackendConnected: (backendConnected) =>
    set((state) => ({
      backendConnected,
      computeSource: backendConnected
        ? state.computeSource === 'backend_offline'
          ? 'backend_quant'
          : state.computeSource
        : 'backend_offline',
    })),

  setPortalRole: (portalRole) => {
    activeSessionSeq += 1;
    set({
      portalRole,
      sessionToken: null,
      activeHouseholdId: null,
      activeAccountId: null,
      households: [],
      accountSnapshot: null,
      selectedBillId: null,
    });
    void get().initLedgerSession(portalRole);
  },

  setAccountScope: (accountScope) => {
    set({ accountScope });
  },

  applyDemoStartingPoint: (seedId) => {
    const nowIso = new Date().toISOString();
    if (seedId === 'zero_start') {
      const zeroWeights = { ...PERSONA_MAP['nextgen-global'].seededTargetWeights };
      const starterGoal: FinancialGoal = {
        id: `goal-zero-${Date.now()}`,
        nameCn: '首笔应急与起步目标',
        category: 'wealth',
        targetAmountCny: 3000,
        currentAllocatedCny: 500,
        monthlyContributionCny: 300,
        horizonYears: 1,
        priority: 'essential',
      };
      const emptyPlan = computeRebalancePlan({
        currentWeights: zeroWeights,
        targetWeights: zeroWeights,
        totalCapital: 500,
        taxLots: [],
        mode: 'cash-inflow',
        cashInflowCny: 500,
        driftThreshold: DEFAULT_DRIFT_THRESHOLD,
        marginalTaxRate: DEFAULT_MARGINAL_TAX_RATE,
      });
      set({
        activeDemoSeed: seedId,
        accountScope: 'personal',
        totalCapital: 500,
        monthlyContribution: 300,
        holdingsLots: [],
        ledgerTransactions: [],
        goals: [starterGoal],
        activeGoalId: starterGoal.id,
        activeGoalVersion: get().activeGoalVersion + 1,
        rebalancePlan: emptyPlan,
        autoSavingsPlan: {
          enabled: false,
          monthlyAmountCny: 300,
          nextRunDate: '2026-05-01',
          paused: false,
          skippedNext: false,
          inFlightAmountCny: 0,
          catchUpAllowed: false,
        },
        selectedBillId: null,
        lastRebalancedAt: null,
      });
      return;
    }
    if (seedId === 'blank_missing') {
      const zeroWeights = { ...PERSONA_MAP['affluent-growth'].seededTargetWeights };
      const emptyPlan = computeRebalancePlan({
        currentWeights: zeroWeights,
        targetWeights: zeroWeights,
        totalCapital: 0,
        taxLots: [],
        mode: 'full',
        cashInflowCny: 0,
        driftThreshold: DEFAULT_DRIFT_THRESHOLD,
        marginalTaxRate: DEFAULT_MARGINAL_TAX_RATE,
      });
      set({
        activeDemoSeed: seedId,
        accountScope: 'personal',
        totalCapital: 0,
        monthlyContribution: 0,
        holdingsLots: [],
        ledgerTransactions: [],
        goals: [],
        activeGoalId: null,
        activeGoalVersion: get().activeGoalVersion + 1,
        rebalancePlan: emptyPlan,
        autoSavingsPlan: {
          enabled: false,
          monthlyAmountCny: 0,
          nextRunDate: '待设置',
          paused: true,
          skippedNext: false,
          inFlightAmountCny: 0,
          catchUpAllowed: false,
        },
        selectedBillId: null,
        lastRebalancedAt: nowIso,
      });
      return;
    }
    const mapSeedToPersona: Record<
      Exclude<DemoStartingPointId, 'zero_start' | 'blank_missing'>,
      { personaId: PersonaId; scope: AccountScope }
    > = {
      su_yan: { personaId: 'nextgen-global', scope: 'personal' },
      lin_zhixing: { personaId: 'affluent-growth', scope: 'authorized_family' },
      chen_qiming: { personaId: 'hnw-private', scope: 'authorized_family' },
      zhou_wanqing: { personaId: 'retirement-preservation', scope: 'personal' },
    };
    const cfg = mapSeedToPersona[seedId];
    const fresh = buildPersonaState(cfg.personaId);
    personaStateCache[cfg.personaId] = fresh;
    set({
      ...fresh,
      activeDemoSeed: seedId,
      accountScope: cfg.scope,
      selectedBillId: null,
      copilotLoading: false,
      activeGoalId: fresh.goals[0]?.id ?? null,
      autoSavingsPlan: {
        enabled: true,
        monthlyAmountCny: fresh.monthlyContribution,
        nextRunDate: '2026-04-15',
        paused: false,
        skippedNext: false,
        inFlightAmountCny: 0,
        catchUpAllowed: false,
      },
    });
  },

  pauseAutoSavingsPlan: () =>
    set((state) => ({
      autoSavingsPlan: {
        ...state.autoSavingsPlan,
        paused: true,
        skippedNext: true,
      },
    })),

  skipNextAutoSavings: () =>
    set((state) => ({
      autoSavingsPlan: {
        ...state.autoSavingsPlan,
        skippedNext: true,
      },
    })),

  resumeAutoSavingsPlan: () =>
    set((state) => ({
      autoSavingsPlan: {
        ...state.autoSavingsPlan,
        enabled: true,
        paused: false,
        skippedNext: false,
      },
    })),

  setComputeSource: (computeSource, runId) =>
    set((state) => ({
      computeSource,
      lastRunId: runId !== undefined ? runId : state.lastRunId,
    })),

  initLedgerSession: async (roleOverride) => {
    const role = roleOverride ?? get().portalRole;
    const seq = ++activeSessionSeq;
    const issued = await issueSessionApi({
      principal: `web-${role}-demo`,
      role,
    });
    if (seq !== activeSessionSeq) return false;
    if (!issued.ok) {
      set({
        backendConnected: false,
        computeSource: 'backend_offline',
      });
      return false;
    }
    const token = issued.data.token;
    set({
      sessionToken: token,
      backendConnected: true,
      computeSource: 'backend_quant',
      lastRunId: issued.requestId,
    });

    const listRes = await listHouseholdsApi({ token });
    if (seq !== activeSessionSeq) return false;
    const normalizedHouseholds: LedgerHouseholdSummary[] = listRes.ok
      ? listRes.data.households.map((h) => ({
          ...h,
          account_id: h.account_id || h.accounts?.[0]?.account_id || '',
          clock_at: h.clock_at ?? h.accounts?.[0]?.clock_at,
          account_version: h.account_version ?? h.accounts?.[0]?.account_version,
        }))
      : [];
    const usableHouseholds = normalizedHouseholds.filter((h) => Boolean(h.account_id));

    if (listRes.ok && usableHouseholds.length > 0) {
      const first = usableHouseholds[0];
      const currentAccId = get().activeAccountId;
      const matched =
        (currentAccId ? usableHouseholds.find((h) => h.account_id === currentAccId) : undefined) ??
        first;
      set({
        households: usableHouseholds,
        activeHouseholdId: matched.household_id,
        activeAccountId: matched.account_id,
      });
      await get().refreshAccountSnapshot(matched.account_id);
    } else if (listRes.ok) {
      const created = await createHouseholdApi(
        { template_id: 'H_BASE', name: PERSONA_MAP[get().activePersonaId].nameCn },
        { token }
      );
      if (seq !== activeSessionSeq) return false;
      if (created.ok) {
        const snap = created.data.snapshot;
        set({
          activeHouseholdId: created.data.household_id,
          activeAccountId: created.data.account_id,
          accountSnapshot: snap,
          clockAt: snap.clock_at ?? snap.as_of ?? get().clockAt,
          households: [
            {
              household_id: created.data.household_id,
              account_id: created.data.account_id,
              name: snap.name ?? PERSONA_MAP[get().activePersonaId].nameCn,
              clock_at: snap.clock_at ?? snap.as_of,
              account_version: snap.account_version,
            },
          ],
        });
      }
    }
    return true;
  },

  refreshAccountSnapshot: async (accountIdOverride) => {
    const state = get();
    const seq = activeSessionSeq;
    const accId = accountIdOverride ?? state.activeAccountId;
    if (!accId || !state.sessionToken) return null;
    const res = await getAccountSnapshotApi(accId, { token: state.sessionToken });
    if (seq !== activeSessionSeq) return null;
    if (!res.ok) {
      if (res.error.httpStatus === 0) {
        set({ backendConnected: false, computeSource: 'backend_offline' });
      }
      return null;
    }
    set({
      accountSnapshot: res.data,
      activeHouseholdId: res.data.household_id ?? state.activeHouseholdId,
      activeAccountId: res.data.account_id ?? accId,
      clockAt: res.data.clock_at ?? res.data.as_of ?? state.clockAt,
      computeSource: 'backend_quant',
      lastRunId: res.requestId,
    });
    return res.data;
  },

  createHousehold: async (payload) => {
    let token = get().sessionToken;
    if (!token) {
      await get().initLedgerSession();
      token = get().sessionToken;
    }
    if (!token) {
      return {
        ok: false,
        requestId: 'offline',
        messageCn: '后端账本服务当前离线，无法新建持久化家庭账户。',
      };
    }
    const res = await createHouseholdApi(payload, { token });
    if (!res.ok) {
      return {
        ok: false,
        requestId: res.requestId,
        messageCn: `${res.error.messageCn} (请求号: ${res.requestId})`,
      };
    }
    const snap = res.data.snapshot;
    set((state) => ({
      activeHouseholdId: res.data.household_id,
      activeAccountId: res.data.account_id,
      accountSnapshot: snap,
      selectedBillId: null,
      clockAt: snap.clock_at ?? snap.as_of ?? state.clockAt,
      lastRunId: res.requestId,
      households: [
        {
          household_id: res.data.household_id,
          account_id: res.data.account_id,
          name: snap.name ?? payload.name ?? '新建家庭账户',
          clock_at: snap.clock_at ?? snap.as_of,
          account_version: snap.account_version,
        },
        ...state.households.filter((h) => h.account_id !== res.data.account_id),
      ],
    }));
    return {
      ok: true,
      accountId: res.data.account_id,
      requestId: res.requestId,
      messageCn: `已新建家庭账户 ${snap.name ?? res.data.account_id} (请求号: ${res.requestId})`,
    };
  },

  selectBillForAction: (billId, targetPage) =>
    set((state) => ({
      selectedBillId: billId,
      activePage: targetPage ?? state.activePage,
    })),

  setSimulationInitialTab: (simulationInitialTab) => set({ simulationInitialTab }),

  navigateToGoalSimulation: (goalId) =>
    set((state) => {
      const target = state.goals.find((g) => g.id === goalId);
      if (!target) {
        return {
          simulationInitialTab: 'monte-carlo',
          activePage: 'simulation',
        };
      }
      const nextMcParams: MonteCarloParams = {
        ...state.mcParams,
        goalAmount: target.targetAmountCny,
        horizonYears: Math.max(1, target.horizonYears),
      };
      const monteCarloResult = runMonteCarloSimulation(state.targetWeights, nextMcParams);
      return {
        activeGoalId: goalId,
        mcParams: nextMcParams,
        monteCarloResult,
        simulationInitialTab: 'monte-carlo',
        activePage: 'simulation',
      };
    }),

  submitUnifiedProposalFlow: async (params) => {
    let token = get().sessionToken;
    let accountId = get().activeAccountId;
    if (!token || !accountId) {
      await get().initLedgerSession();
      token = get().sessionToken;
      accountId = get().activeAccountId;
    }
    if (!token || !accountId) {
      return {
        ok: false,
        requestId: 'offline',
        messageCn: '后端账本服务离线，已禁止绕过审核确认流程直接采纳方案。',
      };
    }

    const candidateBillId = params?.billId ?? get().selectedBillId ?? undefined;
    const realBills = get().accountSnapshot?.bills ?? [];
    const validBillId =
      candidateBillId &&
      !candidateBillId.startsWith('demo-') &&
      realBills.some((b) => b.bill_id === candidateBillId)
        ? candidateBillId
        : undefined;

    const propRes = await createProposalApi(
      accountId,
      {
        bill_id: validBillId,
        payment_fact_confirmed: true,
      },
      { token }
    );
    if (!propRes.ok) {
      return {
        ok: false,
        requestId: propRes.requestId,
        messageCn: `创建提案草案失败：${propRes.error.messageCn} (请求号: ${propRes.requestId})`,
      };
    }
    const proposal = propRes.data.proposal as Record<string, unknown> | undefined;
    const proposalId = String(proposal?.proposal_id ?? propRes.resourceId ?? '');
    const options = Array.isArray(proposal?.options)
      ? (proposal.options as Array<Record<string, unknown>>)
      : [];
    const realOptionIds = options
      .map((o) => String(o.option_id ?? ''))
      .filter((id) => id.length > 0);
    if (realOptionIds.length === 0) {
      return {
        ok: false,
        proposalId,
        requestId: propRes.requestId,
        messageCn: `提案草案 ${proposalId} 未返回可复核选项，无法继续提交复核。`,
      };
    }

    // Resolve dynamic backend option_id (never pass synthetic UI IDs like OPT_BUY_FIRST to /review!)
    let chosenOptionId = realOptionIds[0];
    if (params?.optionId && realOptionIds.includes(params.optionId)) {
      chosenOptionId = params.optionId;
    } else if (params?.optionId === 'OPT_HOLD') {
      const holdOpt = options.find((o) =>
        String(o.kind ?? o.action ?? o.label_cn ?? o.title ?? '').toLowerCase().includes('hold') ||
        String(o.label_cn ?? o.title ?? '').includes('保持现状')
      );
      if (holdOpt?.option_id) chosenOptionId = String(holdOpt.option_id);
    } else if (params?.optionId === 'OPT_SELL_REDEEM') {
      const sellOpt = options.find((o) =>
        String(o.kind ?? o.action ?? '').toLowerCase().includes('redeem') ||
        String(o.kind ?? o.action ?? '').toLowerCase().includes('sell')
      );
      if (sellOpt?.option_id) chosenOptionId = String(sellOpt.option_id);
    }

    const revRes = await reviewProposalOptionApi(
      proposalId,
      { option_id: chosenOptionId, decision: 'APPROVED' },
      { token }
    );
    if (!revRes.ok) {
      return {
        ok: false,
        proposalId,
        requestId: revRes.requestId,
        messageCn: `服务端独立复核未通过：${revRes.error.messageCn} (请求号: ${revRes.requestId})`,
      };
    }
    const reviewId = String(revRes.data.review_id ?? revRes.resourceId ?? '');

    const choiceRes = await recordClientChoiceApi(
      proposalId,
      {
        option_id: chosenOptionId,
        decision: params?.decision ?? 'ACCEPT',
        review_id: reviewId,
        reason: params?.reason ?? '客户确认采纳经服务端复核的目标配置方案',
      },
      { token }
    );
    if (!choiceRes.ok) {
      return {
        ok: false,
        proposalId,
        reviewId,
        requestId: choiceRes.requestId,
        messageCn: `记录客户选择失败：${choiceRes.error.messageCn} (请求号: ${choiceRes.requestId})`,
      };
    }
    await get().refreshAccountSnapshot(accountId);
    return {
      ok: true,
      proposalId,
      reviewId,
      choiceId: String(choiceRes.data.choice_id ?? choiceRes.resourceId ?? ''),
      requestId: choiceRes.requestId,
      messageCn: `已通过统一提案→复核(${reviewId})→确认(${choiceRes.resourceId})闭环（非实盘交易）`,
    };
  },

  switchPersona: (personaId) => {
    const state = get();
    if (personaId === state.activePersonaId) return;
    // T030: Invalidate any in-flight Copilot request from outgoing household so late responses are discarded
    activeChatReqSeq += 1;
    // T006: Persist outgoing persona slice in cache so switching accounts never wipes trades/fees/goals/chat
    personaStateCache[state.activePersonaId] = extractPersonaSlice(state);
    const cached = personaStateCache[personaId];
    const nextState = cached ?? buildPersonaState(personaId);
    if (!cached) {
      personaStateCache[personaId] = nextState;
    }
    set({
      ...nextState,
      copilotLoading: false,
      selectedBillId: null,
      activeGoalId: nextState.goals[0]?.id ?? null,
    });
    if (state.activeAccountId && state.sessionToken) {
      void get().refreshAccountSnapshot(state.activeAccountId);
    }
  },

  resetDemoPersona: (personaIdOverride) => {
    const targetId = personaIdOverride ?? get().activePersonaId;
    const fresh = buildPersonaState(targetId);
    personaStateCache[targetId] = fresh;
    if (targetId === get().activePersonaId) {
      set({
        ...fresh,
        activeGoalId: fresh.goals[0]?.id ?? null,
      });
    }
  },

  setActiveEngine: (activeEngine) => set({ activeEngine }),

  setRiskDnaOverrideScore: (score) =>
    set((state) => {
      const clamped = score === null ? null : Math.max(1, Math.min(100, Math.round(score)));
      const effectiveRiskScore = clamped ?? state.riskDnaResult.score;
      const mvoResult = computeMvoAnalysis({ riskDnaScore: effectiveRiskScore });
      const blResult = computeBlackLitterman({
        views: state.blViews,
        riskDnaScore: effectiveRiskScore,
      });
      return {
        riskDnaOverrideScore: clamped,
        effectiveRiskScore,
        mvoResult,
        blResult,
      };
    }),

  applyTargetWeights: (weights, engine) =>
    set((state) => {
      // Normalize cleanly so sum = 1.0
      const sum = ASSETS.reduce((acc, a) => acc + Math.max(0, weights[a.id] ?? 0), 0);
      const normalized = {} as WeightMap;
      for (const a of ASSETS) {
        normalized[a.id] = sum > 0 ? Number((Math.max(0, weights[a.id] ?? 0) / sum).toFixed(6)) : 0.1;
      }

      const targetMetrics = computePortfolioMetrics(normalized);
      const rebalancePlan = computeRebalancePlan({
        currentWeights: state.currentWeights,
        targetWeights: normalized,
        totalCapital: state.totalCapital,
        taxLots: state.holdingsLots,
        mode: state.rebalanceMode,
        cashInflowCny: state.rebalanceCashInflow,
        driftThreshold: state.driftThreshold,
        marginalTaxRate: state.marginalTaxRate,
      });
      const monteCarloResult = runMonteCarloSimulation(normalized, state.mcParams);

      return {
        targetWeights: normalized,
        activeEngine: engine ?? state.activeEngine,
        targetMetrics,
        rebalancePlan,
        monteCarloResult,
      };
    }),

  setTotalCapital: (capital) =>
    set((state) => {
      // U8: Preserve small principals verbatim (e.g. ¥500) without inflating to ¥50,000
      const safeCap = Math.max(0, Math.round(capital));
      const scale = state.totalCapital > 0 ? safeCap / state.totalCapital : 1;
      const holdingsLots = state.holdingsLots.map((lot) => {
        const currentValueCny = Math.round(lot.currentValueCny * scale);
        const costBasisCny = Math.round(lot.costBasisCny * scale);
        const unrealizedPnlCny = currentValueCny - costBasisCny;
        const asset = ASSET_MAP[lot.assetId];
        return {
          ...lot,
          currentValueCny,
          costBasisCny,
          unrealizedPnlCny,
          unrealizedPnlPct: costBasisCny > 0 ? unrealizedPnlCny / costBasisCny : 0,
          shares: Number((currentValueCny / asset.unitPriceCny).toFixed(2)),
        };
      });
      const mcParams = { ...state.mcParams, initialCapital: safeCap };
      const stressResults = runAllStressTests(state.currentWeights, safeCap);
      const rebalancePlan = computeRebalancePlan({
        currentWeights: state.currentWeights,
        targetWeights: state.targetWeights,
        totalCapital: safeCap,
        taxLots: holdingsLots,
        mode: state.rebalanceMode,
        cashInflowCny: state.rebalanceCashInflow,
        driftThreshold: state.driftThreshold,
        marginalTaxRate: state.marginalTaxRate,
      });
      const monteCarloResult = runMonteCarloSimulation(state.targetWeights, mcParams);

      return {
        totalCapital: safeCap,
        holdingsLots,
        mcParams,
        stressResults,
        rebalancePlan,
        monteCarloResult,
      };
    }),

  setRebalanceMode: (rebalanceMode) =>
    set((state) => ({
      rebalanceMode,
      rebalancePlan: computeRebalancePlan({
        currentWeights: state.currentWeights,
        targetWeights: state.targetWeights,
        totalCapital: state.totalCapital,
        taxLots: state.holdingsLots,
        mode: rebalanceMode,
        cashInflowCny: state.rebalanceCashInflow,
        driftThreshold: state.driftThreshold,
        marginalTaxRate: state.marginalTaxRate,
      }),
    })),

  setRebalanceCashInflow: (amount) =>
    set((state) => {
      const rebalanceCashInflow = Math.max(0, Math.round(amount));
      return {
        rebalanceCashInflow,
        rebalancePlan: computeRebalancePlan({
          currentWeights: state.currentWeights,
          targetWeights: state.targetWeights,
          totalCapital: state.totalCapital,
          taxLots: state.holdingsLots,
          mode: state.rebalanceMode,
          cashInflowCny: rebalanceCashInflow,
          driftThreshold: state.driftThreshold,
          marginalTaxRate: state.marginalTaxRate,
        }),
      };
    }),

  setDriftThreshold: (threshold) =>
    set((state) => {
      const driftThreshold = Math.max(0.01, Math.min(0.1, threshold));
      return {
        driftThreshold,
        rebalancePlan: computeRebalancePlan({
          currentWeights: state.currentWeights,
          targetWeights: state.targetWeights,
          totalCapital: state.totalCapital,
          taxLots: state.holdingsLots,
          mode: state.rebalanceMode,
          cashInflowCny: state.rebalanceCashInflow,
          driftThreshold,
          marginalTaxRate: state.marginalTaxRate,
        }),
      };
    }),

  setMarginalTaxRate: (rate) =>
    set((state) => {
      const marginalTaxRate = Math.max(0.1, Math.min(0.35, rate));
      return {
        marginalTaxRate,
        rebalancePlan: computeRebalancePlan({
          currentWeights: state.currentWeights,
          targetWeights: state.targetWeights,
          totalCapital: state.totalCapital,
          taxLots: state.holdingsLots,
          mode: state.rebalanceMode,
          cashInflowCny: state.rebalanceCashInflow,
          driftThreshold: state.driftThreshold,
          marginalTaxRate,
        }),
      };
    }),

  executeRebalance: (modeOverride, cashInflowOverride) => {
    const state = get();
    const mode = modeOverride ?? state.rebalanceMode;
    const inflow =
      mode === 'cash-inflow' ? Math.max(0, cashInflowOverride ?? state.rebalanceCashInflow) : 0;

    const plan = computeRebalancePlan({
      currentWeights: state.currentWeights,
      targetWeights: state.targetWeights,
      totalCapital: state.totalCapital,
      taxLots: state.holdingsLots,
      mode,
      cashInflowCny: inflow,
      driftThreshold: state.driftThreshold,
      marginalTaxRate: state.marginalTaxRate,
    });

    if (plan.orders.length === 0) {
      return { executedOrders: 0, rejectedOrders: 0, newTotalDrift: plan.totalDrift };
    }

    // T010: Respect min-lot rule (¥1,000 minimum lot) — never forcibly align holdings to postRebalanceWeights!
    const MIN_LOT_CNY = 1000;
    const acceptedOrders = plan.orders.filter((o) => Math.abs(o.amountCny) >= MIN_LOT_CNY);
    const rejectedOrders = plan.orders.length - acceptedOrders.length;

    if (acceptedOrders.length === 0) {
      return { executedOrders: 0, rejectedOrders, newTotalDrift: plan.totalDrift };
    }

    const nowIso = new Date().toISOString();
    const lotMap = new Map(state.holdingsLots.map((l) => [l.assetId, { ...l }]));
    let totalFeesCny = 0;

    for (const order of acceptedOrders) {
      const existing = lotMap.get(order.assetId);
      const signedDelta = order.action === 'BUY' ? order.amountCny : -order.amountCny;
      totalFeesCny += order.estimatedFeeCny;
      const asset = ASSET_MAP[order.assetId];
      if (existing) {
        const nextVal = Math.max(0, Math.round(existing.currentValueCny + signedDelta));
        let newCostBasis = existing.costBasisCny;
        if (signedDelta > 0) {
          newCostBasis = existing.costBasisCny + signedDelta;
        } else if (existing.currentValueCny > 0) {
          const keepRatio = Math.max(0, nextVal / existing.currentValueCny);
          newCostBasis = Math.round(existing.costBasisCny * keepRatio);
        }
        const unrealizedPnlCny = nextVal - newCostBasis;
        lotMap.set(order.assetId, {
          ...existing,
          currentValueCny: nextVal,
          costBasisCny: newCostBasis,
          unrealizedPnlCny,
          unrealizedPnlPct: newCostBasis > 0 ? unrealizedPnlCny / newCostBasis : 0,
          shares: Number((nextVal / asset.unitPriceCny).toFixed(2)),
        });
      } else if (signedDelta > 0) {
        lotMap.set(order.assetId, {
          id: `lot-${state.activePersonaId}-${order.assetId.toLowerCase()}`,
          assetId: order.assetId,
          ticker: asset.ticker,
          acquiredDate: nowIso.slice(0, 10),
          shares: Number((signedDelta / asset.unitPriceCny).toFixed(2)),
          costBasisCny: signedDelta,
          currentValueCny: signedDelta,
          unrealizedPnlCny: 0,
          unrealizedPnlPct: 0,
          holdingDays: 0,
          harvested: false,
        });
      }
    }

    const newLots = Array.from(lotMap.values()).filter((l) => l.currentValueCny > 0);
    const actualHoldingsSum = newLots.reduce((acc, l) => acc + l.currentValueCny, 0);
    const newTotalCapital = Math.max(1, actualHoldingsSum - Math.round(totalFeesCny));
    const newCurrentWeights = {} as WeightMap;
    for (const asset of ASSETS) {
      const lot = lotMap.get(asset.id);
      newCurrentWeights[asset.id] =
        actualHoldingsSum > 0 && lot ? Number((lot.currentValueCny / actualHoldingsSum).toFixed(6)) : 0;
    }

    const newLedgerEntries: LedgerTransaction[] = acceptedOrders.map((order, idx) => ({
      id: makeTxId(mode === 'cash-inflow' ? 'CI' : 'RB', idx + 1),
      timestamp: nowIso,
      type:
        mode === 'cash-inflow'
          ? 'CASH_INFLOW'
          : order.action === 'BUY'
            ? 'REBALANCE_BUY'
            : 'REBALANCE_SELL',
      assetId: order.assetId,
      ticker: order.ticker,
      amountCny: order.amountCny,
      shares: order.estimatedShares,
      feeCny: order.estimatedFeeCny,
      noteCn:
        mode === 'cash-inflow'
          ? `现金流无摩擦再平衡注入 · ${order.ticker} 权重 ${(order.preWeight * 100).toFixed(1)}% → ${(order.postWeight * 100).toFixed(1)}%`
          : `智能纪律再平衡${order.action === 'BUY' ? '补仓买入' : '超配减仓'} · 权重 ${(order.preWeight * 100).toFixed(1)}% → ${(order.postWeight * 100).toFixed(1)}%`,
      status: 'EXECUTED_PAPER',
    }));

    const currentMetrics = computePortfolioMetrics(newCurrentWeights);
    const stressResults = runAllStressTests(newCurrentWeights, newTotalCapital);
    const updatedPlan = computeRebalancePlan({
      currentWeights: newCurrentWeights,
      targetWeights: state.targetWeights,
      totalCapital: newTotalCapital,
      taxLots: newLots,
      mode: state.rebalanceMode,
      cashInflowCny: state.rebalanceCashInflow,
      driftThreshold: state.driftThreshold,
      marginalTaxRate: state.marginalTaxRate,
    });
    const mcParams =
      inflow > 0 ? { ...state.mcParams, initialCapital: newTotalCapital } : state.mcParams;
    const monteCarloResult =
      inflow > 0
        ? runMonteCarloSimulation(state.targetWeights, mcParams)
        : state.monteCarloResult;

    set({
      totalCapital: newTotalCapital,
      currentWeights: newCurrentWeights,
      holdingsLots: newLots,
      ledgerTransactions: [...newLedgerEntries, ...state.ledgerTransactions],
      lastRebalancedAt: nowIso,
      currentMetrics,
      stressResults,
      rebalancePlan: updatedPlan,
      mcParams,
      monteCarloResult,
    });

    return {
      executedOrders: newLedgerEntries.length,
      rejectedOrders,
      newTotalDrift: updatedPlan.totalDrift,
    };
  },

  executeTlhHarvest: (lotId) => {
    const state = get();
    const eligible = state.rebalancePlan.tlhOpportunities.filter(
      (opp) => !opp.isLocked && (!lotId || opp.lotId === lotId)
    );
    if (eligible.length === 0) {
      return { harvestedCount: 0, taxSavedCny: 0 };
    }

    const nowIso = new Date().toISOString();
    const lockUntil = addDaysIso(30);
    const oppByLotId = new Map(eligible.map((o) => [o.lotId, o]));

    let totalTaxSaved = 0;
    const newLedgerEntries: LedgerTransaction[] = [];

    const updatedLots = state.holdingsLots.map((lot) => {
      const opp = oppByLotId.get(lot.id);
      if (!opp) return lot;

      totalTaxSaved += opp.estimatedTaxSavingsCny;
      const asset = ASSET_MAP[lot.assetId];
      newLedgerEntries.push({
        id: makeTxId('TLH', newLedgerEntries.length + 1),
        timestamp: nowIso,
        type: 'TLH_HARVEST',
        assetId: lot.assetId,
        ticker: lot.ticker,
        substituteTicker: opp.substitute.ticker,
        amountCny: lot.currentValueCny,
        shares: lot.shares,
        feeCny: Number((lot.currentValueCny * TRANSACTION_FEE_RATE).toFixed(2)),
        taxSavedCny: opp.estimatedTaxSavingsCny,
        noteCn: `TLH 税务亏损收割：卖出 ${lot.ticker} 同步买入 ${opp.substitute.ticker} (r=${opp.substitute.correlation.toFixed(3)})，30天防洗售锁定至 ${lockUntil}`,
        status: 'EXECUTED_PAPER',
      });

      return {
        ...lot,
        costBasisCny: lot.currentValueCny,
        unrealizedPnlCny: 0,
        unrealizedPnlPct: 0,
        harvested: true,
        washSaleLockedUntil: lockUntil,
        substitutedWith: opp.substitute.ticker,
        ticker: opp.substitute.ticker,
        shares: Number((lot.currentValueCny / asset.unitPriceCny).toFixed(2)),
      };
    });

    const updatedPlan = computeRebalancePlan({
      currentWeights: state.currentWeights,
      targetWeights: state.targetWeights,
      totalCapital: state.totalCapital,
      taxLots: updatedLots,
      mode: state.rebalanceMode,
      cashInflowCny: state.rebalanceCashInflow,
      driftThreshold: state.driftThreshold,
      marginalTaxRate: state.marginalTaxRate,
    });

    set({
      holdingsLots: updatedLots,
      harvestedTaxTotal: state.harvestedTaxTotal + totalTaxSaved,
      ledgerTransactions: [...newLedgerEntries, ...state.ledgerTransactions],
      rebalancePlan: updatedPlan,
    });

    return { harvestedCount: newLedgerEntries.length, taxSavedCny: totalTaxSaved };
  },

  updateRiskDna: (partialAnswers, applyRecommendedTarget = false) =>
    set((state) => {
      const riskDnaAnswers: RiskDnaAnswers = {
        ...state.riskDnaAnswers,
        ...partialAnswers,
      };
      const riskDnaResult = evaluateRiskDna(riskDnaAnswers);
      const effectiveRiskScore = riskDnaResult.score;
      const mvoResult = computeMvoAnalysis({ riskDnaScore: effectiveRiskScore });
      const blResult = computeBlackLitterman({
        views: state.blViews,
        riskDnaScore: effectiveRiskScore,
      });

      if (!applyRecommendedTarget) {
        return {
          riskDnaAnswers,
          riskDnaResult,
          riskDnaOverrideScore: null,
          effectiveRiskScore,
          mvoResult,
          blResult,
        };
      }

      const targetWeights = { ...riskDnaResult.recommendedWeights };
      const targetMetrics = computePortfolioMetrics(targetWeights);
      const rebalancePlan = computeRebalancePlan({
        currentWeights: state.currentWeights,
        targetWeights,
        totalCapital: state.totalCapital,
        taxLots: state.holdingsLots,
        mode: state.rebalanceMode,
        cashInflowCny: state.rebalanceCashInflow,
        driftThreshold: state.driftThreshold,
        marginalTaxRate: state.marginalTaxRate,
      });
      const monteCarloResult = runMonteCarloSimulation(targetWeights, state.mcParams);

      return {
        riskDnaAnswers,
        riskDnaResult,
        riskDnaOverrideScore: null,
        effectiveRiskScore,
        targetWeights,
        targetMetrics,
        mvoResult,
        blResult,
        rebalancePlan,
        monteCarloResult,
      };
    }),

  addGoal: (goal) =>
    set((state) => ({
      activeGoalVersion: state.activeGoalVersion + 1,
      goals: [
        ...state.goals,
        {
          ...goal,
          id: `goal-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
        },
      ],
    })),

  updateGoal: (goalId, patch) =>
    set((state) => ({
      activeGoalVersion: state.activeGoalVersion + 1,
      goals: state.goals.map((g) => (g.id === goalId ? { ...g, ...patch } : g)),
    })),

  removeGoal: (goalId) =>
    set((state) => ({
      activeGoalVersion: state.activeGoalVersion + 1,
      goals: state.goals.filter((g) => g.id !== goalId),
    })),

  updateBlView: (viewId, patch) =>
    set((state) => {
      const blViews = state.blViews.map((v) =>
        v.id === viewId ? { ...v, ...patch } : v
      );
      const blResult = computeBlackLitterman({
        views: blViews,
        riskDnaScore: state.effectiveRiskScore,
      });
      return { blViews, blResult };
    }),

  resetBlViews: () =>
    set((state) => {
      const blViews = cloneDefaultBlViews();
      const blResult = computeBlackLitterman({
        views: blViews,
        riskDnaScore: state.effectiveRiskScore,
      });
      return { blViews, blResult };
    }),

  updateMcParams: (patch) =>
    set((state) => {
      const mcParams: MonteCarloParams = { ...state.mcParams, ...patch };
      const monteCarloResult = runMonteCarloSimulation(state.targetWeights, mcParams);
      return {
        mcParams,
        monthlyContribution:
          patch.monthlyContribution !== undefined
            ? patch.monthlyContribution
            : state.monthlyContribution,
        monteCarloResult,
      };
    }),

  resampleMonteCarlo: () =>
    set((state) => {
      const nextSeed = ((state.mcParams.seed * 1664525 + 1013904223) >>> 0) || 987654321;
      const mcParams: MonteCarloParams = { ...state.mcParams, seed: nextSeed };
      const monteCarloResult = runMonteCarloSimulation(state.targetWeights, mcParams);
      return { mcParams, monteCarloResult };
    }),

  setSelectedStressScenario: (selectedStressScenarioId) => set({ selectedStressScenarioId }),

  sendCopilotMessage: async (text) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const state = get();
    const originPersonaId = state.activePersonaId;
    const reqSeq = ++activeChatReqSeq;
    const userMsg: CopilotMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      timestamp: new Date().toISOString(),
      contentCn: trimmed,
    };

    // Build real multi-turn conversation history (excluding welcome card without user prompt)
    const history = state.copilotMessages
      .filter((m) => m.role === 'user' || (m.role === 'assistant' && !/^(?:cio-)?welcome-/.test(m.id)))
      .slice(-12)
      .map((m) => ({
        role: m.role,
        content: m.contentCn,
      }));

    set({
      copilotMessages: [...state.copilotMessages, userMsg],
      copilotLoading: true,
    });

    try {
      const resp = await sendAgentChatApi({
        query: trimmed,
        preferBusinessReview: true,
        messages: history,
        personaId: originPersonaId,
        riskScore: state.effectiveRiskScore,
        totalCapitalCny: state.totalCapital,
        activeEngine: state.activeEngine,
        currentWeights: state.currentWeights,
        targetWeights: state.targetWeights,
        marginalTaxRate: state.marginalTaxRate,
        blViews: state.blViews,
        monthlyContributionCny: state.monthlyContribution,
        harvestedTaxTotal: state.harvestedTaxTotal,
      });

      // T030: Discard late response if user switched household/persona mid-flight
      if (get().activePersonaId !== originPersonaId || reqSeq !== activeChatReqSeq) {
        return;
      }

      const userTurns = [...history.filter(m => m.role === 'user').map(m => m.content), trimmed];
      const assistantMsg: CopilotMessage = {
        id: resp.id,
        reviewedInputs: resp.answerSource === 'business_rules'
          ? resp.businessReview?.sourceTurns.map(n => userTurns[n - 1]).filter(Boolean)
          : undefined,
        role: 'assistant',
        timestamp: resp.timestamp,
        summaryCn: resp.summaryCn,
        contentCn: resp.contentCn,
        metrics: resp.metrics,
        methodologyNoteCn: resp.methodologyNoteCn,
        actions: resp.actions,
        executionMode: resp.executionMode,
        executionBadgeCn: resp.executionBadgeCn,
        modelName: resp.modelName,
        modelAvailable: resp.modelAvailable,
        toolReceipts: resp.toolReceipts as CopilotMessage['toolReceipts'],
        evidenceIds: resp.evidenceIds,
        error: resp.error,
      };

      set((curr) => {
        if (curr.activePersonaId !== originPersonaId || reqSeq !== activeChatReqSeq) {
          return curr;
        }
        return {
          copilotMessages: [...curr.copilotMessages, assistantMsg],
          copilotLoading: false,
        };
      });
    } catch (err) {
      if (get().activePersonaId !== originPersonaId || reqSeq !== activeChatReqSeq) {
        return;
      }
      const errMsg = err instanceof Error ? err.message : String(err);
      const unavailableMsg: CopilotMessage = {
        id: `msg-err-${Date.now()}`,
        role: 'assistant',
        timestamp: new Date().toISOString(),
        summaryCn: '本地模型暂不可用：请求后端推理接口异常。',
        contentCn: `### 本地模型暂不可用\n\n请求 \`/api/agents/chat\` 失败：\`${errMsg}\`。系统未回退至静态规则模板。`,
        metrics: [
          { labelCn: '执行路径', value: '本地模型暂不可用', tone: 'crimson' },
          { labelCn: '基座模型', value: 'qwen3.5:4b', tone: 'crimson' },
        ],
        executionMode: 'model_unavailable',
        executionBadgeCn: '本地模型暂不可用',
        modelName: 'qwen3.5:4b',
        modelAvailable: false,
        error: errMsg,
      };
      set((curr) => {
        if (curr.activePersonaId !== originPersonaId || reqSeq !== activeChatReqSeq) {
          return curr;
        }
        return {
          copilotMessages: [...curr.copilotMessages, unavailableMsg],
          copilotLoading: false,
        };
      });
    }
  },

  executeCopilotAction: (action) => {
    // A chat candidate is a link to review, never an execution command.
    if (action.executed || action.candidateOnly || action.requiresReviewAndChoice) return;
    const state = get();
    let confirmationNote = '';

    switch (action.type) {
      case 'APPLY_REBALANCE': {
        const res = state.executeRebalance('full');
        confirmationNote = `已为您执行标准完全再平衡（完成 ${res.executedOrders} 笔订单，组合总漂移已归零至 ${(res.newTotalDrift * 100).toFixed(2)}%），完整流水已写入 Execution Ledger。`;
        break;
      }
      case 'APPLY_BL_OPTIMAL': {
        state.applyTargetWeights(state.blResult.posteriorWeights, 'black-litterman');
        confirmationNote = `已将当前 Black-Litterman 宏观观点后验权重设为全站目标策略（预期年化 ${(state.blResult.metrics.expectedReturn * 100).toFixed(2)}%，夏普 ${state.blResult.metrics.sharpe.toFixed(2)}）。`;
        break;
      }
      case 'APPLY_RISK_PARITY': {
        state.applyTargetWeights(state.riskParityResult.weights, 'risk-parity');
        confirmationNote = `已切换并应用全天候风险平价（Risk Parity ERC）目标策略，组合年化波动率优化至 ${(state.riskParityResult.metrics.volatility * 100).toFixed(2)}%，分散化比率达 ${state.riskParityResult.metrics.diversificationRatio.toFixed(2)}x。`;
        break;
      }
      case 'HARVEST_TAX_LOSS': {
        const res = state.executeTlhHarvest();
        confirmationNote =
          res.harvestedCount > 0
            ? `已完成 ${res.harvestedCount} 笔 TLH 税务亏损收割换仓，锁定节税 ¥${res.taxSavedCny.toLocaleString('en-US')}，并自动开启 30 天防洗售锁定期。`
            : '当前所有可用浮亏批次均已处于收割/防洗售锁定期。';
        break;
      }
      case 'NAVIGATE_SIMULATION': {
        state.setActivePage('simulation');
        state.setCopilotOpen(false);
        confirmationNote = '已为您跳转至蒙特卡洛推演与压力测试实验室。';
        break;
      }
      case 'SWITCH_DEFENSIVE': {
        const defensiveWeights: WeightMap = {
          US_EQ: 0.14,
          US_TECH: 0.06,
          CN_A: 0.07,
          HK_TECH: 0.03,
          DEV_INTL: 0.06,
          US_BOND: 0.2,
          CN_BOND: 0.22,
          GOLD: 0.14,
          REITS: 0.04,
          CASH: 0.04,
        };
        state.applyTargetWeights(defensiveWeights, 'mvo');
        confirmationNote =
          '已启用抗滞胀防御护城河配置（黄金 14% + 中美主权国债 42%），极端危机回撤已大幅收窄，可前往再平衡中心一键调仓。';
        break;
      }
      case 'BOOST_MONTHLY_SIP': {
        const extra = Number(action.payload?.extraMonthly ?? 3000);
        const nextMonthly = state.mcParams.monthlyContribution + extra;
        state.updateMcParams({ monthlyContribution: nextMonthly });
        const updatedProb = get().monteCarloResult.goalAchievementProbability;
        confirmationNote = `已将月度定投提升至 ¥${nextMonthly.toLocaleString('en-US')}/月，蒙特卡洛目标达成概率已刷新为 ${updatedProb.toFixed(1)}%。`;
        break;
      }
    }

    // Mark action button executed & append confirmation entry
    set((curr) => ({
      copilotMessages: [
        ...curr.copilotMessages.map((msg) =>
          msg.actions
            ? {
                ...msg,
                actions: msg.actions.map((a) =>
                  a.id === action.id ? { ...a, executed: true } : a
                ),
              }
            : msg
        ),
        {
          id: `cio-exec-${Date.now()}`,
          role: 'assistant' as const,
          timestamp: new Date().toISOString(),
          summaryCn: '策略指令已实时执行并全站同步',
          contentCn: confirmationNote,
        },
      ],
    }));
  },

  clearCopilotHistory: () => {
    activeChatReqSeq++;
    set((state) => ({
      copilotLoading: false,
      copilotMessages: [createInitialCopilotWelcomeMessage(buildCopilotContext(state))],
    }));
  },
}));

// A persona can be used in several accounts. Never feed another account's
// conversation or a previous role's review basis into the next request.
const conversationCache = new Map<string, CopilotMessage[]>();
function conversationKey(state: WealthStoreState) {
  return JSON.stringify([state.activePersonaId, state.portalRole, state.accountScope,
    state.activeHouseholdId, state.activeAccountId, state.activeDemoSeed]);
}
useWealthStore.subscribe((state, previous) => {
  if (state.activePersonaId === previous.activePersonaId &&
      state.portalRole === previous.portalRole && state.accountScope === previous.accountScope &&
      state.activeHouseholdId === previous.activeHouseholdId &&
      state.activeAccountId === previous.activeAccountId &&
      state.activeDemoSeed === previous.activeDemoSeed) return;
  const restored = conversationCache.get(conversationKey(state));
  const initialConnection = !previous.activeAccountId && state.activeAccountId &&
    previous.portalRole === state.portalRole && previous.accountScope === state.accountScope &&
    previous.activePersonaId === state.activePersonaId && previous.activeDemoSeed === state.activeDemoSeed;
  if (initialConnection && !restored) return;
  activeChatReqSeq++;
  conversationCache.set(conversationKey(previous), previous.copilotMessages);
  conversationCache.delete(conversationKey(state));
  useWealthStore.setState({
    copilotLoading: false,
    copilotMessages: restored ?? [createInitialCopilotWelcomeMessage(buildCopilotContext(state))],
  });
});
