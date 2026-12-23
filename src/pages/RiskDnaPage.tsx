import React, { useEffect, useMemo, useState } from 'react';
import NumberFlow from '@number-flow/react';
import { AnimatePresence, motion } from 'motion/react';
import type { EChartsOption } from 'echarts';
import {
  AlertTriangle,
  ArrowRight,
  Briefcase,
  Check,
  CheckCircle2,
  Clock,
  Compass,
  Crown,
  Globe2,
  GraduationCap,
  Home,
  Layers,
  Plus,
  RotateCcw,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Target,
  Trash2,
  TrendingDown,
  TrendingUp,
  Umbrella,
  Wallet,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
import { cn, LUXURY_EASE } from '@/lib/cn';
import {
  ASSETS,
  CLIENT_PERSONAS,
  PERSONA_MAP,
  USD_CNY_RATE,
} from '@/data/assets';
import {
  KYC_QUESTION_METADATA,
  computePortfolioMetrics,
  runMonteCarloSimulation,
} from '@/quant';
import { useWealthStore } from '@/store/useWealthStore';
import {
  getScopeSummary,
  runScopeProjections,
  type ScopeSummaryData,
} from '@/services/ledgerApi';
import type {
  AssetId,
  FinancialGoal,
  PersonaId,
  RiskDnaAnswers,
  RiskTierCode,
} from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  LuxurySlider,
  MetricTooltip,
  SectionHeader,
  StatusBadge,
} from '@/components/ui';
import {
  EChartContainer,
  MiniSparkline,
  formatCurrency,
  formatPercent,
  getChartTheme,
  renderLuxuryTooltipHtml,
} from '@/components/viz';

type ChoiceLevel = 1 | 2 | 3 | 4;
type GoalCategory = FinancialGoal['category'];
type GoalPriority = FinancialGoal['priority'];

const STAGGER_CONTAINER = {
  hidden: { opacity: 0 },
  show: {
    opacity: 1,
    transition: { staggerChildren: 0.05, delayChildren: 0.02 },
  },
};

const STAGGER_ITEM = {
  hidden: { opacity: 0, y: 12 },
  show: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.34, ease: LUXURY_EASE },
  },
};

const TIER_TONES: Record<RiskTierCode, 'sapphire' | 'emerald' | 'gold' | 'amber' | 'crimson'> = {
  C1: 'sapphire',
  C2: 'emerald',
  C3: 'gold',
  C4: 'amber',
  C5: 'crimson',
};

const ENVELOPE_SCENARIOS: ReadonlyArray<{
  value: ChoiceLevel;
  label: string;
  upsidePct: number;
  downsidePct: number;
  tagline: string;
}> = [
  { value: 1, label: '+5% / -4%', upsidePct: 0.05, downsidePct: -0.04, tagline: '资本保全 · 严控回撤' },
  { value: 2, label: '+9% / -10%', upsidePct: 0.09, downsidePct: -0.1, tagline: '攻守兼备 · 温和波动' },
  { value: 3, label: '+14% / -18%', upsidePct: 0.14, downsidePct: -0.18, tagline: '长期成长 · 容忍回调' },
  { value: 4, label: '+20% / -28%', upsidePct: 0.2, downsidePct: -0.28, tagline: '全球进取 · 复利弹性' },
];

const DRAWDOWN_CURVE_SAMPLE = [100, 102, 104, 101, 96, 91, 86, 82, 83, 82];

const CLASS_GROUPS: ReadonlyArray<{
  key: string;
  labelCn: string;
  assetIds: AssetId[];
  colorDark: string;
  colorLight: string;
}> = [
  {
    key: 'us-dev',
    labelCn: '美股与发达',
    assetIds: ['US_EQ', 'US_TECH', 'DEV_INTL'],
    colorDark: '#38BDF8',
    colorLight: '#0284C7',
  },
  {
    key: 'cn-hk',
    labelCn: 'A股与港股',
    assetIds: ['CN_A', 'HK_TECH'],
    colorDark: '#FB7185',
    colorLight: '#E11D48',
  },
  {
    key: 'bonds',
    labelCn: '中美主权债',
    assetIds: ['US_BOND', 'CN_BOND'],
    colorDark: '#10B981',
    colorLight: '#059669',
  },
  {
    key: 'alts',
    labelCn: '黄金与REITs',
    assetIds: ['GOLD', 'REITS'],
    colorDark: '#D6B36A',
    colorLight: '#B48422',
  },
  {
    key: 'cash',
    labelCn: '短债现金',
    assetIds: ['CASH'],
    colorDark: '#94A3B8',
    colorLight: '#64748B',
  },
];

const GOAL_CATEGORY_META: Record<
  GoalCategory,
  { labelCn: string; icon: React.ComponentType<{ className?: string }>; tone: 'gold' | 'sapphire' | 'emerald' | 'amber' | 'neutral' }
> = {
  retirement: { labelCn: '退休养老', icon: Umbrella, tone: 'emerald' },
  housing: { labelCn: '购房首付', icon: Home, tone: 'sapphire' },
  education: { labelCn: '子女教育', icon: GraduationCap, tone: 'amber' },
  wealth: { labelCn: '财务自由', icon: Sparkles, tone: 'gold' },
  legacy: { labelCn: '家族传承', icon: Crown, tone: 'gold' },
};

const GOAL_PRIORITY_META: Record<
  GoalPriority,
  { labelCn: string; tone: 'crimson' | 'gold' | 'neutral' }
> = {
  essential: { labelCn: '核心刚需', tone: 'crimson' },
  important: { labelCn: '重点规划', tone: 'gold' },
  aspirational: { labelCn: '愿景跃迁', tone: 'neutral' },
};

const GOAL_PRESETS: ReadonlyArray<{
  nameCn: string;
  category: GoalCategory;
  targetAmountCny: number;
  currentAllocatedCny: number;
  monthlyContributionCny: number;
  horizonYears: number;
  priority: GoalPriority;
}> = [
  {
    nameCn: '60岁品质退休养老金',
    category: 'retirement',
    targetAmountCny: 6000000,
    currentAllocatedCny: 1200000,
    monthlyContributionCny: 15000,
    horizonYears: 15,
    priority: 'essential',
  },
  {
    nameCn: '核心学区改善购房首付',
    category: 'housing',
    targetAmountCny: 2800000,
    currentAllocatedCny: 900000,
    monthlyContributionCny: 18000,
    horizonYears: 6,
    priority: 'important',
  },
  {
    nameCn: '子女海外名校本科硕士基金',
    category: 'education',
    targetAmountCny: 3000000,
    currentAllocatedCny: 600000,
    monthlyContributionCny: 10000,
    horizonYears: 12,
    priority: 'essential',
  },
  {
    nameCn: '财务自由永续现金流桶',
    category: 'wealth',
    targetAmountCny: 10000000,
    currentAllocatedCny: 1500000,
    monthlyContributionCny: 25000,
    horizonYears: 15,
    priority: 'aspirational',
  },
];

function stableSeedFromString(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) || 20261222;
}

export const RiskDnaPage: React.FC = () => {
  const theme = useWealthStore((s) => s.theme);
  const currency = useWealthStore((s) => s.currency);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const switchPersona = useWealthStore((s) => s.switchPersona);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const currentWeights = useWealthStore((s) => s.currentWeights);
  const targetWeights = useWealthStore((s) => s.targetWeights);
  const currentMetrics = useWealthStore((s) => s.currentMetrics);
  const riskDnaAnswers = useWealthStore((s) => s.riskDnaAnswers);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const goals = useWealthStore((s) => s.goals);

  const updateRiskDna = useWealthStore((s) => s.updateRiskDna);
  const applyTargetWeights = useWealthStore((s) => s.applyTargetWeights);
  const addGoal = useWealthStore((s) => s.addGoal);
  const removeGoal = useWealthStore((s) => s.removeGoal);
  const updateMcParams = useWealthStore((s) => s.updateMcParams);
  const navigateToGoalSimulation = useWealthStore((s) => s.navigateToGoalSimulation);
  const activeGoalVersion = useWealthStore((s) => s.activeGoalVersion);
  const accountScope = useWealthStore((s) => s.accountScope);
  const activeHouseholdId = useWealthStore((s) => s.activeHouseholdId);
  const activeAccountId = useWealthStore((s) => s.activeAccountId);
  const sessionToken = useWealthStore((s) => s.sessionToken);
  const setActivePage = useWealthStore((s) => s.setActivePage);

  const [scopeSummary, setScopeSummary] = useState<ScopeSummaryData | null>(null);
  const [backendProjNote, setBackendProjNote] = useState<string | null>(null);

  useEffect(() => {
    if (accountScope !== 'authorized_family' || !sessionToken) {
      setScopeSummary(null);
      return;
    }
    const scopeId = activeHouseholdId || activeAccountId;
    if (!scopeId) return;
    let cancelled = false;
    void getScopeSummary(scopeId, { token: sessionToken }).then((res) => {
      if (!cancelled && res.ok) {
        setScopeSummary(res.data);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [accountScope, activeHouseholdId, activeAccountId, sessionToken]);

  const handlePreviewGoalBackend = async () => {
    const scopeId = activeAccountId || activeHouseholdId;
    if (!scopeId || !sessionToken) {
      toast.info('当前未连接后端账本，已展示本地蒙特卡洛试算预览');
      return;
    }
    const res = await runScopeProjections(
      scopeId,
      {
        goal_id: `goal_${Date.now()}`,
        goal_type: 'small_savings',
        target_fen: Math.max(0, Math.round(newGoalTargetCny * 100)),
        horizon_years: Math.max(0.25, newGoalHorizon),
        initial_principal_fen: Math.max(0, Math.round(newGoalAllocatedCny * 100)),
        current_monthly_fen: Math.max(0, Math.round(newGoalMonthlyCny * 100)),
      },
      { token: sessionToken }
    );
    if (!res.ok) {
      toast.error('后端目标测算失败', { description: res.error.messageCn });
      return;
    }
    setBackendProjNote(`后端测算已核验（请求号 ${res.requestId}，小额目标原样保留）`);
    toast.success('已完成后端目标资金测算（支持小额目标 ¥3,000 原样计算）');
  };
  const setCopilotOpen = useWealthStore((s) => s.setCopilotOpen);

  const [justApplied, setJustApplied] = useState(false);
  const [showAddGoal, setShowAddGoal] = useState(false);
  const [newGoalName, setNewGoalName] = useState('品质退休永续储备');
  const [newGoalCategory, setNewGoalCategory] = useState<GoalCategory>('retirement');
  const [newGoalPriority, setNewGoalPriority] = useState<GoalPriority>('essential');
  const [newGoalTargetCny, setNewGoalTargetCny] = useState(5000000);
  const [newGoalAllocatedCny, setNewGoalAllocatedCny] = useState(800000);
  const [newGoalMonthlyCny, setNewGoalMonthlyCny] = useState(15000);
  const [newGoalHorizon, setNewGoalHorizon] = useState(12);

  const persona = PERSONA_MAP[activePersonaId];
  const chartTokens = getChartTheme(theme);
  const currencyFactor = currency === 'USD' ? 1 / USD_CNY_RATE : 1;

  const questionMap = useMemo(() => {
    const map = new Map<keyof RiskDnaAnswers, (typeof KYC_QUESTION_METADATA)[number]>();
    for (const q of KYC_QUESTION_METADATA) {
      map.set(q.field, q);
    }
    return map;
  }, []);

  const handleAnswerChange = (field: keyof RiskDnaAnswers, value: ChoiceLevel) => {
    setJustApplied(false);
    updateRiskDna({ [field]: value }, false);
  };

  const handleDemoGuardrail = () => {
    setJustApplied(false);
    updateRiskDna(
      {
        horizon: 1,
        liquidity: 1,
        incomeStability: 2,
        wealthRatio: 1,
        drawdownReaction: 4,
        returnDrawdownChoice: 4,
        cycleExperience: 3,
        globalDiversification: 4,
      },
      false,
    );
    toast.warning('已模拟「短期刚需 + 激进心理」场景', {
      description: '请观察右侧 Min-Cap 信义适当性护栏如何自动锁定风险上限，守护客户资金安全。',
    });
  };

  const handleResetPersonaAnswers = () => {
    setJustApplied(false);
    updateRiskDna(persona.riskDnaAnswers, false);
    toast.message(`已恢复 ${persona.nameCn} 的默认 KYC 测评参数`);
  };

  const handleSwitchPersona = (id: PersonaId) => {
    if (id === activePersonaId) return;
    setJustApplied(false);
    switchPersona(id);
    const next = PERSONA_MAP[id];
    toast.success(`已载入客群档案：${next.nameCn}`, {
      description: `${next.segmentCn} · 风险 DNA、推荐配置与财富资金桶已同步更新`,
    });
  };

  // Recommended portfolio metrics vs Current portfolio metrics
  const recommendedMetrics = useMemo(
    () => computePortfolioMetrics(riskDnaResult.recommendedWeights),
    [riskDnaResult.recommendedWeights],
  );

  // Check whether current targetWeights already match recommendedWeights closely
  const targetDriftFromRecommended = useMemo(() => {
    let diff = 0;
    for (const asset of ASSETS) {
      diff += Math.abs(
        (riskDnaResult.recommendedWeights[asset.id] ?? 0) -
          (targetWeights[asset.id] ?? 0),
      );
    }
    return diff * 0.5;
  }, [riskDnaResult.recommendedWeights, targetWeights]);

  const handleApplyRecommended = () => {
    applyTargetWeights(riskDnaResult.recommendedWeights, 'mvo');
    setJustApplied(true);
    toast.success(
      `已一键应用 ${riskDnaResult.tierCode} ${riskDnaResult.tierNameCn} 目标配置`,
      {
        description: `预期年化 ${(recommendedMetrics.expectedReturn * 100).toFixed(
          2,
        )}% · 夏普 ${recommendedMetrics.sharpe.toFixed(
          2,
        )} · 全站有效前沿、蒙特卡洛与再平衡清单已同步刷新`,
      },
    );
  };

  // ECharts Gauge for Live Risk DNA Score (1–100)
  const gaugeOption = useMemo<EChartsOption>(() => {
    const score = riskDnaResult.score;
    return {
      series: [
        {
          type: 'gauge',
          startAngle: 200,
          endAngle: -20,
          min: 0,
          max: 100,
          splitNumber: 5,
          center: ['50%', '66%'],
          radius: '86%',
          progress: {
            show: true,
            width: 12,
            roundCap: true,
            itemStyle: {
              color: {
                type: 'linear',
                x: 0,
                y: 0,
                x2: 1,
                y2: 0,
                colorStops: [
                  { offset: 0, color: chartTokens.sapphire },
                  { offset: 0.45, color: chartTokens.emerald },
                  { offset: 0.78, color: chartTokens.goldPrimary },
                  { offset: 1, color: chartTokens.goldBright },
                ],
              },
            },
          },
          pointer: {
            show: true,
            length: '54%',
            width: 3,
            itemStyle: {
              color: chartTokens.goldBright,
            },
          },
          anchor: {
            show: true,
            showAbove: true,
            size: 9,
            itemStyle: {
              color: chartTokens.bgSurface2,
              borderWidth: 2.5,
              borderColor: chartTokens.goldPrimary,
            },
          },
          axisLine: {
            roundCap: true,
            lineStyle: {
              width: 12,
              color: [[1, theme === 'dark' ? 'rgba(255,255,255,0.08)' : 'rgba(15,20,31,0.09)']],
            },
          },
          axisTick: {
            distance: -18,
            splitNumber: 4,
            length: 4,
            lineStyle: {
              width: 1,
              color: chartTokens.borderDefault,
            },
          },
          splitLine: {
            distance: -20,
            length: 7,
            lineStyle: {
              width: 1.5,
              color: chartTokens.textTertiary,
            },
          },
          axisLabel: {
            distance: -30,
            color: chartTokens.textTertiary,
            fontSize: 10,
            fontFamily: chartTokens.fontMono,
            formatter: (v: number) => {
              if (v === 0) return 'C1';
              if (v === 20) return 'C2';
              if (v === 40) return 'C3';
              if (v === 60) return 'C4';
              if (v === 80) return 'C5';
              return '';
            },
          },
          title: { show: false },
          detail: { show: false },
          data: [{ value: score }],
        },
      ],
    };
  }, [riskDnaResult.score, chartTokens, theme]);

  // 6-Dimension Behavioral Radar (Exact 6 dimensions specified in architecture & brief)
  const sixRadarDims = useMemo(() => {
    const byKey = new Map(riskDnaResult.radarDimensions.map((d) => [d.key, d.score]));
    return [
      { label: '风险承受能力', score: riskDnaResult.capacityScore, desc: '客观财务承载力 (S_cap)' },
      { label: '风险偏好意愿', score: riskDnaResult.toleranceScore, desc: '行为主观意愿 (S_tol)' },
      { label: '回撤耐受度', score: byKey.get('resilience') ?? 60, desc: '极端下跌情绪定力' },
      { label: '投资期限', score: byKey.get('horizon') ?? 65, desc: '复利久期耐心' },
      { label: '流动性缓冲', score: byKey.get('liquidity') ?? 65, desc: '应急备用金与现金流安全垫' },
      { label: '全球分散度', score: byKey.get('global') ?? 60, desc: '跨地域多资产对冲意识' },
    ];
  }, [riskDnaResult]);

  const radarOption = useMemo<EChartsOption>(() => {
    const values = sixRadarDims.map((d) => d.score);
    return {
      tooltip: {
        trigger: 'item',
        formatter: () =>
          renderLuxuryTooltipHtml({
            theme,
            title: `风险 DNA 六维透视 · ${riskDnaResult.tierCode}`,
            subtitle: `${riskDnaResult.tierNameCn} (${riskDnaResult.score}/100)`,
            badge: `λ=${riskDnaResult.lossAversionLambda.toFixed(2)}`,
            rows: sixRadarDims.map((d) => ({
              label: d.label,
              value: `${d.score} / 100`,
              highlight: d.score >= 70 ? 'gold' : d.score <= 35 ? 'crimson' : undefined,
              bold: true,
            })),
          }),
      },
      radar: {
        center: ['50%', '52%'],
        radius: '60%',
        splitNumber: 4,
        axisName: {
          color: chartTokens.textSecondary,
          fontSize: 11,
          fontFamily: chartTokens.fontSans,
          padding: [2, 4],
        },
        axisLine: {
          lineStyle: {
            color: chartTokens.gridLine,
          },
        },
        splitLine: {
          lineStyle: {
            color: chartTokens.gridLine,
          },
        },
        splitArea: {
          areaStyle: {
            color:
              theme === 'dark'
                ? ['rgba(255,255,255,0.015)', 'rgba(255,255,255,0.03)']
                : ['rgba(15,20,31,0.015)', 'rgba(15,20,31,0.03)'],
          },
        },
        indicator: sixRadarDims.map((d) => ({ name: d.label, max: 100 })),
      },
      series: [
        {
          name: 'Risk DNA',
          type: 'radar',
          symbol: 'circle',
          symbolSize: 6,
          lineStyle: {
            width: 2,
            color: chartTokens.goldPrimary,
          },
          itemStyle: {
            color: chartTokens.goldBright,
            borderColor: chartTokens.bgSurface2,
            borderWidth: 1.5,
          },
          areaStyle: {
            color:
              theme === 'dark'
                ? 'rgba(214, 179, 106, 0.24)'
                : 'rgba(154, 117, 42, 0.18)',
          },
          data: [{ value: values, name: '六维行为雷达' }],
        },
      ],
    };
  }, [sixRadarDims, chartTokens, theme, riskDnaResult]);

  // 5-Class Comparison: AI Recommended vs Current Holdings
  const classAllocationComparison = useMemo(() => {
    return CLASS_GROUPS.map((grp) => {
      const rec = grp.assetIds.reduce(
        (sum, id) => sum + (riskDnaResult.recommendedWeights[id] ?? 0),
        0,
      );
      const curr = grp.assetIds.reduce(
        (sum, id) => sum + (currentWeights[id] ?? 0),
        0,
      );
      return {
        ...grp,
        recommended: rec,
        current: curr,
        delta: rec - curr,
        color: theme === 'dark' ? grp.colorDark : grp.colorLight,
      };
    });
  }, [riskDnaResult.recommendedWeights, currentWeights, theme]);

  // Live Monte Carlo Achievement Probability for each Wealth Goal Bucket
  const enrichedGoals = useMemo(() => {
    return goals.map((goal) => {
      // U8: Preserve small goals & principals verbatim (e.g. ¥3,000 goal / ¥500 principal)
      const mc = runMonteCarloSimulation(targetWeights, {
        initialCapital: Math.max(0, goal.currentAllocatedCny),
        monthlyContribution: Math.max(0, goal.monthlyContributionCny),
        horizonYears: Math.max(1, Math.min(30, goal.horizonYears)),
        goalAmount: Math.max(1, goal.targetAmountCny),
        inflationRate: 0.025,
        realTerms: false,
        fatTailMode: false,
        numPaths: 300,
        seed: stableSeedFromString(goal.id),
      });
      const progressPct =
        goal.targetAmountCny > 0
          ? Math.min(100, (goal.currentAllocatedCny / goal.targetAmountCny) * 100)
          : 0;
      return {
        goal,
        probability: mc.goalAchievementProbability,
        medianFinalWealth: mc.medianFinalWealth,
        suggestedExtraMonthly: mc.suggestedExtraMonthlyFor85Pct,
        progressPct,
      };
    });
  }, [goals, targetWeights]);

  // Live preview probability inside the inline "Add Goal" creator
  const draftGoalPreview = useMemo(() => {
    if (!showAddGoal) return null;
    const mc = runMonteCarloSimulation(targetWeights, {
      initialCapital: Math.max(0, newGoalAllocatedCny),
      monthlyContribution: Math.max(0, newGoalMonthlyCny),
      horizonYears: Math.max(1, Math.min(30, newGoalHorizon)),
      goalAmount: Math.max(1, newGoalTargetCny),
      inflationRate: 0.025,
      realTerms: false,
      fatTailMode: false,
      numPaths: 250,
      seed: 20269999,
    });
    return {
      probability: mc.goalAchievementProbability,
      medianFinalWealth: mc.medianFinalWealth,
    };
  }, [
    showAddGoal,
    targetWeights,
    newGoalAllocatedCny,
    newGoalMonthlyCny,
    newGoalHorizon,
    newGoalTargetCny,
  ]);

  const handleCreateGoal = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newGoalName.trim();
    if (!trimmed) {
      toast.error('请填写财富目标名称');
      return;
    }
    addGoal({
      nameCn: trimmed,
      category: newGoalCategory,
      targetAmountCny: newGoalTargetCny,
      currentAllocatedCny: newGoalAllocatedCny,
      monthlyContributionCny: newGoalMonthlyCny,
      horizonYears: newGoalHorizon,
      priority: newGoalPriority,
    });
    setShowAddGoal(false);
    toast.success(`已新增财富目标桶：${trimmed}`, {
      description: `目标 ${formatCurrency(newGoalTargetCny * currencyFactor, {
        currency,
        compact: true,
      })} · 期限 ${newGoalHorizon} 年`,
    });
  };

  const handleSimulateGoalInLab = (goal: FinancialGoal) => {
    updateMcParams({
      initialCapital: goal.currentAllocatedCny,
      monthlyContribution: goal.monthlyContributionCny,
      horizonYears: Math.max(1, Math.min(30, goal.horizonYears)),
      goalAmount: goal.targetAmountCny,
    });
    navigateToGoalSimulation(goal.id);
    toast.info(`已将「${goal.nameCn}」(目标版本 v${activeGoalVersion}) 载入蒙特卡洛推演`);
  };

  // Personalized behavioral drawdown scenario figures (15% half-year shock on live capital!)
  const drawdownScenarioLossCny = Math.round(totalCapital * 0.15);
  const selectedEnvelope =
    ENVELOPE_SCENARIOS.find((e) => e.value === riskDnaAnswers.returnDrawdownChoice) ??
    ENVELOPE_SCENARIOS[2];

  const qHorizon = questionMap.get('horizon')!;
  const qLiquidity = questionMap.get('liquidity')!;
  const qIncome = questionMap.get('incomeStability')!;
  const qWealth = questionMap.get('wealthRatio')!;
  const qDrawdown = questionMap.get('drawdownReaction')!;
  const qEnvelope = questionMap.get('returnDrawdownChoice')!;
  const qCycle = questionMap.get('cycleExperience')!;
  const qGlobal = questionMap.get('globalDiversification')!;

  return (
    <motion.div
      variants={STAGGER_CONTAINER}
      initial="hidden"
      animate="show"
      className="space-y-6 min-w-0"
    >
      {/* =====================================================================
          1. PAGE HEADER & 4-PERSONA EDITORIAL QUICK-LOAD STRIP
         ===================================================================== */}
      <motion.section variants={STAGGER_ITEM} className="space-y-4">
        <SectionHeader
          editorial
          eyebrow="BEHAVIORAL FINANCE KYC & GOAL STUDIO"
          title="智能风险 DNA 测评与多目标财富工作室"
          subtitle="融合 Kahneman-Tversky 前景理论损失厌恶校准与客观财务承受力双维正交打分，通过 Min-Cap 信义短板护栏守护每一位受托客户。"
          badge={
            <StatusBadge
              tone={TIER_TONES[riskDnaResult.tierCode]}
              size="md"
              className="num-tabular"
            >
              {riskDnaResult.tierCode} · {riskDnaResult.tierNameCn} ({riskDnaResult.score}分)
            </StatusBadge>
          }
          action={
            <>
              <GoldButton
                variant="secondary"
                size="sm"
                leftIcon={<ShieldAlert className="h-3.5 w-3.5 text-[var(--drift-amber)]" />}
                onClick={handleDemoGuardrail}
              >
                试测信义护栏
              </GoldButton>
              <GoldButton
                variant="ghost"
                size="sm"
                leftIcon={<RotateCcw className="h-3.5 w-3.5" />}
                onClick={handleResetPersonaAnswers}
              >
                恢复默认
              </GoldButton>
              <GoldButton
                variant="primary"
                size="sm"
                leftIcon={<Compass className="h-3.5 w-3.5" />}
                onClick={() => setActivePage('portfolio-lab')}
              >
                组合实验室
              </GoldButton>
            </>
          }
        />

        {/* 4 Flagship Client Persona Selector Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
          {CLIENT_PERSONAS.map((item) => {
            const active = item.id === activePersonaId;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSwitchPersona(item.id)}
                className={cn(
                  'vault-card p-3.5 text-left transition-all flex items-start gap-3 min-w-0',
                  active
                    ? 'border-[var(--border-gold-strong)] bg-[var(--gold-wash)] shadow-[var(--shadow-card)]'
                    : 'hover:border-[var(--border-gold)]',
                )}
              >
                <div
                  className={cn(
                    'h-9 w-9 rounded-xl border flex items-center justify-center font-editorial text-base font-semibold shrink-0',
                    active
                      ? 'bg-[image:var(--gold-gradient)] text-[var(--text-inverse)] border-[var(--border-gold-strong)]'
                      : 'bg-[var(--bg-inset)] text-[var(--gold-primary)] border-[var(--border-subtle)]',
                  )}
                >
                  {item.avatarInitials}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="text-xs font-semibold text-[var(--text-primary)] truncate">
                      {item.nameCn} · {item.age}岁
                    </span>
                    <span className="num-tabular text-[11px] font-semibold text-[var(--gold-primary)] shrink-0">
                      {formatCurrency(item.defaultCapitalCny * currencyFactor, {
                        currency,
                        compact: true,
                      })}
                    </span>
                  </div>
                  <div className="text-[11px] text-[var(--text-secondary)] truncate mt-0.5">
                    {item.segmentCn}
                  </div>
                  <div className="text-[10px] text-[var(--text-tertiary)] truncate mt-0.5">
                    {item.taglineCn}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </motion.section>

      {/* =====================================================================
          2. MAIN 2-COLUMN STUDIO: 8-Dimension Behavioral KYC (Left) +
             Sticky Risk DNA Intelligence Column (Right)
         ===================================================================== */}
      <motion.section
        variants={STAGGER_ITEM}
        className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start"
      >
        {/* LEFT 7-COL: Interactive 8-Dimension Behavioral Risk DNA Studio */}
        <div className="xl:col-span-7 space-y-5 min-w-0">
          {/* CHAPTER I: Objective Financial Capacity (4 Dimensions) */}
          <GlassCard padding="lg" className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3.5 border-b border-[var(--border-subtle)]">
              <div>
                <div className="micro-label text-[var(--analytics-sapphire)]">
                  AXIS I · OBJECTIVE RISK CAPACITY
                </div>
                <h2 className="font-editorial text-xl font-semibold text-[var(--text-primary)] mt-0.5">
                  客观财务承载力评估（4 维硬指标）
                </h2>
              </div>
              <StatusBadge tone="sapphire" size="md" className="num-tabular">
                能力评分 {riskDnaResult.capacityScore} / 100
              </StatusBadge>
            </div>

            {/* Dimension 1: Horizon Selector (Visual Timeline Cards + Synced LuxurySlider) */}
            <div className="space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <Clock className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
                    <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                      {qHorizon.titleCn}
                    </h3>
                  </div>
                  <p className="text-xs text-[var(--text-tertiary)] mt-0.5">
                    {qHorizon.subtitleCn}
                  </p>
                </div>
                <StatusBadge tone="gold" size="xs" className="num-tabular shrink-0">
                  权重 35%
                </StatusBadge>
              </div>

              <LuxurySlider
                value={riskDnaAnswers.horizon}
                min={1}
                max={4}
                step={1}
                onChange={(v) => handleAnswerChange('horizon', v as ChoiceLevel)}
                valueFormatter={(v) =>
                  qHorizon.options.find((o) => o.value === v)?.labelCn ?? `${v}`
                }
                marks={qHorizon.options.map((o) => ({
                  value: o.value,
                  label: o.labelCn,
                }))}
              />

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                {qHorizon.options.map((opt) => {
                  const selected = riskDnaAnswers.horizon === opt.value;
                  const fillPct = opt.value * 25;
                  return (
                    <motion.button
                      key={opt.value}
                      type="button"
                      whileTap={{ scale: 0.98 }}
                      onClick={() => handleAnswerChange('horizon', opt.value)}
                      className={cn(
                        'rounded-xl border p-3 text-left transition-all flex flex-col justify-between gap-2',
                        selected
                          ? 'border-[var(--border-gold-strong)] bg-[var(--gold-wash)] shadow-[0_0_0_1px_var(--border-gold)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-inset)]/60 hover:border-[var(--border-gold)]',
                      )}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="num-tabular text-xs font-semibold text-[var(--text-primary)]">
                          {opt.labelCn}
                        </span>
                        {selected && (
                          <Check className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
                        )}
                      </div>
                      <p className="text-[11px] leading-snug text-[var(--text-secondary)]">
                        {opt.descCn}
                      </p>
                      <div className="h-1 w-full rounded-full bg-[var(--bg-surface-3)] overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all duration-300"
                          style={{
                            width: `${fillPct}%`,
                            background: selected
                              ? 'var(--gold-gradient)'
                              : 'var(--text-tertiary)',
                          }}
                        />
                      </div>
                    </motion.button>
                  );
                })}
              </div>
            </div>

            {/* Dimension 2: Liquidity Safety Cushion Selector */}
            <div className="space-y-3 pt-4 border-t border-[var(--border-subtle)]">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <Shield className="h-4 w-4 text-[var(--alpha-emerald)] shrink-0" />
                    <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                      {qLiquidity.titleCn}
                    </h3>
                  </div>
                  <p className="text-xs text-[var(--text-tertiary)] mt-0.5">
                    {qLiquidity.subtitleCn}
                  </p>
                </div>
                <StatusBadge tone="emerald" size="xs" className="num-tabular shrink-0">
                  权重 25%
                </StatusBadge>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                {qLiquidity.options.map((opt) => {
                  const selected = riskDnaAnswers.liquidity === opt.value;
                  return (
                    <motion.button
                      key={opt.value}
                      type="button"
                      whileTap={{ scale: 0.98 }}
                      onClick={() => handleAnswerChange('liquidity', opt.value)}
                      className={cn(
                        'rounded-xl border p-3 text-left transition-all flex flex-col justify-between gap-2',
                        selected
                          ? 'border-[var(--border-gold-strong)] bg-[var(--gold-wash)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-inset)]/60 hover:border-[var(--border-gold)]',
                      )}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="num-tabular text-xs font-semibold text-[var(--text-primary)]">
                          {opt.labelCn}
                        </span>
                        {/* 4-segment liquidity shield bars */}
                        <span className="inline-flex items-center gap-0.5">
                          {[1, 2, 3, 4].map((seg) => (
                            <span
                              key={seg}
                              className={cn(
                                'h-2.5 w-1 rounded-xs transition-colors',
                                seg <= opt.value
                                  ? selected
                                    ? 'bg-[var(--gold-primary)]'
                                    : 'bg-[var(--alpha-emerald)]/70'
                                  : 'bg-[var(--bg-surface-3)]',
                              )}
                            />
                          ))}
                        </span>
                      </div>
                      <p className="text-[11px] leading-snug text-[var(--text-secondary)]">
                        {opt.descCn}
                      </p>
                    </motion.button>
                  );
                })}
              </div>
            </div>

            {/* Dimensions 3 & 4: Income Stability & Wealth Ratio (Side-by-Side Architectural Grids) */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5 pt-4 border-t border-[var(--border-subtle)]">
              {/* Q3: Income Stability */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <Briefcase className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
                    <h3 className="text-xs sm:text-[13px] font-semibold text-[var(--text-primary)] truncate">
                      {qIncome.titleCn}
                    </h3>
                  </div>
                  <span className="num-tabular text-[10px] text-[var(--text-tertiary)] shrink-0">
                    20%
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {qIncome.options.map((opt) => {
                    const selected = riskDnaAnswers.incomeStability === opt.value;
                    return (
                      <motion.button
                        key={opt.value}
                        type="button"
                        whileTap={{ scale: 0.98 }}
                        onClick={() => handleAnswerChange('incomeStability', opt.value)}
                        className={cn(
                          'rounded-xl border p-2.5 text-left transition-all',
                          selected
                            ? 'border-[var(--border-gold-strong)] bg-[var(--gold-wash)]'
                            : 'border-[var(--border-subtle)] bg-[var(--bg-inset)]/60 hover:border-[var(--border-gold)]',
                        )}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-xs font-semibold text-[var(--text-primary)]">
                            {opt.labelCn}
                          </span>
                          {selected && (
                            <Check className="h-3 w-3 text-[var(--gold-primary)] shrink-0" />
                          )}
                        </div>
                        <p className="text-[10px] leading-snug text-[var(--text-secondary)] mt-1">
                          {opt.descCn}
                        </p>
                      </motion.button>
                    );
                  })}
                </div>
              </div>

              {/* Q4: Wealth Ratio */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <Wallet className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
                    <h3 className="text-xs sm:text-[13px] font-semibold text-[var(--text-primary)] truncate">
                      {qWealth.titleCn}
                    </h3>
                  </div>
                  <span className="num-tabular text-[10px] text-[var(--text-tertiary)] shrink-0">
                    20%
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {qWealth.options.map((opt) => {
                    const selected = riskDnaAnswers.wealthRatio === opt.value;
                    return (
                      <motion.button
                        key={opt.value}
                        type="button"
                        whileTap={{ scale: 0.98 }}
                        onClick={() => handleAnswerChange('wealthRatio', opt.value)}
                        className={cn(
                          'rounded-xl border p-2.5 text-left transition-all',
                          selected
                            ? 'border-[var(--border-gold-strong)] bg-[var(--gold-wash)]'
                            : 'border-[var(--border-subtle)] bg-[var(--bg-inset)]/60 hover:border-[var(--border-gold)]',
                        )}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="num-tabular text-xs font-semibold text-[var(--text-primary)]">
                            {opt.labelCn}
                          </span>
                          {selected && (
                            <Check className="h-3 w-3 text-[var(--gold-primary)] shrink-0" />
                          )}
                        </div>
                        <p className="text-[10px] leading-snug text-[var(--text-secondary)] mt-1">
                          {opt.descCn}
                        </p>
                      </motion.button>
                    );
                  })}
                </div>
              </div>
            </div>
          </GlassCard>

          {/* CHAPTER II: Behavioral Finance & Prospect Theory Tolerance (4 Dimensions) */}
          <GlassCard variant="gold-accent" padding="lg" className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3.5 border-b border-[var(--border-subtle)]">
              <div>
                <div className="micro-label text-[var(--gold-primary)]">
                  AXIS II · PROSPECT THEORY &amp; BEHAVIORAL TOLERANCE
                </div>
                <h2 className="font-editorial text-xl font-semibold text-[var(--text-primary)] mt-0.5">
                  行为金融偏好与极端回撤情景测试（4 维心理校准）
                </h2>
              </div>
              <div className="flex items-center gap-2">
                <StatusBadge tone="gold" size="md" className="num-tabular">
                  意愿评分 {riskDnaResult.toleranceScore} / 100
                </StatusBadge>
                <StatusBadge tone="neutral" size="sm" className="num-tabular">
                  损失厌恶 λ = {riskDnaResult.lossAversionLambda.toFixed(2)}
                </StatusBadge>
              </div>
            </div>

            {/* Dimension 5: Loss-Aversion Behavioral Drawdown Scenario Visualizer */}
            <div className="rounded-2xl border border-[var(--border-gold)] bg-[var(--bg-inset)]/80 p-4 sm:p-5 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="space-y-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <TrendingDown className="h-4 w-4 text-[var(--risk-crimson)] shrink-0" />
                    <span className="micro-label text-[var(--risk-crimson)]">
                      LOSS-AVERSION SCENARIO SIMULATOR · 情景压力直觉测试
                    </span>
                  </div>
                  <h3 className="font-editorial text-lg sm:text-[20px] font-semibold text-[var(--text-primary)] leading-snug">
                    如果您的{' '}
                    <span className="num-tabular text-[var(--gold-primary)]">
                      {formatCurrency(totalCapital * currencyFactor, {
                        currency,
                        compact: true,
                      })}
                    </span>{' '}
                    组合在半年内浮亏{' '}
                    <span className="num-tabular text-[var(--risk-crimson)]">
                      -
                      {formatCurrency(drawdownScenarioLossCny * currencyFactor, {
                        currency,
                        compact: true,
                      })}
                    </span>
                    （-15%），您会怎么做？
                  </h3>
                  <p className="text-xs text-[var(--text-secondary)]">
                    {qDrawdown.subtitleCn} · 拖动下方滑块或直接选择您的真实应对动作
                  </p>
                </div>

                {/* Live simulated -15% drawdown sparkline visual */}
                <div className="shrink-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/90 px-3 py-2 flex items-center gap-3">
                  <div>
                    <div className="text-[10px] text-[var(--text-tertiary)]">
                      情景回撤账面
                    </div>
                    <div className="num-tabular text-sm font-semibold text-[var(--risk-crimson)]">
                      -15.0%
                    </div>
                  </div>
                  <MiniSparkline
                    data={DRAWDOWN_CURVE_SAMPLE}
                    width={72}
                    height={28}
                    theme={theme}
                    tone="crimson"
                  />
                </div>
              </div>

              <LuxurySlider
                label="行为反应强度调节"
                sublabel="实时校准损失厌恶系数 λ"
                value={riskDnaAnswers.drawdownReaction}
                min={1}
                max={4}
                step={1}
                onChange={(v) =>
                  handleAnswerChange('drawdownReaction', v as ChoiceLevel)
                }
                valueFormatter={(v) =>
                  qDrawdown.options.find((o) => o.value === v)?.labelCn ?? ''
                }
                marks={[
                  { value: 1, label: '全部清仓' },
                  { value: 2, label: '减仓一半' },
                  { value: 3, label: '定力持有' },
                  { value: 4, label: '低位补仓' },
                ]}
              />

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
                {qDrawdown.options.map((opt) => {
                  const selected = riskDnaAnswers.drawdownReaction === opt.value;
                  return (
                    <motion.button
                      key={opt.value}
                      type="button"
                      whileTap={{ scale: 0.98 }}
                      onClick={() => handleAnswerChange('drawdownReaction', opt.value)}
                      className={cn(
                        'rounded-xl border p-3 text-left transition-all flex flex-col justify-between gap-1.5',
                        selected
                          ? 'border-[var(--border-gold-strong)] bg-[var(--gold-wash)] shadow-[0_0_0_1px_var(--border-gold)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/70 hover:border-[var(--border-gold)]',
                      )}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-xs font-semibold text-[var(--text-primary)]">
                          {opt.labelCn}
                        </span>
                        {selected && (
                          <Check className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
                        )}
                      </div>
                      <p className="text-[11px] leading-snug text-[var(--text-secondary)]">
                        {opt.descCn}
                      </p>
                    </motion.button>
                  );
                })}
              </div>
            </div>

            {/* Dimension 6: Return vs Maximum Drawdown Comfort Envelope (LuxurySlider + Live CNY Upside/Downside Bar) */}
            <div className="space-y-3.5 pt-2">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <TrendingUp className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
                    <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                      {qEnvelope.titleCn}
                    </h3>
                  </div>
                  <p className="text-xs text-[var(--text-tertiary)] mt-0.5">
                    {qEnvelope.subtitleCn}
                  </p>
                </div>
                <StatusBadge tone="gold" size="xs" className="num-tabular shrink-0">
                  {selectedEnvelope.label}
                </StatusBadge>
              </div>

              <LuxurySlider
                label="年度收益 / 最大可承受回撤区间"
                value={riskDnaAnswers.returnDrawdownChoice}
                min={1}
                max={4}
                step={1}
                onChange={(v) =>
                  handleAnswerChange('returnDrawdownChoice', v as ChoiceLevel)
                }
                valueFormatter={(v) =>
                  ENVELOPE_SCENARIOS.find((e) => e.value === v)?.label ?? ''
                }
                marks={ENVELOPE_SCENARIOS.map((e) => ({
                  value: e.value,
                  label: e.label,
                }))}
              />

              {/* Visual Asymmetric Upside vs Downside Monetary Envelope */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/65 p-3.5">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-[var(--text-secondary)]">
                      景气年份潜在年收益
                    </span>
                    <span className="num-tabular font-semibold text-[var(--alpha-emerald)]">
                      +{(selectedEnvelope.upsidePct * 100).toFixed(0)}% (
                      {formatCurrency(
                        totalCapital * selectedEnvelope.upsidePct * currencyFactor,
                        { currency, compact: true, showSign: true },
                      )}
                      )
                    </span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-[var(--bg-surface-3)] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-[var(--alpha-emerald)] transition-all duration-300"
                      style={{
                        width: `${Math.min(100, (selectedEnvelope.upsidePct / 0.22) * 100)}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-[var(--text-secondary)]">
                      极端熊市最大心理回撤底线
                    </span>
                    <span className="num-tabular font-semibold text-[var(--risk-crimson)]">
                      {(selectedEnvelope.downsidePct * 100).toFixed(0)}% (
                      {formatCurrency(
                        totalCapital * selectedEnvelope.downsidePct * currencyFactor,
                        { currency, compact: true },
                      )}
                      )
                    </span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-[var(--bg-surface-3)] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-[var(--risk-crimson)] transition-all duration-300"
                      style={{
                        width: `${Math.min(100, (Math.abs(selectedEnvelope.downsidePct) / 0.3) * 100)}%`,
                      }}
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* Dimensions 7 & 8: Cycle Experience & Global Diversification */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5 pt-4 border-t border-[var(--border-subtle)]">
              {/* Q7: Cycle Experience */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <Layers className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
                    <h3 className="text-xs sm:text-[13px] font-semibold text-[var(--text-primary)] truncate">
                      {qCycle.titleCn}
                    </h3>
                  </div>
                  <span className="num-tabular text-[10px] text-[var(--text-tertiary)] shrink-0">
                    15%
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {qCycle.options.map((opt) => {
                    const selected = riskDnaAnswers.cycleExperience === opt.value;
                    return (
                      <motion.button
                        key={opt.value}
                        type="button"
                        whileTap={{ scale: 0.98 }}
                        onClick={() => handleAnswerChange('cycleExperience', opt.value)}
                        className={cn(
                          'rounded-xl border p-2.5 text-left transition-all',
                          selected
                            ? 'border-[var(--border-gold-strong)] bg-[var(--gold-wash)]'
                            : 'border-[var(--border-subtle)] bg-[var(--bg-inset)]/60 hover:border-[var(--border-gold)]',
                        )}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-xs font-semibold text-[var(--text-primary)]">
                            {opt.labelCn}
                          </span>
                          {selected && (
                            <Check className="h-3 w-3 text-[var(--gold-primary)] shrink-0" />
                          )}
                        </div>
                        <p className="text-[10px] leading-snug text-[var(--text-secondary)] mt-1">
                          {opt.descCn}
                        </p>
                      </motion.button>
                    );
                  })}
                </div>
              </div>

              {/* Q8: Global Diversification */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <Globe2 className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
                    <h3 className="text-xs sm:text-[13px] font-semibold text-[var(--text-primary)] truncate">
                      {qGlobal.titleCn}
                    </h3>
                  </div>
                  <span className="num-tabular text-[10px] text-[var(--text-tertiary)] shrink-0">
                    15%
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {qGlobal.options.map((opt) => {
                    const selected =
                      riskDnaAnswers.globalDiversification === opt.value;
                    return (
                      <motion.button
                        key={opt.value}
                        type="button"
                        whileTap={{ scale: 0.98 }}
                        onClick={() =>
                          handleAnswerChange('globalDiversification', opt.value)
                        }
                        className={cn(
                          'rounded-xl border p-2.5 text-left transition-all',
                          selected
                            ? 'border-[var(--border-gold-strong)] bg-[var(--gold-wash)]'
                            : 'border-[var(--border-subtle)] bg-[var(--bg-inset)]/60 hover:border-[var(--border-gold)]',
                        )}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-xs font-semibold text-[var(--text-primary)]">
                            {opt.labelCn}
                          </span>
                          {selected && (
                            <Check className="h-3 w-3 text-[var(--gold-primary)] shrink-0" />
                          )}
                        </div>
                        <p className="text-[10px] leading-snug text-[var(--text-secondary)] mt-1">
                          {opt.descCn}
                        </p>
                      </motion.button>
                    );
                  })}
                </div>
              </div>
            </div>
          </GlassCard>
        </div>

        {/* RIGHT 5-COL (STICKY): Live Risk DNA Intelligence Column */}
        <div className="xl:col-span-5 xl:sticky xl:top-20 space-y-5 min-w-0">
          {/* 1. Live Risk DNA Score Gauge + Tier Badge + Min-Cap Guardrail Alert */}
          <GlassCard variant="elevated" padding="lg" className="space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="micro-label text-[var(--gold-primary)]">
                  LIVE RISK DNA TELEMETRY
                </div>
                <h3 className="text-base font-semibold text-[var(--text-primary)] mt-0.5">
                  量化风险 DNA 综合评分
                </h3>
              </div>
              <StatusBadge
                tone={TIER_TONES[riskDnaResult.tierCode]}
                size="md"
                className="num-tabular"
              >
                {riskDnaResult.tierCode} · {riskDnaResult.tierNameCn}
              </StatusBadge>
            </div>

            {/* Semi-Circular ECharts Gauge + Animated NumberFlow Center Readout */}
            <div className="space-y-1.5">
              <div className="relative">
                <EChartContainer
                  option={gaugeOption}
                  theme={theme}
                  height={188}
                  ariaLabel="风险 DNA 量化评分仪表盘"
                />
                <div className="pointer-events-none absolute inset-x-0 bottom-2 flex items-baseline justify-center gap-1">
                  <span
                    data-testid="risk-dna-score"
                    className="num-tabular text-4xl font-semibold text-[var(--text-primary)] leading-none"
                  >
                    <NumberFlow value={riskDnaResult.score} />
                  </span>
                  <span className="num-tabular text-xs text-[var(--text-tertiary)]">
                    / 100
                  </span>
                </div>
              </div>
              <div className="flex items-center justify-center gap-2 text-[11px] text-[var(--text-secondary)] num-tabular">
                <span className="whitespace-nowrap">
                  目标波动 {(riskDnaResult.targetVolRange[0] * 100).toFixed(1)}%–
                  {(riskDnaResult.targetVolRange[1] * 100).toFixed(1)}%
                </span>
                <span>·</span>
                <span className="whitespace-nowrap">
                  厌恶 γ={riskDnaResult.riskAversionGamma.toFixed(2)}
                </span>
              </div>
            </div>

            {/* Dual-Axis Capacity vs Tolerance Comparison Bars */}
            <div className="rounded-xl bg-[var(--bg-inset)]/75 border border-[var(--border-subtle)] p-3.5 space-y-2.5">
              <div className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[var(--text-secondary)]">
                    客观财务承载力 (S_cap)
                  </span>
                  <span className="num-tabular font-semibold text-[var(--analytics-sapphire)]">
                    {riskDnaResult.capacityScore} 分
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-[var(--bg-surface-3)] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[var(--analytics-sapphire)] transition-all duration-300"
                    style={{ width: `${riskDnaResult.capacityScore}%` }}
                  />
                </div>
              </div>

              <div className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[var(--text-secondary)]">
                    行为风险偏好意愿 (S_tol)
                  </span>
                  <span className="num-tabular font-semibold text-[var(--gold-primary)]">
                    {riskDnaResult.toleranceScore} 分
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-[var(--bg-surface-3)] overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${riskDnaResult.toleranceScore}%`,
                      background: 'var(--gold-gradient)',
                    }}
                  />
                </div>
              </div>

              <div className="pt-1.5 border-t border-[var(--border-subtle)] flex items-center justify-between text-[10px] text-[var(--text-tertiary)] num-tabular">
                <span>Min-Cap 约束公式</span>
                <span>
                  min(0.5·Cap + 0.5·Tol, Cap + 12) = {riskDnaResult.score}
                </span>
              </div>
            </div>

            {/* Min-Cap Fiduciary Guardrail Alert */}
            <AnimatePresence mode="wait">
              {riskDnaResult.guardrailTriggered ? (
                <motion.div
                  key="guardrail-active"
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -4 }}
                  data-testid="fiduciary-guardrail-alert"
                  className="rounded-xl border border-[color:color-mix(in_srgb,var(--drift-amber)_48%,transparent)] bg-[var(--drift-amber-soft)] p-3.5 flex items-start gap-2.5"
                >
                  <AlertTriangle className="h-4.5 w-4.5 text-[var(--drift-amber)] shrink-0 mt-0.5" />
                  <div className="space-y-1 min-w-0">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-xs font-semibold text-[var(--text-primary)]">
                        Min-Cap 信义适当性护栏已激活
                      </span>
                      <StatusBadge tone="amber" size="xs" className="num-tabular">
                        上限锁定 {riskDnaResult.score}分
                      </StatusBadge>
                    </div>
                    <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
                      {riskDnaResult.guardrailMessageCn}
                    </p>
                  </div>
                </motion.div>
              ) : (
                <motion.div
                  key="guardrail-pass"
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -4 }}
                  className="rounded-xl border border-[color:color-mix(in_srgb,var(--alpha-emerald)_30%,transparent)] bg-[var(--alpha-emerald-soft)] px-3.5 py-2.5 flex items-center justify-between gap-2"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <ShieldCheck className="h-4 w-4 text-[var(--alpha-emerald)] shrink-0" />
                    <span className="text-xs font-medium text-[var(--text-primary)] truncate">
                      信义适当性校验通过 · 客观能力与心理意愿匹配
                    </span>
                  </div>
                  <span className="num-tabular text-[10px] text-[var(--alpha-emerald)] shrink-0">
                    Cap+12 安全
                  </span>
                </motion.div>
              )}
            </AnimatePresence>

            {/* Behavioral Diagnostic Badges */}
            <div className="flex flex-wrap items-center gap-1.5">
              {riskDnaResult.behavioralTags.map((tag) => (
                <StatusBadge
                  key={tag}
                  tone={tag.includes('护栏') ? 'amber' : 'gold'}
                  size="xs"
                >
                  {tag}
                </StatusBadge>
              ))}
            </div>
          </GlassCard>

          {/* 2. 6-Dimension Behavioral Radar Chart */}
          <GlassCard padding="lg" className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="micro-label text-[var(--gold-primary)]">
                  6-DIMENSION BEHAVIORAL RADAR
                </div>
                <h3 className="text-sm sm:text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                  六维风险行为特征雷达
                </h3>
              </div>
              <span className="num-tabular text-[11px] text-[var(--text-tertiary)]">
                实时 60fps 联动
              </span>
            </div>

            <EChartContainer
              option={radarOption}
              theme={theme}
              height={252}
              ariaLabel="六维风险行为雷达图"
            />
          </GlassCard>

          {/* 3. Live Preview: AI Recommended Target Allocation vs Current + 1-Click Apply */}
          <GlassCard variant="gold-accent" padding="lg" className="space-y-4">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="micro-label text-[var(--gold-primary)]">
                  AI RECOMMENDED TARGET ALLOCATION
                </div>
                <h3 className="text-sm sm:text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                  AI 推荐目标配置 vs 当前持仓
                </h3>
              </div>
              <StatusBadge
                tone={targetDriftFromRecommended < 0.015 ? 'emerald' : 'gold'}
                size="xs"
                className="num-tabular"
              >
                {targetDriftFromRecommended < 0.015 ? '已同步' : '待应用'}
              </StatusBadge>
            </div>

            {/* Key Expected Metrics Preview (Recommended vs Current) */}
            <div className="grid grid-cols-3 gap-2 rounded-xl bg-[var(--bg-inset)]/75 border border-[var(--border-subtle)] p-3 text-center">
              <div>
                <div className="text-[10px] text-[var(--text-tertiary)]">
                  预期年化
                </div>
                <div className="num-tabular text-sm font-semibold text-[var(--gold-primary)] mt-0.5">
                  {(recommendedMetrics.expectedReturn * 100).toFixed(2)}%
                </div>
                <div className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                  当前 {(currentMetrics.expectedReturn * 100).toFixed(2)}%
                </div>
              </div>
              <div className="border-x border-[var(--border-subtle)]">
                <div className="text-[10px] text-[var(--text-tertiary)]">
                  年化波动
                </div>
                <div className="num-tabular text-sm font-semibold text-[var(--text-primary)] mt-0.5">
                  {(recommendedMetrics.volatility * 100).toFixed(2)}%
                </div>
                <div className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                  当前 {(currentMetrics.volatility * 100).toFixed(2)}%
                </div>
              </div>
              <div>
                <div className="flex items-center justify-center gap-0.5 text-[10px] text-[var(--text-tertiary)]">
                  <span>夏普比率</span>
                  <MetricTooltip term="sharpe" align="right" />
                </div>
                <div className="num-tabular text-sm font-semibold text-[var(--alpha-emerald)] mt-0.5">
                  {recommendedMetrics.sharpe.toFixed(2)}
                </div>
                <div className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                  当前 {currentMetrics.sharpe.toFixed(2)}
                </div>
              </div>
            </div>

            {/* 5-Class Allocation Comparison Bars */}
            <div className="space-y-2.5">
              {classAllocationComparison.map((grp) => (
                <div key={grp.key} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className="h-2 w-2 rounded-full shrink-0"
                        style={{ backgroundColor: grp.color }}
                      />
                      <span className="text-[var(--text-primary)] font-medium truncate">
                        {grp.labelCn}
                      </span>
                    </div>
                    <div className="flex items-center gap-2 num-tabular shrink-0">
                      <span className="font-semibold text-[var(--gold-primary)]">
                        {(grp.recommended * 100).toFixed(1)}%
                      </span>
                      <span className="text-[11px] text-[var(--text-tertiary)]">
                        现 {(grp.current * 100).toFixed(1)}%
                      </span>
                      <span
                        className={cn(
                          'w-12 text-right text-[11px]',
                          grp.delta > 0.01
                            ? 'text-[var(--alpha-emerald)]'
                            : grp.delta < -0.01
                              ? 'text-[var(--risk-crimson)]'
                              : 'text-[var(--text-tertiary)]',
                        )}
                      >
                        {formatPercent(grp.delta, { decimals: 1, showSign: true })}
                      </span>
                    </div>
                  </div>
                  <div className="relative h-1.5 w-full rounded-full bg-[var(--bg-surface-3)] overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${Math.min(100, grp.recommended * 100)}%`,
                        backgroundColor: grp.color,
                      }}
                    />
                    <span
                      className="absolute inset-y-0 w-0.5 bg-[var(--text-primary)] opacity-70"
                      style={{ left: `${Math.min(99, grp.current * 100)}%` }}
                      title={`当前实际权重 ${(grp.current * 100).toFixed(1)}%`}
                    />
                  </div>
                </div>
              ))}
            </div>

            {/* 1-Click Apply CTA */}
            <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
              <GoldButton
                variant="primary"
                size="lg"
                fullWidth
                data-testid="apply-risk-dna-weights"
                leftIcon={
                  justApplied ? (
                    <CheckCircle2 className="h-4 w-4" />
                  ) : (
                    <Sparkles className="h-4 w-4" />
                  )
                }
                onClick={handleApplyRecommended}
              >
                {justApplied ? '已同步至全站目标组合' : '一键应用至目标组合'}
              </GoldButton>

              <div className="grid grid-cols-2 gap-2">
                <GoldButton
                  variant="secondary"
                  size="xs"
                  fullWidth
                  rightIcon={<ArrowRight className="h-3 w-3" />}
                  onClick={() => setActivePage('rebalance')}
                >
                  生成调仓指令单
                </GoldButton>
                <GoldButton
                  variant="ghost"
                  size="xs"
                  fullWidth
                  leftIcon={<Sparkles className="h-3 w-3 text-[var(--gold-primary)]" />}
                  onClick={() => setCopilotOpen(true)}
                >
                  请 CIO 深度解读
                </GoldButton>
              </div>
            </div>
          </GlassCard>
        </div>
      </motion.section>

      {/* =====================================================================
          3. BOTTOM SECTION: MULTI-GOAL WEALTH BUCKETS MANAGER
         ===================================================================== */}
      <motion.section variants={STAGGER_ITEM} className="space-y-4">
        <SectionHeader
          eyebrow="MULTI-GOAL WEALTH BUCKETS"
          title="多目标财富资金桶管理"
          subtitle="将抽象的资产净值拆分为独立的人生里程碑资金桶，每个目标均基于当前目标组合实时运行蒙特卡洛达成概率测算。"
          badge={
            <StatusBadge tone="gold" size="sm" className="num-tabular">
              共 {goals.length} 个活跃目标
            </StatusBadge>
          }
          action={
            <GoldButton
              variant={showAddGoal ? 'secondary' : 'primary'}
              size="sm"
              data-testid="toggle-add-goal-btn"
              leftIcon={
                showAddGoal ? (
                  <X className="h-3.5 w-3.5" />
                ) : (
                  <Plus className="h-3.5 w-3.5" />
                )
              }
              onClick={() => setShowAddGoal((prev) => !prev)}
            >
              {showAddGoal ? '收起创建面板' : '新增财富目标'}
            </GoldButton>
          }
        />

        {/* Inline Interactive "新增财富目标" Creator */}
        <AnimatePresence>
          {showAddGoal && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.28, ease: LUXURY_EASE }}
              className="overflow-hidden"
            >
              <GlassCard variant="gold-accent" padding="lg">
                <form onSubmit={handleCreateGoal} className="space-y-5">
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[var(--border-subtle)]">
                    <div>
                      <div className="micro-label text-[var(--gold-primary)]">
                        CREATE NEW WEALTH BUCKET
                      </div>
                      <h3 className="font-editorial text-lg font-semibold text-[var(--text-primary)] mt-0.5">
                        新建人生财富目标资金桶
                      </h3>
                    </div>

                    {/* Quick Preset Chips */}
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] text-[var(--text-tertiary)] mr-1">
                        快速模板：
                      </span>
                      {GOAL_PRESETS.map((preset) => (
                        <button
                          key={preset.nameCn}
                          type="button"
                          onClick={() => {
                            setNewGoalName(preset.nameCn);
                            setNewGoalCategory(preset.category);
                            setNewGoalTargetCny(preset.targetAmountCny);
                            setNewGoalAllocatedCny(preset.currentAllocatedCny);
                            setNewGoalMonthlyCny(preset.monthlyContributionCny);
                            setNewGoalHorizon(preset.horizonYears);
                            setNewGoalPriority(preset.priority);
                          }}
                          className="px-2.5 py-1 rounded-lg text-[11px] font-medium bg-[var(--bg-inset)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)] hover:text-[var(--gold-primary)] transition-colors"
                        >
                          {GOAL_CATEGORY_META[preset.category].labelCn}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                    {/* Left: Name, Category, Priority */}
                    <div className="lg:col-span-5 space-y-4">
                      <div className="space-y-1.5">
                        <label
                          htmlFor="new-goal-name"
                          className="text-xs font-medium text-[var(--text-secondary)]"
                        >
                          目标名称
                        </label>
                        <input
                          id="new-goal-name"
                          type="text"
                          value={newGoalName}
                          onChange={(e) => setNewGoalName(e.target.value)}
                          placeholder="例如：子女海外常春藤教育基金"
                          className="w-full h-10 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] focus:border-[var(--border-gold-strong)] px-3.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] outline-none transition-colors"
                        />
                      </div>

                      <div className="space-y-1.5">
                        <span className="text-xs font-medium text-[var(--text-secondary)]">
                          目标类别
                        </span>
                        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-2 gap-2">
                          {(
                            ['retirement', 'housing', 'education', 'wealth'] as GoalCategory[]
                          ).map((cat) => {
                            const meta = GOAL_CATEGORY_META[cat];
                            const Icon = meta.icon;
                            const active = newGoalCategory === cat;
                            return (
                              <button
                                key={cat}
                                type="button"
                                onClick={() => setNewGoalCategory(cat)}
                                className={cn(
                                  'flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-medium transition-all',
                                  active
                                    ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-primary)]'
                                    : 'bg-[var(--bg-inset)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)]',
                                )}
                              >
                                <Icon className="h-3.5 w-3.5 shrink-0" />
                                <span>{meta.labelCn}</span>
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <span className="text-xs font-medium text-[var(--text-secondary)]">
                          目标优先级
                        </span>
                        <div className="grid grid-cols-3 gap-2">
                          {(
                            ['essential', 'important', 'aspirational'] as GoalPriority[]
                          ).map((prio) => {
                            const active = newGoalPriority === prio;
                            return (
                              <button
                                key={prio}
                                type="button"
                                onClick={() => setNewGoalPriority(prio)}
                                className={cn(
                                  'rounded-xl border py-2 text-xs font-medium transition-all',
                                  active
                                    ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-primary)]'
                                    : 'bg-[var(--bg-inset)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)]',
                                )}
                              >
                                {GOAL_PRIORITY_META[prio].labelCn}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    </div>

                    {/* Right: Sliders + Instant Monte Carlo Preview */}
                    <div className="lg:col-span-7 space-y-4">
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <LuxurySlider
                          label="目标金额（支持小额如 ¥3,000 起）"
                          value={newGoalTargetCny}
                          min={500}
                          max={20000000}
                          step={500}
                          onChange={setNewGoalTargetCny}
                          valueFormatter={(v) =>
                            formatCurrency(v * currencyFactor, {
                              currency,
                              compact: v >= 100000,
                            })
                          }
                        />
                        <LuxurySlider
                          label="初始分配资金（支持 ¥500 起）"
                          value={newGoalAllocatedCny}
                          min={0}
                          max={Math.max(10000000, newGoalTargetCny)}
                          step={100}
                          onChange={setNewGoalAllocatedCny}
                          valueFormatter={(v) =>
                            formatCurrency(v * currencyFactor, {
                              currency,
                              compact: v >= 100000,
                            })
                          }
                        />
                        <LuxurySlider
                          label="每月定投金额"
                          value={newGoalMonthlyCny}
                          min={0}
                          max={100000}
                          step={100}
                          onChange={setNewGoalMonthlyCny}
                          valueFormatter={(v) =>
                            `${formatCurrency(v * currencyFactor, { currency })}/月`
                          }
                        />
                        <LuxurySlider
                          label="目标达成期限"
                          value={newGoalHorizon}
                          min={1}
                          max={30}
                          step={1}
                          onChange={setNewGoalHorizon}
                          valueFormatter={(v) => `${v} 年`}
                        />
                      </div>

                      {/* Live Draft Monte Carlo Preview Bar */}
                      {draftGoalPreview && (
                        <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/80 px-4 py-3 flex flex-wrap items-center justify-between gap-3">
                          <div className="flex items-center gap-3">
                            <Target className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
                            <div className="text-xs">
                              <span className="text-[var(--text-secondary)]">
                                实时蒙特卡洛预估达成率：
                              </span>
                              <strong
                                className={cn(
                                  'num-tabular ml-1 text-sm',
                                  draftGoalPreview.probability >= 80
                                    ? 'text-[var(--alpha-emerald)]'
                                    : draftGoalPreview.probability >= 60
                                      ? 'text-[var(--gold-primary)]'
                                      : 'text-[var(--risk-crimson)]',
                                )}
                              >
                                {draftGoalPreview.probability.toFixed(1)}%
                              </strong>
                              <span className="num-tabular text-[11px] text-[var(--text-tertiary)] ml-2">
                                (P50 中位终值{' '}
                                {formatCurrency(
                                  draftGoalPreview.medianFinalWealth * currencyFactor,
                                  { currency, compact: true },
                                )}
                                )
                              </span>
                            </div>
                          </div>

                          <div className="flex items-center gap-2 flex-wrap">
                            <GoldButton
                              variant="secondary"
                              size="sm"
                              onClick={() => void handlePreviewGoalBackend()}
                            >
                              后端核验测算
                            </GoldButton>
                            <GoldButton
                              variant="ghost"
                              size="sm"
                              onClick={() => setShowAddGoal(false)}
                            >
                              取消
                            </GoldButton>
                            <GoldButton
                              type="submit"
                              variant="primary"
                              size="sm"
                              leftIcon={<Plus className="h-3.5 w-3.5" />}
                            >
                              保存至目标资金桶
                            </GoldButton>
                          </div>
                        </div>
                      )}
                      {backendProjNote && (
                        <div className="text-[11px] num-tabular text-[var(--alpha-emerald)]">
                          {backendProjNote}
                        </div>
                      )}
                      {scopeSummary && accountScope === 'authorized_family' && (
                        <div
                          data-testid="family-anti-inference-banner"
                          className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/70 px-3 py-2 text-[11px] num-tabular text-[var(--text-secondary)] flex flex-wrap gap-x-3 gap-y-1"
                        >
                          <span>授权范围：{scopeSummary.completeness}</span>
                          <span>可见账户：{scopeSummary.visible_account_count}</span>
                          <span>隐藏未授权账户：{scopeSummary.hidden_account_count}</span>
                          <span>anti_inference={String(scopeSummary.anti_inference_protected)}</span>
                        </div>
                      )}
                    </div>
                  </div>
                </form>
              </GlassCard>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Active Wealth Goal Cards Grid */}
        {enrichedGoals.length === 0 ? (
          <GlassCard padding="lg" className="text-center py-10 space-y-3">
            <Target className="h-8 w-8 text-[var(--gold-primary)] mx-auto opacity-80" />
            <p className="text-sm text-[var(--text-secondary)]">
              暂无活跃财富目标桶，点击上方「新增财富目标」建立专属复利规划。
            </p>
          </GlassCard>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5">
            {enrichedGoals.map(
              ({
                goal,
                probability,
                medianFinalWealth,
                suggestedExtraMonthly,
                progressPct,
              }) => {
                const catMeta = GOAL_CATEGORY_META[goal.category];
                const prioMeta = GOAL_PRIORITY_META[goal.priority];
                const CatIcon = catMeta.icon;
                const probTone =
                  probability >= 80
                    ? 'emerald'
                    : probability >= 60
                      ? 'gold'
                      : 'crimson';

                return (
                  <GlassCard
                    key={goal.id}
                    variant="interactive"
                    padding="lg"
                    className="flex flex-col justify-between gap-4 min-w-0"
                  >
                    <div className="space-y-3">
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex items-start gap-2.5 min-w-0">
                          <div className="h-9 w-9 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center text-[var(--gold-primary)] shrink-0">
                            <CatIcon className="h-4.5 w-4.5" />
                          </div>
                          <div className="min-w-0">
                            <h3 className="text-sm font-semibold text-[var(--text-primary)] truncate">
                              {goal.nameCn}
                            </h3>
                            <div className="flex flex-wrap items-center gap-1.5 mt-1">
                              <StatusBadge tone={catMeta.tone} size="xs">
                                {catMeta.labelCn}
                              </StatusBadge>
                              <StatusBadge tone={prioMeta.tone} size="xs">
                                {prioMeta.labelCn}
                              </StatusBadge>
                            </div>
                          </div>
                        </div>

                        <button
                          type="button"
                          aria-label={`移除目标 ${goal.nameCn}`}
                          onClick={() => {
                            removeGoal(goal.id);
                            toast.message(`已移除财富目标：${goal.nameCn}`);
                          }}
                          className="h-7 w-7 rounded-lg flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--risk-crimson)] hover:bg-[var(--risk-crimson-soft)] transition-colors shrink-0"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>

                      {/* Funding Progress Bar */}
                      <div className="space-y-1.5">
                        <div className="flex items-baseline justify-between gap-2 num-tabular">
                          <span className="text-lg font-semibold text-[var(--text-primary)]">
                            {formatCurrency(
                              goal.currentAllocatedCny * currencyFactor,
                              { currency, compact: true },
                            )}
                          </span>
                          <span className="text-xs text-[var(--text-tertiary)]">
                            目标{' '}
                            {formatCurrency(
                              goal.targetAmountCny * currencyFactor,
                              { currency, compact: true },
                            )}{' '}
                            ({progressPct.toFixed(0)}%)
                          </span>
                        </div>

                        <div className="h-2 w-full rounded-full bg-[var(--bg-inset)] border border-[var(--border-subtle)] overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-500"
                            style={{
                              width: `${progressPct}%`,
                              background: 'var(--gold-gradient)',
                            }}
                          />
                        </div>
                      </div>

                      {/* Monte Carlo Achievement Probability & Horizon Stats */}
                      <div className="grid grid-cols-3 gap-2 rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] p-2.5 text-center">
                        <div>
                          <div className="text-[10px] text-[var(--text-tertiary)]">
                            蒙特卡洛达成率
                          </div>
                          <div className="mt-1">
                            <StatusBadge
                              tone={probTone}
                              size="xs"
                              className="num-tabular"
                            >
                              {probability.toFixed(1)}%
                            </StatusBadge>
                          </div>
                        </div>
                        <div className="border-x border-[var(--border-subtle)]">
                          <div className="text-[10px] text-[var(--text-tertiary)]">
                            月度定投
                          </div>
                          <div className="num-tabular text-xs font-semibold text-[var(--text-primary)] mt-1">
                            {formatCurrency(
                              goal.monthlyContributionCny * currencyFactor,
                              { currency, compact: true },
                            )}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] text-[var(--text-tertiary)]">
                            目标年限
                          </div>
                          <div className="num-tabular text-xs font-semibold text-[var(--text-primary)] mt-1">
                            {goal.horizonYears} 年
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Footer: P50 Forecast + Jump to Simulation */}
                    <div className="pt-2.5 border-t border-[var(--border-subtle)] flex items-center justify-between gap-2 text-[11px]">
                      <div className="text-[var(--text-secondary)] truncate num-tabular">
                        P50 预测{' '}
                        <strong className="text-[var(--gold-primary)]">
                          {formatCurrency(medianFinalWealth * currencyFactor, {
                            currency,
                            compact: true,
                          })}
                        </strong>
                        {suggestedExtraMonthly > 0 && probability < 85 && (
                          <span className="text-[var(--text-tertiary)] ml-1">
                            · 提至85%需+
                            {formatCurrency(
                              suggestedExtraMonthly * currencyFactor,
                              { currency, compact: true },
                            )}
                            /月
                          </span>
                        )}
                      </div>

                      <button
                        type="button"
                        onClick={() => handleSimulateGoalInLab(goal)}
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--gold-primary)] hover:text-[var(--gold-bright)] shrink-0 transition-colors"
                      >
                        推演
                        <ArrowRight className="h-3 w-3" />
                      </button>
                    </div>
                  </GlassCard>
                );
              },
            )}
          </div>
        )}
      </motion.section>
    </motion.div>
  );
};

export default RiskDnaPage;
