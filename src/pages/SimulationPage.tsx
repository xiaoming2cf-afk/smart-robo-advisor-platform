import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { toast } from 'sonner';
import type { ECElementEvent, EChartsOption } from 'echarts';
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  BarChart3,
  Clock,
  Flame,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Shield,
  ShieldAlert,
  ShieldCheck,
  SkipForward,
  Sparkles,
  Target,
  TrendingUp,
  Zap,
} from 'lucide-react';
import { cn, LUXURY_EASE, SPRING_TACTILE } from '@/lib/cn';
import { ASSET_MAP, PERSONA_MAP, USD_CNY_RATE } from '@/data/assets';
import { runAllStressTests } from '@/quant';
import { useWealthStore } from '@/store/useWealthStore';
import {
  runClosedLoopSimulationApi,
  runLocalClosedLoopSimulation,
  runMonteCarloApi,
} from '@/services/apiClient';
import type {
  ClosedLoopRequest,
  ClosedLoopResponse,
  EngineSource,
  MarketRegime,
  MonteCarloApiResponse,
  ShockInjectionConfig,
  SimEvent,
  SimEventType,
  SimLifeEvent,
} from '@/types/agentsSim';
import type { CurrencyCode, StressScenarioId } from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  LuxurySlider,
  MetricTooltip,
  SectionHeader,
  StatusBadge,
  type StatusTone,
} from '@/components/ui';
import {
  EChartContainer,
  createVerticalGradient,
  formatBps,
  formatCurrency,
  formatPercent,
  getAssetColor,
  getChartTheme,
  renderLuxuryTooltipHtml,
} from '@/components/viz';

// ============================================================================
// Types & Metadata
// ============================================================================

type SimLabTabId = 'closed-loop' | 'montecarlo' | 'stress';
type ShockPresetId = 'none' | 'crisis_18' | 'stagflation_24' | 'ai_bull_12';
type PlaybackSpeed = 1 | 5 | 15;

interface SimTabMeta {
  id: SimLabTabId;
  labelCn: string;
  subCn: string;
  icon: React.FC<{ className?: string }>;
}

const SIM_TABS: readonly SimTabMeta[] = [
  {
    id: 'closed-loop',
    labelCn: '动态闭环仿真沙盒',
    subCn: 'Markov + GARCH 智能体托管对照',
    icon: Activity,
  },
  {
    id: 'montecarlo',
    labelCn: '蒙特卡洛财富推演',
    subCn: '1,200–5,000 Paths 置信锥',
    icon: BarChart3,
  },
  {
    id: 'stress',
    labelCn: '极端危机压力测试',
    subCn: '6 大历史与宏观情景穿透',
    icon: ShieldAlert,
  },
];

const REGIME_STYLE: Record<
  MarketRegime,
  {
    labelCn: string;
    en: string;
    tone: StatusTone;
    bandDark: string;
    bandLight: string;
    textDark: string;
    textLight: string;
  }
> = {
  EXPANSION: {
    labelCn: '繁荣扩张',
    en: 'EXPANSION',
    tone: 'emerald',
    bandDark: 'rgba(16, 185, 129, 0.06)',
    bandLight: 'rgba(5, 150, 105, 0.055)',
    textDark: 'rgba(16, 185, 129, 0.72)',
    textLight: 'rgba(5, 150, 105, 0.78)',
  },
  STAGFLATION: {
    labelCn: '滞胀紧缩',
    en: 'STAGFLATION',
    tone: 'gold',
    bandDark: 'rgba(245, 158, 11, 0.09)',
    bandLight: 'rgba(217, 119, 6, 0.08)',
    textDark: 'rgba(245, 158, 11, 0.85)',
    textLight: 'rgba(180, 83, 9, 0.85)',
  },
  CRISIS: {
    labelCn: '流动性危机',
    en: 'CRISIS',
    tone: 'crimson',
    bandDark: 'rgba(244, 63, 94, 0.12)',
    bandLight: 'rgba(225, 29, 72, 0.095)',
    textDark: 'rgba(244, 63, 94, 0.90)',
    textLight: 'rgba(190, 18, 60, 0.90)',
  },
  RECOVERY: {
    labelCn: '复苏修复',
    en: 'RECOVERY',
    tone: 'sapphire',
    bandDark: 'rgba(56, 189, 248, 0.075)',
    bandLight: 'rgba(2, 132, 199, 0.065)',
    textDark: 'rgba(56, 189, 248, 0.80)',
    textLight: 'rgba(2, 132, 199, 0.82)',
  },
};

const SHOCK_PRESETS: Array<{
  id: ShockPresetId;
  labelCn: string;
  descCn: string;
}> = [
  { id: 'none', labelCn: '无冲击', descCn: '纯随机马尔可夫体制演化' },
  { id: 'crisis_18', labelCn: '第18月流动性危机', descCn: '6个月系统性流动性紧缩' },
  { id: 'stagflation_24', labelCn: '第24月滞胀冲击', descCn: '6个月股债双杀高通胀' },
  { id: 'ai_bull_12', labelCn: '第12月AI牛市', descCn: '盈利扩张周期与大额红利注入' },
];

const EVENT_TYPE_LABEL: Record<SimEventType, { tag: string; tone: StatusTone }> = {
  REGIME_DERISK: { tag: 'REGIME_SHIFT', tone: 'gold' },
  REGIME_RERISK: { tag: 'REGIME_SHIFT', tone: 'emerald' },
  DRIFT_REBALANCE: { tag: 'DRIFT_REBALANCE', tone: 'sapphire' },
  TLH_HARVEST: { tag: 'TLH_HARVEST', tone: 'emerald' },
  PANIC_SELL: { tag: 'PANIC_SELL', tone: 'crimson' },
  FOMO_REENTRY: { tag: 'FOMO_REENTRY', tone: 'crimson' },
  GUARDRAIL_INTERVENTION: { tag: 'PANIC_SELL_BLOCKED', tone: 'gold' },
  LIFE_EVENT_CASHFLOW: { tag: 'LIFE_EVENT_CASHFLOW', tone: 'sapphire' },
};

const SPEED_INTERVAL_MS: Record<PlaybackSpeed, number> = {
  1: 620,
  5: 145,
  15: 55,
};

function formatMoney(cny: number, currency: CurrencyCode, compact = false, showSign = false): string {
  const val = currency === 'USD' ? cny / USD_CNY_RATE : cny;
  return formatCurrency(val, { currency, compact, decimals: 0, showSign });
}

function buildClosedLoopRequest(params: {
  initialCapitalCny: number;
  monthlyContributionCny: number;
  horizonMonths: number;
  targetWeights: ClosedLoopRequest['targetWeights'];
  riskScore: number;
  driftThreshold: number;
  enableGuardrails: boolean;
  marginalTaxRate: number;
  shockPreset: ShockPresetId;
  seed: number;
}): ClosedLoopRequest {
  let injectShock: ShockInjectionConfig | undefined;
  let initialRegime: MarketRegime = 'EXPANSION';
  const lifeEvents: SimLifeEvent[] = [];

  if (params.shockPreset === 'crisis_18') {
    injectShock = {
      enabled: true,
      stepMonth: Math.min(18, Math.max(6, params.horizonMonths - 10)),
      regime: 'CRISIS',
      durationMonths: 6,
    };
    lifeEvents.push({
      month: 12,
      labelCn: '年度绩效奖金定投加仓',
      amountCny: Math.round(params.initialCapitalCny * 0.06),
    });
    if (params.horizonMonths >= 42) {
      lifeEvents.push({
        month: 36,
        labelCn: '家庭置业/教育阶段提取',
        amountCny: -Math.round(params.initialCapitalCny * 0.08),
      });
    }
  } else if (params.shockPreset === 'stagflation_24') {
    injectShock = {
      enabled: true,
      stepMonth: Math.min(24, Math.max(8, params.horizonMonths - 10)),
      regime: 'STAGFLATION',
      durationMonths: 6,
    };
    lifeEvents.push({
      month: 12,
      labelCn: '年度分红与结余注入',
      amountCny: Math.round(params.initialCapitalCny * 0.05),
    });
  } else if (params.shockPreset === 'ai_bull_12') {
    injectShock = { enabled: false, stepMonth: 12, regime: 'CRISIS', durationMonths: 1 };
    initialRegime = 'RECOVERY';
    lifeEvents.push({
      month: 12,
      labelCn: 'AI 周期股权激励与红利注入',
      amountCny: Math.round(params.initialCapitalCny * 0.1),
    });
  } else {
    injectShock = { enabled: false, stepMonth: 18, regime: 'CRISIS', durationMonths: 6 };
  }

  return {
    initialCapitalCny: params.initialCapitalCny,
    monthlyContributionCny: params.monthlyContributionCny,
    horizonMonths: params.horizonMonths,
    targetWeights: params.targetWeights,
    riskScore: params.riskScore,
    driftThreshold: params.driftThreshold,
    enableRegimeDefense: params.enableGuardrails,
    enableTlh: params.enableGuardrails,
    marginalTaxRate: params.marginalTaxRate,
    fatTailDf: 5,
    initialRegime,
    injectShock,
    lifeEvents,
    seed: params.seed,
  };
}

// ============================================================================
// Main Page Component: SimulationPage
// ============================================================================

export const SimulationPage: React.FC = () => {
  const theme = useWealthStore((s) => s.theme);
  const currency = useWealthStore((s) => s.currency);
  const backendConnected = useWealthStore((s) => s.backendConnected);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const monthlyContribution = useWealthStore((s) => s.monthlyContribution);
  const effectiveRiskScore = useWealthStore((s) => s.effectiveRiskScore);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const currentWeights = useWealthStore((s) => s.currentWeights);
  const targetWeights = useWealthStore((s) => s.targetWeights);
  const marginalTaxRate = useWealthStore((s) => s.marginalTaxRate);
  const mcParams = useWealthStore((s) => s.mcParams);
  const storeMonteCarloResult = useWealthStore((s) => s.monteCarloResult);
  const updateMcParams = useWealthStore((s) => s.updateMcParams);
  const resampleMonteCarlo = useWealthStore((s) => s.resampleMonteCarlo);
  const selectedStressScenarioId = useWealthStore((s) => s.selectedStressScenarioId);
  const setSelectedStressScenario = useWealthStore((s) => s.setSelectedStressScenario);
  const simulationInitialTab = useWealthStore((s) => s.simulationInitialTab);
  const setSimulationInitialTab = useWealthStore((s) => s.setSimulationInitialTab);
  const activeGoalVersion = useWealthStore((s) => s.activeGoalVersion);
  const setComputeSource = useWealthStore((s) => s.setComputeSource);

  const persona = PERSONA_MAP[activePersonaId];
  const chartTheme = getChartTheme(theme);

  // Active Top Tab (T028: respects simulationInitialTab from RiskDna "模拟目标")
  const [activeTab, setActiveTab] = useState<SimLabTabId>(
    simulationInitialTab === 'monte-carlo'
      ? 'montecarlo'
      : simulationInitialTab === 'stress'
        ? 'stress'
        : 'closed-loop'
  );

  useEffect(() => {
    if (simulationInitialTab === 'monte-carlo') {
      setActiveTab('montecarlo');
      setSimulationInitialTab('closed-loop');
    } else if (simulationInitialTab === 'stress') {
      setActiveTab('stress');
      setSimulationInitialTab('closed-loop');
    }
  }, [simulationInitialTab, setSimulationInitialTab]);

  // ==========================================================================
  // TAB 1 STATE: Closed-Loop Dynamic Simulation (Markov + GARCH 3-Track)
  // ==========================================================================
  const [simHorizonMonths, setSimHorizonMonths] = useState<number>(60);
  const [simMonthlySip, setSimMonthlySip] = useState<number>(monthlyContribution);
  const [shockPreset, setShockPreset] = useState<ShockPresetId>('crisis_18');
  const [simDriftThreshold, setSimDriftThreshold] = useState<number>(0.05);
  const [enableGuardrails, setEnableGuardrails] = useState<boolean>(true);
  const [simSeed, setSimSeed] = useState<number>(202612);
  const [simLoading, setSimLoading] = useState<boolean>(false);

  // Sync monthly SIP when persona switches
  useEffect(() => {
    setSimMonthlySip(monthlyContribution);
  }, [activePersonaId, monthlyContribution]);

  const initialSimReq = useMemo(
    () =>
      buildClosedLoopRequest({
        initialCapitalCny: totalCapital,
        monthlyContributionCny: simMonthlySip,
        horizonMonths: simHorizonMonths,
        targetWeights,
        riskScore: effectiveRiskScore,
        driftThreshold: simDriftThreshold,
        enableGuardrails,
        marginalTaxRate,
        shockPreset,
        seed: simSeed,
      }),
    [
      totalCapital,
      simMonthlySip,
      simHorizonMonths,
      targetWeights,
      effectiveRiskScore,
      simDriftThreshold,
      enableGuardrails,
      marginalTaxRate,
      shockPreset,
      simSeed,
    ]
  );

  // Synchronous initial state so frame 0 renders immediately with zero empty canvas
  const [simResult, setSimResult] = useState<ClosedLoopResponse>(() =>
    runLocalClosedLoopSimulation(initialSimReq)
  );
  const [cursorMonth, setCursorMonth] = useState<number>(simHorizonMonths);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(5);

  // Re-run closed-loop simulation whenever parameters change (via FastAPI + local fallback)
  const simRunSeqRef = useRef(0);
  useEffect(() => {
    const seq = ++simRunSeqRef.current;
    // Update local synchronously for crisp instant interactivity, then upgrade via FastAPI if available
    const localFast = runLocalClosedLoopSimulation(initialSimReq);
    setSimResult(localFast);
    setCursorMonth((prev) => Math.min(prev, initialSimReq.horizonMonths) || initialSimReq.horizonMonths);

    if (!backendConnected) {
      setComputeSource('backend_offline');
      setSimLoading(false);
      return;
    }

    setSimLoading(true);
    runClosedLoopSimulationApi(initialSimReq)
      .then((res) => {
        if (seq !== simRunSeqRef.current) return;
        setSimResult(res);
        setComputeSource(
          res.engineSource === 'python-backend' ? 'backend_quant' : 'local_preview'
        );
      })
      .finally(() => {
        if (seq === simRunSeqRef.current) setSimLoading(false);
      });
  }, [initialSimReq, backendConnected, setComputeSource]);

  // Adjust cursor when horizon shrinks
  useEffect(() => {
    setCursorMonth(simHorizonMonths);
    setIsPlaying(false);
  }, [simHorizonMonths]);

  // Time-Warp Playback Loop
  useEffect(() => {
    if (!isPlaying) return;
    const intervalMs = SPEED_INTERVAL_MS[playbackSpeed];
    const timer = window.setInterval(() => {
      setCursorMonth((prev) => {
        if (prev >= simResult.horizonMonths) {
          setIsPlaying(false);
          return simResult.horizonMonths;
        }
        return prev + 1;
      });
    }, intervalMs);

    return () => window.clearInterval(timer);
  }, [isPlaying, playbackSpeed, simResult.horizonMonths]);

  const handleTogglePlay = () => {
    if (isPlaying) {
      setIsPlaying(false);
      return;
    }
    if (cursorMonth >= simResult.horizonMonths) {
      setCursorMonth(1);
    }
    setIsPlaying(true);
  };

  const handleStepForward = () => {
    setIsPlaying(false);
    setCursorMonth((prev) => Math.min(simResult.horizonMonths, prev + 1));
  };

  const handleResetPlayback = () => {
    setIsPlaying(false);
    setCursorMonth(1);
  };

  const handleNewSeedSimulate = () => {
    const nextSeed = ((simSeed * 1664525 + 1013904223) >>> 0) % 999999 + 100000;
    setSimSeed(nextSeed);
    setCursorMonth(simHorizonMonths);
    setIsPlaying(false);
    toast.success('已切换随机种子并完成新路径仿真', {
      description: `Seed #${nextSeed} · 4-Regime Markov + GARCH(1,1) + Student-t (df=5)`,
    });
  };

  const activeStep = useMemo(() => {
    const idx = Math.max(0, Math.min(simResult.steps.length - 1, cursorMonth - 1));
    return simResult.steps[idx] ?? simResult.steps[0];
  }, [simResult.steps, cursorMonth]);

  const triggeredEvents = useMemo(() => {
    return simResult.events
      .filter((e) => e.month <= cursorMonth)
      .slice()
      .reverse();
  }, [simResult.events, cursorMonth]);

  // Build synchronized 3-Way Equity + Underwater Drawdown ECharts option
  const closedLoopChartOption = useMemo<EChartsOption>(() => {
    const t = chartTheme;
    const steps = simResult.steps;
    const dates = steps.map((s) => s.dateLabel);

    const agentSeries = steps.map((s) => (s.month <= cursorMonth ? s.agentNavCny : null));
    const bhSeries = steps.map((s) => (s.month <= cursorMonth ? s.buyHoldNavCny : null));
    const panicSeries = steps.map((s) => (s.month <= cursorMonth ? s.panicNavCny : null));

    const agentDdSeries = steps.map((s) =>
      s.month <= cursorMonth ? Number((s.agentDrawdown * 100).toFixed(2)) : null
    );
    const bhDdSeries = steps.map((s) =>
      s.month <= cursorMonth ? Number((s.buyHoldDrawdown * 100).toFixed(2)) : null
    );
    const panicDdSeries = steps.map((s) =>
      s.month <= cursorMonth ? Number((s.panicDrawdown * 100).toFixed(2)) : null
    );

    // Contiguous regime background bands (markArea)
    const regimeBands: Array<
      [
        {
          name: string;
          xAxis: string;
          itemStyle: { color: string };
          label: { show: boolean; color: string; fontSize: number; position: 'insideTop' };
        },
        { xAxis: string },
      ]
    > = [];

    if (steps.length > 0) {
      let startIdx = 0;
      let reg = steps[0].regime;
      for (let i = 1; i <= steps.length; i++) {
        const nextReg = i < steps.length ? steps[i].regime : null;
        if (nextReg !== reg) {
          const endIdx = i - 1;
          const span = endIdx - startIdx + 1;
          const rs = REGIME_STYLE[reg];
          regimeBands.push([
            {
              name: span >= 4 ? rs.labelCn : '',
              xAxis: steps[startIdx].dateLabel,
              itemStyle: {
                color: theme === 'dark' ? rs.bandDark : rs.bandLight,
              },
              label: {
                show: span >= 4,
                color: theme === 'dark' ? rs.textDark : rs.textLight,
                fontSize: 10,
                position: 'insideTop',
              },
            },
            {
              xAxis: steps[Math.min(steps.length - 1, endIdx + (i < steps.length ? 1 : 0))].dateLabel,
            },
          ]);
          if (nextReg) {
            startIdx = i;
            reg = nextReg;
          }
        }
      }
    }

    // Highlight key event markers on Agent curve
    const eventPoints = simResult.events
      .filter(
        (ev) =>
          ev.month <= cursorMonth &&
          (ev.eventType === 'REGIME_DERISK' ||
            ev.eventType === 'PANIC_SELL' ||
            ev.eventType === 'TLH_HARVEST')
      )
      .slice(0, 8)
      .map((ev) => {
        const st = steps[ev.month - 1];
        if (!st) return null;
        const isPanic = ev.eventType === 'PANIC_SELL';
        return {
          name: ev.titleCn,
          coord: [st.dateLabel, isPanic ? st.panicNavCny : st.agentNavCny],
          symbol: 'circle',
          symbolSize: isPanic ? 8 : 7,
          itemStyle: {
            color:
              ev.eventType === 'REGIME_DERISK'
                ? t.goldPrimary
                : ev.eventType === 'TLH_HARVEST'
                  ? t.emerald
                  : t.crimson,
            borderColor: t.bgSurface2,
            borderWidth: 1.5,
          },
        };
      })
      .filter((p): p is NonNullable<typeof p> => p !== null);

    return {
      animation: !isPlaying,
      animationDuration: 360,
      animationDurationUpdate: isPlaying ? 0 : 220,
      axisPointer: {
        link: [{ xAxisIndex: 'all' }],
        lineStyle: { color: t.crosshair, width: 1, type: 'dashed' },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'line' },
        formatter: (rawParams: unknown) => {
          const list = Array.isArray(rawParams)
            ? (rawParams as Array<{ dataIndex?: number }>)
            : [];
          const idx = list[0]?.dataIndex ?? 0;
          const step = steps[idx];
          if (!step) return '';
          const rm = REGIME_STYLE[step.regime];
          return renderLuxuryTooltipHtml({
            theme,
            title: `${step.dateLabel} · 第 ${step.month} 月`,
            subtitle: `GARCH 条件波动率 ${formatPercent(step.marketVolatilityAnn, { decimals: 1 })}`,
            badge: rm.labelCn,
            rows: [
              {
                label: 'AI 智能体自动托管',
                value: formatMoney(step.agentNavCny, currency),
                color: t.goldPrimary,
                highlight: 'gold',
                bold: true,
              },
              {
                label: '纯买入持有 Buy & Hold',
                value: formatMoney(step.buyHoldNavCny, currency),
                color: t.sapphire,
                highlight: 'sapphire',
              },
              {
                label: '追涨杀跌 Panic/FOMO',
                value: formatMoney(step.panicNavCny, currency),
                color: t.crimson,
                highlight: 'crimson',
              },
              {
                label: '智能体 / 散户回撤',
                value: `${formatPercent(step.agentDrawdown, { decimals: 1 })} / ${formatPercent(step.panicDrawdown, { decimals: 1 })}`,
                highlight: 'muted',
              },
              {
                label: '累计节税 / 滑点成本',
                value: `+${formatMoney(step.cumulativeTaxSavedCny, currency)} / -${formatMoney(step.cumulativeCostCny, currency)}`,
                highlight: 'emerald',
              },
            ],
          });
        },
      },
      legend: {
        top: 0,
        left: 0,
        itemWidth: 14,
        itemHeight: 8,
        itemGap: 16,
        textStyle: { color: t.textSecondary, fontSize: 11.5, fontFamily: t.fontSans },
        data: ['AI 智能体自动托管', '纯买入持有 Buy & Hold', '追涨杀跌 Panic/FOMO'],
      },
      grid: [
        { left: 66, right: 18, top: 38, height: '56%' },
        { left: 66, right: 18, top: '74%', height: '19%' },
      ],
      xAxis: [
        {
          type: 'category',
          gridIndex: 0,
          data: dates,
          boundaryGap: false,
          axisLine: { lineStyle: { color: t.axisLine } },
          axisTick: { show: false },
          axisLabel: { show: false },
        },
        {
          type: 'category',
          gridIndex: 1,
          data: dates,
          boundaryGap: false,
          axisLine: { lineStyle: { color: t.axisLine } },
          axisTick: { show: false },
          axisLabel: {
            color: t.textTertiary,
            fontSize: 10.5,
            fontFamily: t.fontMono,
            interval: Math.max(2, Math.floor(dates.length / 8)),
          },
        },
      ],
      yAxis: [
        {
          type: 'value',
          gridIndex: 0,
          scale: true,
          splitNumber: 4,
          splitLine: { lineStyle: { color: t.gridLine } },
          axisLabel: {
            color: t.textTertiary,
            fontSize: 10.5,
            fontFamily: t.fontMono,
            formatter: (v: number) => formatMoney(v, currency, true),
          },
        },
        {
          type: 'value',
          gridIndex: 1,
          max: 0,
          splitNumber: 2,
          splitLine: { lineStyle: { color: t.gridLine } },
          axisLabel: {
            color: t.textTertiary,
            fontSize: 10,
            fontFamily: t.fontMono,
            formatter: (v: number) => `${v}%`,
          },
        },
      ],
      series: [
        {
          name: 'AI 智能体自动托管',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          showSymbol: false,
          smooth: 0.18,
          data: agentSeries,
          lineStyle: { color: t.goldPrimary, width: 2.6 },
          itemStyle: { color: t.goldPrimary },
          areaStyle: {
            color: createVerticalGradient(
              theme === 'dark' ? 'rgba(214, 179, 106, 0.24)' : 'rgba(154, 117, 42, 0.18)',
              'rgba(214, 179, 106, 0.0)'
            ),
          },
          markArea: {
            silent: true,
            data: regimeBands,
          },
          markPoint: {
            silent: true,
            label: { show: false },
            data: eventPoints,
          },
        },
        {
          name: '纯买入持有 Buy & Hold',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          showSymbol: false,
          smooth: 0.18,
          data: bhSeries,
          lineStyle: { color: t.sapphire, width: 1.9 },
          itemStyle: { color: t.sapphire },
        },
        {
          name: '追涨杀跌 Panic/FOMO',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          showSymbol: false,
          smooth: 0.18,
          data: panicSeries,
          lineStyle: { color: t.crimson, width: 1.8, type: 'dashed' },
          itemStyle: { color: t.crimson },
        },
        // Bottom Underwater Drawdown Series
        {
          name: '智能体回撤',
          type: 'line',
          xAxisIndex: 1,
          yAxisIndex: 1,
          showSymbol: false,
          smooth: 0.15,
          data: agentDdSeries,
          lineStyle: { color: t.goldPrimary, width: 1.6 },
          areaStyle: {
            color: theme === 'dark' ? 'rgba(214, 179, 106, 0.16)' : 'rgba(154, 117, 42, 0.14)',
          },
        },
        {
          name: '买入持有回撤',
          type: 'line',
          xAxisIndex: 1,
          yAxisIndex: 1,
          showSymbol: false,
          smooth: 0.15,
          data: bhDdSeries,
          lineStyle: { color: t.sapphire, width: 1.2 },
        },
        {
          name: '追涨杀跌回撤',
          type: 'line',
          xAxisIndex: 1,
          yAxisIndex: 1,
          showSymbol: false,
          smooth: 0.15,
          data: panicDdSeries,
          lineStyle: { color: t.crimson, width: 1.3, type: 'dashed' },
          areaStyle: {
            color: theme === 'dark' ? 'rgba(244, 63, 94, 0.14)' : 'rgba(225, 29, 72, 0.10)',
          },
        },
      ],
    };
  }, [simResult, cursorMonth, theme, chartTheme, currency, isPlaying]);

  // ==========================================================================
  // TAB 2 STATE: Monte Carlo Wealth Engine (1,200 - 5,000 Paths)
  // ==========================================================================
  const [mcOverride, setMcOverride] = useState<MonteCarloApiResponse | null>(null);
  const [mc5kRunning, setMc5kRunning] = useState<boolean>(false);

  // Clear 5k override whenever underlying store mcParams or targetWeights change
  useEffect(() => {
    setMcOverride(null);
  }, [mcParams, targetWeights]);

  const activeMc = mcOverride ?? storeMonteCarloResult;
  const activeMcPaths = mcOverride?.numPaths ?? mcParams.numPaths;
  const activeMcSource: EngineSource = mcOverride?.engineSource ?? 'local-quant';
  const activeMcLatencyMs = mcOverride?.computeTimeMs ?? null;

  const handleRun5000Paths = useCallback(async () => {
    setMc5kRunning(true);
    try {
      const res = await runMonteCarloApi({
        weights: targetWeights,
        params: { ...mcParams, numPaths: 5000 },
      });
      setMcOverride(res);
      toast.success(`已完成 ${res.numPaths.toLocaleString('en-US')} 条高精度蒙特卡洛路径推演`, {
        description: `${res.engineSource === 'python-backend' ? 'Python NumPy 向量化求解' : '本地 Cholesky 引擎'} · 耗时 ${res.computeTimeMs} ms · 达成概率 ${res.goalAchievementProbability.toFixed(1)}%`,
      });
    } finally {
      setMc5kRunning(false);
    }
  }, [targetWeights, mcParams]);

  // Monte Carlo Confidence Fan Chart Option
  const mcFanOption = useMemo<EChartsOption>(() => {
    const t = chartTheme;
    const pts = activeMc.yearlyPercentiles;
    const years = pts.map((p) => (p.year === 0 ? '当前' : `第${p.year}年`));

    const p10Base = pts.map((p) => Math.round(p.p10));
    const bandP10P25 = pts.map((p) => Math.max(0, Math.round(p.p25 - p.p10)));
    const bandP25P75 = pts.map((p) => Math.max(0, Math.round(p.p75 - p.p25)));
    const bandP75P90 = pts.map((p) => Math.max(0, Math.round(p.p90 - p.p75)));

    const sampleLineSeries = activeMc.samplePaths.slice(0, 8).map((path, idx) => ({
      name: `sample-${idx}`,
      type: 'line' as const,
      data: path.map((v) => Math.round(v)),
      showSymbol: false,
      silent: true,
      smooth: 0.2,
      lineStyle: {
        color: theme === 'dark' ? 'rgba(240, 213, 147, 0.14)' : 'rgba(154, 117, 42, 0.15)',
        width: 1,
      },
      z: 1,
    }));

    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: {
          type: 'line',
          lineStyle: { color: t.crosshair, type: 'dashed' },
        },
        formatter: (rawParams: unknown) => {
          const list = Array.isArray(rawParams)
            ? (rawParams as Array<{ dataIndex?: number }>)
            : [];
          const idx = list[0]?.dataIndex ?? 0;
          const pt = pts[idx];
          if (!pt) return '';
          return renderLuxuryTooltipHtml({
            theme,
            title: pt.year === 0 ? '初始投资起算点 (Y0)' : `第 ${pt.year} 年末财富分布`,
            subtitle: mcParams.realTerms
              ? `实际购买力口径（扣除 ${(mcParams.inflationRate * 100).toFixed(1)}% 年通胀）`
              : '名义货币口径',
            badge: mcParams.fatTailMode ? 'Student-t df=5' : 'Log-Normal',
            rows: [
              {
                label: 'P90 乐观上沿',
                value: formatMoney(pt.p90, currency),
                color: t.emerald,
                highlight: 'emerald',
              },
              {
                label: 'P75 偏优分位',
                value: formatMoney(pt.p75, currency),
                color: t.goldBright,
              },
              {
                label: 'P50 中位终值',
                value: formatMoney(pt.p50, currency),
                color: t.goldPrimary,
                highlight: 'gold',
                bold: true,
              },
              {
                label: 'P25 保守分位',
                value: formatMoney(pt.p25, currency),
                color: t.sapphire,
              },
              {
                label: 'P10 逆风底线',
                value: formatMoney(pt.p10, currency),
                color: t.crimson,
                highlight: 'crimson',
              },
              {
                label: '累计投入本金',
                value: formatMoney(pt.totalContributed, currency),
                highlight: 'muted',
              },
            ],
            footer: `财富目标线：${formatMoney(mcParams.goalAmount, currency)}`,
          });
        },
      },
      legend: {
        top: 0,
        left: 0,
        itemWidth: 14,
        itemHeight: 8,
        textStyle: { color: t.textSecondary, fontSize: 11.5, fontFamily: t.fontSans },
        data: ['P50 中位路径', 'P90 乐观情景', 'P10 逆风底线', '累计投入本金'],
      },
      grid: { left: 68, right: 20, top: 40, bottom: 28 },
      xAxis: {
        type: 'category',
        data: years,
        boundaryGap: false,
        axisLine: { lineStyle: { color: t.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: t.textTertiary, fontSize: 11, fontFamily: t.fontMono },
      },
      yAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: t.gridLine } },
        axisLabel: {
          color: t.textTertiary,
          fontSize: 10.5,
          fontFamily: t.fontMono,
          formatter: (v: number) => formatMoney(v, currency, true),
        },
      },
      series: [
        // Stacked Confidence Cones (P10 -> P25 -> P75 -> P90)
        {
          name: '_p10_base',
          type: 'line',
          stack: 'mc-cone',
          data: p10Base,
          showSymbol: false,
          silent: true,
          smooth: 0.24,
          lineStyle: { opacity: 0 },
          areaStyle: { opacity: 0 },
        },
        {
          name: '_p10_p25',
          type: 'line',
          stack: 'mc-cone',
          data: bandP10P25,
          showSymbol: false,
          silent: true,
          smooth: 0.24,
          lineStyle: { opacity: 0 },
          areaStyle: {
            color: theme === 'dark' ? 'rgba(214, 179, 106, 0.10)' : 'rgba(154, 117, 42, 0.08)',
          },
        },
        {
          name: '_p25_p75',
          type: 'line',
          stack: 'mc-cone',
          data: bandP25P75,
          showSymbol: false,
          silent: true,
          smooth: 0.24,
          lineStyle: { opacity: 0 },
          areaStyle: {
            color: theme === 'dark' ? 'rgba(214, 179, 106, 0.22)' : 'rgba(154, 117, 42, 0.17)',
          },
        },
        {
          name: '_p75_p90',
          type: 'line',
          stack: 'mc-cone',
          data: bandP75P90,
          showSymbol: false,
          silent: true,
          smooth: 0.24,
          lineStyle: { opacity: 0 },
          areaStyle: {
            color: theme === 'dark' ? 'rgba(214, 179, 106, 0.10)' : 'rgba(154, 117, 42, 0.08)',
          },
        },
        ...sampleLineSeries,
        {
          name: 'P90 乐观情景',
          type: 'line',
          data: pts.map((p) => Math.round(p.p90)),
          showSymbol: false,
          smooth: 0.24,
          lineStyle: { color: t.emerald, width: 1.5, type: 'dashed' },
          itemStyle: { color: t.emerald },
          z: 4,
        },
        {
          name: 'P50 中位路径',
          type: 'line',
          data: pts.map((p) => Math.round(p.p50)),
          showSymbol: false,
          smooth: 0.24,
          lineStyle: { color: t.goldPrimary, width: 2.8 },
          itemStyle: { color: t.goldPrimary },
          z: 6,
          markLine: {
            silent: true,
            symbol: ['none', 'none'],
            lineStyle: { color: t.emerald, width: 1.6, type: 'dashed' },
            label: {
              show: true,
              position: 'insideEndTop',
              formatter: `目标 ${formatMoney(mcParams.goalAmount, currency, true)}`,
              color: t.emerald,
              fontFamily: t.fontMono,
              fontSize: 11,
              fontWeight: 600,
              backgroundColor: theme === 'dark' ? 'rgba(11,15,24,0.85)' : 'rgba(255,255,255,0.88)',
              padding: [3, 7],
              borderRadius: 6,
            },
            data: [{ yAxis: mcParams.goalAmount }],
          },
        },
        {
          name: 'P10 逆风底线',
          type: 'line',
          data: pts.map((p) => Math.round(p.p10)),
          showSymbol: false,
          smooth: 0.24,
          lineStyle: { color: t.crimson, width: 1.5, type: 'dotted' },
          itemStyle: { color: t.crimson },
          z: 4,
        },
        {
          name: '累计投入本金',
          type: 'line',
          data: pts.map((p) => Math.round(p.totalContributed)),
          showSymbol: false,
          smooth: 0.1,
          lineStyle: { color: t.sapphire, width: 1.5, type: 'dashed' },
          itemStyle: { color: t.sapphire },
          z: 5,
        },
      ],
    };
  }, [activeMc, mcParams, theme, chartTheme, currency]);

  // Terminal Wealth Distribution Histogram Option
  const mcHistOption = useMemo<EChartsOption>(() => {
    const t = chartTheme;
    const bins = activeMc.finalDistributionBins;
    const labels = bins.map((b) => formatMoney(b.midVal, currency, true));

    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (rawParams: unknown) => {
          const list = Array.isArray(rawParams)
            ? (rawParams as Array<{ dataIndex?: number }>)
            : [];
          const idx = list[0]?.dataIndex ?? 0;
          const bin = bins[idx];
          if (!bin) return '';
          const meetsGoal = bin.midVal >= mcParams.goalAmount;
          return renderLuxuryTooltipHtml({
            theme,
            title: `${formatMoney(bin.minVal, currency, true)} – ${formatMoney(bin.maxVal, currency, true)}`,
            badge: meetsGoal ? '达成目标' : '低于目标',
            rows: [
              {
                label: '落入路径数',
                value: `${bin.count.toLocaleString('en-US')} 条`,
                highlight: meetsGoal ? 'gold' : 'muted',
                bold: true,
              },
              {
                label: '频率占比',
                value: `${(bin.frequency * 100).toFixed(1)}%`,
                highlight: meetsGoal ? 'emerald' : 'crimson',
              },
            ],
          });
        },
      },
      grid: { left: 46, right: 16, top: 22, bottom: 34 },
      xAxis: {
        type: 'category',
        data: labels,
        axisLine: { lineStyle: { color: t.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: t.textTertiary,
          fontSize: 10,
          fontFamily: t.fontMono,
          interval: Math.max(1, Math.floor(labels.length / 6)),
        },
      },
      yAxis: {
        type: 'value',
        splitNumber: 3,
        splitLine: { lineStyle: { color: t.gridLine } },
        axisLabel: {
          color: t.textTertiary,
          fontSize: 10,
          fontFamily: t.fontMono,
          formatter: (v: number) => `${v}%`,
        },
      },
      series: [
        {
          name: '终值概率分布',
          type: 'bar',
          barMaxWidth: 26,
          data: bins.map((b) => {
            const meets = b.midVal >= mcParams.goalAmount;
            return {
              value: Number((b.frequency * 100).toFixed(2)),
              itemStyle: {
                borderRadius: [5, 5, 0, 0],
                color: meets
                  ? createVerticalGradient(t.goldBright, t.goldDeep)
                  : theme === 'dark'
                    ? 'rgba(148, 163, 184, 0.34)'
                    : 'rgba(100, 116, 139, 0.28)',
              },
            };
          }),
        },
      ],
    };
  }, [activeMc.finalDistributionBins, mcParams.goalAmount, theme, chartTheme, currency]);

  // ==========================================================================
  // TAB 3 STATE: 6-Scenario Historical & Macro Stress Lab
  // ==========================================================================
  const [stressPortfolioMode, setStressPortfolioMode] = useState<'target' | 'current'>('target');

  const stressResults = useMemo(() => {
    const w = stressPortfolioMode === 'target' ? targetWeights : currentWeights;
    return runAllStressTests(w, totalCapital);
  }, [stressPortfolioMode, targetWeights, currentWeights, totalCapital]);

  const activeStress = useMemo(
    () =>
      stressResults.find((r) => r.scenario.id === selectedStressScenarioId) ?? stressResults[0],
    [stressResults, selectedStressScenarioId]
  );

  // 6-Scenario Comparison Grouped Bar Chart Option
  const stressCompareOption = useMemo<EChartsOption>(() => {
    const t = chartTheme;
    const names = stressResults.map((r) => r.scenario.nameCn);

    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (rawParams: unknown) => {
          const list = Array.isArray(rawParams)
            ? (rawParams as Array<{ dataIndex?: number }>)
            : [];
          const idx = list[0]?.dataIndex ?? 0;
          const res = stressResults[idx];
          if (!res) return '';
          return renderLuxuryTooltipHtml({
            theme,
            title: res.scenario.nameCn,
            subtitle: `${res.scenario.periodLabel} · ${res.scenario.recoveryLabelCn}`,
            badge: `防御 Alpha ${formatBps(res.defensiveAlphaBps, false)}`,
            rows: [
              {
                label: '曜金组合模拟表现',
                value: formatPercent(res.portfolioReturn, { decimals: 2, showSign: true }),
                color: t.goldPrimary,
                highlight: res.portfolioReturn >= 0 ? 'emerald' : 'gold',
                bold: true,
              },
              {
                label: '经典 60/40 基准',
                value: formatPercent(res.benchmark6040Return, { decimals: 2, showSign: true }),
                color: t.sapphire,
                highlight: 'sapphire',
              },
              {
                label: '沪深300 权益基准',
                value: formatPercent(res.csi300Return, { decimals: 2, showSign: true }),
                color: t.crimson,
                highlight: 'crimson',
              },
              {
                label: '组合预估绝对盈亏',
                value: formatMoney(res.estimatedPnlCny, currency, false, true),
                highlight: res.estimatedPnlCny >= 0 ? 'emerald' : 'crimson',
                bold: true,
              },
            ],
            footer: '点击柱状图即可切换下方 10 大资产归因瀑布图',
          });
        },
      },
      legend: {
        top: 0,
        left: 0,
        itemWidth: 12,
        itemHeight: 8,
        textStyle: { color: t.textSecondary, fontSize: 11.5, fontFamily: t.fontSans },
        data: ['曜金组合', '60/40 基准', '沪深300'],
      },
      grid: { left: 56, right: 18, top: 38, bottom: 38 },
      xAxis: {
        type: 'category',
        data: names,
        axisLine: { lineStyle: { color: t.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: t.textSecondary,
          fontSize: 11,
          interval: 0,
          formatter: (val: string) => (val.length > 7 ? `${val.slice(0, 7)}\n${val.slice(7)}` : val),
        },
      },
      yAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: t.gridLine } },
        axisLabel: {
          color: t.textTertiary,
          fontSize: 10.5,
          fontFamily: t.fontMono,
          formatter: (v: number) => `${v > 0 ? '+' : ''}${v}%`,
        },
      },
      color: [t.goldPrimary, t.sapphire, t.crimson],
      series: [
        {
          name: '曜金组合',
          type: 'bar',
          barMaxWidth: 22,
          itemStyle: { color: t.goldPrimary },
          data: stressResults.map((r) => {
            const selected = r.scenario.id === activeStress.scenario.id;
            const pct = Number((r.portfolioReturn * 100).toFixed(2));
            return {
              value: pct,
              itemStyle: {
                color: selected
                  ? t.goldBright
                  : createVerticalGradient(t.goldPrimary, t.goldDeep),
                borderColor: selected ? t.textPrimary : 'transparent',
                borderWidth: selected ? 1.5 : 0,
                borderRadius: pct >= 0 ? [5, 5, 0, 0] : [0, 0, 5, 5],
              },
            };
          }),
        },
        {
          name: '60/40 基准',
          type: 'bar',
          barMaxWidth: 22,
          itemStyle: { color: t.sapphire },
          data: stressResults.map((r) => {
            const pct = Number((r.benchmark6040Return * 100).toFixed(2));
            return {
              value: pct,
              itemStyle: {
                color: t.sapphire,
                opacity: 0.78,
                borderRadius: pct >= 0 ? [5, 5, 0, 0] : [0, 0, 5, 5],
              },
            };
          }),
        },
        {
          name: '沪深300',
          type: 'bar',
          barMaxWidth: 22,
          itemStyle: { color: t.crimson },
          data: stressResults.map((r) => {
            const pct = Number((r.csi300Return * 100).toFixed(2));
            return {
              value: pct,
              itemStyle: {
                color: t.crimson,
                opacity: 0.65,
                borderRadius: pct >= 0 ? [5, 5, 0, 0] : [0, 0, 5, 5],
              },
            };
          }),
        },
      ],
    };
  }, [stressResults, activeStress.scenario.id, theme, chartTheme, currency]);

  const handleStressBarClick = useCallback(
    (params: ECElementEvent) => {
      const idx = params.dataIndex;
      const target = stressResults[idx];
      if (target) {
        setSelectedStressScenario(target.scenario.id);
      }
    },
    [stressResults, setSelectedStressScenario]
  );

  // Selected Scenario Asset-Level Attribution Waterfall/Diverging Bar Chart
  const stressAttributionOption = useMemo<EChartsOption>(() => {
    const t = chartTheme;
    const sorted = [...activeStress.contributions].sort((a, b) => a.contribution - b.contribution);
    const contribPcts = sorted.map((c) => Number((c.contribution * 100).toFixed(2)));
    const minPct = Math.min(0, ...contribPcts);
    const maxPct = Math.max(0, ...contribPcts);
    // Generous left/right X-axis headroom so outside negative bar labels never collide with Y-axis labels
    const xAxisMin = minPct < 0 ? Math.floor(minPct * 1.48 - 2) : 0;
    const xAxisMax = maxPct > 0 ? Math.ceil(maxPct * 1.38 + 1.5) : 2;

    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (rawParams: unknown) => {
          const list = Array.isArray(rawParams)
            ? (rawParams as Array<{ dataIndex?: number }>)
            : [];
          const idx = list[0]?.dataIndex ?? 0;
          const item = sorted[idx];
          if (!item) return '';
          const asset = ASSET_MAP[item.assetId];
          const pnlCny = totalCapital * item.contribution;
          return renderLuxuryTooltipHtml({
            theme,
            title: `${asset.shortNameCn} (${asset.ticker})`,
            subtitle: `组合权重 ${formatPercent(item.weight, { decimals: 1 })} · 单资产冲击 ${formatPercent(item.assetShock, { decimals: 1, showSign: true })}`,
            badge: item.contribution >= 0 ? '避风港贡献' : '回撤拖累',
            rows: [
              {
                label: '对组合收益贡献',
                value: formatPercent(item.contribution, { decimals: 2, showSign: true }),
                color: getAssetColor(item.assetId, theme),
                highlight: item.contribution >= 0 ? 'emerald' : 'crimson',
                bold: true,
              },
              {
                label: '预估盈亏金额',
                value: formatMoney(pnlCny, currency, false, true),
                highlight: pnlCny >= 0 ? 'emerald' : 'crimson',
              },
            ],
          });
        },
      },
      grid: { left: 124, right: 58, top: 14, bottom: 26 },
      xAxis: {
        type: 'value',
        min: xAxisMin,
        max: xAxisMax,
        splitLine: { lineStyle: { color: t.gridLine } },
        axisLabel: {
          color: t.textTertiary,
          fontSize: 10.5,
          fontFamily: t.fontMono,
          formatter: (v: number) => `${v > 0 ? '+' : ''}${v}%`,
        },
      },
      yAxis: {
        type: 'category',
        data: sorted.map((c) => `${ASSET_MAP[c.assetId].shortNameCn} ${ASSET_MAP[c.assetId].ticker}`),
        axisLine: { lineStyle: { color: t.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: t.textSecondary, fontSize: 11, margin: 12 },
      },
      series: [
        {
          name: '资产贡献度',
          type: 'bar',
          barMaxWidth: 16,
          label: {
            show: true,
            position: 'outside',
            fontFamily: t.fontMono,
            fontSize: 10.5,
            color: t.textSecondary,
            formatter: (p: unknown) => {
              const v = Number((p as { value?: number }).value ?? 0);
              return `${v > 0 ? '+' : ''}${v.toFixed(2)}%`;
            },
          },
          data: sorted.map((c) => {
            const val = Number((c.contribution * 100).toFixed(2));
            return {
              value: val,
              itemStyle: {
                color: val >= 0 ? t.emerald : t.crimson,
                borderRadius: val >= 0 ? [0, 5, 5, 0] : [5, 0, 0, 5],
              },
            };
          }),
        },
      ],
    };
  }, [activeStress, theme, chartTheme, totalCapital, currency]);

  // Live behavioral gap at current cursor month
  const liveBehaviorSavingsCny = activeStep
    ? activeStep.agentNavCny - activeStep.panicNavCny
    : simResult.attribution.behavioralSavingsCny;
  const activeRegimeMeta = REGIME_STYLE[activeStep?.regime ?? 'EXPANSION'];

  // Goal Probability Ring calculations for Tab 2
  const goalProb = activeMc.goalAchievementProbability;
  const probRingRadius = 46;
  const probRingCirc = 2 * Math.PI * probRingRadius;
  const probDashOffset = probRingCirc * (1 - Math.max(0, Math.min(100, goalProb)) / 100);
  const probColor =
    goalProb >= 80
      ? 'var(--alpha-emerald)'
      : goalProb >= 60
        ? 'var(--gold-primary)'
        : 'var(--risk-crimson)';

  return (
    <div className="space-y-5 sm:space-y-6 pb-8">
      {/* Page Editorial Header */}
      <SectionHeader
        editorial
        eyebrow="AURELIA SIMLAB · DYNAMIC QUANT SIMULATION"
        title="市场模拟与压力测试"
        subtitle={`当前受托账户：${persona.nameCn}（${riskDnaResult.tierCode} ${riskDnaResult.tierNameCn} · 本金 ${formatMoney(totalCapital, currency, true)} · 目标版本 v${activeGoalVersion}）`}
        badge={
          <StatusBadge
            tone={
              simResult.engineSource === 'python-backend'
                ? 'emerald'
                : backendConnected
                  ? 'gold'
                  : 'crimson'
            }
            size="sm"
            dot
            pulse={simResult.engineSource === 'python-backend'}
          >
            {simResult.engineSource === 'python-backend'
              ? '后端实时求解（Python Markov+GARCH）'
              : backendConnected
                ? '本地试算预览（非正式后端求解）'
                : '后端离线 · 仅本地试算预览'}
          </StatusBadge>
        }
      />

      {/* Refined 3-Tab Institutional Pill Switcher */}
      <div
        role="tablist"
        aria-label="仿真实验室三大模块"
        className="grid grid-cols-1 sm:grid-cols-3 gap-2 p-1.5 rounded-2xl bg-[var(--bg-surface-1)]/90 border border-[var(--border-subtle)] backdrop-blur-md"
      >
        {SIM_TABS.map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(tab.id)}
              className={cn(
                'relative flex items-center gap-3 rounded-xl px-4 py-3 text-left transition-colors min-w-0',
                active
                  ? 'text-[var(--text-primary)]'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              )}
            >
              {active && (
                <motion.div
                  layoutId="simlab-active-tab"
                  transition={SPRING_TACTILE}
                  className="absolute inset-0 rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-gold)] shadow-[var(--shadow-card)]"
                />
              )}
              <div
                className={cn(
                  'relative z-10 h-9 w-9 rounded-xl flex items-center justify-center shrink-0 border transition-colors',
                  active
                    ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-bright)]'
                    : 'bg-[var(--bg-surface-3)]/80 border-[var(--border-subtle)] text-[var(--text-tertiary)]'
                )}
              >
                <Icon className="h-4 w-4" />
              </div>
              <div className="relative z-10 min-w-0">
                <div className="text-xs sm:text-[13px] font-semibold truncate">{tab.labelCn}</div>
                <div className="text-[10.5px] text-[var(--text-tertiary)] truncate">{tab.subCn}</div>
              </div>
            </button>
          );
        })}
      </div>

      {/* ====================================================================
          TAB 1: DYNAMIC CLOSED-LOOP SIMULATION SANDBOX
         ==================================================================== */}
      <AnimatePresence mode="wait">
        {activeTab === 'closed-loop' && (
          <motion.div
            key="tab-closed-loop"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.24, ease: LUXURY_EASE } }}
            exit={{ opacity: 0, y: -4, transition: { duration: 0.14 } }}
            className="space-y-5"
          >
            {/* Interactive Simulation Controls Panel */}
            <GlassCard variant="default" padding="md" className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-12 gap-4 items-end">
                {/* Horizon Pills */}
                <div className="xl:col-span-2 space-y-1.5">
                  <div className="micro-label">仿真周期 (HORIZON)</div>
                  <div className="inline-flex w-full rounded-xl bg-[var(--bg-inset)] p-1 border border-[var(--border-subtle)]">
                    {[
                      { months: 36, label: '3年' },
                      { months: 60, label: '5年' },
                      { months: 120, label: '10年' },
                    ].map((opt) => (
                      <button
                        key={opt.months}
                        type="button"
                        onClick={() => setSimHorizonMonths(opt.months)}
                        className={cn(
                          'flex-1 rounded-lg py-1.5 text-xs font-medium num-tabular transition-all',
                          simHorizonMonths === opt.months
                            ? 'bg-[var(--gold-wash)] text-[var(--gold-bright)] border border-[var(--border-gold)]'
                            : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
                        )}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Monthly Contribution Slider */}
                <div className="xl:col-span-3">
                  <LuxurySlider
                    label="月度纪律定投"
                    value={simMonthlySip}
                    min={0}
                    max={100000}
                    step={2000}
                    onChange={setSimMonthlySip}
                    valueFormatter={(v) => `${formatMoney(v, currency)}/月`}
                  />
                </div>

                {/* Mid-Path Crisis Shock Injection Selector */}
                <div className="xl:col-span-4 space-y-1.5">
                  <div className="micro-label text-[var(--gold-primary)]">
                    中段宏观冲击注入 (SHOCK INJECTION)
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {SHOCK_PRESETS.map((sp) => {
                      const active = shockPreset === sp.id;
                      return (
                        <button
                          key={sp.id}
                          type="button"
                          onClick={() => setShockPreset(sp.id)}
                          title={sp.descCn}
                          className={cn(
                            'rounded-xl px-2.5 py-1.5 text-[11px] font-medium border text-left truncate transition-all',
                            active
                              ? sp.id === 'crisis_18'
                                ? 'bg-[var(--risk-crimson-soft)] border-[color:color-mix(in_srgb,var(--risk-crimson)_42%,transparent)] text-[var(--risk-crimson)]'
                                : sp.id === 'stagflation_24'
                                  ? 'bg-[var(--drift-amber-soft)] border-[color:color-mix(in_srgb,var(--drift-amber)_42%,transparent)] text-[var(--drift-amber)]'
                                  : 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-bright)]'
                              : 'bg-[var(--bg-surface-2)]/80 border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)]'
                          )}
                        >
                          {sp.labelCn}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Drift Rebalance Threshold + Guardrail + Reseed */}
                <div className="xl:col-span-3 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="micro-label">漂移再平衡阈值</span>
                    <div className="inline-flex rounded-lg bg-[var(--bg-inset)] p-0.5 border border-[var(--border-subtle)]">
                      {[0.03, 0.05, 0.08].map((th) => (
                        <button
                          key={th}
                          type="button"
                          onClick={() => setSimDriftThreshold(th)}
                          className={cn(
                            'px-2 py-0.5 rounded-md text-[11px] num-tabular font-medium transition-colors',
                            Math.abs(simDriftThreshold - th) < 0.005
                              ? 'bg-[var(--gold-wash)] text-[var(--gold-bright)] border border-[var(--border-gold)]'
                              : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
                          )}
                        >
                          {(th * 100).toFixed(0)}%
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => setEnableGuardrails((v) => !v)}
                      className={cn(
                        'flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl px-2.5 py-1.5 text-[11px] font-medium border transition-all',
                        enableGuardrails
                          ? 'bg-[var(--alpha-emerald-soft)] border-[color:color-mix(in_srgb,var(--alpha-emerald)_35%,transparent)] text-[var(--alpha-emerald)]'
                          : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-tertiary)]'
                      )}
                    >
                      <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate">启用AI行为纠偏护栏</span>
                    </button>

                    <GoldButton
                      variant="secondary"
                      size="xs"
                      loading={simLoading}
                      leftIcon={<RefreshCw className="h-3 w-3" />}
                      onClick={handleNewSeedSimulate}
                      title="切换随机种子并重新生成市场路径"
                    >
                      重演
                    </GoldButton>
                  </div>
                </div>
              </div>
            </GlassCard>

            {/* Live Time-Warp Playback Bar + Active Market Regime Pill */}
            <GlassCard variant="gold-accent" padding="sm">
              <div className="flex flex-col lg:flex-row lg:items-center gap-3.5">
                {/* Transport Buttons */}
                <div className="flex items-center gap-1.5 shrink-0 flex-wrap">
                  <GoldButton
                    variant="primary"
                    size="sm"
                    leftIcon={
                      isPlaying ? (
                        <Pause className="h-3.5 w-3.5 fill-current" />
                      ) : (
                        <Play className="h-3.5 w-3.5 fill-current" />
                      )
                    }
                    onClick={handleTogglePlay}
                  >
                    {isPlaying ? '暂停' : cursorMonth >= simResult.horizonMonths ? '从头播放' : '播放'}
                  </GoldButton>

                  <GoldButton
                    variant="secondary"
                    size="sm"
                    leftIcon={<SkipForward className="h-3.5 w-3.5" />}
                    onClick={handleStepForward}
                    disabled={cursorMonth >= simResult.horizonMonths}
                  >
                    +1月
                  </GoldButton>

                  <GoldButton
                    variant="ghost"
                    size="sm"
                    leftIcon={<RotateCcw className="h-3.5 w-3.5" />}
                    onClick={handleResetPlayback}
                  >
                    重置
                  </GoldButton>

                  {/* Speed Pills */}
                  <div className="inline-flex rounded-xl bg-[var(--bg-inset)] p-0.5 border border-[var(--border-subtle)] ml-1">
                    {([1, 5, 15] as PlaybackSpeed[]).map((spd) => (
                      <button
                        key={spd}
                        type="button"
                        onClick={() => setPlaybackSpeed(spd)}
                        className={cn(
                          'px-2 py-1 rounded-lg text-[11px] font-semibold num-tabular transition-colors',
                          playbackSpeed === spd
                            ? 'bg-[var(--gold-wash)] text-[var(--gold-bright)] border border-[var(--border-gold)]'
                            : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
                        )}
                      >
                        {spd}x
                      </button>
                    ))}
                  </div>
                </div>

                {/* Timeline Scrub Slider */}
                <div className="flex-1 min-w-0 flex items-center gap-3">
                  <span className="num-tabular text-xs font-semibold text-[var(--gold-bright)] shrink-0">
                    {activeStep?.dateLabel ?? '2027-01'}
                  </span>
                  <input
                    type="range"
                    min={1}
                    max={simResult.horizonMonths}
                    step={1}
                    value={cursorMonth}
                    aria-label="闭环仿真时间轴进度条"
                    onChange={(e) => {
                      setIsPlaying(false);
                      setCursorMonth(Number(e.target.value));
                    }}
                    className="luxury-range flex-1"
                  />
                  <span className="num-tabular text-[11px] text-[var(--text-tertiary)] shrink-0">
                    M{cursorMonth}/{simResult.horizonMonths}
                  </span>
                </div>

                {/* Live Market Regime Pill + Active Volatility */}
                <div className="flex items-center gap-2 shrink-0 flex-wrap">
                  <StatusBadge
                    tone={activeRegimeMeta.tone}
                    size="md"
                    dot
                    pulse={activeStep?.regime === 'CRISIS' || isPlaying}
                  >
                    {activeRegimeMeta.labelCn} · 波动{' '}
                    {formatPercent(activeStep?.marketVolatilityAnn ?? 0.12, { decimals: 1 })}
                  </StatusBadge>
                  <span className="num-tabular text-[11px] text-[var(--text-tertiary)] hidden xl:inline">
                    Seed #{simResult.seed}
                  </span>
                </div>
              </div>
            </GlassCard>

            {/* 3-Way Synchronized Equity & Underwater Drawdown Canvas */}
            <GlassCard variant="elevated" padding="md">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-3">
                <div>
                  <div className="micro-label text-[var(--gold-primary)]">
                    3-TRACK CLOSED-LOOP EQUITY &amp; DRAWDOWN TRAJECTORY
                  </div>
                  <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                    AI 全自动智能体托管 vs 纯买入持有 vs 追涨杀跌散户（含实盘滑点与体制色带）
                  </h3>
                </div>
                <div className="flex items-center gap-3 flex-wrap text-xs num-tabular">
                  <span className="text-[var(--gold-bright)] font-semibold">
                    AI托管 {formatMoney(activeStep?.agentNavCny ?? totalCapital, currency, true)}
                  </span>
                  <span className="text-[var(--analytics-sapphire)]">
                    买入持有 {formatMoney(activeStep?.buyHoldNavCny ?? totalCapital, currency, true)}
                  </span>
                  <span className="text-[var(--risk-crimson)]">
                    追涨杀跌 {formatMoney(activeStep?.panicNavCny ?? totalCapital, currency, true)}
                  </span>
                </div>
              </div>

              <EChartContainer
                option={closedLoopChartOption}
                theme={theme}
                height={420}
                notMerge={true}
                ariaLabel="三轨动态闭环仿真净值与回撤对比图"
              />
            </GlassCard>

            {/* Decomposed Alpha Attribution Strip (4 Luxury Attribution Cards) */}
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
              <GlassCard variant="interactive" padding="md" className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="micro-label">REBALANCE ALPHA</span>
                  <TrendingUp className="h-4 w-4 text-[var(--gold-primary)]" />
                </div>
                <div className="text-xs text-[var(--text-secondary)]">再平衡超额收益 (bps)</div>
                <div
                  className={cn(
                    'num-tabular text-2xl font-semibold',
                    simResult.attribution.rebalanceAlphaBps >= 0
                      ? 'text-[var(--gold-bright)]'
                      : 'text-[var(--risk-crimson)]'
                  )}
                >
                  {formatBps(simResult.attribution.rebalanceAlphaBps, false)}
                </div>
                <div className="flex items-center justify-between text-[11px] text-[var(--text-tertiary)] num-tabular">
                  <span>净超额 {formatBps(simResult.attribution.netAgentAlphaBps, false)}</span>
                  <span>滑点费率 {simResult.attribution.executionCostBps} bps</span>
                </div>
              </GlassCard>

              <GlassCard variant="interactive" padding="md" className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="micro-label">TAX-LOSS HARVESTING</span>
                  <Sparkles className="h-4 w-4 text-[var(--alpha-emerald)]" />
                </div>
                <div className="text-xs text-[var(--text-secondary)]">税务亏损收割节税</div>
                <div className="num-tabular text-2xl font-semibold text-[var(--alpha-emerald)]">
                  +{formatMoney(activeStep?.cumulativeTaxSavedCny ?? 0, currency)}
                </div>
                <div className="flex items-center justify-between text-[11px] text-[var(--text-tertiary)] num-tabular">
                  <span>年化节税 {formatBps(simResult.attribution.tlhTaxAlphaBps, false)}</span>
                  <span>30天防洗售合规</span>
                </div>
              </GlassCard>

              <GlassCard variant="interactive" padding="md" className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="micro-label">CRISIS PROTECTION</span>
                  <Shield className="h-4 w-4 text-[var(--analytics-sapphire)]" />
                </div>
                <div className="text-xs text-[var(--text-secondary)]">危机降险回撤保护 (bps)</div>
                <div
                  className={cn(
                    'num-tabular text-2xl font-semibold',
                    simResult.attribution.regimeProtectionBps >= 0
                      ? 'text-[var(--analytics-sapphire)]'
                      : 'text-[var(--drift-amber)]'
                  )}
                >
                  {formatBps(simResult.attribution.regimeProtectionBps, false)}
                </div>
                <div className="flex items-center justify-between text-[11px] text-[var(--text-tertiary)] num-tabular">
                  <span>AI回撤 {formatPercent(simResult.summary.agent.maxDrawdown, { decimals: 1 })}</span>
                  <span>B&amp;H {formatPercent(simResult.summary.buyHold.maxDrawdown, { decimals: 1 })}</span>
                </div>
              </GlassCard>

              <GlassCard variant="gold-accent" padding="md" className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="micro-label text-[var(--gold-primary)]">BEHAVIORAL GUARDRAIL</span>
                  <ShieldCheck className="h-4 w-4 text-[var(--gold-bright)]" />
                </div>
                <div className="text-xs text-[var(--text-secondary)]">对比追涨杀跌少亏</div>
                <div
                  className={cn(
                    'num-tabular text-2xl font-semibold',
                    liveBehaviorSavingsCny >= 0
                      ? 'text-[var(--gold-bright)]'
                      : 'text-[var(--risk-crimson)]'
                  )}
                >
                  {formatMoney(liveBehaviorSavingsCny, currency, false, true)}
                </div>
                <div className="flex items-center justify-between text-[11px] text-[var(--text-tertiary)] num-tabular">
                  <span>已扣实盘摩擦 {formatMoney(activeStep?.cumulativeCostCny ?? 0, currency)}</span>
                  <span>零未来函数</span>
                </div>
              </GlassCard>
            </div>

            {/* Bottom Split: Live Autonomous Event Ticker (7 cols) + 3-Track Scorecard (5 cols) */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
              {/* Live Autonomous Agent Event Ticker */}
              <GlassCard variant="default" padding="md" className="xl:col-span-7 space-y-3 min-w-0">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div>
                    <div className="micro-label text-[var(--gold-primary)]">
                      LIVE AUTONOMOUS AGENT EVENT TICKER
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                      智能体闭环触发日志流（随播放进度实时播报）
                    </h3>
                  </div>
                  <StatusBadge tone="gold" size="xs" className="num-tabular">
                    已触发 {triggeredEvents.length} / {simResult.events.length} 事件
                  </StatusBadge>
                </div>

                <div className="max-h-[360px] overflow-y-auto pr-1 space-y-2.5">
                  {triggeredEvents.length === 0 ? (
                    <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] p-6 text-center text-xs text-[var(--text-tertiary)]">
                      当前播放进度（第 {cursorMonth} 月）尚无再平衡或危机事件触发，点击播放或拖动时间轴观察智能体自主响应。
                    </div>
                  ) : (
                    triggeredEvents.map((ev: SimEvent) => {
                      const evMeta = EVENT_TYPE_LABEL[ev.eventType];
                      return (
                        <div
                          key={ev.id}
                          className={cn(
                            'rounded-xl border p-3 transition-colors',
                            ev.track === 'panic'
                              ? 'bg-[var(--risk-crimson-soft)]/55 border-[color:color-mix(in_srgb,var(--risk-crimson)_30%,transparent)]'
                              : 'bg-[var(--bg-surface-2)]/85 border-[var(--border-subtle)] hover:border-[var(--border-gold)]'
                          )}
                        >
                          <div className="flex items-start justify-between gap-2 flex-wrap mb-1">
                            <div className="flex items-center gap-2 flex-wrap min-w-0">
                              <span className="num-tabular text-[11px] font-semibold text-[var(--gold-bright)]">
                                {ev.dateLabel} (M{ev.month})
                              </span>
                              <StatusBadge tone={evMeta.tone} size="xs">
                                {evMeta.tag}
                              </StatusBadge>
                            </div>
                            <span
                              className={cn(
                                'num-tabular text-xs font-semibold shrink-0',
                                ev.impactCny >= 0
                                  ? 'text-[var(--alpha-emerald)]'
                                  : 'text-[var(--risk-crimson)]'
                              )}
                            >
                              {formatMoney(ev.impactCny, currency, false, true)}
                            </span>
                          </div>
                          <div className="text-xs font-semibold text-[var(--text-primary)]">
                            {ev.titleCn}
                          </div>
                          <p className="text-[11.5px] leading-relaxed text-[var(--text-secondary)] mt-0.5">
                            {ev.detailCn}
                          </p>
                        </div>
                      );
                    })
                  )}
                </div>
              </GlassCard>

              {/* 3-Track Head-to-Head Scorecard + Regime Breakdown */}
              <GlassCard variant="default" padding="md" className="xl:col-span-5 space-y-4 min-w-0">
                <div>
                  <div className="micro-label text-[var(--gold-primary)]">
                    3-TRACK INSTITUTIONAL SCORECARD
                  </div>
                  <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                    全周期三轨绩效与体制分布对照
                  </h3>
                </div>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/65 overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-[var(--border-subtle)] text-[10.5px] text-[var(--text-tertiary)]">
                        <th className="py-2 px-3 font-medium">策略轨道</th>
                        <th className="py-2 px-2 text-right font-medium">期末资产</th>
                        <th className="py-2 px-2 text-right font-medium">年化</th>
                        <th className="py-2 px-2 text-right font-medium">夏普</th>
                        <th className="py-2 px-3 text-right font-medium">最大回撤</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)] num-tabular">
                      <tr className="bg-[var(--gold-wash)]/45">
                        <td className="py-2.5 px-3 font-sans font-semibold text-[var(--gold-bright)] whitespace-nowrap">
                          AI 智能体托管
                        </td>
                        <td className="py-2.5 px-2 text-right font-semibold text-[var(--text-primary)]">
                          {formatMoney(simResult.summary.agent.finalWealthCny, currency, true)}
                        </td>
                        <td className="py-2.5 px-2 text-right text-[var(--alpha-emerald)]">
                          {formatPercent(simResult.summary.agent.cagr, { decimals: 2, showSign: true })}
                        </td>
                        <td className="py-2.5 px-2 text-right text-[var(--gold-bright)]">
                          {simResult.summary.agent.sharpe.toFixed(2)}
                        </td>
                        <td className="py-2.5 px-3 text-right text-[var(--text-secondary)]">
                          {formatPercent(simResult.summary.agent.maxDrawdown, { decimals: 1 })}
                        </td>
                      </tr>
                      <tr>
                        <td className="py-2.5 px-3 font-sans font-medium text-[var(--analytics-sapphire)] whitespace-nowrap">
                          纯买入持有
                        </td>
                        <td className="py-2.5 px-2 text-right text-[var(--text-primary)]">
                          {formatMoney(simResult.summary.buyHold.finalWealthCny, currency, true)}
                        </td>
                        <td className="py-2.5 px-2 text-right text-[var(--text-secondary)]">
                          {formatPercent(simResult.summary.buyHold.cagr, { decimals: 2, showSign: true })}
                        </td>
                        <td className="py-2.5 px-2 text-right text-[var(--text-secondary)]">
                          {simResult.summary.buyHold.sharpe.toFixed(2)}
                        </td>
                        <td className="py-2.5 px-3 text-right text-[var(--text-secondary)]">
                          {formatPercent(simResult.summary.buyHold.maxDrawdown, { decimals: 1 })}
                        </td>
                      </tr>
                      <tr>
                        <td className="py-2.5 px-3 font-sans font-medium text-[var(--risk-crimson)] whitespace-nowrap">
                          追涨杀跌散户
                        </td>
                        <td className="py-2.5 px-2 text-right text-[var(--text-primary)]">
                          {formatMoney(simResult.summary.panicInvestor.finalWealthCny, currency, true)}
                        </td>
                        <td className="py-2.5 px-2 text-right text-[var(--risk-crimson)]">
                          {formatPercent(simResult.summary.panicInvestor.cagr, { decimals: 2, showSign: true })}
                        </td>
                        <td className="py-2.5 px-2 text-right text-[var(--risk-crimson)]">
                          {simResult.summary.panicInvestor.sharpe.toFixed(2)}
                        </td>
                        <td className="py-2.5 px-3 text-right text-[var(--risk-crimson)]">
                          {formatPercent(simResult.summary.panicInvestor.maxDrawdown, { decimals: 1 })}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>

                {/* Regime Month Distribution Bar */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="micro-label">MARKOV 体制月数分布</span>
                    <span className="num-tabular text-[var(--text-tertiary)]">
                      共 {simResult.horizonMonths} 个月
                    </span>
                  </div>
                  <div className="h-2.5 w-full rounded-full overflow-hidden flex bg-[var(--bg-inset)] border border-[var(--border-subtle)]">
                    {(['EXPANSION', 'STAGFLATION', 'CRISIS', 'RECOVERY'] as MarketRegime[]).map(
                      (reg) => {
                        const cnt = simResult.regimeBreakdown[reg] ?? 0;
                        const pct = (cnt / Math.max(1, simResult.horizonMonths)) * 100;
                        if (pct <= 0) return null;
                        const colorVar =
                          reg === 'EXPANSION'
                            ? 'var(--alpha-emerald)'
                            : reg === 'STAGFLATION'
                              ? 'var(--drift-amber)'
                              : reg === 'CRISIS'
                                ? 'var(--risk-crimson)'
                                : 'var(--analytics-sapphire)';
                        return (
                          <div
                            key={reg}
                            style={{ width: `${pct}%`, backgroundColor: colorVar }}
                            title={`${REGIME_STYLE[reg].labelCn}: ${cnt} 个月`}
                          />
                        );
                      }
                    )}
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[11px] num-tabular">
                    {(['EXPANSION', 'STAGFLATION', 'CRISIS', 'RECOVERY'] as MarketRegime[]).map(
                      (reg) => (
                        <div
                          key={`rb-${reg}`}
                          className="flex items-center justify-between rounded-lg bg-[var(--bg-surface-2)]/70 border border-[var(--border-subtle)] px-2.5 py-1.5"
                        >
                          <span className="font-sans text-[var(--text-secondary)]">
                            {REGIME_STYLE[reg].labelCn}
                          </span>
                          <span className="font-semibold text-[var(--text-primary)]">
                            {simResult.regimeBreakdown[reg] ?? 0} 月
                          </span>
                        </div>
                      )
                    )}
                  </div>
                </div>
              </GlassCard>
            </div>
          </motion.div>
        )}

        {/* ====================================================================
            TAB 2: MONTE CARLO WEALTH PROJECTION (1,200 - 5,000 PATHS)
           ==================================================================== */}
        {activeTab === 'montecarlo' && (
          <motion.div
            key="tab-montecarlo"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.24, ease: LUXURY_EASE } }}
            exit={{ opacity: 0, y: -4, transition: { duration: 0.14 } }}
            className="space-y-5"
          >
            {/* Monte Carlo Controls + Goal Achievement Radial Readout */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
              {/* Left 8 Cols: Parameter Sliders & Toggles */}
              <GlassCard variant="default" padding="md" className="xl:col-span-8 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="micro-label text-[var(--gold-primary)]">
                      STOCHASTIC WEALTH ENGINE · 参数实验室
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                      蒙特卡洛参数与尾部风险配置
                    </h3>
                  </div>

                  <div className="flex items-center gap-2 flex-wrap">
                    <StatusBadge
                      tone={activeMcSource === 'python-backend' ? 'emerald' : 'gold'}
                      size="xs"
                      dot
                    >
                      {activeMcPaths.toLocaleString('en-US')} Paths ·{' '}
                      {activeMcSource === 'python-backend' ? 'Python NumPy' : 'Local Cholesky'}
                      {activeMcLatencyMs !== null ? ` (${activeMcLatencyMs}ms)` : ''}
                    </StatusBadge>
                    <GoldButton
                      variant="secondary"
                      size="xs"
                      leftIcon={<RefreshCw className="h-3 w-3" />}
                      onClick={() => {
                        resampleMonteCarlo();
                        toast.info('已刷新蒙特卡洛随机种子');
                      }}
                    >
                      重新抽样
                    </GoldButton>
                    <GoldButton
                      variant="primary"
                      size="xs"
                      loading={mc5kRunning}
                      leftIcon={<Zap className="h-3 w-3" />}
                      onClick={() => void handleRun5000Paths()}
                    >
                      运行 5,000 路径高精度推演
                    </GoldButton>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <LuxurySlider
                    label="投资期限 (Horizon)"
                    value={mcParams.horizonYears}
                    min={5}
                    max={30}
                    step={1}
                    onChange={(v) => updateMcParams({ horizonYears: v })}
                    valueFormatter={(v) => `${v} 年`}
                    marks={[
                      { value: 5, label: '5年' },
                      { value: 10, label: '10年' },
                      { value: 20, label: '20年' },
                      { value: 30, label: '30年' },
                    ]}
                  />

                  <LuxurySlider
                    label="月度定投金额 (Monthly SIP)"
                    value={mcParams.monthlyContribution}
                    min={0}
                    max={100000}
                    step={2000}
                    onChange={(v) => updateMcParams({ monthlyContribution: v })}
                    valueFormatter={(v) => `${formatMoney(v, currency)}/月`}
                  />

                  <LuxurySlider
                    label="财富目标金额 (Goal Target)"
                    value={mcParams.goalAmount}
                    min={Math.max(500000, Math.round(totalCapital * 1.1))}
                    max={Math.max(15000000, Math.round(totalCapital * 6))}
                    step={100000}
                    onChange={(v) => updateMcParams({ goalAmount: v })}
                    valueFormatter={(v) => formatMoney(v, currency, true)}
                  />

                  <LuxurySlider
                    label="年化通胀假设 (Annual Inflation)"
                    value={Number((mcParams.inflationRate * 100).toFixed(1))}
                    min={0}
                    max={6}
                    step={0.5}
                    onChange={(v) => updateMcParams({ inflationRate: v / 100 })}
                    valueFormatter={(v) => `${v.toFixed(1)}%`}
                    marks={[
                      { value: 0, label: '0%' },
                      { value: 2.5, label: '2.5%' },
                      { value: 4.5, label: '4.5%' },
                      { value: 6, label: '6%' },
                    ]}
                  />
                </div>

                {/* Toggle Buttons: Real Terms + Fat Tail Student-t */}
                <div className="flex flex-wrap items-center gap-3 pt-1">
                  <button
                    type="button"
                    onClick={() => updateMcParams({ realTerms: !mcParams.realTerms })}
                    className={cn(
                      'inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs font-medium border transition-all',
                      mcParams.realTerms
                        ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-bright)]'
                        : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)]'
                    )}
                  >
                    <span
                      className={cn(
                        'h-2 w-2 rounded-full',
                        mcParams.realTerms ? 'bg-[var(--gold-bright)]' : 'bg-[var(--text-tertiary)]'
                      )}
                    />
                    扣除通胀（实际购买力口径）
                  </button>

                  <button
                    type="button"
                    onClick={() => updateMcParams({ fatTailMode: !mcParams.fatTailMode })}
                    className={cn(
                      'inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs font-medium border transition-all',
                      mcParams.fatTailMode
                        ? 'bg-[var(--risk-crimson-soft)] border-[color:color-mix(in_srgb,var(--risk-crimson)_40%,transparent)] text-[var(--risk-crimson)]'
                        : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)]'
                    )}
                  >
                    <Flame className="h-3.5 w-3.5" />
                    肥尾危机模式 (Student-t df=5)
                  </button>
                </div>
              </GlassCard>

              {/* Right 4 Cols: Goal Achievement Radial Gauge */}
              <GlassCard variant="gold-accent" padding="md" className="xl:col-span-4 flex flex-col justify-between gap-3">
                <div className="flex items-center justify-between">
                  <span className="micro-label text-[var(--gold-primary)]">
                    GOAL ACHIEVEMENT PROBABILITY
                  </span>
                  <Target className="h-4 w-4 text-[var(--gold-bright)]" />
                </div>

                <div className="flex items-center gap-4">
                  {/* Precision SVG Radial Gauge */}
                  <div className="relative h-28 w-28 shrink-0">
                    <svg viewBox="0 0 112 112" className="h-full w-full -rotate-90">
                      <circle
                        cx="56"
                        cy="56"
                        r={probRingRadius}
                        fill="none"
                        stroke="var(--bg-inset)"
                        strokeWidth="8"
                      />
                      <circle
                        cx="56"
                        cy="56"
                        r={probRingRadius}
                        fill="none"
                        stroke={probColor}
                        strokeWidth="8"
                        strokeLinecap="round"
                        strokeDasharray={probRingCirc}
                        strokeDashoffset={probDashOffset}
                        style={{ transition: 'stroke-dashoffset 480ms cubic-bezier(0.22, 1, 0.36, 1)' }}
                      />
                    </svg>
                    <div className="absolute inset-0 flex flex-col items-center justify-center">
                      <span
                        className="num-tabular text-xl font-bold leading-none"
                        style={{ color: probColor }}
                      >
                        {goalProb.toFixed(1)}%
                      </span>
                      <span className="text-[10px] text-[var(--text-tertiary)] mt-1">目标达成率</span>
                    </div>
                  </div>

                  <div className="min-w-0 space-y-1.5 flex-1">
                    <div className="text-xs text-[var(--text-secondary)]">
                      目标线{' '}
                      <strong className="num-tabular text-[var(--text-primary)]">
                        {formatMoney(mcParams.goalAmount, currency, true)}
                      </strong>
                    </div>
                    <div className="text-xs text-[var(--text-secondary)]">
                      P50 中位终值{' '}
                      <strong className="num-tabular text-[var(--gold-bright)]">
                        {formatMoney(activeMc.medianFinalWealth, currency, true)}
                      </strong>
                    </div>
                    <div className="text-xs text-[var(--text-secondary)] flex items-center gap-1">
                      模拟索提诺
                      <MetricTooltip term="sortino" />
                      <strong className="num-tabular text-[var(--alpha-emerald)]">
                        {activeMc.simulatedSortino.toFixed(2)}
                      </strong>
                    </div>
                  </div>
                </div>

                {/* Reverse SIP Suggestion */}
                {activeMc.suggestedExtraMonthlyFor85Pct > 0 ? (
                  <div className="rounded-xl bg-[var(--bg-inset)]/80 border border-[var(--border-gold)] p-2.5 flex items-center justify-between gap-2">
                    <div className="text-[11px] text-[var(--text-secondary)] leading-snug">
                      距 <strong className="text-[var(--gold-bright)]">85% 高置信</strong> 建议每月追加{' '}
                      <strong className="num-tabular text-[var(--text-primary)]">
                        +{formatMoney(activeMc.suggestedExtraMonthlyFor85Pct, currency)}
                      </strong>
                    </div>
                    <GoldButton
                      size="xs"
                      onClick={() => {
                        const next =
                          mcParams.monthlyContribution + activeMc.suggestedExtraMonthlyFor85Pct;
                        updateMcParams({ monthlyContribution: next });
                        toast.success('已采纳 85% 高置信定投方案', {
                          description: `月度定投已提升至 ${formatMoney(next, currency)}/月`,
                        });
                      }}
                    >
                      采纳
                    </GoldButton>
                  </div>
                ) : (
                  <div className="rounded-xl bg-[var(--alpha-emerald-soft)] border border-[color:color-mix(in_srgb,var(--alpha-emerald)_30%,transparent)] px-3 py-2 text-[11px] text-[var(--alpha-emerald)] flex items-center gap-1.5">
                    <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                    目标达成概率已突破 85% 机构高置信安全门槛！
                  </div>
                )}
              </GlassCard>
            </div>

            {/* 4 Key Percentile KPI Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
              <GlassCard variant="default" padding="sm">
                <div className="micro-label">P90 OPTIMISTIC · 乐观上沿</div>
                <div className="num-tabular text-xl font-semibold text-[var(--alpha-emerald)] mt-1">
                  {formatMoney(activeMc.p90FinalWealth, currency, true)}
                </div>
                <div className="text-[11px] text-[var(--text-tertiary)] mt-0.5">
                  顺风周期第 90 分位终值
                </div>
              </GlassCard>

              <GlassCard variant="gold-accent" padding="sm">
                <div className="micro-label text-[var(--gold-primary)]">P50 MEDIAN · 中位预期</div>
                <div className="num-tabular text-xl font-semibold text-[var(--gold-bright)] mt-1">
                  {formatMoney(activeMc.medianFinalWealth, currency, true)}
                </div>
                <div className="text-[11px] text-[var(--text-tertiary)] mt-0.5">
                  中位数复利倍数{' '}
                  <span className="num-tabular text-[var(--text-secondary)]">
                    {(
                      activeMc.medianFinalWealth / Math.max(1, activeMc.totalPrincipalContributed)
                    ).toFixed(2)}
                    x
                  </span>
                </div>
              </GlassCard>

              <GlassCard variant="default" padding="sm">
                <div className="micro-label">P10 DOWNSIDE · 逆风底线</div>
                <div className="num-tabular text-xl font-semibold text-[var(--risk-crimson)] mt-1">
                  {formatMoney(activeMc.p10FinalWealth, currency, true)}
                </div>
                <div className="text-[11px] text-[var(--text-tertiary)] mt-0.5">
                  最差 10% 情景下财富底线
                </div>
              </GlassCard>

              <GlassCard variant="default" padding="sm">
                <div className="micro-label">TOTAL PRINCIPAL · 累计本金</div>
                <div className="num-tabular text-xl font-semibold text-[var(--analytics-sapphire)] mt-1">
                  {formatMoney(activeMc.totalPrincipalContributed, currency, true)}
                </div>
                <div className="text-[11px] text-[var(--text-tertiary)] mt-0.5">
                  初始本金 + {mcParams.horizonYears} 年累计定投
                </div>
              </GlassCard>
            </div>

            {/* Fan Chart (7 cols) + Terminal Distribution Histogram (5 cols) */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
              <GlassCard variant="elevated" padding="md" className="xl:col-span-7 min-w-0">
                <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
                  <div>
                    <div className="micro-label text-[var(--gold-primary)]">
                      MONTE CARLO CONFIDENCE FAN CONE
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                      P10 / P25 / P50 / P75 / P90 财富置信扇形锥（含目标参考线）
                    </h3>
                  </div>
                  <StatusBadge tone="neutral" size="xs" className="num-tabular">
                    {mcParams.horizonYears}Y · {activeMcPaths.toLocaleString('en-US')} Paths
                  </StatusBadge>
                </div>
                <EChartContainer
                  option={mcFanOption}
                  theme={theme}
                  height={360}
                  ariaLabel="蒙特卡洛财富置信扇形图"
                />
              </GlassCard>

              <GlassCard variant="elevated" padding="md" className="xl:col-span-5 min-w-0">
                <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
                  <div>
                    <div className="micro-label text-[var(--gold-primary)]">
                      TERMINAL WEALTH DISTRIBUTION
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                      期末财富概率分布直方图
                    </h3>
                  </div>
                  <span className="text-[11px] text-[var(--gold-bright)]">金色 = 达成目标区间</span>
                </div>
                <EChartContainer
                  option={mcHistOption}
                  theme={theme}
                  height={360}
                  ariaLabel="蒙特卡洛期末财富分布直方图"
                />
              </GlassCard>
            </div>
          </motion.div>
        )}

        {/* ====================================================================
            TAB 3: 6-SCENARIO HISTORICAL & MACRO STRESS TESTING LAB
           ==================================================================== */}
        {activeTab === 'stress' && (
          <motion.div
            key="tab-stress"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.24, ease: LUXURY_EASE } }}
            exit={{ opacity: 0, y: -4, transition: { duration: 0.14 } }}
            className="space-y-5"
          >
            {/* Scope Toggle Header */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <div className="micro-label text-[var(--gold-primary)]">
                  6-SCENARIO HISTORICAL &amp; MACRO STRESS LAB
                </div>
                <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                  穿透六大极端危机与宏观体制冲击 · 点击任意情景卡片或柱体展开资产级归因
                </h3>
              </div>

              <div className="inline-flex rounded-xl bg-[var(--bg-inset)] p-1 border border-[var(--border-subtle)] self-start sm:self-auto">
                <button
                  type="button"
                  onClick={() => setStressPortfolioMode('target')}
                  className={cn(
                    'px-3 py-1.5 rounded-lg text-xs font-medium transition-all',
                    stressPortfolioMode === 'target'
                      ? 'bg-[var(--gold-wash)] text-[var(--gold-bright)] border border-[var(--border-gold)]'
                      : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
                  )}
                >
                  测试目标策略权重
                </button>
                <button
                  type="button"
                  onClick={() => setStressPortfolioMode('current')}
                  className={cn(
                    'px-3 py-1.5 rounded-lg text-xs font-medium transition-all',
                    stressPortfolioMode === 'current'
                      ? 'bg-[var(--gold-wash)] text-[var(--gold-bright)] border border-[var(--border-gold)]'
                      : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
                  )}
                >
                  测试当前实际持仓
                </button>
              </div>
            </div>

            {/* 6 Interactive Scenario Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
              {stressResults.map((res) => {
                const selected = res.scenario.id === activeStress.scenario.id;
                const isPos = res.portfolioReturn >= 0;
                return (
                  <button
                    key={res.scenario.id}
                    type="button"
                    onClick={() => setSelectedStressScenario(res.scenario.id as StressScenarioId)}
                    className={cn(
                      'text-left rounded-2xl p-4 border transition-all duration-200',
                      'bg-[var(--bg-glass)] backdrop-blur-md',
                      selected
                        ? 'border-[var(--border-gold-strong)] ring-1 ring-[var(--gold-glow)] shadow-[var(--shadow-elevated)]'
                        : 'border-[var(--border-subtle)] hover:border-[var(--border-gold)]'
                    )}
                  >
                    <div className="flex items-center justify-between gap-2 mb-2">
                      <span className="num-tabular text-[10.5px] font-medium text-[var(--text-tertiary)]">
                        {res.scenario.periodLabel}
                      </span>
                      <StatusBadge
                        tone={res.defensiveAlphaBps >= 0 ? 'emerald' : 'amber'}
                        size="xs"
                        className="num-tabular"
                      >
                        防御 {formatBps(res.defensiveAlphaBps, false)}
                      </StatusBadge>
                    </div>

                    <div className="flex items-baseline justify-between gap-2">
                      <h4 className="text-sm font-semibold text-[var(--text-primary)] truncate">
                        {res.scenario.nameCn}
                      </h4>
                      <span
                        className={cn(
                          'num-tabular text-lg font-bold shrink-0',
                          isPos ? 'text-[var(--alpha-emerald)]' : 'text-[var(--risk-crimson)]'
                        )}
                      >
                        {formatPercent(res.portfolioReturn, { decimals: 1, showSign: true })}
                      </span>
                    </div>

                    <div className="mt-2.5 pt-2.5 border-t border-[var(--border-subtle)] flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
                      <span className="inline-flex items-center gap-1">
                        <Clock className="h-3 w-3 text-[var(--gold-primary)]" />
                        {res.scenario.recoveryMonths > 0
                          ? `预计修复 ${res.scenario.recoveryMonths} 个月`
                          : '顺风扩展周期'}
                      </span>
                      <span className="num-tabular text-[var(--text-tertiary)]">
                        60/40: {formatPercent(res.benchmark6040Return, { decimals: 1, showSign: true })}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Scenario Comparison Grouped Bar Chart */}
            <GlassCard variant="elevated" padding="md">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div>
                  <div className="micro-label text-[var(--gold-primary)]">
                    SCENARIO COMPARISON · 组合 vs 60/40 基准 vs 沪深300
                  </div>
                  <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                    六大极端情景收益与抗跌韧性横向对比
                  </h3>
                </div>
                <StatusBadge tone="gold" size="xs">
                  当前聚焦：{activeStress.scenario.nameCn}
                </StatusBadge>
              </div>
              <EChartContainer
                option={stressCompareOption}
                theme={theme}
                height={320}
                onChartClick={handleStressBarClick}
                ariaLabel="六大极端情景组合与基准对比柱状图"
              />
            </GlassCard>

            {/* Selected Scenario Deep-Dive & Asset-Level Attribution Waterfall */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
              {/* Asset-Level P&L Attribution Chart (7 cols) */}
              <GlassCard variant="elevated" padding="md" className="xl:col-span-7 min-w-0">
                <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
                  <div>
                    <div className="micro-label text-[var(--gold-primary)]">
                      ASSET-LEVEL P&amp;L ATTRIBUTION WATERFALL
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                      {activeStress.scenario.nameCn} · 10 大资产回撤拖累与避风港贡献拆解
                    </h3>
                  </div>
                  <span className="num-tabular text-xs font-semibold text-[var(--text-secondary)]">
                    合计 {formatPercent(activeStress.portfolioReturn, { decimals: 2, showSign: true })}
                  </span>
                </div>
                <EChartContainer
                  option={stressAttributionOption}
                  theme={theme}
                  height={340}
                  ariaLabel="单情景资产级盈亏归因拆解图"
                />
              </GlassCard>

              {/* Selected Scenario Institutional Brief Rail (5 cols) */}
              <GlassCard variant="gold-accent" padding="lg" className="xl:col-span-5 space-y-4 min-w-0">
                <div className="space-y-1.5 pb-3 border-b border-[var(--border-subtle)]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="micro-label text-[var(--gold-primary)]">
                      {activeStress.scenario.nameEn}
                    </span>
                    <StatusBadge
                      tone={activeStress.portfolioReturn >= 0 ? 'emerald' : 'crimson'}
                      size="sm"
                    >
                      {activeStress.scenario.periodLabel}
                    </StatusBadge>
                  </div>
                  <h3 className="font-editorial text-xl font-semibold text-[var(--text-primary)]">
                    {activeStress.scenario.nameCn}
                  </h3>
                  <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                    {activeStress.scenario.descriptionCn}
                  </p>
                </div>

                {/* Key Stress Metrics Grid */}
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3">
                    <div className="text-[11px] text-[var(--text-tertiary)]">组合模拟收益率</div>
                    <div
                      className={cn(
                        'num-tabular text-xl font-bold mt-0.5',
                        activeStress.portfolioReturn >= 0
                          ? 'text-[var(--alpha-emerald)]'
                          : 'text-[var(--risk-crimson)]'
                      )}
                    >
                      {formatPercent(activeStress.portfolioReturn, { decimals: 2, showSign: true })}
                    </div>
                  </div>

                  <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3">
                    <div className="text-[11px] text-[var(--text-tertiary)]">预估绝对盈亏</div>
                    <div
                      className={cn(
                        'num-tabular text-xl font-bold mt-0.5',
                        activeStress.estimatedPnlCny >= 0
                          ? 'text-[var(--alpha-emerald)]'
                          : 'text-[var(--risk-crimson)]'
                      )}
                    >
                      {formatMoney(activeStress.estimatedPnlCny, currency, true, true)}
                    </div>
                  </div>

                  <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3">
                    <div className="text-[11px] text-[var(--text-tertiary)]">
                      相对 60/40 防御 Alpha
                    </div>
                    <div className="num-tabular text-lg font-semibold text-[var(--gold-bright)] mt-0.5">
                      {formatBps(activeStress.defensiveAlphaBps, false)}
                    </div>
                  </div>

                  <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3">
                    <div className="text-[11px] text-[var(--text-tertiary)]">历史预计修复周期</div>
                    <div className="num-tabular text-lg font-semibold text-[var(--analytics-sapphire)] mt-0.5">
                      {activeStress.scenario.recoveryMonths > 0
                        ? `${activeStress.scenario.recoveryMonths} 个月`
                        : '无回撤'}
                    </div>
                  </div>
                </div>

                {/* Best Safe Haven vs Worst Drag Callouts */}
                <div className="space-y-2.5">
                  <div className="rounded-xl bg-[var(--alpha-emerald-soft)] border border-[color:color-mix(in_srgb,var(--alpha-emerald)_28%,transparent)] p-3 flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <ArrowUpRight className="h-4 w-4 text-[var(--alpha-emerald)] shrink-0" />
                      <div className="min-w-0">
                        <div className="text-[10.5px] font-semibold text-[var(--alpha-emerald)]">
                          最佳避风港 / 正向引擎
                        </div>
                        <div className="text-xs font-semibold text-[var(--text-primary)] truncate">
                          {ASSET_MAP[activeStress.bestContributor.assetId].shortNameCn} (
                          {ASSET_MAP[activeStress.bestContributor.assetId].ticker})
                        </div>
                      </div>
                    </div>
                    <div className="text-right num-tabular shrink-0">
                      <div className="text-xs font-bold text-[var(--alpha-emerald)]">
                        {formatPercent(activeStress.bestContributor.contribution, { decimals: 2, showSign: true })}
                      </div>
                      <div className="text-[10px] text-[var(--text-tertiary)]">
                        单资产 {formatPercent(activeStress.bestContributor.assetShock, { decimals: 1, showSign: true })}
                      </div>
                    </div>
                  </div>

                  <div className="rounded-xl bg-[var(--risk-crimson-soft)] border border-[color:color-mix(in_srgb,var(--risk-crimson)_28%,transparent)] p-3 flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <ArrowDownRight className="h-4 w-4 text-[var(--risk-crimson)] shrink-0" />
                      <div className="min-w-0">
                        <div className="text-[10.5px] font-semibold text-[var(--risk-crimson)]">
                          最大回撤拖累源
                        </div>
                        <div className="text-xs font-semibold text-[var(--text-primary)] truncate">
                          {ASSET_MAP[activeStress.worstContributor.assetId].shortNameCn} (
                          {ASSET_MAP[activeStress.worstContributor.assetId].ticker})
                        </div>
                      </div>
                    </div>
                    <div className="text-right num-tabular shrink-0">
                      <div className="text-xs font-bold text-[var(--risk-crimson)]">
                        {formatPercent(activeStress.worstContributor.contribution, { decimals: 2, showSign: true })}
                      </div>
                      <div className="text-[10px] text-[var(--text-tertiary)]">
                        单资产 {formatPercent(activeStress.worstContributor.assetShock, { decimals: 1, showSign: true })}
                      </div>
                    </div>
                  </div>
                </div>
              </GlassCard>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default SimulationPage;
