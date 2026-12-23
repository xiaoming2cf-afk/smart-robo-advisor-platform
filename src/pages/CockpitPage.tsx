import React, { useEffect, useMemo, useState } from 'react';
import NumberFlow from '@number-flow/react';
import { motion } from 'motion/react';
import type { EChartsOption } from 'echarts';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Bot,
  CheckCircle2,
  Compass,
  Crosshair,
  Layers,
  RefreshCw,
  Scale,
  ShieldCheck,
  Sparkles,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import { toast } from 'sonner';
import { cn, LUXURY_EASE } from '@/lib/cn';
import {
  ASSETS,
  ASSET_MAP,
  CLIENT_PERSONAS,
  HISTORICAL_NAV_SERIES,
  PERSONA_MAP,
  TRADITIONAL_ACTIVE_TER,
  USD_CNY_RATE,
} from '@/data/assets';
import { computeRiskContributions } from '@/quant';
import { useWealthStore } from '@/store/useWealthStore';
import {
  createAutoPlan,
  formatFenToYuan,
  getFollowups,
  getLedgerStatementCsv,
  listAutoPlans,
  pauseAutoPlan,
  resumeAutoPlan,
  skipAutoOccurrence,
  type AutoPlanItem,
  type DemoStartingPointId,
  type FollowupItem,
  type LedgerBillItem,
} from '@/services/ledgerApi';
import type { AssetId, PersonaId, StrategyEngine } from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  KpiMetric,
  MetricTooltip,
  SectionHeader,
  StatusBadge,
} from '@/components/ui';
import {
  CapitalConstellation3D,
  EChartContainer,
  LightweightEquityChart,
  MiniSparkline,
  formatCurrency,
  formatPercent,
  getAssetColor,
  getChartTheme,
  renderLuxuryTooltipHtml,
} from '@/components/viz';

const ENGINE_META: Record<
  StrategyEngine,
  { labelCn: string; shortCn: string; badge: string }
> = {
  mvo: { labelCn: 'Markowitz 有效前沿', shortCn: 'MVO 有效前沿', badge: 'MVO' },
  'black-litterman': {
    labelCn: 'Black-Litterman 观点增强',
    shortCn: 'BL 宏观观点',
    badge: 'BL-VIEW',
  },
  'risk-parity': {
    labelCn: '全天候风险平价 (ERC)',
    shortCn: 'Risk Parity',
    badge: 'ALL-WEATHER',
  },
};

interface AllocationBucket {
  key: string;
  labelCn: string;
  shortCn: string;
  assetIds: AssetId[];
  colorDark: string;
  colorLight: string;
}

const ALLOCATION_BUCKETS: readonly AllocationBucket[] = [
  {
    key: 'us-dev-equity',
    labelCn: '美股与发达',
    shortCn: '美股',
    assetIds: ['US_EQ', 'US_TECH', 'DEV_INTL'],
    colorDark: '#38BDF8',
    colorLight: '#0284C7',
  },
  {
    key: 'cn-hk-equity',
    labelCn: 'A股与港股',
    shortCn: 'A股港股',
    assetIds: ['CN_A', 'HK_TECH'],
    colorDark: '#FB7185',
    colorLight: '#E11D48',
  },
  {
    key: 'fixed-income',
    labelCn: '固收利率债',
    shortCn: '固收利率',
    assetIds: ['US_BOND', 'CN_BOND'],
    colorDark: '#10B981',
    colorLight: '#059669',
  },
  {
    key: 'gold-reits',
    labelCn: '黄金与REITs',
    shortCn: '黄金REITs',
    assetIds: ['GOLD', 'REITS'],
    colorDark: '#D6B36A',
    colorLight: '#B48422',
  },
  {
    key: 'cash',
    labelCn: '现金流动性',
    shortCn: '现金',
    assetIds: ['CASH'],
    colorDark: '#94A3B8',
    colorLight: '#64748B',
  },
] as const;

const AGENT_ROSTER_PILLS = [
  { id: 'macro', label: '宏观策略', code: 'MACRO' },
  { id: 'quant', label: '量化配置', code: 'QUANT' },
  { id: 'risk', label: '风控官', code: 'CRO' },
  { id: 'tax', label: '税务优化', code: 'TLH' },
  { id: 'cio', label: 'CIO裁决', code: 'CIO' },
] as const;

const STAGGER_CONTAINER = {
  hidden: { opacity: 0 },
  show: {
    opacity: 1,
    transition: { staggerChildren: 0.055, delayChildren: 0.02 },
  },
};

const STAGGER_ITEM = {
  hidden: { opacity: 0, y: 12 },
  show: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.36, ease: LUXURY_EASE },
  },
};

function getExecutiveGreeting(personaId: PersonaId, nameCn: string): {
  salutation: string;
  note: string;
} {
  switch (personaId) {
    case 'hnw-private':
      return {
        salutation: `尊享私人银行席位 · ${nameCn}先生`,
        note: '跨周期全球家族财富配置与跨境税务 Alpha 实时监测中',
      };
    case 'retirement-preservation':
      return {
        salutation: `稳健永续受托账户 · ${nameCn}女士`,
        note: '低波防御压舱石与抗通胀退休现金流护航系统运行正常',
      };
    case 'nextgen-global':
      return {
        salutation: `全球核心-卫星账户 · ${nameCn}`,
        note: '长久期复利引擎与全天候纪律再平衡模块已同步至最新市场状态',
      };
    case 'affluent-growth':
    default:
      return {
        salutation: `私人财富指挥台 · ${nameCn}`,
        note: '瑞士买方信义纪律驱动，实时守护您的多目标全球复利轨迹',
      };
  }
}

export const CockpitPage: React.FC = () => {
  const theme = useWealthStore((s) => s.theme);
  const currency = useWealthStore((s) => s.currency);
  const toggleCurrency = useWealthStore((s) => s.toggleCurrency);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const switchPersona = useWealthStore((s) => s.switchPersona);
  const activeEngine = useWealthStore((s) => s.activeEngine);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const currentWeights = useWealthStore((s) => s.currentWeights);
  const targetWeights = useWealthStore((s) => s.targetWeights);
  const holdingsLots = useWealthStore((s) => s.holdingsLots);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const currentMetrics = useWealthStore((s) => s.currentMetrics);
  const targetMetrics = useWealthStore((s) => s.targetMetrics);
  const rebalancePlan = useWealthStore((s) => s.rebalancePlan);
  const stressResults = useWealthStore((s) => s.stressResults);
  const monteCarloResult = useWealthStore((s) => s.monteCarloResult);
  const driftThreshold = useWealthStore((s) => s.driftThreshold);
  const harvestedTaxTotal = useWealthStore((s) => s.harvestedTaxTotal);
  const backendConnected = useWealthStore((s) => s.backendConnected);
  const accountScope = useWealthStore((s) => s.accountScope);
  const activeDemoSeed = useWealthStore((s) => s.activeDemoSeed);
  const applyDemoStartingPoint = useWealthStore((s) => s.applyDemoStartingPoint);
  const autoSavingsPlan = useWealthStore((s) => s.autoSavingsPlan);
  const pauseAutoSavingsPlan = useWealthStore((s) => s.pauseAutoSavingsPlan);
  const skipNextAutoSavings = useWealthStore((s) => s.skipNextAutoSavings);
  const resumeAutoSavingsPlan = useWealthStore((s) => s.resumeAutoSavingsPlan);
  const accountSnapshot = useWealthStore((s) => s.accountSnapshot);
  const sessionToken = useWealthStore((s) => s.sessionToken);
  const activeAccountId = useWealthStore((s) => s.activeAccountId);
  const createHousehold = useWealthStore((s) => s.createHousehold);
  const selectBillForAction = useWealthStore((s) => s.selectBillForAction);
  const clockAt = useWealthStore((s) => s.clockAt);
  const [creatingHousehold, setCreatingHousehold] = useState(false);

  // Wave B: Real SQLite-persisted auto-savings plans & followups
  const [persistedPlan, setPersistedPlan] = useState<AutoPlanItem | null>(null);
  const [planBusy, setPlanBusy] = useState(false);
  const [lastPauseReceipt, setLastPauseReceipt] = useState<{
    cancelled_occurrence_ids: string[];
    in_flight_occurrence_ids: string[];
    next_bill_cash_preserved_fen: number;
    allow_catchup: boolean;
  } | null>(null);
  const [followups, setFollowups] = useState<FollowupItem[]>([]);

  useEffect(() => {
    if (!sessionToken || !activeAccountId) {
      setPersistedPlan(null);
      setFollowups([]);
      return;
    }
    let cancelled = false;
    void listAutoPlans(activeAccountId, { token: sessionToken }).then(async (res) => {
      if (cancelled || !res.ok) return;
      if (res.data.plans.length > 0) {
        setPersistedPlan(res.data.plans[0]);
      } else {
        const created = await createAutoPlan(
          activeAccountId,
          {
            plan_type: 'fixed',
            amount_fen: Math.max(10_000, Math.round(autoSavingsPlan.monthlyAmountCny * 100)),
            reserve_fen: 300_000,
            next_scheduled_date: autoSavingsPlan.nextRunDate || '2027-02-05',
            allow_catchup: false,
            seed_walkthrough_occurrences: true,
          },
          { token: sessionToken }
        );
        if (!cancelled && created.ok) {
          setPersistedPlan(created.data);
        }
      }
    });
    void getFollowups(activeAccountId, 95, { token: sessionToken }).then((res) => {
      if (!cancelled && res.ok) {
        setFollowups(res.data.followups);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [sessionToken, activeAccountId]);

  const isPlanPaused = persistedPlan
    ? persistedPlan.pause_kind === 'USER_ACTIVE'
    : autoSavingsPlan.paused;

  const handlePausePlanReal = async () => {
    if (!persistedPlan || !sessionToken) {
      pauseAutoSavingsPlan();
      toast.info('已执行「先停一下」（离线本地状态）：下期未扣款计划已暂停，不会自动补扣');
      return;
    }
    setPlanBusy(true);
    try {
      const res = await pauseAutoPlan(persistedPlan.plan_id, { token: sessionToken });
      if (!res.ok) {
        toast.error('暂停计划失败', { description: `${res.error.messageCn} (${res.requestId})` });
        return;
      }
      setLastPauseReceipt({
        cancelled_occurrence_ids: res.data.cancelled_occurrence_ids,
        in_flight_occurrence_ids: res.data.in_flight_occurrence_ids,
        next_bill_cash_preserved_fen: res.data.next_bill_cash_preserved_fen,
        allow_catchup: res.data.allow_catchup,
      });
      pauseAutoSavingsPlan();
      if (activeAccountId) {
        const refreshed = await listAutoPlans(activeAccountId, { token: sessionToken });
        if (refreshed.ok && refreshed.data.plans.length > 0) {
          setPersistedPlan(refreshed.data.plans[0]);
        }
      }
      toast.info('已持久化「先停一下」到 SQLite', {
        description: `已取消待扣 ${res.data.cancelled_occurrence_ids.length} 期 · 保留在途 ${res.data.in_flight_occurrence_ids.length} 期 · allow_catchup=${res.data.allow_catchup}`,
      });
    } finally {
      setPlanBusy(false);
    }
  };

  const handleSkipNextReal = async () => {
    const scheduledOcc = persistedPlan?.occurrences.find((o) => o.state === 'SCHEDULED');
    if (!scheduledOcc || !sessionToken) {
      skipNextAutoSavings();
      toast.info('已跳过下一期自动计划（不补扣）');
      return;
    }
    setPlanBusy(true);
    try {
      const res = await skipAutoOccurrence(scheduledOcc.occurrence_id, { token: sessionToken });
      if (!res.ok) {
        toast.error('跳过期次失败', { description: res.error.messageCn });
        return;
      }
      skipNextAutoSavings();
      if (activeAccountId) {
        const refreshed = await listAutoPlans(activeAccountId, { token: sessionToken });
        if (refreshed.ok && refreshed.data.plans.length > 0) {
          setPersistedPlan(refreshed.data.plans[0]);
        }
      }
      toast.info(`已跳过期次 ${scheduledOcc.occurrence_id}（不补扣）`);
    } finally {
      setPlanBusy(false);
    }
  };

  const handleResumePlanReal = async () => {
    if (!persistedPlan || !sessionToken) {
      resumeAutoSavingsPlan();
      toast.success('已恢复自动计划');
      return;
    }
    setPlanBusy(true);
    try {
      const res = await resumeAutoPlan(persistedPlan.plan_id, { token: sessionToken });
      if (!res.ok) {
        toast.error('恢复计划失败', { description: res.error.messageCn });
        return;
      }
      resumeAutoSavingsPlan();
      setLastPauseReceipt(null);
      if (activeAccountId) {
        const refreshed = await listAutoPlans(activeAccountId, { token: sessionToken });
        if (refreshed.ok && refreshed.data.plans.length > 0) {
          setPersistedPlan(refreshed.data.plans[0]);
        }
      }
      toast.success('已恢复自动计划（历史错过期次不会补扣）');
    } finally {
      setPlanBusy(false);
    }
  };

  const handleDownloadStatementCsv = async () => {
    if (!activeAccountId || !sessionToken) {
      toast.error('后端账本服务未连接，无法导出服务端 CSV 对账单');
      return;
    }
    const res = await getLedgerStatementCsv(activeAccountId, { token: sessionToken });
    if (!res.ok) {
      toast.error('导出 CSV 对账单失败', { description: res.messageCn });
      return;
    }
    const blob = new Blob([res.csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = res.filename;
    a.click();
    URL.revokeObjectURL(url);
    toast.success(`已从服务端导出对账单 ${res.filename}`);
  };
  const setActivePage = useWealthStore((s) => s.setActivePage);
  const setCopilotOpen = useWealthStore((s) => s.setCopilotOpen);

  const [focusedAssetId, setFocusedAssetId] = useState<AssetId | null>(null);
  const [holdingsSort, setHoldingsSort] = useState<'weight' | 'drift'>('weight');
  const [allocationView, setAllocationView] = useState<'donut' | 'sunburst'>('donut');
  const [isCompactViewport, setIsCompactViewport] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(max-width: 639px)');
    const update = () => setIsCompactViewport(mq.matches);
    update();
    mq.addEventListener('change', update);
    return () => mq.removeEventListener('change', update);
  }, []);

  const persona = PERSONA_MAP[activePersonaId];
  const greeting = getExecutiveGreeting(activePersonaId, persona.nameCn);
  const chartTokens = getChartTheme(theme);
  const currencyFactor = currency === 'USD' ? 1 / USD_CNY_RATE : 1;
  const currencySym = currency === 'USD' ? '$' : '¥';

  const displayCapital = Math.round(totalCapital * currencyFactor);

  // Live risk contributions for 3D constellation raycaster HUD & focused readout
  const currentRiskContributions = useMemo(
    () => computeRiskContributions(currentWeights),
    [currentWeights],
  );

  const riskContributionMap = useMemo(() => {
    const map = new Map<AssetId, number>();
    for (const item of currentRiskContributions) {
      map.set(item.assetId, item.riskContributionPct);
    }
    return map;
  }, [currentRiskContributions]);

  // Historical cumulative return, max drawdown & daily P&L (matched exactly with TopBar)
  const navAnalytics = useMemo(() => {
    const series = HISTORICAL_NAV_SERIES;
    const first = series[0];
    const last = series[series.length - 1];
    const prev = series[series.length - 2];

    const cumulativeRet =
      first && last && first.portfolioNav > 0
        ? (last.portfolioNav - first.portfolioNav) / first.portfolioNav
        : 0.285;
    const bench6040Ret =
      first && last && first.benchmark6040Nav > 0
        ? (last.benchmark6040Nav - first.benchmark6040Nav) / first.benchmark6040Nav
        : 0.21;
    const alphaVs6040 = cumulativeRet - bench6040Ret;

    const maxDrawdown = series.reduce(
      (minDd, pt) => Math.min(minDd, pt.drawdownPct),
      0,
    );

    const weeklyRet =
      last && prev && prev.portfolioNav > 0
        ? (last.portfolioNav - prev.portfolioNav) / prev.portfolioNav
        : 0.0042;
    const scaledDailyPct =
      weeklyRet / 4.2 + (currentMetrics.expectedReturn - 0.065) * 0.04;
    const dailyPct = Math.max(-0.028, Math.min(0.032, scaledDailyPct));
    const dailyPnlCny = totalCapital * dailyPct;

    const navSparkline = series
      .filter((_, idx) => idx % 6 === 0 || idx === series.length - 1)
      .map((p) => p.portfolioNav);

    const volSparkline = series
      .slice(-26)
      .map((p) => Math.max(2, Math.abs(p.drawdownPct) * 100 + 6.5));

    return {
      cumulativeRet,
      alphaVs6040,
      maxDrawdown,
      dailyPct,
      dailyPnlCny,
      navSparkline,
      volSparkline,
    };
  }, [totalCapital, currentMetrics.expectedReturn]);

  // Holding unrealized P&L summary from live tax lots
  const holdingsPnl = useMemo(() => {
    let totalCost = 0;
    let totalValue = 0;
    for (const lot of holdingsLots) {
      totalCost += lot.costBasisCny;
      totalValue += lot.currentValueCny;
    }
    const unrealizedPnlCny = totalValue - totalCost;
    const unrealizedPnlPct = totalCost > 0 ? unrealizedPnlCny / totalCost : 0;
    return { unrealizedPnlCny, unrealizedPnlPct };
  }, [holdingsLots]);

  // Sorted drift items & top drifted asset
  const driftByAsset = useMemo(() => {
    const map = new Map(rebalancePlan.drifts.map((d) => [d.assetId, d]));
    return map;
  }, [rebalancePlan.drifts]);

  const maxDriftedItem = useMemo(() => {
    if (rebalancePlan.drifts.length === 0) return null;
    return [...rebalancePlan.drifts].sort(
      (a, b) => Math.abs(b.absoluteDrift) - Math.abs(a.absoluteDrift),
    )[0];
  }, [rebalancePlan.drifts]);

  // Top 4 quick-focus tickers for the 3D Constellation controller
  const constellationFocusAssets = useMemo(() => {
    return [...ASSETS]
      .sort((a, b) => (currentWeights[b.id] ?? 0) - (currentWeights[a.id] ?? 0))
      .slice(0, 4);
  }, [currentWeights]);

  const activeFocusedAsset = useMemo(() => {
    const id =
      focusedAssetId ??
      maxDriftedItem?.assetId ??
      constellationFocusAssets[0]?.id ??
      'US_EQ';
    const def = ASSET_MAP[id];
    const currW = currentWeights[id] ?? 0;
    const targW = targetWeights[id] ?? 0;
    const drift = currW - targW;
    const rc = riskContributionMap.get(id) ?? 0;
    return { def, currW, targW, drift, rc };
  }, [
    focusedAssetId,
    maxDriftedItem,
    constellationFocusAssets,
    currentWeights,
    targetWeights,
    riskContributionMap,
  ]);

  // 5-Class Allocation Summary (Current vs Target)
  const allocationBuckets = useMemo(() => {
    return ALLOCATION_BUCKETS.map((bucket) => {
      const currentWeight = bucket.assetIds.reduce(
        (sum, id) => sum + (currentWeights[id] ?? 0),
        0,
      );
      const targetWeight = bucket.assetIds.reduce(
        (sum, id) => sum + (targetWeights[id] ?? 0),
        0,
      );
      const drift = currentWeight - targetWeight;
      const color = theme === 'dark' ? bucket.colorDark : bucket.colorLight;
      const children = bucket.assetIds
        .map((id) => {
          const asset = ASSET_MAP[id];
          return {
            id,
            ticker: asset.ticker,
            nameCn: asset.shortNameCn,
            current: currentWeights[id] ?? 0,
            target: targetWeights[id] ?? 0,
            color: getAssetColor(id, theme, asset.index),
          };
        })
        .filter((c) => c.current > 0.001 || c.target > 0.001);

      return {
        ...bucket,
        color,
        currentWeight,
        targetWeight,
        drift,
        children,
      };
    });
  }, [currentWeights, targetWeights, theme]);

  const totalEquityWeight = useMemo(() => {
    return (
      (allocationBuckets[0]?.currentWeight ?? 0) +
      (allocationBuckets[1]?.currentWeight ?? 0)
    );
  }, [allocationBuckets]);

  // ECharts option for Dual-Ring Current vs Target Donut OR Sunburst
  const allocationChartOption = useMemo<EChartsOption>(() => {
    if (allocationView === 'sunburst') {
      const sunburstData = allocationBuckets
        .filter((b) => b.currentWeight > 0.002)
        .map((bucket) => ({
          name: bucket.shortCn,
          itemStyle: {
            color: bucket.color,
            borderColor: chartTokens.bgSurface2,
            borderWidth: 2,
          },
          children: bucket.children.map((child) => ({
            name: child.ticker,
            value: Number((child.current * 100).toFixed(2)),
            itemStyle: {
              color: child.color,
              borderColor: chartTokens.bgSurface2,
              borderWidth: 1.5,
            },
          })),
        }));

      return {
        tooltip: {
          trigger: 'item',
          formatter: (params: unknown) => {
            const p = params as {
              name?: string;
              value?: number;
              treePathInfo?: Array<{ name: string; value?: number }>;
            };
            const name = p.name ?? '';
            const asset = ASSETS.find((a) => a.ticker === name);
            if (asset) {
              const curr = currentWeights[asset.id] ?? 0;
              const targ = targetWeights[asset.id] ?? 0;
              const diff = curr - targ;
              return renderLuxuryTooltipHtml({
                theme,
                title: `${asset.shortNameCn} (${asset.ticker})`,
                subtitle: asset.assetClassCn,
                badge: asset.regionCn,
                rows: [
                  {
                    label: '当前持仓权重',
                    value: formatPercent(curr, { decimals: 1 }),
                    color: getAssetColor(asset.id, theme, asset.index),
                    highlight: 'gold',
                    bold: true,
                  },
                  {
                    label: '模型目标权重',
                    value: formatPercent(targ, { decimals: 1 }),
                  },
                  {
                    label: '实时偏离',
                    value: formatPercent(diff, { decimals: 1, showSign: true }),
                    highlight:
                      Math.abs(diff) >= driftThreshold
                        ? 'crimson'
                        : 'emerald',
                  },
                  {
                    label: '当前市值',
                    value: formatCurrency(totalCapital * curr * currencyFactor, {
                      currency,
                      compact: true,
                    }),
                  },
                ],
              });
            }

            const bucket = allocationBuckets.find((b) => b.shortCn === name);
            if (bucket) {
              return renderLuxuryTooltipHtml({
                theme,
                title: bucket.labelCn,
                subtitle: '资产大类穿透汇总',
                rows: [
                  {
                    label: '当前权重',
                    value: formatPercent(bucket.currentWeight, { decimals: 1 }),
                    color: bucket.color,
                    highlight: 'gold',
                    bold: true,
                  },
                  {
                    label: '目标权重',
                    value: formatPercent(bucket.targetWeight, { decimals: 1 }),
                  },
                  {
                    label: '大类偏离',
                    value: formatPercent(bucket.drift, {
                      decimals: 1,
                      showSign: true,
                    }),
                    highlight:
                      Math.abs(bucket.drift) >= 0.03 ? 'crimson' : 'emerald',
                  },
                ],
              });
            }
            return '';
          },
        },
        series: [
          {
            type: 'sunburst',
            radius: ['28%', '92%'],
            center: ['50%', '50%'],
            sort: undefined,
            nodeClick: false,
            data: sunburstData,
            emphasis: {
              focus: 'ancestor',
            },
            levels: [
              {},
              {
                r0: '28%',
                r: '60%',
                label: {
                  rotate: 'tangential',
                  color: chartTokens.textInverse,
                  fontSize: 10,
                  fontWeight: 600,
                  fontFamily: chartTokens.fontSans,
                },
              },
              {
                r0: '63%',
                r: '92%',
                label: {
                  color: chartTokens.textPrimary,
                  fontSize: 10,
                  fontFamily: chartTokens.fontMono,
                  minAngle: 14,
                },
              },
            ],
          },
        ],
      };
    }

    // Default: Institutional Dual-Ring Donut (Outer = Current Actual, Inner = Model Target)
    return {
      tooltip: {
        trigger: 'item',
        formatter: (params: unknown) => {
          const p = params as { name?: string; seriesName?: string };
          const bucket = allocationBuckets.find((b) => b.shortCn === p.name);
          if (!bucket) return '';
          const tickersText = bucket.children
            .map((c) => `${c.ticker} ${(c.current * 100).toFixed(1)}%`)
            .join(' · ');
          return renderLuxuryTooltipHtml({
            theme,
            title: bucket.labelCn,
            subtitle: p.seriesName === '目标配置' ? '内环 · 量化目标权重' : '外环 · 当前实际持仓',
            badge: bucket.shortCn,
            rows: [
              {
                label: '当前实际权重',
                value: formatPercent(bucket.currentWeight, { decimals: 1 }),
                color: bucket.color,
                highlight: 'gold',
                bold: true,
              },
              {
                label: '策略目标权重',
                value: formatPercent(bucket.targetWeight, { decimals: 1 }),
                color: chartTokens.textTertiary,
              },
              {
                label: '绝对偏离幅度',
                value: formatPercent(bucket.drift, {
                  decimals: 1,
                  showSign: true,
                }),
                highlight:
                  Math.abs(bucket.drift) >= 0.03
                    ? 'crimson'
                    : Math.abs(bucket.drift) >= 0.015
                      ? 'gold'
                      : 'emerald',
              },
              {
                label: '对应市值',
                value: formatCurrency(
                  totalCapital * bucket.currentWeight * currencyFactor,
                  { currency, compact: true },
                ),
              },
            ],
            footer: tickersText ? `穿透标的：${tickersText}` : undefined,
          });
        },
      },
      title: {
        text: `${(totalEquityWeight * 100).toFixed(0)}%`,
        subtext: '全球权益',
        left: 'center',
        top: '40%',
        itemGap: 3,
        textStyle: {
          color: chartTokens.textPrimary,
          fontFamily: chartTokens.fontMono,
          fontSize: 22,
          fontWeight: 600,
        },
        subtextStyle: {
          color: chartTokens.textTertiary,
          fontFamily: chartTokens.fontSans,
          fontSize: 11,
        },
      },
      series: [
        {
          name: '目标配置',
          type: 'pie',
          radius: ['46%', '58%'],
          center: ['50%', '50%'],
          avoidLabelOverlap: false,
          padAngle: 2,
          itemStyle: {
            borderRadius: 4,
            borderColor: chartTokens.bgSurface2,
            borderWidth: 1.5,
            opacity: theme === 'dark' ? 0.45 : 0.42,
          },
          label: { show: false },
          emphasis: {
            scale: true,
            scaleSize: 3,
            itemStyle: { opacity: 0.9 },
          },
          data: allocationBuckets.map((b) => ({
            name: b.shortCn,
            value: Number((b.targetWeight * 100).toFixed(2)),
            itemStyle: { color: b.color },
          })),
        },
        {
          name: '当前实际',
          type: 'pie',
          radius: ['66%', '86%'],
          center: ['50%', '50%'],
          avoidLabelOverlap: false,
          padAngle: 2.5,
          itemStyle: {
            borderRadius: 6,
            borderColor: chartTokens.bgSurface2,
            borderWidth: 2,
          },
          label: { show: false },
          emphasis: {
            scale: true,
            scaleSize: 5,
          },
          data: allocationBuckets.map((b) => ({
            name: b.shortCn,
            value: Number((b.currentWeight * 100).toFixed(2)),
            itemStyle: { color: b.color },
          })),
        },
      ],
    };
  }, [
    allocationBuckets,
    allocationView,
    chartTokens,
    currency,
    currencyFactor,
    currentWeights,
    driftThreshold,
    targetWeights,
    theme,
    totalCapital,
    totalEquityWeight,
  ]);

  // Top 5 ETFs for Holdings & Live Drift card
  const topHoldings = useMemo(() => {
    const items = ASSETS.map((asset) => {
      const currW = currentWeights[asset.id] ?? 0;
      const targW = targetWeights[asset.id] ?? 0;
      const driftInfo = driftByAsset.get(asset.id);
      const drift = driftInfo?.absoluteDrift ?? currW - targW;
      const exceeds = driftInfo?.exceedsThreshold ?? Math.abs(drift) >= driftThreshold;
      return {
        asset,
        currW,
        targW,
        drift,
        exceeds,
        valueDisplay: totalCapital * currW * currencyFactor,
        color: getAssetColor(asset.id, theme, asset.index),
      };
    });

    if (holdingsSort === 'drift') {
      items.sort((a, b) => Math.abs(b.drift) - Math.abs(a.drift));
    } else {
      items.sort((a, b) => b.currW - a.currW);
    }

    return items.slice(0, 5);
  }, [
    currentWeights,
    targetWeights,
    driftByAsset,
    driftThreshold,
    totalCapital,
    currencyFactor,
    theme,
    holdingsSort,
  ]);

  // Worst stress test & best defensive cushion for CIO Daily Briefing
  const cioBriefing = useMemo(() => {
    const sortedStress = [...stressResults].sort(
      (a, b) => a.portfolioReturn - b.portfolioReturn,
    );
    const worstCrisis = sortedStress[0];
    const feeSavingsBps = Math.round(
      (TRADITIONAL_ACTIVE_TER - currentMetrics.weightedTer) * 10000,
    );
    const tlhReadyCount = rebalancePlan.tlhOpportunities.filter(
      (o) => !o.isLocked,
    ).length;
    const totalTaxAlphaCny =
      rebalancePlan.totalEstimatedTaxAlphaCny + harvestedTaxTotal;

    const maxDriftAsset = maxDriftedItem
      ? ASSET_MAP[maxDriftedItem.assetId]
      : null;

    const bullets = [
      maxDriftAsset && rebalancePlan.status !== 'healthy'
        ? {
            tone: 'amber' as const,
            title: '仓位漂移预警',
            body: `${maxDriftAsset.shortNameCn} (${maxDriftAsset.ticker}) 较模型目标${
              maxDriftedItem!.absoluteDrift > 0 ? '超配' : '低配'
            } ${formatPercent(maxDriftedItem!.absoluteDrift, {
              decimals: 1,
              showSign: true,
            })}，建议执行无摩擦再平衡以锁定高位盈利并恢复风险预算。`,
          }
        : {
            tone: 'emerald' as const,
            title: '纪律再平衡在轨',
            body: `组合总漂移度仅 ${(rebalancePlan.totalDrift * 100).toFixed(
              2,
            )}%，10 大资产权重紧密贴合 ${ENGINE_META[activeEngine].shortCn} 最优边界。`,
          },
      {
        tone: 'gold' as const,
        title: '税务与费率复利 Alpha',
        body:
          tlhReadyCount > 0
            ? `侦测到 ${tlhReadyCount} 笔可收割浮亏批次，结合 30 天防洗售替代 ETF 预计释放 ${formatCurrency(
                rebalancePlan.totalEstimatedTaxAlphaCny * currencyFactor,
                { currency },
              )} 当年节税额；穿透费率较传统私行低 ${feeSavingsBps} bps。`
            : `当前年度已累计锁定节税 ${formatCurrency(
                harvestedTaxTotal * currencyFactor,
                { currency },
              )}，底层 ETF 加权 TER 仅 ${(currentMetrics.weightedTer * 100).toFixed(
                2,
              )}%，10 年预计节约隐性费用 ${formatCurrency(
                rebalancePlan.tenYearFeeSavingsCny * currencyFactor,
                { currency, compact: true },
              )}。`,
      },
      {
        tone: 'sapphire' as const,
        title: '极端压力与目标达成评估',
        body: worstCrisis
          ? `在「${worstCrisis.scenario.nameCn}」压力情景下预计回撤 ${(
              worstCrisis.portfolioReturn * 100
            ).toFixed(1)}%（相对 60/40 基准 ${
              worstCrisis.defensiveAlphaBps >= 0 ? '少跌 +' : '多跌 '
            }${worstCrisis.defensiveAlphaBps} bps）；蒙特卡洛目标达成率 ${monteCarloResult.goalAchievementProbability.toFixed(
              1,
            )}%。`
          : `蒙特卡洛 1,200 路径推演显示核心财富目标达成概率为 ${monteCarloResult.goalAchievementProbability.toFixed(
              1,
            )}%。`,
      },
    ];

    return {
      bullets,
      feeSavingsBps,
      tlhReadyCount,
      totalTaxAlphaCny,
    };
  }, [
    stressResults,
    currentMetrics.weightedTer,
    rebalancePlan,
    harvestedTaxTotal,
    maxDriftedItem,
    activeEngine,
    currencyFactor,
    currency,
    monteCarloResult.goalAchievementProbability,
  ]);

  const driftStatusTone =
    rebalancePlan.status === 'action-required'
      ? 'crimson'
      : rebalancePlan.status === 'mild'
        ? 'amber'
        : 'emerald';

  const driftStatusLabel =
    rebalancePlan.status === 'action-required'
      ? '建议再平衡'
      : rebalancePlan.status === 'mild'
        ? '轻度偏离'
        : '均衡健康';

  const handleQuickPersonaSwitch = (id: PersonaId) => {
    if (id === activePersonaId) return;
    switchPersona(id);
    setFocusedAssetId(null);
    const next = PERSONA_MAP[id];
    toast.success(`已切换示范客群：${next.nameCn}`, {
      description: `${next.segmentCn} · 3D 资本星图与净值指标已实时刷新`,
    });
  };

  const handleCreateNewHousehold = async () => {
    setCreatingHousehold(true);
    try {
      const res = await createHousehold({
        template_id: 'H_BASE',
        name: `${persona.nameCn}家庭账户`,
      });
      if (res.ok) {
        toast.success(res.messageCn);
      } else {
        toast.error('新建家庭账户失败', { description: res.messageCn });
      }
    } finally {
      setCreatingHousehold(false);
    }
  };

  // U0.07: Strictly honest real bill list — NEVER inject fake demo bills when real list is empty!
  const realBills: LedgerBillItem[] = useMemo(() => {
    if (!accountSnapshot || !Array.isArray(accountSnapshot.bills)) {
      return [];
    }
    return accountSnapshot.bills;
  }, [accountSnapshot]);

  const nextConfirmedBill = realBills[0] ?? null;
  const todayHeadlineCn = useMemo(() => {
    if (!backendConnected && !accountSnapshot) {
      return '当前处于离线状态（仅查看缓存时点），正式账单核算与资金变更需连接后端账本后执行。';
    }
    if (!nextConfirmedBill) {
      return `当前范围（${accountScope === 'personal' ? '个人账户' : '已授权家庭'}）暂无刚性账单；您可以先录入一笔工资/支出或保持现状。`;
    }
    const amtText = formatFenToYuan(nextConfirmedBill.amount_fen);
    const dueText =
      nextConfirmedBill.due_at ??
      (nextConfirmedBill.due_month ? `第 ${nextConfirmedBill.due_month} 个月` : '到期日待确认');
    if (nextConfirmedBill.gap_fen === null || nextConfirmedBill.gap_fen === undefined) {
      return `下一笔确认支出「${nextConfirmedBill.purpose}」金额 ${amtText}（${dueText}），当前资金缺口待核算，建议先核对可用现金与到账日。`;
    }
    if (nextConfirmedBill.gap_fen > 0) {
      return `「${nextConfirmedBill.purpose}」(${dueText}) 需付 ${amtText}，当前剩余缺口 ${formatFenToYuan(nextConfirmedBill.gap_fen)}；建议先暂停本期定投，查看可提前到账资金。`;
    }
    return `「${nextConfirmedBill.purpose}」(${dueText}) 金额 ${amtText} 资金已覆盖；可按计划执行或保持现状。`;
  }, [backendConnected, accountSnapshot, nextConfirmedBill, accountScope]);

  const DEMO_SEEDS: ReadonlyArray<{ id: DemoStartingPointId; labelCn: string }> = [
    { id: 'zero_start', labelCn: '新用户零起点 (无家庭/无模型)' },
    { id: 'su_yan', labelCn: '苏晏 (自选+托管)' },
    { id: 'lin_zhixing', labelCn: '林知行 (双薪育儿)' },
    { id: 'chen_qiming', labelCn: '陈启明 (企业主担保)' },
    { id: 'zhou_wanqing', labelCn: '周婉清 (临近退休)' },
    { id: 'blank_missing', labelCn: '空白/信息缺失' },
  ];

  return (
    <motion.div
      variants={STAGGER_CONTAINER}
      initial="hidden"
      animate="show"
      className="space-y-5 xl:space-y-6 min-w-0"
    >
      {/* U8: 今日行动一句话结论 + 自动计划快控（先停一下）+ 6 个可重置隔离演示起点 */}
      <motion.section variants={STAGGER_ITEM} className="min-w-0 space-y-3">
        <GlassCard variant="gold-accent" padding="md" className="space-y-3">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="min-w-0 space-y-1">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="micro-label text-[var(--gold-primary)]">
                  TODAY&apos;S ACTION · 今日行动一句话结论
                </span>
                <StatusBadge tone="sapphire" size="xs">
                  {accountScope === 'personal' ? '个人账户独立可用' : '已授权家庭范围'}
                </StatusBadge>
                <StatusBadge tone={isPlanPaused ? 'amber' : 'emerald'} size="xs" dot>
                  {isPlanPaused
                    ? '自动计划已暂停（不补扣）'
                    : autoSavingsPlan.skippedNext
                      ? '已跳过下一期定投'
                      : `自动计划运行中 · 下次 ${persistedPlan?.next_scheduled_date ?? autoSavingsPlan.nextRunDate}`}
                </StatusBadge>
              </div>
              <p
                data-testid="today-action-headline"
                className="text-xs sm:text-[13.5px] font-medium text-[var(--text-primary)] leading-relaxed"
              >
                {todayHeadlineCn}
              </p>
              <div className="text-[11px] text-[var(--text-tertiary)] flex flex-wrap gap-x-3 gap-y-1">
                <span>
                  点击「先停一下」将取消：下期未扣款计划（{formatCurrency((persistedPlan ? persistedPlan.amount_fen / 100 : autoSavingsPlan.monthlyAmountCny), { currency })}）
                </span>
                <span>
                  仍在途不受影响：{formatCurrency(
                    persistedPlan
                      ? persistedPlan.occurrences
                          .filter((o) => o.state === 'IN_FLIGHT' || o.state === 'SUBMITTED')
                          .reduce((acc, o) => acc + o.amount_fen, 0) / 100
                      : autoSavingsPlan.inFlightAmountCny,
                    { currency }
                  )}
                </span>
                <span>
                  是否补扣：{(persistedPlan?.allow_catchup ?? autoSavingsPlan.catchUpAllowed) ? '允许补扣' : '不自动补扣'}
                </span>
                {persistedPlan && (
                  <span className="num-tabular text-[var(--alpha-emerald)]">
                    SQLite 计划 {persistedPlan.plan_id}
                  </span>
                )}
              </div>
              {lastPauseReceipt && (
                <div
                  data-testid="pause-receipt-summary"
                  className="text-[10.5px] num-tabular text-[var(--gold-primary)] bg-[var(--bg-inset)]/70 border border-[var(--border-gold)]/50 rounded-lg px-2.5 py-1 inline-flex flex-wrap gap-x-2.5"
                >
                  <span>已取消期次：{lastPauseReceipt.cancelled_occurrence_ids.length}</span>
                  <span>保留在途：{lastPauseReceipt.in_flight_occurrence_ids.length}</span>
                  <span>
                    保留下期现金：{formatFenToYuan(lastPauseReceipt.next_bill_cash_preserved_fen)}
                  </span>
                  <span>allow_catchup={String(lastPauseReceipt.allow_catchup)}</span>
                </div>
              )}
            </div>

            <div className="flex items-center gap-1.5 flex-wrap shrink-0">
              {!isPlanPaused ? (
                <>
                  <GoldButton
                    variant="secondary"
                    size="xs"
                    loading={planBusy}
                    data-testid="btn-pause-plan"
                    onClick={() => void handlePausePlanReal()}
                  >
                    先停一下
                  </GoldButton>
                  <GoldButton
                    variant="ghost"
                    size="xs"
                    loading={planBusy}
                    onClick={() => void handleSkipNextReal()}
                  >
                    跳过下期
                  </GoldButton>
                </>
              ) : (
                <GoldButton
                  variant="primary"
                  size="xs"
                  loading={planBusy}
                  onClick={() => void handleResumePlanReal()}
                >
                  恢复计划
                </GoldButton>
              )}
              <GoldButton
                variant="ghost"
                size="xs"
                onClick={() => void handleDownloadStatementCsv()}
              >
                导出对账单 CSV
              </GoldButton>
              <GoldButton
                variant="ghost"
                size="xs"
                onClick={() => setActivePage('rebalance')}
              >
                查看现金日历与方案
              </GoldButton>
            </div>
          </div>

          {followups.length > 0 && (
            <div className="pt-2 border-t border-[var(--border-subtle)] flex flex-wrap items-center gap-2 text-[10.5px] text-[var(--text-tertiary)]">
              <span>复访观察窗：</span>
              {followups.map((f) => (
                <StatusBadge
                  key={f.horizon_days}
                  tone={f.observation_kind === 'SIMULATED' ? 'emerald' : 'neutral'}
                  size="xs"
                  className="num-tabular"
                >
                  {f.horizon_days}日 · {f.observation_kind}
                </StatusBadge>
              ))}
            </div>
          )}

          {/* 6 Resettable Isolated Demo Starting Points */}
          <div className="pt-2.5 border-t border-[var(--border-subtle)] flex items-center gap-1.5 flex-wrap">
            <span className="text-[10.5px] text-[var(--text-tertiary)] mr-1">
              可重置隔离起点：
            </span>
            {DEMO_SEEDS.map((seed) => {
              const active = activeDemoSeed === seed.id;
              return (
                <button
                  key={seed.id}
                  type="button"
                  data-testid={`demo-seed-${seed.id}`}
                  onClick={() => {
                    applyDemoStartingPoint(seed.id);
                    toast.info(`已重置隔离起点：${seed.labelCn}`);
                  }}
                  className={cn(
                    'rounded-lg px-2 py-1 text-[10.5px] font-medium border transition-colors',
                    active
                      ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-primary)]'
                      : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)]'
                  )}
                >
                  {seed.labelCn}
                </button>
              );
            })}
          </div>
        </GlassCard>

        {/* T027 / U0.07: Strictly Honest Upcoming Rigid Bills Strip */}
        <GlassCard variant="default" padding="md" className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="micro-label text-[var(--gold-primary)]">
                CASH CALENDAR &amp; RIGID BILLS · 账本时点 {clockAt.slice(0, 10)}
              </div>
              <h2 className="text-sm font-semibold text-[var(--text-primary)] mt-0.5">
                即将到期刚性账单与资金缺口（按后端账本真实状态展示）
              </h2>
            </div>
            <div className="flex items-center gap-2 flex-wrap">
              <StatusBadge
                tone={accountSnapshot ? 'emerald' : backendConnected ? 'gold' : 'crimson'}
                size="xs"
                dot
              >
                {accountSnapshot
                  ? `账户 ${accountSnapshot.account_id} · v${accountSnapshot.account_version}`
                  : backendConnected
                    ? '待同步账本快照'
                    : '离线（仅查看缓存时点）'}
              </StatusBadge>
              <GoldButton
                variant="secondary"
                size="xs"
                loading={creatingHousehold}
                onClick={() => void handleCreateNewHousehold()}
              >
                新建家庭账户
              </GoldButton>
            </div>
          </div>

          {!backendConnected && !accountSnapshot ? (
            <div
              data-testid="bills-offline-state"
              className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/70 p-3 text-xs text-[var(--text-secondary)]"
            >
              离线（仅查看缓存时点）— 当前未连接后端账本，不虚构示范账单或零缺口。
            </div>
          ) : realBills.length === 0 ? (
            <div
              data-testid="bills-empty-state"
              className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/70 p-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-secondary)]"
            >
              <span>暂无刚性账单（个人账户无需创建家庭即可独立录入收支与目标）。</span>
              <GoldButton variant="ghost" size="xs" onClick={() => setActivePage('risk-dna')}>
                去录入目标或支出
              </GoldButton>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2.5">
              {realBills.slice(0, 3).map((bill) => {
                const isUncomputed =
                  bill.gap_fen === null ||
                  bill.gap_fen === undefined ||
                  bill.coverage_status === 'pending';
                const gapBadgeText = isUncomputed
                  ? '待核算'
                  : bill.gap_fen! > 0
                    ? `缺口 ${formatFenToYuan(bill.gap_fen!, true)}`
                    : '资金已覆盖';
                const gapTone = isUncomputed
                  ? 'amber'
                  : bill.gap_fen! > 0
                    ? 'crimson'
                    : 'emerald';

                return (
                  <button
                    key={bill.bill_id}
                    type="button"
                    data-testid={`cockpit-bill-${bill.bill_id}`}
                    onClick={() => {
                      selectBillForAction(bill.bill_id, 'rebalance');
                      toast.info(`已定位账单「${bill.purpose}」`, {
                        description: `金额 ${formatFenToYuan(bill.amount_fen)} · 到期 ${bill.due_at ?? '待确认'} · 状态 ${gapBadgeText}`,
                      });
                    }}
                    className="text-left rounded-xl border border-[var(--border-subtle)] hover:border-[var(--border-gold)] bg-[var(--bg-surface-2)]/85 p-3 transition-colors space-y-1.5 min-w-0"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[var(--text-primary)] truncate">
                        {bill.purpose}
                      </span>
                      <StatusBadge tone={gapTone} size="xs" className="num-tabular shrink-0">
                        {gapBadgeText}
                      </StatusBadge>
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] num-tabular text-[var(--text-secondary)]">
                      <span>金额：{formatFenToYuan(bill.amount_fen)}</span>
                      <span>
                        到期：{bill.due_at ?? (bill.due_month ? `第${bill.due_month}个月` : '待补充')}
                      </span>
                    </div>
                    <div className="flex items-center justify-between gap-2 text-[10.5px] text-[var(--text-tertiary)]">
                      <span className="truncate">来源：{bill.source ?? '客户已确认事实'}</span>
                      <span className="text-[var(--gold-primary)] shrink-0 inline-flex items-center gap-0.5">
                        直达处理 <ArrowRight className="h-3 w-3" />
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </GlassCard>
      </motion.section>
      {/* =====================================================================
          1. HERO SPLIT SHOWCASE (7:5 Golden Ratio on Desktop)
          Left: Executive Net Worth, Metrics Strip & Live Drift Warning Ribbon
          Right: Three.js WebGL2 CapitalConstellation3D in Floating Glass Frame
         ===================================================================== */}
      <motion.section
        variants={STAGGER_ITEM}
        className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-stretch"
      >
        {/* LEFT 7-COL: Executive Net Worth Showcase */}
        <GlassCard
          variant="gold-accent"
          padding="lg"
          className="xl:col-span-7 flex flex-col justify-between gap-5 min-w-0"
        >
          {/* Editorial Greeting & Persona Strip */}
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <span className="h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] shrink-0" />
                <span className="micro-label text-[var(--gold-primary)]">
                  AURELIA EXECUTIVE COCKPIT
                </span>
                <StatusBadge tone="gold" size="xs" className="num-tabular">
                  {ENGINE_META[activeEngine].badge}
                </StatusBadge>
                <button
                  type="button"
                  onClick={() => setActivePage('risk-dna')}
                  className="inline-flex"
                  title="查看完整行为金融 Risk DNA 画像"
                >
                  <StatusBadge
                    tone="neutral"
                    size="xs"
                    className="num-tabular hover:border-[var(--border-gold)] transition-colors"
                  >
                    {riskDnaResult.tierCode} {riskDnaResult.tierNameCn} ·{' '}
                    {riskDnaResult.score}分
                  </StatusBadge>
                </button>
              </div>

              {/* Compact 4-Persona Quick Pills */}
              <div className="inline-flex items-center gap-1 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] p-0.5 max-w-full overflow-x-auto">
                {CLIENT_PERSONAS.map((p) => {
                  const active = p.id === activePersonaId;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => handleQuickPersonaSwitch(p.id)}
                      className={cn(
                        'px-2.5 py-1 rounded-lg text-[11px] font-medium whitespace-nowrap transition-all',
                        active
                          ? 'bg-[var(--gold-wash)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                          : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)] border border-transparent',
                      )}
                    >
                      {p.nameCn}
                    </button>
                  );
                })}
              </div>
            </div>

            <div>
              <h1 className="font-editorial text-2xl sm:text-[30px] font-semibold leading-[1.16] text-[var(--text-primary)]">
                {greeting.salutation}
              </h1>
              <p className="mt-1 text-xs sm:text-[13px] text-[var(--text-secondary)]">
                {greeting.note}
              </p>
            </div>
          </div>

          {/* Total AUM Animated NumberFlow + Cumulative Return & Today's P&L */}
          <div className="rounded-2xl bg-[var(--bg-inset)]/75 border border-[var(--border-subtle)] p-4 sm:p-5 space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="min-w-0">
                <div className="flex items-center gap-2 mb-1.5">
                  <span className="micro-label">
                    受托资产总净值 · TOTAL AUM ({currency})
                  </span>
                  <button
                    type="button"
                    onClick={toggleCurrency}
                    className="num-tabular rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] hover:border-[var(--border-gold)] hover:text-[var(--gold-primary)] transition-colors"
                    title="一键切换人民币 ¥ / 美元 $"
                  >
                    {currency === 'CNY' ? '切换 USD' : '切换 CNY'}
                  </button>
                </div>

                <div className="flex items-baseline gap-1.5 flex-wrap">
                  <span className="text-xl sm:text-2xl font-medium text-[var(--gold-primary)] num-tabular">
                    {currencySym}
                  </span>
                  <span
                    data-testid="hero-total-aum"
                    className="num-tabular text-3xl sm:text-[40px] xl:text-[44px] font-semibold tracking-tight leading-none text-[var(--text-primary)]"
                  >
                    <NumberFlow value={displayCapital} locales="en-US" />
                  </span>
                  {currency === 'USD' && (
                    <span className="num-tabular text-xs text-[var(--text-tertiary)] ml-1">
                      ≈ ¥{(totalCapital / 10000).toFixed(1)}万
                    </span>
                  )}
                </div>
              </div>

              {/* Cumulative Return & Today's P&L Pill Stack */}
              <div className="flex flex-wrap sm:flex-col items-start sm:items-end gap-1.5">
                <div className="inline-flex items-center gap-2 rounded-xl bg-[var(--alpha-emerald-soft)] border border-[color:color-mix(in_srgb,var(--alpha-emerald)_28%,transparent)] px-3 py-1.5">
                  <TrendingUp className="h-3.5 w-3.5 text-[var(--alpha-emerald)] shrink-0" />
                  <span className="text-[11px] text-[var(--text-secondary)]">
                    累计模拟回报
                  </span>
                  <span className="num-tabular text-xs sm:text-[13px] font-semibold text-[var(--alpha-emerald)]">
                    {formatPercent(navAnalytics.cumulativeRet, {
                      decimals: 2,
                      showSign: true,
                    })}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-[11px] num-tabular">
                  <span
                    className={cn(
                      'inline-flex items-center gap-1 font-medium',
                      navAnalytics.dailyPct >= 0
                        ? 'text-[var(--alpha-emerald)]'
                        : 'text-[var(--risk-crimson)]',
                    )}
                  >
                    {navAnalytics.dailyPct >= 0 ? (
                      <TrendingUp className="h-3 w-3" />
                    ) : (
                      <TrendingDown className="h-3 w-3" />
                    )}
                    今日盈亏{' '}
                    {formatCurrency(navAnalytics.dailyPnlCny * currencyFactor, {
                      currency,
                      showSign: true,
                    })}{' '}
                    (
                    {formatPercent(navAnalytics.dailyPct, {
                      decimals: 2,
                      showSign: true,
                    })}
                    )
                  </span>
                  <span className="text-[var(--border-default)]">·</span>
                  <span className="text-[var(--text-tertiary)]">
                    持仓浮盈{' '}
                    <strong
                      className={cn(
                        'font-medium',
                        holdingsPnl.unrealizedPnlCny >= 0
                          ? 'text-[var(--alpha-emerald)]'
                          : 'text-[var(--risk-crimson)]',
                      )}
                    >
                      {formatCurrency(
                        holdingsPnl.unrealizedPnlCny * currencyFactor,
                        { currency, compact: true, showSign: true },
                      )}
                    </strong>
                  </span>
                </div>
              </div>
            </div>

            {/* Institutional Risk-Adjusted Strip: Sharpe / Sortino / Max Drawdown / Weighted TER */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3.5 border-t border-[var(--border-subtle)]">
              <div className="min-w-0">
                <div className="flex items-center gap-1 text-[11px] text-[var(--text-tertiary)]">
                  <span>夏普比率</span>
                  <MetricTooltip term="sharpe" align="left" />
                </div>
                <div className="mt-1 num-tabular text-base sm:text-lg font-semibold leading-tight text-[var(--gold-primary)]">
                  {currentMetrics.sharpe.toFixed(2)}
                </div>
                <div className="mt-0.5 text-[10px] text-[var(--alpha-emerald)] num-tabular whitespace-nowrap">
                  目标 {targetMetrics.sharpe.toFixed(2)}
                </div>
              </div>

              <div className="min-w-0">
                <div className="flex items-center gap-1 text-[11px] text-[var(--text-tertiary)]">
                  <span>索提诺比率</span>
                  <MetricTooltip term="sortino" />
                </div>
                <div className="mt-1 num-tabular text-base sm:text-lg font-semibold leading-tight text-[var(--text-primary)]">
                  {currentMetrics.sortino.toFixed(2)}
                </div>
                <div className="mt-0.5 text-[10px] text-[var(--text-tertiary)] whitespace-nowrap">
                  下行效率
                </div>
              </div>

              <div className="min-w-0">
                <div className="flex items-center gap-1 text-[11px] text-[var(--text-tertiary)]">
                  <span>3Y 最大回撤</span>
                  <MetricTooltip term="cvar" />
                </div>
                <div className="mt-1 num-tabular text-base sm:text-lg font-semibold leading-tight text-[var(--risk-crimson)]">
                  {(navAnalytics.maxDrawdown * 100).toFixed(2)}%
                </div>
                <div className="mt-0.5 text-[10px] text-[var(--text-tertiary)] num-tabular whitespace-nowrap">
                  VaR -{(currentMetrics.var95 * 100).toFixed(1)}%
                </div>
              </div>

              <div className="min-w-0">
                <div className="flex items-center gap-1 text-[11px] text-[var(--text-tertiary)]">
                  <span>综合费率 TER</span>
                  <MetricTooltip term="ter" align="right" />
                </div>
                <div className="mt-1 num-tabular text-base sm:text-lg font-semibold leading-tight text-[var(--alpha-emerald)]">
                  {(currentMetrics.weightedTer * 100).toFixed(2)}%
                </div>
                <div className="mt-0.5 text-[10px] text-[var(--alpha-emerald)] num-tabular whitespace-nowrap">
                  省 {cioBriefing.feeSavingsBps} bps
                </div>
              </div>
            </div>
          </div>

          {/* Live Drift Warning / Discipline Ribbon with 1-Click Jumps */}
          <div
            data-testid="cockpit-drift-ribbon"
            className={cn(
              'rounded-xl border px-3.5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3 transition-colors',
              rebalancePlan.status === 'action-required'
                ? 'bg-[var(--risk-crimson-soft)] border-[color:color-mix(in_srgb,var(--risk-crimson)_32%,transparent)]'
                : rebalancePlan.status === 'mild'
                  ? 'bg-[var(--drift-amber-soft)] border-[color:color-mix(in_srgb,var(--drift-amber)_34%,transparent)]'
                  : 'bg-[var(--alpha-emerald-soft)] border-[color:color-mix(in_srgb,var(--alpha-emerald)_30%,transparent)]',
            )}
          >
            <div className="flex items-start sm:items-center gap-2.5 min-w-0">
              <div
                className={cn(
                  'h-8 w-8 rounded-lg flex items-center justify-center shrink-0 mt-0.5 sm:mt-0',
                  rebalancePlan.status === 'action-required'
                    ? 'bg-[color:color-mix(in_srgb,var(--risk-crimson)_18%,transparent)] text-[var(--risk-crimson)]'
                    : rebalancePlan.status === 'mild'
                      ? 'bg-[color:color-mix(in_srgb,var(--drift-amber)_18%,transparent)] text-[var(--drift-amber)]'
                      : 'bg-[color:color-mix(in_srgb,var(--alpha-emerald)_18%,transparent)] text-[var(--alpha-emerald)]',
                )}
              >
                {rebalancePlan.status === 'healthy' ? (
                  <CheckCircle2 className="h-4 w-4" />
                ) : (
                  <AlertTriangle className="h-4 w-4" />
                )}
              </div>
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-xs font-semibold text-[var(--text-primary)]">
                    {rebalancePlan.status === 'healthy'
                      ? '组合权重处于纪律均衡轨道'
                      : `实时漂移预警 · 总漂移 ${(rebalancePlan.totalDrift * 100).toFixed(1)}%`}
                  </span>
                  <StatusBadge
                    tone={driftStatusTone}
                    size="xs"
                    dot
                    pulse={rebalancePlan.status === 'action-required'}
                  >
                    {driftStatusLabel}
                  </StatusBadge>
                </div>
                <p className="text-[11px] text-[var(--text-secondary)] mt-0.5 truncate">
                  {rebalancePlan.status === 'healthy'
                    ? '所有 10 类 ETF 均处于 ±3.0% 警戒线内，系统持续 7×24 监测市场偏离与 TLH 窗口。'
                    : maxDriftedItem
                      ? `${ASSET_MAP[maxDriftedItem.assetId].shortNameCn} (${ASSET_MAP[maxDriftedItem.assetId].ticker}) 偏离 ${formatPercent(
                          maxDriftedItem.absoluteDrift,
                          { decimals: 1, showSign: true },
                        )} · 共 ${rebalancePlan.breachedCount} 项触发再平衡阈值`
                      : '检测到资产权重结构偏离目标模型，建议及时执行纪律再平衡。'}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 shrink-0 flex-wrap">
              <GoldButton
                variant="primary"
                size="xs"
                leftIcon={<Scale className="h-3.5 w-3.5" />}
                onClick={() => setActivePage('rebalance')}
              >
                智能再平衡
              </GoldButton>
              <GoldButton
                variant="secondary"
                size="xs"
                leftIcon={<Bot className="h-3.5 w-3.5" />}
                onClick={() => setActivePage('agent-council')}
              >
                投委会辩论
              </GoldButton>
            </div>
          </div>
        </GlassCard>

        {/* RIGHT 5-COL: Three.js WebGL2 3D Capital Constellation in Floating Obsidian/Porcelain Glass Viewport */}
        <GlassCard
          variant="elevated"
          padding="none"
          className="xl:col-span-5 flex flex-col justify-between overflow-hidden min-w-0"
        >
          {/* Top Frame Bar: Title + Quick Focus / Orbit Pills */}
          <div className="px-4 pt-3.5 pb-2.5 border-b border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                <Compass className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
                <span className="text-xs font-semibold text-[var(--text-primary)]">
                  多资产资本星图
                </span>
                <span className="micro-label text-[9px] hidden sm:inline">
                  3D CONSTELLATION
                </span>
              </div>
            </div>

            {/* Quick Camera / Asset Focus Controls */}
            <div className="flex items-center gap-1 flex-wrap">
              <button
                type="button"
                onClick={() => setFocusedAssetId(null)}
                className={cn(
                  'inline-flex items-center gap-1 px-2 py-0.5 rounded-lg text-[10px] font-medium transition-colors',
                  focusedAssetId === null
                    ? 'bg-[var(--gold-wash)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                    : 'bg-[var(--bg-inset)] text-[var(--text-tertiary)] border border-[var(--border-subtle)] hover:text-[var(--text-primary)]',
                )}
                title="复位全景轨道视角"
              >
                <RefreshCw className="h-2.5 w-2.5" />
                全景
              </button>
              {constellationFocusAssets.map((a) => {
                const selected = focusedAssetId === a.id;
                const dotColor = getAssetColor(a.id, theme, a.index);
                return (
                  <button
                    key={a.id}
                    type="button"
                    onClick={() =>
                      setFocusedAssetId((prev) => (prev === a.id ? null : a.id))
                    }
                    className={cn(
                      'inline-flex items-center gap-1 px-2 py-0.5 rounded-lg text-[10px] num-tabular font-medium transition-colors',
                      selected
                        ? 'bg-[var(--gold-wash)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                        : 'bg-[var(--bg-inset)] text-[var(--text-secondary)] border border-[var(--border-subtle)] hover:border-[var(--border-default)]',
                    )}
                  >
                    <span
                      className="h-1.5 w-1.5 rounded-full shrink-0"
                      style={{ backgroundColor: dotColor }}
                    />
                    {a.ticker}
                  </button>
                );
              })}
            </div>
          </div>

          {/* WebGL2 3D Multi-Asset Capital Constellation */}
          <div className="relative flex-1 min-h-[260px] flex items-center">
            <CapitalConstellation3D
              weights={currentWeights}
              targetWeights={targetWeights}
              riskContributions={currentRiskContributions}
              theme={theme}
              height={isCompactViewport ? 270 : 344}
              selectedAssetId={focusedAssetId}
              onSelectAsset={(id) =>
                setFocusedAssetId((prev) => (prev === id ? null : id))
              }
              className="rounded-none"
            />
          </div>

          {/* Bottom Focused Asset Telemetry Strip */}
          <div className="px-4 py-2.5 border-t border-[var(--border-subtle)] bg-[var(--bg-inset)]/65 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-2 min-w-0">
              <Crosshair className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
              <span
                className="h-2 w-2 rounded-full shrink-0"
                style={{
                  backgroundColor: getAssetColor(
                    activeFocusedAsset.def.id,
                    theme,
                    activeFocusedAsset.def.index,
                  ),
                }}
              />
              <span className="font-semibold text-[var(--text-primary)] truncate">
                {activeFocusedAsset.def.shortNameCn}
              </span>
              <span className="num-tabular text-[var(--gold-primary)] font-medium">
                {activeFocusedAsset.def.ticker}
              </span>
              <span className="hidden sm:inline text-[var(--text-tertiary)]">
                · 权重{' '}
                <strong className="num-tabular text-[var(--text-primary)]">
                  {(activeFocusedAsset.currW * 100).toFixed(1)}%
                </strong>
                {' / '}风险贡献{' '}
                <strong className="num-tabular text-[var(--text-primary)]">
                  {(activeFocusedAsset.rc * 100).toFixed(1)}%
                </strong>
              </span>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <span
                className={cn(
                  'num-tabular px-1.5 py-0.5 rounded-md text-[10px] font-semibold',
                  Math.abs(activeFocusedAsset.drift) >= driftThreshold
                    ? 'bg-[var(--drift-amber-soft)] text-[var(--drift-amber)]'
                    : 'bg-[var(--bg-surface-3)] text-[var(--text-secondary)]',
                )}
              >
                偏离{' '}
                {formatPercent(activeFocusedAsset.drift, {
                  decimals: 1,
                  showSign: true,
                })}
              </span>
              <button
                type="button"
                onClick={() => setActivePage('assets')}
                className="inline-flex items-center gap-0.5 text-[11px] font-medium text-[var(--gold-primary)] hover:text-[var(--gold-bright)] transition-colors"
              >
                穿透
                <ArrowRight className="h-3 w-3" />
              </button>
            </div>
          </div>
        </GlassCard>
      </motion.section>

      {/* =====================================================================
          2. 4-CARD INSTITUTIONAL QUANT KPI STRIP (with Embedded MiniSparklines)
         ===================================================================== */}
      <motion.section
        variants={STAGGER_ITEM}
        className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"
      >
        <KpiMetric
          eyebrow="EXPECTED NET RETURN"
          label="预期年化净收益 (扣费后)"
          value={Number((currentMetrics.expectedReturn * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={`超额60/40 ${formatPercent(navAnalytics.alphaVs6040, {
            decimals: 1,
            showSign: true,
          })}`}
          deltaTone={navAnalytics.alphaVs6040 >= 0 ? 'positive' : 'negative'}
          tooltip={{ term: 'sharpe' }}
          icon={<TrendingUp className="h-4 w-4" />}
          sparkline={
            <MiniSparkline
              data={navAnalytics.navSparkline}
              width={86}
              height={30}
              theme={theme}
              tone="gold"
            />
          }
          onClick={() => setActivePage('portfolio-lab')}
        />

        <KpiMetric
          eyebrow="PORTFOLIO VOLATILITY"
          label="组合年化波动率"
          value={Number((currentMetrics.volatility * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={`分散度 ${currentMetrics.diversificationRatio.toFixed(2)}x`}
          deltaTone="gold"
          tooltip={{ term: 'diversification' }}
          icon={<ShieldCheck className="h-4 w-4" />}
          sparkline={
            <MiniSparkline
              data={navAnalytics.volSparkline}
              width={86}
              height={30}
              theme={theme}
              tone="sapphire"
            />
          }
          onClick={() => setActivePage('portfolio-lab')}
        />

        <KpiMetric
          eyebrow="DRIFT MONITOR"
          label="实时持仓总漂移度"
          value={Number((rebalancePlan.totalDrift * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={driftStatusLabel}
          deltaTone={
            rebalancePlan.status === 'action-required'
              ? 'negative'
              : rebalancePlan.status === 'mild'
                ? 'gold'
                : 'positive'
          }
          deltaLabel={`阈值 ±${(driftThreshold * 100).toFixed(0)}%`}
          tooltip={{ term: 'drift' }}
          icon={<Scale className="h-4 w-4" />}
          onClick={() => setActivePage('rebalance')}
        />

        <KpiMetric
          eyebrow="TLH TAX ALPHA"
          label="年度预估节税 Alpha"
          value={Math.round(cioBriefing.totalTaxAlphaCny * currencyFactor)}
          prefix={currencySym}
          delta={`10年省费 ${formatCurrency(
            rebalancePlan.tenYearFeeSavingsCny * currencyFactor,
            { currency, compact: true },
          )}`}
          deltaTone="positive"
          tooltip={{ term: 'tlh', align: 'right' }}
          icon={<Sparkles className="h-4 w-4" />}
          onClick={() => setActivePage('rebalance')}
        />
      </motion.section>

      {/* =====================================================================
          3. INSTITUTIONAL PERFORMANCE CANVAS (TradingView Lightweight Charts v5)
         ===================================================================== */}
      <motion.section variants={STAGGER_ITEM}>
        <GlassCard padding="lg" className="space-y-4">
          <SectionHeader
            eyebrow="INSTITUTIONAL PERFORMANCE CANVAS"
            title="组合历史模拟净值与水下回撤归因"
            subtitle={`基于 10 大全球核心 ETF 与 ${ENGINE_META[activeEngine].labelCn} 引擎构建，支持多周期收益与 60/40、沪深300、S&P 500 实时基准对照`}
            badge={
              <StatusBadge tone="emerald" size="sm" className="num-tabular">
                3Y 累计{' '}
                {formatPercent(navAnalytics.cumulativeRet, {
                  decimals: 2,
                  showSign: true,
                })}
              </StatusBadge>
            }
            action={
              <div className="flex items-center gap-2">
                <StatusBadge tone="neutral" size="sm" className="num-tabular">
                  目标达成率 {monteCarloResult.goalAchievementProbability.toFixed(1)}%
                </StatusBadge>
                <GoldButton
                  variant="ghost"
                  size="xs"
                  rightIcon={<ArrowRight className="h-3.5 w-3.5" />}
                  onClick={() => setActivePage('simulation')}
                >
                  进入压力实验室
                </GoldButton>
              </div>
            }
          />

          <LightweightEquityChart
            data={HISTORICAL_NAV_SERIES}
            theme={theme}
            totalCapital={totalCapital}
            currency={currency}
            height={isCompactViewport ? 280 : 340}
            defaultTimeframe="1Y"
            defaultBenchmarks={['classic6040']}
            defaultValueMode="cny"
            defaultShowDrawdown
          />
        </GlassCard>
      </motion.section>

      {/* =====================================================================
          4. TACTICAL INTELLIGENCE GRID (3-Column Responsive)
          Col 1: Asset Allocation Sunburst / Dual-Ring Donut (Current vs Target)
          Col 2: Top 5 Holdings & Live Drift Card with MiniSparklines
          Col 3: Aurelia CIO Daily Briefing & Multi-Agent Status Card
         ===================================================================== */}
      <motion.section
        variants={STAGGER_ITEM}
        className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-12 gap-5 items-stretch"
      >
        {/* CARD 1: Asset Allocation Sunburst / Dual-Ring Donut */}
        <GlassCard
          padding="lg"
          className="xl:col-span-4 flex flex-col justify-between gap-4 min-w-0"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="micro-label text-[var(--gold-primary)] mb-1">
                ASSET ALLOCATION
              </div>
              <h3 className="text-[15px] sm:text-base font-semibold text-[var(--text-primary)]">
                大类资产配置 · 实际 vs 目标
              </h3>
              <p className="text-[11px] text-[var(--text-tertiary)] mt-0.5">
                {allocationView === 'donut'
                  ? '外环为当前实际持仓，内环为模型目标权重'
                  : '内圈五大类资产，外圈穿透至底层 10 只全球 ETF'}
              </p>
            </div>

            <div className="inline-flex rounded-lg bg-[var(--bg-inset)] border border-[var(--border-subtle)] p-0.5 shrink-0">
              <button
                type="button"
                onClick={() => setAllocationView('donut')}
                className={cn(
                  'px-2 py-1 rounded-md text-[10px] font-medium transition-colors',
                  allocationView === 'donut'
                    ? 'bg-[var(--gold-wash)] text-[var(--gold-primary)]'
                    : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]',
                )}
              >
                双环对比
              </button>
              <button
                type="button"
                onClick={() => setAllocationView('sunburst')}
                className={cn(
                  'px-2 py-1 rounded-md text-[10px] font-medium transition-colors',
                  allocationView === 'sunburst'
                    ? 'bg-[var(--gold-wash)] text-[var(--gold-primary)]'
                    : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]',
                )}
              >
                旭日穿透
              </button>
            </div>
          </div>

          <EChartContainer
            option={allocationChartOption}
            theme={theme}
            height={224}
            ariaLabel="大类资产配置当前与目标对比图"
          />

          {/* 5 Asset-Class Comparison Breakdown List */}
          <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
            {allocationBuckets.map((bucket) => (
              <div
                key={bucket.key}
                className="flex items-center justify-between gap-2 text-xs"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className="h-2.5 w-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: bucket.color }}
                  />
                  <span className="text-[var(--text-primary)] font-medium truncate">
                    {bucket.shortCn}
                  </span>
                </div>
                <div className="flex items-center gap-2.5 num-tabular shrink-0">
                  <span className="text-[var(--text-primary)] font-semibold">
                    {(bucket.currentWeight * 100).toFixed(1)}%
                  </span>
                  <span className="text-[11px] text-[var(--text-tertiary)]">
                    目标 {(bucket.targetWeight * 100).toFixed(1)}%
                  </span>
                  <span
                    className={cn(
                      'w-12 text-right text-[11px] font-medium',
                      Math.abs(bucket.drift) >= 0.03
                        ? 'text-[var(--drift-amber)]'
                        : 'text-[var(--text-tertiary)]',
                    )}
                  >
                    {formatPercent(bucket.drift, {
                      decimals: 1,
                      showSign: true,
                    })}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </GlassCard>

        {/* CARD 2: Top 5 Holdings & Live Drift Card */}
        <GlassCard
          padding="lg"
          className="xl:col-span-4 flex flex-col justify-between gap-4 min-w-0"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="micro-label text-[var(--gold-primary)] mb-1">
                TOP HOLDINGS &amp; DRIFT
              </div>
              <h3 className="text-[15px] sm:text-base font-semibold text-[var(--text-primary)]">
                核心持仓 ETF 与实时漂移
              </h3>
              <p className="text-[11px] text-[var(--text-tertiary)] mt-0.5">
                点击任一标的穿透费率、相关性与审计账本
              </p>
            </div>

            <div className="inline-flex rounded-lg bg-[var(--bg-inset)] border border-[var(--border-subtle)] p-0.5 shrink-0">
              <button
                type="button"
                onClick={() => setHoldingsSort('weight')}
                className={cn(
                  'px-2 py-1 rounded-md text-[10px] font-medium transition-colors',
                  holdingsSort === 'weight'
                    ? 'bg-[var(--gold-wash)] text-[var(--gold-primary)]'
                    : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]',
                )}
              >
                重仓前5
              </button>
              <button
                type="button"
                onClick={() => setHoldingsSort('drift')}
                className={cn(
                  'px-2 py-1 rounded-md text-[10px] font-medium transition-colors',
                  holdingsSort === 'drift'
                    ? 'bg-[var(--gold-wash)] text-[var(--gold-primary)]'
                    : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]',
                )}
              >
                偏离前5
              </button>
            </div>
          </div>

          <div className="space-y-2.5 flex-1">
            {topHoldings.map((item) => {
              const maxBarScale = 0.35;
              const currPctBar = Math.min(100, (item.currW / maxBarScale) * 100);
              const targPctMark = Math.min(98, Math.max(2, (item.targW / maxBarScale) * 100));

              return (
                <button
                  key={item.asset.id}
                  type="button"
                  onClick={() => setActivePage('assets')}
                  onMouseEnter={() => setFocusedAssetId(item.asset.id)}
                  className="w-full text-left rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/60 hover:bg-[var(--bg-surface-3)]/80 hover:border-[var(--border-gold)] px-3 py-2.5 transition-all group"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span
                        className="h-7 w-1 rounded-full shrink-0"
                        style={{ backgroundColor: item.color }}
                      />
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span className="num-tabular text-xs font-semibold text-[var(--text-primary)] group-hover:text-[var(--gold-primary)] transition-colors">
                            {item.asset.ticker}
                          </span>
                          <span className="text-xs text-[var(--text-secondary)] truncate">
                            {item.asset.shortNameCn}
                          </span>
                        </div>
                        <div className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                          {formatCurrency(item.valueDisplay, {
                            currency,
                            compact: true,
                          })}{' '}
                          · TER {(item.asset.ter * 100).toFixed(2)}%
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-2.5 shrink-0">
                      <div className="hidden sm:block">
                        <MiniSparkline
                          data={item.asset.sparkline1Y}
                          width={64}
                          height={22}
                          theme={theme}
                          strokeWidth={1.6}
                          showEndDot={false}
                        />
                      </div>

                      <div className="text-right">
                        <div className="num-tabular text-xs font-semibold text-[var(--text-primary)]">
                          {(item.currW * 100).toFixed(1)}%
                        </div>
                        <StatusBadge
                          tone={
                            item.exceeds
                              ? item.drift > 0
                                ? 'crimson'
                                : 'amber'
                              : 'neutral'
                          }
                          size="xs"
                          className="num-tabular mt-0.5"
                        >
                          {formatPercent(item.drift, {
                            decimals: 1,
                            showSign: true,
                          })}
                        </StatusBadge>
                      </div>
                    </div>
                  </div>

                  {/* Weight bar with subtle target marker notch */}
                  <div className="mt-2 relative h-1.5 w-full rounded-full bg-[var(--bg-surface-3)] overflow-visible">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${currPctBar}%`,
                        backgroundColor: item.color,
                      }}
                    />
                    <span
                      className="absolute top-1/2 -translate-y-1/2 h-2.5 w-0.5 rounded-full bg-[var(--text-primary)] opacity-75"
                      style={{ left: `${targPctMark}%` }}
                      title={`目标权重 ${(item.targW * 100).toFixed(1)}%`}
                    />
                  </div>
                </button>
              );
            })}
          </div>

          <div className="pt-2 border-t border-[var(--border-subtle)] flex items-center justify-between gap-2">
            <span className="text-[11px] text-[var(--text-tertiary)]">
              竖线刻度为目标模型权重
            </span>
            <button
              type="button"
              onClick={() => setActivePage('assets')}
              className="inline-flex items-center gap-1 text-xs font-medium text-[var(--gold-primary)] hover:text-[var(--gold-bright)] transition-colors"
            >
              <Layers className="h-3.5 w-3.5" />
              查看全部 10 只 ETF
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </GlassCard>

        {/* CARD 3: Aurelia CIO Daily Briefing & Multi-Agent Status Card */}
        <GlassCard
          variant="gold-accent"
          padding="lg"
          className="lg:col-span-2 xl:col-span-4 flex flex-col justify-between gap-4 min-w-0"
        >
          <div className="space-y-3">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="micro-label text-[var(--gold-primary)] mb-1">
                  AURELIA CIO DAILY BRIEFING
                </div>
                <h3 className="text-[15px] sm:text-base font-semibold text-[var(--text-primary)]">
                  首席投资官日报与多智能体席位
                </h3>
              </div>
              <StatusBadge tone="emerald" size="xs" dot pulse>
                5-Agent 就绪
              </StatusBadge>
            </div>

            {/* Macro Regime + Live TLH Tax Alpha Badge Row */}
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge tone="sapphire" size="sm">
                宏观状态：温和扩张 · AI 资本周期
              </StatusBadge>
              <button
                type="button"
                onClick={() => setActivePage('rebalance')}
                className="inline-flex"
              >
                <StatusBadge
                  tone="gold"
                  size="sm"
                  className="num-tabular hover:border-[var(--border-gold-strong)] transition-colors"
                >
                  TLH 节税 Alpha{' '}
                  {formatCurrency(
                    cioBriefing.totalTaxAlphaCny * currencyFactor,
                    { currency },
                  )}
                </StatusBadge>
              </button>
            </div>

            {/* 5-Agent Specialist Roster Micro-Strip */}
            <div className="grid grid-cols-5 gap-1.5">
              {AGENT_ROSTER_PILLS.map((ag) => (
                <button
                  key={ag.id}
                  type="button"
                  onClick={() => setActivePage('agent-council')}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-inset)]/75 hover:border-[var(--border-gold)] py-1.5 px-1 text-center transition-colors"
                >
                  <div className="num-tabular text-[9px] font-semibold text-[var(--gold-primary)] tracking-wider">
                    {ag.code}
                  </div>
                  <div className="text-[10px] text-[var(--text-secondary)] truncate mt-0.5">
                    {ag.label}
                  </div>
                </button>
              ))}
            </div>

            {/* 3 Dynamic Grounded CIO Intelligence Briefs */}
            <div className="space-y-2.5">
              {cioBriefing.bullets.map((item) => (
                <div
                  key={item.title}
                  className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/65 p-3"
                >
                  <div className="flex items-center gap-2 mb-1">
                    <span
                      className={cn(
                        'h-1.5 w-1.5 rounded-full shrink-0',
                        item.tone === 'amber'
                          ? 'bg-[var(--drift-amber)]'
                          : item.tone === 'emerald'
                            ? 'bg-[var(--alpha-emerald)]'
                            : item.tone === 'sapphire'
                              ? 'bg-[var(--analytics-sapphire)]'
                              : 'bg-[var(--gold-primary)]',
                      )}
                    />
                    <span className="text-xs font-semibold text-[var(--text-primary)]">
                      {item.title}
                    </span>
                  </div>
                  <p className="text-[12px] leading-relaxed text-[var(--text-secondary)]">
                    {item.body}
                  </p>
                </div>
              ))}
            </div>
          </div>

          {/* Quick Launch CTA Buttons */}
          <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
            <GoldButton
              variant="primary"
              size="md"
              fullWidth
              leftIcon={<Bot className="h-4 w-4" />}
              rightIcon={<ArrowRight className="h-3.5 w-3.5" />}
              onClick={() => setActivePage('agent-council')}
            >
              召集团队投委会辩论
            </GoldButton>

            <div className="grid grid-cols-2 gap-2">
              <GoldButton
                variant="secondary"
                size="sm"
                fullWidth
                leftIcon={<Activity className="h-3.5 w-3.5" />}
                onClick={() => setActivePage('simulation')}
              >
                运行闭环仿真沙盒
              </GoldButton>
              <GoldButton
                variant="ghost"
                size="sm"
                fullWidth
                leftIcon={<Sparkles className="h-3.5 w-3.5 text-[var(--gold-primary)]" />}
                onClick={() => setCopilotOpen(true)}
              >
                对话 AI CIO
              </GoldButton>
            </div>
          </div>
        </GlassCard>
      </motion.section>
    </motion.div>
  );
};

export default CockpitPage;
