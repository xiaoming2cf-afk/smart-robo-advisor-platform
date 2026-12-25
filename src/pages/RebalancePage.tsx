import { SectionIndex } from '@/components/layout/WorkspaceSections';
import React, { useCallback, useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import NumberFlow from '@number-flow/react';
import { toast } from 'sonner';
import type { EChartsOption } from 'echarts';
import {
  ArrowDownRight,
  ArrowRight,
  ArrowUpRight,
  CheckCircle2,
  Coins,
  FileSpreadsheet,
  Lock,
  PiggyBank,
  RefreshCw,
  Scale,
  Scissors,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  Wallet,
  Zap,
} from 'lucide-react';
import { cn, LUXURY_EASE, SPRING_TACTILE } from '@/lib/cn';
import {
  ASSET_MAP,
  PERSONA_MAP,
  TRADITIONAL_ACTIVE_TER,
  TRANSACTION_FEE_RATE,
  USD_CNY_RATE,
} from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import { previewScopeAllocations } from '@/services/ledgerApi';
import type { RebalanceMode } from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  KpiMetric,
  LuxurySlider,
  MetricTooltip,
  SectionHeader,
  StatusBadge,
  type StatusTone,
} from '@/components/ui';
import {
  EChartContainer,
  createVerticalGradient,
  formatCurrency,
  formatNumber,
  formatPercent,
  getAssetColor,
  getChartTheme,
  renderLuxuryTooltipHtml,
} from '@/components/viz';

const TRADITIONAL_SUBSCRIPTION_FEE = 0.012; // 1.2% upfront subscription fee

function getDriftTierInfo(
  driftPct: number
): {
  labelCn: string;
  tierRangeCn: string;
  tone: StatusTone;
  deltaTone: 'positive' | 'gold' | 'negative';
} {
  if (driftPct < 2.0) {
    return {
      labelCn: '健康',
      tierRangeCn: '健康 <2%',
      tone: 'emerald',
      deltaTone: 'positive',
    };
  }
  if (driftPct <= 5.0) {
    return {
      labelCn: '关注',
      tierRangeCn: '关注 2–5%',
      tone: 'amber',
      deltaTone: 'gold',
    };
  }
  return {
    labelCn: '建议调仓',
    tierRangeCn: '建议调仓 >5%',
    tone: 'crimson',
    deltaTone: 'negative',
  };
}

export const RebalancePage: React.FC = () => {
  const theme = useWealthStore((s) => s.theme);
  const currency = useWealthStore((s) => s.currency);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const holdingsLots = useWealthStore((s) => s.holdingsLots);
  const rebalanceMode = useWealthStore((s) => s.rebalanceMode);
  const rebalanceCashInflow = useWealthStore((s) => s.rebalanceCashInflow);
  const driftThreshold = useWealthStore((s) => s.driftThreshold);
  const marginalTaxRate = useWealthStore((s) => s.marginalTaxRate);
  const rebalancePlan = useWealthStore((s) => s.rebalancePlan);
  const harvestedTaxTotal = useWealthStore((s) => s.harvestedTaxTotal);
  const lastRebalancedAt = useWealthStore((s) => s.lastRebalancedAt);
  const ledgerTransactions = useWealthStore((s) => s.ledgerTransactions);

  const setRebalanceMode = useWealthStore((s) => s.setRebalanceMode);
  const setRebalanceCashInflow = useWealthStore((s) => s.setRebalanceCashInflow);
  const setDriftThreshold = useWealthStore((s) => s.setDriftThreshold);
  const setMarginalTaxRate = useWealthStore((s) => s.setMarginalTaxRate);
  const executeRebalance = useWealthStore((s) => s.executeRebalance);
  const executeTlhHarvest = useWealthStore((s) => s.executeTlhHarvest);
  const submitUnifiedProposalFlow = useWealthStore((s) => s.submitUnifiedProposalFlow);
  const activeAccountId = useWealthStore((s) => s.activeAccountId);
  const sessionToken = useWealthStore((s) => s.sessionToken);
  const currentWeights = useWealthStore((s) => s.currentWeights);
  const targetWeights = useWealthStore((s) => s.targetWeights);
  const setActivePage = useWealthStore((s) => s.setActivePage);

  const [allocPreviewMsg, setAllocPreviewMsg] = useState<string | null>(null);
  const [allocPreviewBusy, setAllocPreviewBusy] = useState(false);

  const handleRunAllocPreview = async () => {
    if (!activeAccountId || !sessionToken) {
      toast.info('当前未连接后端账本，仅展示本地再平衡测算');
      return;
    }
    setAllocPreviewBusy(true);
    try {
      const holdingsFen: Record<string, number> = {};
      for (const [aid, w] of Object.entries(currentWeights)) {
        holdingsFen[aid] = Math.round(totalCapital * 100 * Number(w));
      }
      const res = await previewScopeAllocations(
        activeAccountId,
        {
          holdings_fen: holdingsFen,
          target_weights: targetWeights,
          inflow_fen: Math.max(0, Math.round(rebalanceCashInflow * 100)),
          include_multi_strategy: true,
        },
        { token: sessionToken }
      );
      if (!res.ok) {
        toast.error('穿透与仅用入金再平衡预览失败', { description: res.error.messageCn });
        return;
      }
      setAllocPreviewMsg(
        `已返回后端只读预览（mutated=${String(res.data.mutated)} · 请求号 ${res.requestId}）`
      );
      toast.success('已完成后端穿透与仅用入金再平衡预览（未改账）');
    } finally {
      setAllocPreviewBusy(false);
    }
  };

  const [isExecutingRebalance, setIsExecutingRebalance] = useState(false);
  const [harvestingLotId, setHarvestingLotId] = useState<string | null>(null);
  const [sortDriftByMagnitude, setSortDriftByMagnitude] = useState(true);
  const [includeUpfrontSubFee, setIncludeUpfrontSubFee] = useState(true);
  // U8: Explicit proposal option selection — starts null (NEVER auto-select option 1 or auto-accept!)
  const [selectedProposalOption, setSelectedProposalOption] = useState<
    'OPT_HOLD' | 'OPT_BUY_FIRST' | 'OPT_SELL_REDEEM' | null
  >(null);
  const [proposalSubmitting, setProposalSubmitting] = useState(false);
  const [proposalError, setProposalError] = useState<string | null>(null);
  const accountScope = useWealthStore(s => s.accountScope);
  React.useEffect(() => {
    setSelectedProposalOption(null);
    setProposalError(null);
  }, [activePersonaId, accountScope]);

  const tokens = useMemo(() => getChartTheme(theme), [theme]);
  const persona = PERSONA_MAP[activePersonaId];

  const convertMoney = useCallback(
    (cny: number) => (currency === 'USD' ? cny / USD_CNY_RATE : cny),
    [currency]
  );

  const moneyStr = useCallback(
    (cny: number, opts?: { compact?: boolean; decimals?: number; showSign?: boolean }) =>
      formatCurrency(convertMoney(cny), {
        currency,
        compact: opts?.compact ?? false,
        decimals: opts?.decimals ?? 0,
        showSign: opts?.showSign ?? false,
      }),
    [convertMoney, currency]
  );

  const currencyPrefix = currency === 'USD' ? '$' : '¥';
  const totalDriftPct = rebalancePlan.totalDrift * 100;
  const maxAbsDriftPct = rebalancePlan.maxAbsDrift * 100;
  // Use portfolio total drift for 3-tier status (or maxAbsDrift if higher), aligning cleanly with <2% / 2-5% / >5%
  const headlineDriftPct = Math.max(totalDriftPct, maxAbsDriftPct);
  const driftTier = getDriftTierInfo(headlineDriftPct);

  // Estimate post-execution total drift
  const projectedPostDriftPct = useMemo(() => {
    let absSum = 0;
    for (const d of rebalancePlan.drifts) {
      const postW = rebalancePlan.postRebalanceWeights[d.assetId] ?? d.currentWeight;
      absSum += Math.abs(postW - d.targetWeight);
    }
    return 0.5 * absSum * 100;
  }, [rebalancePlan]);

  // Sorted drift rows for horizontal diverging chart
  const orderedDrifts = useMemo(() => {
    const list = [...rebalancePlan.drifts];
    if (sortDriftByMagnitude) {
      list.sort((a, b) => b.absoluteDrift - a.absoluteDrift);
    }
    return list;
  }, [rebalancePlan.drifts, sortDriftByMagnitude]);

  // Drift Divergence Horizontal Bar Chart (ECharts)
  const driftChartOption = useMemo<EChartsOption>(() => {
    const isDark = theme === 'dark';
    const thresholdPct = Number((driftThreshold * 100).toFixed(1));
    const maxAbsVal = Math.max(
      thresholdPct + 1.2,
      ...orderedDrifts.map((d) => Math.abs(d.absoluteDrift * 100) + 0.8),
      4.5
    );
    const axisBound = Number(Math.ceil(maxAbsVal * 2) / 2);

    const yCategories = orderedDrifts.map((d) => {
      const a = ASSET_MAP[d.assetId];
      return `${a.ticker} · ${a.shortNameCn}`;
    });

    const barData = orderedDrifts.map((d) => {
      const val = Number((d.absoluteDrift * 100).toFixed(2));
      const isOver = val > 0.01;
      const isUnder = val < -0.01;
      const breached = Math.abs(val) >= thresholdPct;

      let barColor: string = tokens.textTertiary;
      if (isOver) {
        barColor = breached ? tokens.crimson : tokens.goldPrimary;
      } else if (isUnder) {
        barColor = breached ? tokens.sapphire : tokens.emerald;
      }

      return {
        value: val,
        driftItem: d,
        itemStyle: {
          color: barColor,
          borderRadius: val >= 0 ? [0, 5, 5, 0] : [5, 0, 0, 5],
          shadowBlur: breached ? 10 : 0,
          shadowColor: breached ? `${barColor}55` : 'transparent',
        },
        label: {
          show: true,
          position: val >= 0 ? ('right' as const) : ('left' as const),
          distance: 6,
          formatter: `${val > 0 ? '+' : ''}${val.toFixed(1)}%`,
          fontFamily: tokens.fontMono,
          fontSize: 11,
          fontWeight: breached ? 700 : 500,
          color: breached ? barColor : tokens.textSecondary,
        },
      };
    });

    return {
      animationDurationUpdate: 520,
      animationEasingUpdate: 'cubicOut',
      grid: {
        left: 104,
        right: 46,
        top: 26,
        bottom: 34,
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: {
          type: 'shadow',
          shadowStyle: {
            color: isDark ? 'rgba(141, 153, 255, 0.05)' : 'rgba(72, 70, 248, 0.05)',
          },
        },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const idx = first?.dataIndex ?? 0;
          const item = orderedDrifts[idx];
          if (!item) return '';
          const asset = ASSET_MAP[item.assetId];
          const driftPct = item.absoluteDrift * 100;
          const diffCny = item.targetValueCny - item.currentValueCny;
          const actionText =
            Math.abs(driftPct) < 0.15
              ? '权重精准对齐'
              : driftPct > 0
                ? `超配建议减仓 ${moneyStr(Math.abs(diffCny))}`
                : `低配建议补仓 ${moneyStr(Math.abs(diffCny))}`;

          return renderLuxuryTooltipHtml({
            theme,
            title: `${asset.ticker} · ${asset.nameCn}`,
            subtitle: asset.assetClassCn,
            badge:
              Math.abs(driftPct) >= thresholdPct
                ? '超阈值警戒'
                : Math.abs(driftPct) < 0.2
                  ? '已对齐'
                  : '健康区间',
            rows: [
              {
                label: '当前实际权重',
                value: `${(item.currentWeight * 100).toFixed(2)}%`,
                bold: true,
              },
              {
                label: '目标策略权重',
                value: `${(item.targetWeight * 100).toFixed(2)}%`,
                highlight: 'gold',
              },
              {
                label: '绝对偏离 Δw',
                value: `${driftPct > 0 ? '+' : ''}${driftPct.toFixed(2)}%`,
                highlight:
                  Math.abs(driftPct) < 0.15
                    ? 'emerald'
                    : driftPct > 0
                      ? 'crimson'
                      : 'sapphire',
                bold: true,
              },
              {
                label: '当前持仓市值',
                value: moneyStr(item.currentValueCny),
              },
            ],
            footer: actionText,
          });
        },
      },
      xAxis: {
        type: 'value',
        min: -axisBound,
        max: axisBound,
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontMono,
          fontSize: 11,
          formatter: (val: number) => `${val > 0 ? '+' : ''}${val}%`,
        },
        splitLine: { lineStyle: { color: tokens.gridLine, type: 'dashed' } },
      },
      yAxis: {
        type: 'category',
        inverse: true,
        data: yCategories,
        axisLine: {
          show: true,
          lineStyle: { color: tokens.borderDefault },
        },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textPrimary,
          fontFamily: tokens.fontMono,
          fontSize: 10.5,
        },
      },
      series: [
        {
          name: '持仓偏离度',
          type: 'bar',
          barMaxWidth: 16,
          data: barData,
          markLine: {
            symbol: ['none', 'none'],
            silent: true,
            lineStyle: {
              color: tokens.amber,
              type: 'dashed',
              width: 1.4,
            },
            label: {
              fontFamily: tokens.fontMono,
              fontSize: 10,
              color: tokens.amber,
              backgroundColor: isDark ? 'rgba(13, 17, 26, 0.85)' : 'rgba(255, 255, 255, 0.9)',
              padding: [2, 5],
              borderRadius: 4,
            },
            data: [
              {
                xAxis: -thresholdPct,
                label: { formatter: `−${thresholdPct}% 阈值` },
              },
              {
                xAxis: thresholdPct,
                label: { formatter: `+${thresholdPct}% 阈值` },
              },
            ],
          },
        },
      ],
    };
  }, [theme, tokens, orderedDrifts, driftThreshold, moneyStr]);

  // 10-Year Compounding Fee Drag Comparison Data & ECharts Option
  const feeComparisonSeries = useMemo(() => {
    const grossReturn = rebalancePlan.postMetrics.grossExpectedReturn;
    const aureliaTer = rebalancePlan.postMetrics.weightedTer;
    const netAurelia = Math.max(0.01, grossReturn - aureliaTer);
    const netTrad = Math.max(0.005, grossReturn - TRADITIONAL_ACTIVE_TER);
    const tradInitialPrincipal = includeUpfrontSubFee
      ? totalCapital * (1 - TRADITIONAL_SUBSCRIPTION_FEE)
      : totalCapital;

    const years: string[] = [];
    const aureliaVals: number[] = [];
    const tradVals: number[] = [];
    const savedVals: number[] = [];

    for (let yr = 0; yr <= 10; yr++) {
      years.push(yr === 0 ? '期初' : `第${yr}年`);
      const aVal = Math.round(totalCapital * Math.pow(1 + netAurelia, yr));
      const tVal = Math.round(tradInitialPrincipal * Math.pow(1 + netTrad, yr));
      aureliaVals.push(aVal);
      tradVals.push(tVal);
      savedVals.push(Math.max(0, aVal - tVal));
    }

    return {
      years,
      aureliaVals,
      tradVals,
      savedVals,
      terminalAurelia: aureliaVals[10],
      terminalTrad: tradVals[10],
      terminalSavingsWithSub: savedVals[10],
      aureliaTer,
    };
  }, [
    totalCapital,
    rebalancePlan.postMetrics.grossExpectedReturn,
    rebalancePlan.postMetrics.weightedTer,
    includeUpfrontSubFee,
  ]);

  const feeDragChartOption = useMemo<EChartsOption>(() => {
    const isDark = theme === 'dark';
    const scale = currency === 'USD' ? 1 / USD_CNY_RATE : 1;
    const aureliaScaled = feeComparisonSeries.aureliaVals.map((v) => Math.round(v * scale));
    const tradScaled = feeComparisonSeries.tradVals.map((v) => Math.round(v * scale));
    const rawMin = Math.min(...tradScaled, ...aureliaScaled);
    const rawMax = Math.max(...tradScaled, ...aureliaScaled);
    const approxStep = Math.max(1, (rawMax - rawMin) / 4.5);
    const mag = Math.pow(10, Math.floor(Math.log10(approxStep)));
    const norm = approxStep / mag;
    const niceFactor = norm <= 1.2 ? 1 : norm <= 2.5 ? 2 : norm <= 5 ? 5 : 10;
    const yStep = niceFactor * mag;
    const minY = Math.max(0, Math.floor((rawMin * 0.96) / yStep) * yStep);
    const maxY = Math.ceil((rawMax * 1.03) / yStep) * yStep;

    return {
      grid: {
        left: 68,
        right: 24,
        top: 40,
        bottom: 34,
      },
      legend: {
        top: 0,
        right: 8,
        itemWidth: 12,
        itemHeight: 8,
        textStyle: {
          color: tokens.textSecondary,
          fontSize: 11,
          fontFamily: tokens.fontSans,
        },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: {
          type: 'line',
          lineStyle: { color: tokens.crosshair, type: 'dashed' },
        },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const idx = first?.dataIndex ?? 0;
          const aVal = feeComparisonSeries.aureliaVals[idx];
          const tVal = feeComparisonSeries.tradVals[idx];
          const diff = feeComparisonSeries.savedVals[idx];
          return renderLuxuryTooltipHtml({
            theme,
            title: `${feeComparisonSeries.years[idx]} · 复利净值对比`,
            subtitle: includeUpfrontSubFee
              ? `对比 1.50% 管理费 + 1.2% 首年申购费`
              : `纯管理费率复利对比（${(feeComparisonSeries.aureliaTer * 100).toFixed(2)}% vs 1.50%）`,
            badge: `累计省 ${moneyStr(diff, { compact: true })}`,
            rows: [
              {
                label: `曜金机构 ETF (${(feeComparisonSeries.aureliaTer * 100).toFixed(2)}%)`,
                value: moneyStr(aVal),
                color: tokens.goldPrimary,
                highlight: 'gold',
                bold: true,
              },
              {
                label: '传统主动基金 (1.50%)',
                value: moneyStr(tVal),
                color: tokens.crimson,
                highlight: 'muted',
              },
              {
                label: '费率复利净增厚',
                value: `+${moneyStr(diff)}`,
                highlight: 'emerald',
                bold: true,
              },
            ],
          });
        },
      },
      xAxis: {
        type: 'category',
        boundaryGap: false,
        data: feeComparisonSeries.years,
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textSecondary,
          fontFamily: tokens.fontSans,
          fontSize: 11,
        },
      },
      yAxis: {
        type: 'value',
        min: minY,
        max: maxY,
        interval: yStep,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontMono,
          fontSize: 11,
          formatter: (val: number) =>
            formatCurrency(val, { currency, compact: true, decimals: 0 }),
        },
        splitLine: { lineStyle: { color: tokens.gridLine } },
      },
      series: [
        {
          name: `曜金机构 ETF 组合 (${(feeComparisonSeries.aureliaTer * 100).toFixed(2)}% TER)`,
          type: 'line',
          smooth: 0.3,
          symbol: 'circle',
          symbolSize: 6,
          data: aureliaScaled,
          lineStyle: {
            width: 2.6,
            color: tokens.goldPrimary,
          },
          itemStyle: {
            color: tokens.goldBright,
            borderColor: tokens.bgSurface2,
            borderWidth: 1.5,
          },
          areaStyle: {
            color: createVerticalGradient(
              isDark ? 'rgba(141, 153, 255, 0.28)' : 'rgba(72, 70, 248, 0.20)',
              'rgba(141, 153, 255, 0.02)'
            ),
          },
          z: 3,
        },
        {
          name: includeUpfrontSubFee
            ? '传统主动基金 (1.50% TER + 1.2% 申购费)'
            : '传统主动基金 (1.50% TER)',
          type: 'line',
          smooth: 0.3,
          symbol: 'circle',
          symbolSize: 5,
          data: tradScaled,
          lineStyle: {
            width: 2,
            type: 'dashed',
            color: tokens.crimson,
          },
          itemStyle: {
            color: tokens.crimson,
          },
          areaStyle: {
            color: createVerticalGradient(
              isDark ? 'rgba(244, 63, 94, 0.14)' : 'rgba(225, 29, 72, 0.09)',
              'rgba(244, 63, 94, 0.0)'
            ),
          },
          z: 2,
        },
      ],
    };
  }, [theme, tokens, currency, feeComparisonSeries, includeUpfrontSubFee, moneyStr]);

  // Harvested wash-sale locked lots (retained visibly after TLH execution)
  const lockedTlhLots = useMemo(
    () => holdingsLots.filter((lot) => Boolean(lot.harvested || lot.washSaleLockedUntil)),
    [holdingsLots]
  );

  const activeTlhOpps = useMemo(
    () => rebalancePlan.tlhOpportunities.filter((opp) => !opp.isLocked),
    [rebalancePlan.tlhOpportunities]
  );

  // Recent execution feed from live ledger
  const recentExecutions = useMemo(
    () =>
      ledgerTransactions
        .filter((tx) => tx.type !== 'INITIAL_ALLOCATION')
        .slice(0, 5),
    [ledgerTransactions]
  );

  const handleExecuteRebalance = useCallback(() => {
    if (rebalancePlan.orders.length === 0 || isExecutingRebalance) return;
    setIsExecutingRebalance(true);

    window.setTimeout(() => {
      const result = executeRebalance(rebalanceMode, rebalanceCashInflow);
      setIsExecutingRebalance(false);
      if (result.executedOrders > 0) {
        const rejectNote =
          result.rejectedOrders > 0
            ? `（另有 ${result.rejectedOrders} 笔低于 ¥1,000 最小交易单位已拒绝，未强制对齐持仓）`
            : '';
        toast.success(
          rebalanceMode === 'cash-inflow'
            ? `模拟调仓回执 · ${result.executedOrders} 笔买入已入账${rejectNote}`
            : `模拟调仓回执 · ${result.executedOrders} 笔指令已入账${rejectNote}`,
          {
            description: `组合总漂移更新为 ${(result.newTotalDrift * 100).toFixed(2)}%，完整模拟审计流水已写入账本（非实盘交易）。`,
            action: {
              label: '查看资产与基金流水',
              onClick: () => setActivePage('assets'),
            },
          }
        );
      } else if (result.rejectedOrders > 0) {
        toast.warning(`全部 ${result.rejectedOrders} 笔调仓金额低于 ¥1,000 最小交易单位，已拒绝执行`, {
          description: '持仓保持原样（mutated=false），未强制对齐至目标权重。',
        });
      }
    }, 320);
  }, [
    rebalancePlan.orders.length,
    isExecutingRebalance,
    executeRebalance,
    rebalanceMode,
    rebalanceCashInflow,
    setActivePage,
  ]);

  const handleHarvestSingle = useCallback(
    (lotId: string, ticker: string, subTicker: string) => {
      setHarvestingLotId(lotId);
      window.setTimeout(() => {
        const res = executeTlhHarvest(lotId);
        setHarvestingLotId(null);
        if (res.harvestedCount > 0) {
          toast.success(`税务亏损收割完成：${ticker} → ${subTicker}`, {
            description: `锁定预估节税 Alpha ${moneyStr(res.taxSavedCny)}，已自动启用 30 天 IRS 防洗售合规锁定期并写入账本。`,
          });
        }
      }, 240);
    },
    [executeTlhHarvest, moneyStr]
  );

  const handleHarvestAll = useCallback(() => {
    if (activeTlhOpps.length === 0) return;
    setHarvestingLotId('ALL');
    window.setTimeout(() => {
      const res = executeTlhHarvest();
      setHarvestingLotId(null);
      if (res.harvestedCount > 0) {
        toast.success(`批量 TLH 税务亏损收割完成（共 ${res.harvestedCount} 笔）`, {
          description: `本轮共锁定预估节税 ${moneyStr(res.taxSavedCny)}，全部替代 ETF 已同步建立 30 天防洗售锁定期。`,
        });
      }
    }, 280);
  }, [activeTlhOpps.length, executeTlhHarvest, moneyStr]);

  return (
    <div className="space-y-6 pb-8">
      {/* Editorial Header */}
      <SectionHeader
        editorial
        title="组合调整"
        subtitle={`${persona.nameCn} · 对照当前持仓与目标比例，核对模拟调仓成本。`}
        badge={
          <StatusBadge
            tone={driftTier.tone}
            size="sm"
            dot
            pulse={driftTier.tone === 'crimson'}
          >
            {driftTier.tierRangeCn}
          </StatusBadge>
        }
        action={
          <>
            <div className="inline-flex items-center gap-1 p-1 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] text-[11px]">
              <span className="px-2 text-[var(--text-tertiary)] hidden sm:inline">警戒阈值</span>
              {[0.02, 0.03, 0.05].map((th) => {
                const active = Math.abs(driftThreshold - th) < 0.002;
                return (
                  <button
                    key={th}
                    type="button"
                    onClick={() => setDriftThreshold(th)}
                    className={cn(
                      'px-2 py-1 rounded-lg num-tabular font-medium transition-colors',
                      active
                        ? 'bg-[var(--bg-surface-2)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                        : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                    )}
                  >
                    ±{(th * 100).toFixed(0)}%
                  </button>
                );
              })}
            </div>
            <GoldButton
              variant="secondary"
              size="sm"
              leftIcon={<FileSpreadsheet className="h-3.5 w-3.5" />}
              onClick={() => setActivePage('assets')}
            >
              资产与流水
            </GoldButton>
          </>
        }
      />

      <SectionIndex links={[
        { id: 'drift-view', label: '持仓偏离' }, { id: 'order-review', label: '调仓方案' },
        { id: 'tax-review', label: '税损分析' }, { id: 'annual-cost', label: '持有成本' },
      ]} />
      <div className="reading-metrics" id="drift-view">
        <KpiMetric
          eyebrow="PORTFOLIO DRIFT"
          label="组合总漂移度 / 最大偏离"
          value={Number(headlineDriftPct.toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={driftTier.tierRangeCn}
          deltaLabel={`单标的最大 ${maxAbsDriftPct.toFixed(1)}%`}
          deltaTone={driftTier.deltaTone}
          tooltip={{ term: 'drift' }}
          icon={<Scale className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="REBALANCE TURNOVER"
          label="预估调仓总换手额"
          value={Math.round(convertMoney(rebalancePlan.totalTurnoverCny))}
          prefix={currencyPrefix}
          format={{ maximumFractionDigits: 0 }}
          delta={`${rebalancePlan.orders.length} 笔指令`}
          deltaLabel={`预估佣金 ${moneyStr(rebalancePlan.totalEstimatedFeeCny, { decimals: 2 })}`}
          deltaTone="gold"
          icon={<RefreshCw className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="TAX-LOSS HARVEST ALPHA"
          label="可用税务亏损收割节税"
          value={Math.round(convertMoney(rebalancePlan.totalEstimatedTaxAlphaCny))}
          prefix={currencyPrefix}
          format={{ maximumFractionDigits: 0 }}
          delta={
            harvestedTaxTotal > 0
              ? `已收割 ${moneyStr(harvestedTaxTotal)}`
              : `${activeTlhOpps.length} 个浮亏批次`
          }
          deltaLabel={
            harvestedTaxTotal > 0 ? undefined : `按 ${(marginalTaxRate * 100).toFixed(0)}% 税率`
          }
          deltaTone={
            rebalancePlan.totalEstimatedTaxAlphaCny > 0 || harvestedTaxTotal > 0
              ? 'positive'
              : 'neutral'
          }
          tooltip={{ term: 'tlh' }}
          icon={<Scissors className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="10-YEAR FEE ALPHA"
          label="10 年费率复利节省"
          value={Math.round(convertMoney(rebalancePlan.tenYearFeeSavingsCny))}
          prefix={currencyPrefix}
          format={{ maximumFractionDigits: 0 }}
          delta={`TER ${(rebalancePlan.postMetrics.weightedTer * 100).toFixed(2)}%`}
          deltaLabel="vs 传统主动 1.50%"
          deltaTone="positive"
          tooltip={{ term: 'ter' }}
          icon={<PiggyBank className="h-4 w-4" />}
        />
      </div>

      {/* 3-Tier Drift Threshold Visual Gauge + Drift Divergence Chart */}
      <GlassCard variant="default" padding="none" className="drift-visual">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base sm:text-lg font-semibold text-[var(--text-primary)]">
                持仓偏离
              </h3>
              <StatusBadge tone={driftTier.tone} size="xs" className="num-tabular">
                超阈值标的 {rebalancePlan.breachedCount} 项
              </StatusBadge>
            </div>
            <p className="text-xs text-[var(--text-secondary)] mt-0.5">
              右侧为超出目标的部分，左侧为低于目标的部分。
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {/* 3-Tier Health Legend Pill */}
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] text-[10px]">
              <span
                className={cn(
                  'inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md font-medium',
                  driftTier.tone === 'emerald'
                    ? 'bg-[var(--alpha-emerald-soft)] text-[var(--alpha-emerald)]'
                    : 'text-[var(--text-tertiary)]'
                )}
              >
                <span className="h-1.5 w-1.5 rounded-full bg-[var(--alpha-emerald)]" />
                健康 &lt;2%
              </span>
              <span
                className={cn(
                  'inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md font-medium',
                  driftTier.tone === 'amber'
                    ? 'bg-[var(--drift-amber-soft)] text-[var(--drift-amber)]'
                    : 'text-[var(--text-tertiary)]'
                )}
              >
                <span className="h-1.5 w-1.5 rounded-full bg-[var(--drift-amber)]" />
                关注 2–5%
              </span>
              <span
                className={cn(
                  'inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md font-medium',
                  driftTier.tone === 'crimson'
                    ? 'bg-[var(--risk-crimson-soft)] text-[var(--risk-crimson)]'
                    : 'text-[var(--text-tertiary)]'
                )}
              >
                <span className="h-1.5 w-1.5 rounded-full bg-[var(--risk-crimson)]" />
                建议调仓 &gt;5%
              </span>
            </div>

            <button
              type="button"
              onClick={() => setSortDriftByMagnitude((v) => !v)}
              className="px-2.5 py-1.5 rounded-lg text-[11px] font-medium bg-[var(--bg-surface-2)] border border-[var(--border-default)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-gold)] transition-colors"
            >
              {sortDriftByMagnitude ? '当前：按偏离排序' : '当前：按资产顺序'}
            </button>
          </div>
        </div>

        <EChartContainer
          option={driftChartOption}
          theme={theme}
          height={350}
          ariaLabel="持仓偏离度双向水平柱状图"
        />

        {/* Fiduciary 3-Tier Drift Threshold Scale */}
        <div className="pt-2 border-t border-[var(--border-subtle)] space-y-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-[var(--text-tertiary)]">组合漂移健康标尺（当前 D = {totalDriftPct.toFixed(2)}%）</span>
            <span className="num-tabular text-[var(--text-secondary)]">
              0% · 2% 健康界 · 5% 调仓线 · 10%+
            </span>
          </div>
          <div className="relative h-2 w-full rounded-full overflow-hidden bg-[var(--bg-inset)] flex">
            <div className="h-full w-[20%] bg-[var(--alpha-emerald)]/70" />
            <div className="h-full w-[30%] bg-[var(--drift-amber)]/70" />
            <div className="h-full w-[50%] bg-[var(--risk-crimson)]/70" />
            <div
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 h-3.5 w-3.5 rounded-full bg-[var(--gold-bright)] border-2 border-[var(--bg-surface-2)] shadow-[0_0_10px_var(--gold-glow)] transition-all duration-500"
              style={{ left: `${Math.min(98, Math.max(2, (headlineDriftPct / 10) * 100))}%` }}
            />
          </div>
        </div>
      </GlassCard>

      {/* Smart Rebalancing Order Engine + Trade Blotter */}
      <GlassCard id="order-review" variant="gold-accent" padding="none" className="space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base sm:text-lg font-semibold text-[var(--text-primary)]">
                调仓方案预览
              </h3>
              <StatusBadge tone="neutral" size="xs">
                Paper Advisory Execution
              </StatusBadge>
            </div>
            <p className="text-xs text-[var(--text-secondary)] mt-0.5">
              比较完整调仓与仅用新增现金调整的差异。
            </p>
          </div>

          {/* Dual Mode Switcher: Full Rebalance vs Cash-Inflow Only */}
          <div
            role="tablist"
            aria-label="再平衡执行模式切换"
            className="grid grid-cols-2 sm:inline-flex items-center gap-1 p-1 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] shrink-0"
          >
            {(
              [
                {
                  id: 'full' as RebalanceMode,
                  label: '全量精准再平衡',
                  sub: 'Full Rebalance',
                },
                {
                  id: 'cash-inflow' as RebalanceMode,
                  label: '增量资金无税再平衡',
                  sub: 'Cash-Inflow Only',
                },
              ] as const
            ).map((modeOpt) => {
              const active = rebalanceMode === modeOpt.id;
              return (
                <button
                  key={modeOpt.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setRebalanceMode(modeOpt.id)}
                  className={cn(
                    'relative px-3.5 py-2 rounded-lg text-xs font-medium transition-colors min-h-[40px]',
                    active
                      ? 'text-[var(--text-primary)]'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  )}
                >
                  {active && (
                    <motion.span
                      layoutId="rebalance-mode-pill"
                      transition={SPRING_TACTILE}
                      className="absolute inset-0 rounded-lg bg-[var(--bg-surface-2)] border border-[var(--border-gold)] shadow-[0_4px_14px_-6px_var(--gold-glow)]"
                    />
                  )}
                  <span className="relative z-10">{modeOpt.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Interactive Cash Injection Slider when Cash-Inflow Mode is selected */}
        <AnimatePresence initial={false}>
          {rebalanceMode === 'cash-inflow' && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{
                opacity: 1,
                height: 'auto',
                transition: { duration: 0.24, ease: LUXURY_EASE },
              }}
              exit={{
                opacity: 0,
                height: 0,
                transition: { duration: 0.18, ease: LUXURY_EASE },
              }}
              className="overflow-hidden"
            >
              <div className="rounded-2xl p-4 sm:p-5 bg-[var(--bg-surface-2)]/85 border border-[var(--border-gold)] space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Wallet className="h-4 w-4 text-[var(--alpha-emerald)]" />
                    <span className="text-xs sm:text-sm font-semibold text-[var(--text-primary)]">
                      增量资金无摩擦注资额度（零卖出 · 零资本利得税）
                    </span>
                  </div>
                  <StatusBadge tone="emerald" size="xs" className="num-tabular">
                    注资后总资产 {moneyStr(totalCapital + rebalanceCashInflow)}
                  </StatusBadge>
                </div>

                <LuxurySlider
                  label="本次追加投资金额 (CNY 基准)"
                  value={Math.min(500000, Math.max(10000, rebalanceCashInflow))}
                  min={10000}
                  max={500000}
                  step={5000}
                  onChange={(v) => setRebalanceCashInflow(v)}
                  valueFormatter={(v) => moneyStr(v)}
                  marks={[
                    { value: 10000, label: '¥1万' },
                    { value: 50000, label: '¥5万' },
                    { value: 150000, label: '¥15万' },
                    { value: 300000, label: '¥30万' },
                    { value: 500000, label: '¥50万' },
                  ]}
                />
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Pre vs Post Execution Impact Summary Bar */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 rounded-2xl bg-[var(--bg-inset)]/75 border border-[var(--border-subtle)] p-3.5 text-xs">
          <div className="space-y-1">
            <div className="text-[11px] text-[var(--text-tertiary)]">漂移收敛预期</div>
            <div className="num-tabular font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
              <span>{totalDriftPct.toFixed(2)}%</span>
              <ArrowRight className="h-3 w-3 text-[var(--gold-primary)]" />
              <span className="text-[var(--alpha-emerald)]">
                {projectedPostDriftPct.toFixed(2)}%
              </span>
            </div>
          </div>

          <div className="space-y-1">
            <div className="text-[11px] text-[var(--text-tertiary)]">组合夏普比率</div>
            <div className="num-tabular font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
              <span>{formatNumber(rebalancePlan.preMetrics.sharpe, 3)}</span>
              <ArrowRight className="h-3 w-3 text-[var(--gold-primary)]" />
              <span
                className={
                  rebalancePlan.sharpeImprovement >= 0
                    ? 'text-[var(--alpha-emerald)]'
                    : 'text-[var(--gold-primary)]'
                }
              >
                {formatNumber(rebalancePlan.postMetrics.sharpe, 3)}
              </span>
            </div>
          </div>

          <div className="space-y-1">
            <div className="text-[11px] text-[var(--text-tertiary)]">预估执行滑点/费用</div>
            <div className="num-tabular font-semibold text-[var(--text-primary)]">
              {moneyStr(rebalancePlan.totalEstimatedFeeCny, { decimals: 2 })}
              <span className="ml-1.5 text-[10px] font-normal text-[var(--text-tertiary)]">
                ({(TRANSACTION_FEE_RATE * 10000).toFixed(1)} bps)
              </span>
            </div>
          </div>

          <div className="space-y-1">
            <div className="text-[11px] text-[var(--text-tertiary)]">卖出税负触发</div>
            <div className="font-semibold">
              {rebalanceMode === 'cash-inflow' ? (
                <span className="text-[var(--alpha-emerald)]">零卖出 · 0 税负</span>
              ) : (
                <span className="text-[var(--text-secondary)]">
                  卖出 {rebalancePlan.orders.filter((o) => o.action === 'SELL').length} 笔 / 买入{' '}
                  {rebalancePlan.orders.filter((o) => o.action === 'BUY').length} 笔
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Institutional Trade Blotter Table */}
        {rebalancePlan.orders.length > 0 ? (
          <div className="overflow-x-auto -mx-1 px-1">
            <table className="w-full min-w-[680px] text-left border-collapse">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[11px] font-semibold uppercase tracking-wider text-[var(--text-tertiary)]">
                  <th className="py-2.5 pr-3">方向</th>
                  <th className="py-2.5 px-3">标的 ETF</th>
                  <th className="py-2.5 px-3 text-right">当前权重 → 目标权重</th>
                  <th className="py-2.5 px-3 text-right">估算股数/份</th>
                  <th className="py-2.5 px-3 text-right">交易金额 ({currency})</th>
                  <th className="py-2.5 pl-3 text-right">预估滑点/佣金</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)] text-xs">
                {rebalancePlan.orders.map((order) => {
                  const asset = ASSET_MAP[order.assetId];
                  const isSell = order.action === 'SELL';
                  const color = getAssetColor(order.assetId, theme);
                  return (
                    <tr
                      key={`${order.action}-${order.assetId}`}
                      className="hover:bg-[var(--bg-surface-3)]/55 transition-colors"
                    >
                      <td className="py-3 pr-3">
                        <StatusBadge
                          tone={isSell ? 'crimson' : 'emerald'}
                          size="xs"
                          icon={
                            isSell ? (
                              <ArrowDownRight className="h-3 w-3" />
                            ) : (
                              <ArrowUpRight className="h-3 w-3" />
                            )
                          }
                          className="num-tabular font-semibold"
                        >
                          {isSell ? 'SELL 卖出' : 'BUY 买入'}
                        </StatusBadge>
                      </td>
                      <td className="py-3 px-3">
                        <div className="flex items-center gap-2.5">
                          <span
                            className="h-2.5 w-2.5 rounded-full shrink-0"
                            style={{ background: color }}
                          />
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span className="num-tabular font-semibold text-[var(--text-primary)]">
                                {order.ticker}
                              </span>
                              <span className="text-[var(--text-secondary)] truncate">
                                {asset.shortNameCn}
                              </span>
                            </div>
                            <div className="text-[10px] text-[var(--text-tertiary)]">
                              {asset.assetClassCn} · 偏离 {order.driftBefore > 0 ? '+' : ''}
                              {(order.driftBefore * 100).toFixed(1)}%
                            </div>
                          </div>
                        </div>
                      </td>
                      <td className="py-3 px-3 text-right num-tabular">
                        <span className="text-[var(--text-secondary)]">
                          {(order.preWeight * 100).toFixed(1)}%
                        </span>
                        <span className="mx-1.5 text-[var(--text-tertiary)]">→</span>
                        <span className="font-semibold text-[var(--gold-primary)]">
                          {(order.postWeight * 100).toFixed(1)}%
                        </span>
                      </td>
                      <td className="py-3 px-3 text-right num-tabular text-[var(--text-secondary)]">
                        {formatNumber(order.estimatedShares, 2)} 份
                      </td>
                      <td className="py-3 px-3 text-right num-tabular font-semibold text-[var(--text-primary)]">
                        {moneyStr(order.amountCny)}
                      </td>
                      <td className="py-3 pl-3 text-right num-tabular text-[var(--text-tertiary)]">
                        {moneyStr(order.estimatedFeeCny, { decimals: 2 })}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="rounded-2xl bg-[var(--alpha-emerald-soft)] border border-[color:color-mix(in_srgb,var(--alpha-emerald)_28%,transparent)] p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="flex items-start gap-3">
              <div className="h-10 w-10 rounded-xl bg-[var(--bg-surface-2)] border border-[color:color-mix(in_srgb,var(--alpha-emerald)_35%,transparent)] flex items-center justify-center text-[var(--alpha-emerald)] shrink-0">
                <CheckCircle2 className="h-5 w-5" />
              </div>
              <div>
                <h4 className="text-sm font-semibold text-[var(--text-primary)]">
                  组合持仓已精准对齐目标策略（当前漂移 {totalDriftPct.toFixed(2)}%）
                </h4>
                <p className="text-xs text-[var(--text-secondary)] mt-1">
                  所有 10 大资产均位于健康偏差带内，无需产生额外换手费用。您可切换至「增量资金无税再平衡」模拟追加定投，或在组合实验室调整目标策略。
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <GoldButton
                variant="secondary"
                size="sm"
                onClick={() => setRebalanceMode('cash-inflow')}
              >
                模拟追加定投
              </GoldButton>
              <GoldButton
                variant="ghost"
                size="sm"
                onClick={() => setActivePage('portfolio-lab')}
              >
                前往组合实验室
              </GoldButton>
            </div>
          </div>
        )}

        {/* U8: Explicit Option Selection + Bidirectional BUY/SELL + Explicit Confirmation Gate */}
        <div className="rounded-2xl border border-[var(--border-gold)] bg-[var(--bg-inset)]/70 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="micro-label text-[var(--gold-primary)]">
                EXPLICIT PROPOSAL CHOICE &amp; BIDIRECTIONAL BUY/SELL · 预览 / 选案 / 复核 / 明示确认
              </div>
              <div className="text-xs font-semibold text-[var(--text-primary)] mt-0.5">
                请显式选择方案（不自动选中、不自动同意；支持保持现状、首次模拟买入 BUY 与卖出提款 SELL）
              </div>
            </div>
            <StatusBadge tone="sapphire" size="xs">
              预览不改账 (mutated=false)
            </StatusBadge>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            {[
              {
                id: 'OPT_HOLD' as const,
                title: '保持现状 (HOLD)',
                desc: '不发起买卖，保留现有持仓与现金结构',
              },
              {
                id: 'OPT_BUY_FIRST' as const,
                title: '首次 / 追加模拟买入 (BUY)',
                desc: '用可用现金或增量入金执行首次模拟建仓/定投买入',
              },
              {
                id: 'OPT_SELL_REDEEM' as const,
                title: '按需卖出 / 提款筹资 (SELL)',
                desc: '按费用与到账日优先顺序卖出筹资，保留最小单位拦截',
              },
            ].map((opt) => {
              const active = selectedProposalOption === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  data-testid={`proposal-opt-${opt.id}`}
                  aria-pressed={active}
                  disabled={proposalSubmitting}
                  onClick={() => {
                    setProposalError(null);
                    setSelectedProposalOption(opt.id);
                    if (opt.id === 'OPT_BUY_FIRST') setRebalanceMode('cash-inflow');
                    if (opt.id === 'OPT_SELL_REDEEM') setRebalanceMode('full');
                  }}
                  className={cn(
                    'rounded-xl border p-2.5 text-left transition-colors space-y-1',
                    active
                      ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)]'
                      : 'bg-[var(--bg-surface-2)]/85 border-[var(--border-subtle)] hover:border-[var(--border-gold)]'
                  )}
                >
                  <div className="text-xs font-semibold text-[var(--text-primary)]">{opt.title}</div>
                  <div className="text-[11px] text-[var(--text-secondary)]">{opt.desc}</div>
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-1.5 pt-1">
            <GoldButton
              variant="secondary"
              size="xs"
              loading={allocPreviewBusy}
              onClick={() => void handleRunAllocPreview()}
            >
              穿透与仅用入金预览
            </GoldButton>
            {(
              [
                { decision: 'ACCEPT', label: '明示同意 (ACCEPT)', variant: 'primary' },
                { decision: 'PARTIAL', label: '部分执行 (PARTIAL)', variant: 'secondary' },
                { decision: 'DEFER', label: '推迟 (DEFER)', variant: 'ghost' },
                { decision: 'DECLINE', label: '拒绝 (DECLINE)', variant: 'ghost' },
                { decision: 'HUMAN', label: '转人工 (HUMAN)', variant: 'ghost' },
              ] as const
            ).map((btn) => (
              <GoldButton
                key={btn.decision}
                variant={btn.variant}
                size="xs"
                loading={proposalSubmitting}
                disabled={!selectedProposalOption}
                onClick={async () => {
                  if (!selectedProposalOption) return;
                  if (selectedProposalOption === 'OPT_HOLD') {
                    toast.info('已选择「保持现状 (HOLD)」：账户持仓与现金未发生任何变更');
                    return;
                  }
                  setProposalSubmitting(true);
                  setProposalError(null);
                  try {
                    const flow = await submitUnifiedProposalFlow({
                      optionId: selectedProposalOption,
                      decision: btn.decision,
                      reason: `组合调整页显式选择 ${selectedProposalOption} 并提交 ${btn.decision}`,
                    });
                    const current = useWealthStore.getState();
                    if (current.activePersonaId !== activePersonaId || current.accountScope !== accountScope) return;
                    if (!flow.ok) {
                      setProposalError(flow.messageCn);
                      toast.error('服务端复核/确认未通过', { description: flow.messageCn });
                    } else {
                      toast.success(`已记录明示决定 ${btn.decision}（非实盘交易）`, {
                        description: flow.messageCn,
                      });
                    }
                  } finally {
                    setProposalSubmitting(false);
                  }
                }}
              >
                {btn.label}
              </GoldButton>
            ))}
          </div>
          {proposalSubmitting && <p role="status" className="text-sm text-[var(--text-secondary)]">正在等待服务端复核…</p>}
          {proposalError && (
            <p role="alert" data-testid="proposal-error" className="text-sm text-[var(--risk-crimson)]">
              复核未通过，方案未确认。{proposalError}
            </p>
          )}
          {allocPreviewMsg && (
            <div className="text-[11px] num-tabular text-[var(--analytics-sapphire)]">
              {allocPreviewMsg}
            </div>
          )}
        </div>

        {/* Primary Execution Bar */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-2 border-t border-[var(--border-subtle)]">
          <div className="text-[11px] text-[var(--text-tertiary)] space-y-0.5">
            <div>
              {lastRebalancedAt
                ? `最近执行时间：${new Date(lastRebalancedAt).toLocaleString('zh-CN', { hour12: false })} · 状态：已写入沙盒审计账本`
                : '提示：点击右侧按钮将即时模拟撮合全部调仓指令，归零持仓漂移并追加至审计流水账本。'}
            </div>
          </div>

          <GoldButton
            variant="primary"
            size="lg"
            loading={isExecutingRebalance}
            disabled={rebalancePlan.orders.length === 0}
            leftIcon={<Zap className="h-4 w-4" />}
            onClick={handleExecuteRebalance}
          >
            模拟一键执行智能再平衡
          </GoldButton>
        </div>
      </GlassCard>

      {/* Tax-Loss Harvesting (TLH) Vault */}
      <GlassCard id="tax-review" variant="default" padding="none" className="space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2 mb-1.5">
              <ShieldCheck className="h-3.5 w-3.5 text-[var(--alpha-emerald)]" />
              <span className="micro-label text-[var(--alpha-emerald)]">
                TAX-LOSS HARVESTING VAULT · 30-DAY WASH-SALE GUARD
              </span>
              <MetricTooltip term="tlh" />
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h3 className="text-base sm:text-lg font-semibold text-[var(--text-primary)]">
                税务亏损收割金库 (TLH)
              </h3>
              <StatusBadge tone="emerald" size="xs" dot className="num-tabular">
                年度已锁定节税 {currencyPrefix}
                <NumberFlow
                  value={Math.round(convertMoney(harvestedTaxTotal))}
                  locales="en-US"
                  className="num-tabular"
                />
              </StatusBadge>
              {activeTlhOpps.length > 0 && (
                <StatusBadge tone="gold" size="xs" className="num-tabular">
                  待收割潜力 {moneyStr(rebalancePlan.totalEstimatedTaxAlphaCny)}
                </StatusBadge>
              )}
            </div>
            <p className="text-xs text-[var(--text-secondary)] mt-1">
              自动扫描浮亏持仓批次，卖出确认抵税亏损并毫秒级换入高相关性（r &gt; 0.96）不同指数/发行方替代 ETF，严格恪守 30 天防洗售合规护栏。
            </p>
          </div>

          <div className="flex flex-col sm:flex-row sm:items-center gap-3 shrink-0 lg:min-w-[340px]">
            <div className="flex-1 min-w-[180px]">
              <LuxurySlider
                label="边际资本利得税率"
                value={Math.round(marginalTaxRate * 100)}
                min={10}
                max={35}
                step={1}
                onChange={(v) => setMarginalTaxRate(v / 100)}
                valueFormatter={(v) => `${v}%`}
              />
            </div>
            {activeTlhOpps.length > 0 && (
              <GoldButton
                variant="primary"
                size="sm"
                loading={harvestingLotId === 'ALL'}
                leftIcon={<Scissors className="h-3.5 w-3.5" />}
                onClick={handleHarvestAll}
                className="shrink-0"
              >
                一键全部收割 ({activeTlhOpps.length})
              </GoldButton>
            )}
          </div>
        </div>

        {/* Active Eligible TLH Opportunity Cards */}
        {activeTlhOpps.length > 0 && (
          <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-3 gap-4">
            {activeTlhOpps.map((opp) => {
              const asset = ASSET_MAP[opp.assetId];
              const color = getAssetColor(opp.assetId, theme);
              return (
                <div
                  key={opp.lotId}
                  className="rounded-2xl p-4 bg-[var(--bg-surface-2)]/90 border border-[var(--border-default)] hover:border-[var(--border-gold)] transition-all flex flex-col justify-between gap-4"
                >
                  <div className="space-y-3">
                    {/* Top Row: Source Asset & Loss Pill */}
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span
                          className="h-3 w-3 rounded-full shrink-0"
                          style={{ background: color, boxShadow: `0 0 8px ${color}66` }}
                        />
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5">
                            <span className="num-tabular text-sm font-semibold text-[var(--text-primary)]">
                              {opp.ticker}
                            </span>
                            <span className="text-xs text-[var(--text-secondary)] truncate">
                              {asset.shortNameCn}
                            </span>
                          </div>
                          <div className="text-[11px] text-[var(--text-tertiary)] num-tabular">
                            成本 {moneyStr(opp.costBasisCny)} → 现值 {moneyStr(opp.currentValueCny)}
                          </div>
                        </div>
                      </div>
                      <StatusBadge tone="crimson" size="xs" className="num-tabular">
                        −{moneyStr(opp.unrealizedLossCny)} ({(opp.unrealizedLossPct * 100).toFixed(1)}%)
                      </StatusBadge>
                    </div>

                    {/* Wash-Sale Compliant Substitute Pairing Box */}
                    <div className="rounded-xl p-3 bg-[var(--bg-inset)] border border-[var(--border-subtle)] space-y-2">
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="text-[var(--text-tertiary)] font-medium">
                          30天防洗售替代配对
                        </span>
                        <StatusBadge tone="sapphire" size="xs" className="num-tabular">
                          相关性 r = {opp.substitute.correlation.toFixed(3)}
                        </StatusBadge>
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 text-xs font-semibold">
                          <span className="num-tabular text-[var(--risk-crimson)] line-through opacity-80">
                            {opp.ticker}
                          </span>
                          <ArrowRight className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                          <span className="num-tabular text-[var(--alpha-emerald)]">
                            {opp.substitute.ticker}
                          </span>
                        </div>
                        <span className="text-[11px] text-[var(--text-secondary)] truncate">
                          {opp.substitute.issuer}
                        </span>
                      </div>
                      <div className="text-[11px] text-[var(--text-tertiary)] truncate">
                        {opp.substitute.nameCn} · 保持同等市场贝塔敞口不踏空
                      </div>
                      {asset.tlhAlternatives.length > 1 && (
                        <div className="text-[10px] text-[var(--text-tertiary)] num-tabular">
                          更多防洗售备选：{asset.tlhAlternatives.join(' / ')}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Bottom Tax Shield & Action Button */}
                  <div className="flex items-center justify-between gap-2 pt-2 border-t border-[var(--border-subtle)]">
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-[var(--text-tertiary)]">
                        预估当年节税护盾
                      </div>
                      <div className="num-tabular text-base font-semibold text-[var(--alpha-emerald)]">
                        +{moneyStr(opp.estimatedTaxSavingsCny)}
                      </div>
                    </div>
                    <GoldButton
                      variant="secondary"
                      size="sm"
                      loading={harvestingLotId === opp.lotId}
                      leftIcon={<Scissors className="h-3.5 w-3.5 text-[var(--gold-primary)]" />}
                      onClick={() =>
                        handleHarvestSingle(opp.lotId, opp.ticker, opp.substitute.ticker)
                      }
                    >
                      执行税务亏损收割
                    </GoldButton>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {/* Harvested & 30-Day Wash-Sale Locked Tax Lots */}
        {lockedTlhLots.length > 0 && (
          <div className="space-y-2.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--alpha-emerald)]">
              <Lock className="h-3.5 w-3.5" />
              <span>已收割并进入 30 天防洗售锁定期（Wash-Sale Compliance Active）</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
              {lockedTlhLots.map((lot) => {
                const asset = ASSET_MAP[lot.assetId];
                const matchingTx = ledgerTransactions.find(
                  (tx) => tx.type === 'TLH_HARVEST' && tx.assetId === lot.assetId
                );
                return (
                  <div
                    key={lot.id}
                    className="rounded-xl p-3.5 bg-[var(--alpha-emerald-soft)] border border-[color:color-mix(in_srgb,var(--alpha-emerald)_30%,transparent)] flex items-center justify-between gap-3"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="num-tabular text-xs font-semibold text-[var(--text-primary)]">
                          {lot.substitutedWith ?? lot.ticker}
                        </span>
                        <span className="text-[11px] text-[var(--text-secondary)] truncate">
                          {asset.shortNameCn}替代敞口
                        </span>
                      </div>
                      <div className="text-[11px] text-[var(--text-tertiary)] mt-0.5 num-tabular">
                        防洗售锁定至 {lot.washSaleLockedUntil ?? '30天后'}
                      </div>
                    </div>
                    <div className="text-right shrink-0">
                      <StatusBadge tone="emerald" size="xs" icon={<Lock className="h-2.5 w-2.5" />}>
                        30天合规锁定
                      </StatusBadge>
                      {matchingTx?.taxSavedCny !== undefined && (
                        <div className="num-tabular text-xs font-semibold text-[var(--alpha-emerald)] mt-1">
                          已节税 +{moneyStr(matchingTx.taxSavedCny)}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {activeTlhOpps.length === 0 && lockedTlhLots.length === 0 && (
          <div className="rounded-xl p-4 bg-[var(--bg-inset)] border border-[var(--border-subtle)] text-xs text-[var(--text-secondary)] flex items-center gap-2.5">
            <Sparkles className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
            <span>当前所有持仓批次均处于盈利或微幅波动区间，暂无需触发税务亏损收割。系统将持续 7×24 监控浮亏窗口。</span>
          </div>
        )}
      </GlassCard>

      {/* 10-Year Compounding Fee Drag Visualizer */}
      <GlassCard id="annual-cost" variant="default" padding="none" className="space-y-4">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2 mb-1.5">
              <Coins className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
              <span className="micro-label text-[var(--gold-primary)]">
                COMPOUNDING FEE ALPHA · 10-YEAR HORIZON
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h3 className="text-base sm:text-lg font-semibold text-[var(--text-primary)]">
                10 年隐性费率复利侵蚀透视
              </h3>
              <StatusBadge tone="gold" size="xs" className="num-tabular">
                纯管理费节省 {moneyStr(rebalancePlan.tenYearFeeSavingsCny)}
              </StatusBadge>
            </div>
            <p className="text-xs text-[var(--text-secondary)] mt-1">
              对比曜金智投底层机构 ETF 组合（加权费率 {(feeComparisonSeries.aureliaTer * 100).toFixed(2)}%，0 申购费）与传统主动基金（1.50% TER + 1.2% 申购费）的 10 年复利终值差额。
            </p>
          </div>

          <div className="inline-flex items-center gap-1 p-1 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] self-start md:self-center shrink-0">
            <button
              type="button"
              onClick={() => setIncludeUpfrontSubFee(true)}
              className={cn(
                'px-2.5 py-1.5 rounded-lg text-[11px] font-medium transition-colors',
                includeUpfrontSubFee
                  ? 'bg-[var(--bg-surface-2)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              )}
            >
              含 1.2% 申购费全口径
            </button>
            <button
              type="button"
              onClick={() => setIncludeUpfrontSubFee(false)}
              className={cn(
                'px-2.5 py-1.5 rounded-lg text-[11px] font-medium transition-colors',
                !includeUpfrontSubFee
                  ? 'bg-[var(--bg-surface-2)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              )}
            >
              仅 1.50% TER 对比
            </button>
          </div>
        </div>

        {/* 3-Column Compounding Summary Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div className="rounded-xl p-3.5 bg-[var(--bg-inset)]/75 border border-[var(--border-gold)]">
            <div className="text-[11px] text-[var(--text-tertiary)]">
              曜金机构 ETF · 10年预期终值
            </div>
            <div className="num-tabular text-lg font-semibold text-[var(--gold-bright)] mt-1">
              {moneyStr(feeComparisonSeries.terminalAurelia)}
            </div>
            <div className="text-[11px] text-[var(--text-secondary)] num-tabular mt-0.5">
              综合 TER {(feeComparisonSeries.aureliaTer * 100).toFixed(2)}% · 0 尾随佣金
            </div>
          </div>

          <div className="rounded-xl p-3.5 bg-[var(--bg-inset)]/75 border border-[var(--border-subtle)]">
            <div className="text-[11px] text-[var(--text-tertiary)]">
              传统主动基金 · 10年预期终值
            </div>
            <div className="num-tabular text-lg font-semibold text-[var(--text-primary)] mt-1">
              {moneyStr(feeComparisonSeries.terminalTrad)}
            </div>
            <div className="text-[11px] text-[var(--risk-crimson)] num-tabular mt-0.5">
              {includeUpfrontSubFee ? '1.50% TER + 1.20% 首年申购费' : '1.50% 年度综合管理费'}
            </div>
          </div>

          <div className="rounded-xl p-3.5 bg-[var(--alpha-emerald-soft)] border border-[color:color-mix(in_srgb,var(--alpha-emerald)_30%,transparent)]">
            <div className="text-[11px] text-[var(--text-secondary)]">
              10 年复利净省费用 (静默 Alpha)
            </div>
            <div className="num-tabular text-lg font-semibold text-[var(--alpha-emerald)] mt-1">
              +{moneyStr(feeComparisonSeries.terminalSavingsWithSub)}
            </div>
            <div className="text-[11px] text-[var(--text-secondary)] num-tabular mt-0.5">
              相当于期初本金的{' '}
              {formatPercent(feeComparisonSeries.terminalSavingsWithSub / Math.max(totalCapital, 1))}
            </div>
          </div>
        </div>

        <EChartContainer
          option={feeDragChartOption}
          theme={theme}
          height={330}
          ariaLabel="10年费率复利侵蚀对比面积图"
        />
      </GlassCard>

      {/* Live Execution Audit Strip (Immediate feedback after Rebalance / TLH execution) */}
      {recentExecutions.length > 0 && (
        <GlassCard variant="default" padding="md" className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <TrendingUp className="h-4 w-4 text-[var(--gold-primary)]" />
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                最新沙盒执行审计回执
              </h3>
              <StatusBadge tone="emerald" size="xs" dot>
                已同步至 Execution Ledger
              </StatusBadge>
            </div>
            <button
              type="button"
              onClick={() => setActivePage('assets')}
              className="text-xs font-medium text-[var(--gold-primary)] hover:text-[var(--gold-bright)] inline-flex items-center gap-1"
            >
              <span>查看完整账本</span>
              <ArrowRight className="h-3 w-3" />
            </button>
          </div>

          <div className="divide-y divide-[var(--border-subtle)] text-xs">
            {recentExecutions.map((tx) => (
              <div
                key={tx.id}
                className="py-2.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <StatusBadge
                    tone={
                      tx.type === 'TLH_HARVEST'
                        ? 'gold'
                        : tx.type === 'REBALANCE_SELL'
                          ? 'crimson'
                          : 'emerald'
                    }
                    size="xs"
                  >
                    {tx.type === 'TLH_HARVEST'
                      ? 'TLH 收割'
                      : tx.type === 'REBALANCE_SELL'
                        ? '再平衡卖出'
                        : tx.type === 'CASH_INFLOW'
                          ? '现金流买入'
                          : '再平衡买入'}
                  </StatusBadge>
                  <span className="num-tabular font-semibold text-[var(--text-primary)]">
                    {tx.ticker}
                    {tx.substituteTicker ? ` → ${tx.substituteTicker}` : ''}
                  </span>
                  <span className="text-[var(--text-secondary)] truncate">{tx.noteCn}</span>
                </div>
                <div className="flex items-center gap-3 shrink-0 num-tabular text-[var(--text-secondary)]">
                  <span className="font-semibold text-[var(--text-primary)]">
                    {moneyStr(tx.amountCny)}
                  </span>
                  {tx.taxSavedCny ? (
                    <span className="text-[var(--alpha-emerald)] font-medium">
                      节税 +{moneyStr(tx.taxSavedCny)}
                    </span>
                  ) : null}
                  <span className="text-[10px] text-[var(--text-tertiary)]">{tx.id}</span>
                </div>
              </div>
            ))}
          </div>
        </GlassCard>
      )}
    </div>
  );
};

export default RebalancePage;
