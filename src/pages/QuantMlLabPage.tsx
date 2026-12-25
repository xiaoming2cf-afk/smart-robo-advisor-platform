import { SectionIndex } from '@/components/layout/WorkspaceSections';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { motion } from 'motion/react';
import { toast } from 'sonner';
import type { EChartsOption } from 'echarts';
import {
  Activity,
  ArrowRight,
  Brain,
  CheckCircle2,
  Cpu,
  GitBranch,
  Layers,
  LineChart,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Target,
  TrendingUp,
} from 'lucide-react';
import { cn, SPRING_TACTILE } from '@/lib/cn';
import { ASSETS, ASSET_IDS, ASSET_MAP, PERSONA_MAP } from '@/data/assets';
import {
  adoptPortfolioApi,
  computePortfolioDigestHex,
  runQuantMlApi,
  buildLocalQuantMlOverview,
} from '@/services/enterpriseApi';
import { useWealthStore } from '@/store/useWealthStore';
import type { MarketRegime } from '@/types/agentsSim';
import type {
  QuantMlOverviewResponse,
  QuantMlStrategyId,
} from '@/types/enterprise';
import type { AssetId, RiskTierCode } from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  KpiMetric,
  LuxurySlider,
  SectionHeader,
  StatusBadge,
  type StatusTone,
} from '@/components/ui';
import {
  EChartContainer,
  createVerticalGradient,
  formatNumber,
  formatPercent,
  getAssetColor,
  getChartTheme,
  renderLuxuryTooltipHtml,
} from '@/components/viz';

const RISK_TIERS: readonly {
  code: RiskTierCode;
  labelCn: string;
  defaultCvarPct: number;
}[] = [
  { code: 'C2', labelCn: 'C2 稳健', defaultCvarPct: 8.5 },
  { code: 'C3', labelCn: 'C3 均衡', defaultCvarPct: 11.5 },
  { code: 'C4', labelCn: 'C4 成长', defaultCvarPct: 14.0 },
  { code: 'C5', labelCn: 'C5 进取', defaultCvarPct: 18.0 },
];

const REGIME_META: Record<
  MarketRegime,
  { labelCn: string; shortCn: string; tone: StatusTone }
> = {
  EXPANSION: { labelCn: '繁荣扩张', shortCn: '繁荣', tone: 'emerald' },
  STAGFLATION: { labelCn: '滞胀紧缩', shortCn: '滞胀', tone: 'amber' },
  CRISIS: { labelCn: '流动性危机', shortCn: '危机', tone: 'crimson' },
  RECOVERY: { labelCn: '复苏修复', shortCn: '复苏', tone: 'sapphire' },
};

const REGIME_ORDER: readonly MarketRegime[] = [
  'EXPANSION',
  'STAGFLATION',
  'CRISIS',
  'RECOVERY',
];

const STRATEGY_ORDER: readonly QuantMlStrategyId[] = [
  'regime_meta',
  'bl_cvxpy',
  'hrp',
  'benchmark_6040',
];

const STRATEGY_SHORT_LABELS: Record<QuantMlStrategyId, string> = {
  regime_meta: '体制元配置器 (Meta)',
  bl_cvxpy: 'BL-CVXPY 硬约束',
  hrp: 'HRP 层次风险平价',
  benchmark_6040: '传统 60/40 基准',
};

function computeNiceAxisBounds(
  values: number[],
  desiredIntervals = 4,
  padBottom = 0.04,
  padTop = 0.05
): { min: number; max: number; interval: number } {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) return { min: 0, max: 100, interval: 25 };
  const rawMin = Math.min(...finite);
  const rawMax = Math.max(...finite);
  const span = Math.max(rawMax - rawMin, 1e-4);
  const approxStep = span / Math.max(desiredIntervals, 2);
  const mag = Math.pow(10, Math.floor(Math.log10(approxStep)));
  const norm = approxStep / mag;
  const niceFactor = norm <= 1.2 ? 1 : norm <= 2.5 ? 2 : norm <= 5 ? 5 : 10;
  const interval = niceFactor * mag;
  const min = Math.floor((rawMin - span * padBottom) / interval) * interval;
  const max = Math.ceil((rawMax + span * padTop) / interval) * interval;
  return {
    min: Number(min.toFixed(6)),
    max: Number(max.toFixed(6)),
    interval: Number(interval.toFixed(6)),
  };
}

export const QuantMlLabPage: React.FC = () => {
  const theme = useWealthStore((s) => s.theme);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const applyTargetWeights = useWealthStore((s) => s.applyTargetWeights);
  const setComputeSource = useWealthStore((s) => s.setComputeSource);
  const setActivePage = useWealthStore((s) => s.setActivePage);

  const initialTier: RiskTierCode =
    riskDnaResult.tierCode === 'C1' ? 'C2' : riskDnaResult.tierCode;
  const initialCvar =
    RISK_TIERS.find((t) => t.code === initialTier)?.defaultCvarPct ?? 14.0;

  const [selectedTier, setSelectedTier] = useState<RiskTierCode>(initialTier);
  const [cvarCeilingPct, setCvarCeilingPct] = useState<number>(initialCvar);
  const [data, setData] = useState<QuantMlOverviewResponse>(() => buildLocalQuantMlOverview({
    risk_tier: initialTier,
    max_cvar: -initialCvar / 100,
    persona_id: activePersonaId,
  }));
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [isAdopting, setIsAdopting] = useState<boolean>(false);
  const [volViewMode, setVolViewMode] = useState<'vol' | 'dcc'>('vol');

  const requestSeqRef = useRef(0);
  const tokens = useMemo(() => getChartTheme(theme), [theme]);
  const persona = PERSONA_MAP[activePersonaId];

  const fetchQuantMl = useCallback(
    async (
      tier: RiskTierCode,
      cvarPct: number,
      personaId: string,
      notify = false
    ) => {
      const seq = ++requestSeqRef.current;
      setIsLoading(true);
      try {
        const res = await runQuantMlApi({
          risk_tier: tier,
          max_cvar: -Number((cvarPct / 100).toFixed(4)),
          persona_id: personaId,
        });
        if (seq !== requestSeqRef.current) return;
        setData(res);
        setComputeSource(res.source === 'python-backend' ? 'backend_quant' : 'local_preview');
        if (notify) {
          if (res.source !== 'python-backend') {
            toast.error('正式量化求解失败：后端离线（当前仅为本地试算预览）', {
              description: '已禁止将本地预览结果标注为 Python 求解。',
            });
          } else {
            const metaSnap = res.allocation.strategies.regime_meta;
            toast.success(`后端实时求解完成 (${res.allocation.solverName})`, {
              description: `风险档位 ${tier} · 95% CVaR 上限 -${cvarPct.toFixed(1)}% · 实测 CVaR ${(metaSnap.cvar95 * 100).toFixed(2)}%`,
            });
          }
        }
      } finally {
        if (seq === requestSeqRef.current) {
          setIsLoading(false);
        }
      }
    },
    []
  );

  // Sync tier cleanly when switching persona, and hydrate on initial mount
  useEffect(() => {
    const nextTier: RiskTierCode =
      riskDnaResult.tierCode === 'C1' ? 'C2' : riskDnaResult.tierCode;
    const nextCvar =
      RISK_TIERS.find((t) => t.code === nextTier)?.defaultCvarPct ?? 14.0;
    setSelectedTier(nextTier);
    setCvarCeilingPct(nextCvar);
    void fetchQuantMl(nextTier, nextCvar, activePersonaId, false);
  }, [activePersonaId, riskDnaResult.tierCode, fetchQuantMl]);

  const handleSelectTier = useCallback(
    (tier: RiskTierCode) => {
      const tierSpec = RISK_TIERS.find((t) => t.code === tier);
      const nextCvar = tierSpec?.defaultCvarPct ?? 14.0;
      setSelectedTier(tier);
      setCvarCeilingPct(nextCvar);
      void fetchQuantMl(tier, nextCvar, activePersonaId, false);
    },
    [activePersonaId, fetchQuantMl]
  );

  const handleRecomputeCvxpy = useCallback(() => {
    void fetchQuantMl(selectedTier, cvarCeilingPct, activePersonaId, true);
  }, [selectedTier, cvarCeilingPct, activePersonaId, fetchQuantMl]);

  const canAdoptMeta = Boolean(
    !isLoading && data.source === 'python-backend' &&
      data.allocation.allHardConstraintsPassed &&
      data.allocation.strategies.regime_meta.hardConstraintsPassed
  );

  const handleAdoptMetaWeights = useCallback(async () => {
    if (!data) return;
    const meta = data.allocation.strategies.regime_meta;
    if (!data.allocation.allHardConstraintsPassed || !meta.hardConstraintsPassed) {
      toast.error('硬约束未通过，禁止采纳为目标配置方案');
      return;
    }
    setIsAdopting(true);
    try {
      const weights = data.allocation.recommendedMetaWeights;
      const digest = await computePortfolioDigestHex(weights);
      const tierEquityCaps: Record<RiskTierCode, number> = {
        C1: 0.25,
        C2: 0.45,
        C3: 0.65,
        C4: 0.8,
        C5: 0.95,
      };
      const resp = await adoptPortfolioApi({
        owner_id: activePersonaId,
        proposal_id: `quant-ml-meta-${selectedTier}`,
        weights,
        portfolio_digest: digest,
        account_version: 1,
        constraint_version: 1,
        idempotency_key: `quant-ml-${activePersonaId}-${selectedTier}-${digest.slice(0, 12)}`,
        fiduciary_limits: {
          risk_tier: selectedTier,
          max_cvar_95: Math.abs(data.allocation.maxCvarLimit),
          max_equity_cap: tierEquityCaps[selectedTier] ?? 0.8,
          max_single_asset_weight: 0.4,
        },
        total_capital_cny: totalCapital,
        approval_status: 'approved',
      });
      if (!resp.ok || !resp.adopted) {
        toast.error('后端风控复核未通过，未采纳目标配置方案', {
          description: resp.messageCn,
        });
        return;
      }
      applyTargetWeights(weights, 'black-litterman');
      toast.success('已采纳为目标配置方案（非实盘交易）', {
        description: `预期年化 ${formatPercent(meta.expectedReturn)} · 年化波动 ${formatPercent(meta.volatility)} · 95% CVaR ${(meta.cvar95 * 100).toFixed(2)}% · 仅更新目标方案，不触发实盘交易`,
        action: {
          label: '前往组合调整',
          onClick: () => setActivePage('rebalance'),
        },
      });
    } finally {
      setIsAdopting(false);
    }
  }, [data, activePersonaId, selectedTier, totalCapital, applyTargetWeights, setActivePage]);

  // Extract headline metrics cleanly
  const metaWfStats = useMemo(() => {
    if (!data) return null;
    return (
      data.walkForward.scorecard.find((s) => s.strategyId === 'regime_meta') ??
      data.walkForward.scorecard[0]
    );
  }, [data]);

  const benchWfStats = useMemo(() => {
    if (!data) return null;
    return (
      data.walkForward.scorecard.find((s) => s.strategyId === 'benchmark_6040') ??
      data.walkForward.scorecard[data.walkForward.scorecard.length - 1]
    );
  }, [data]);

  // --------------------------------------------------------------------------
  // Chart 1: Causal Gaussian HMM Stacked Regime Probability Timeline
  // --------------------------------------------------------------------------
  const hmmTimelineOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const timeline = data.hmmRegime.timeline;
    const dates = timeline.map((pt) => pt.date.slice(5)); // MM-DD
    const regimeColors: Record<MarketRegime, string> = {
      EXPANSION: tokens.emerald,
      RECOVERY: tokens.sapphire,
      STAGFLATION: tokens.amber,
      CRISIS: tokens.crimson,
    };

    return {
      grid: {
        left: 46,
        right: 14,
        top: 34,
        bottom: 28,
      },
      legend: {
        top: 0,
        right: 4,
        itemWidth: 10,
        itemHeight: 8,
        icon: 'roundRect',
        textStyle: {
          color: tokens.textSecondary,
          fontSize: 10.5,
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
          const pt = timeline[first?.dataIndex ?? 0];
          if (!pt) return '';
          const dom = REGIME_META[pt.dominant];
          return renderLuxuryTooltipHtml({
            theme,
            title: `第 ${pt.week} 周 · ${pt.date}`,
            subtitle: '因果前向过滤概率 P(sₜ | Fₜ)',
            badge: `主导: ${dom.labelCn}`,
            rows: [
              {
                label: '繁荣扩张 (EXPANSION)',
                value: `${(pt.EXPANSION * 100).toFixed(1)}%`,
                color: regimeColors.EXPANSION,
                highlight: pt.dominant === 'EXPANSION' ? 'emerald' : undefined,
                bold: pt.dominant === 'EXPANSION',
              },
              {
                label: '复苏修复 (RECOVERY)',
                value: `${(pt.RECOVERY * 100).toFixed(1)}%`,
                color: regimeColors.RECOVERY,
                highlight: pt.dominant === 'RECOVERY' ? 'sapphire' : undefined,
                bold: pt.dominant === 'RECOVERY',
              },
              {
                label: '滞胀紧缩 (STAGFLATION)',
                value: `${(pt.STAGFLATION * 100).toFixed(1)}%`,
                color: regimeColors.STAGFLATION,
                highlight: pt.dominant === 'STAGFLATION' ? 'gold' : undefined,
                bold: pt.dominant === 'STAGFLATION',
              },
              {
                label: '流动性危机 (CRISIS)',
                value: `${(pt.CRISIS * 100).toFixed(1)}%`,
                color: regimeColors.CRISIS,
                highlight: pt.dominant === 'CRISIS' ? 'crimson' : undefined,
                bold: pt.dominant === 'CRISIS',
              },
            ],
          });
        },
      },
      xAxis: {
        type: 'category',
        boundaryGap: false,
        data: dates,
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontMono,
          fontSize: 10,
          interval: Math.max(1, Math.floor(dates.length / 6)),
        },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 100,
        interval: 25,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontMono,
          fontSize: 10,
          formatter: '{value}%',
        },
        splitLine: { lineStyle: { color: tokens.gridLine, type: 'dashed' } },
      },
      series: [
        {
          name: '繁荣扩张',
          type: 'line',
          stack: 'regime',
          smooth: 0.28,
          showSymbol: false,
          lineStyle: { width: 1.4, color: regimeColors.EXPANSION },
          itemStyle: { color: regimeColors.EXPANSION },
          areaStyle: { opacity: theme === 'dark' ? 0.45 : 0.36, color: regimeColors.EXPANSION },
          data: timeline.map((pt) => Number((pt.EXPANSION * 100).toFixed(2))),
        },
        {
          name: '复苏修复',
          type: 'line',
          stack: 'regime',
          smooth: 0.28,
          showSymbol: false,
          lineStyle: { width: 1.2, color: regimeColors.RECOVERY },
          itemStyle: { color: regimeColors.RECOVERY },
          areaStyle: { opacity: theme === 'dark' ? 0.44 : 0.35, color: regimeColors.RECOVERY },
          data: timeline.map((pt) => Number((pt.RECOVERY * 100).toFixed(2))),
        },
        {
          name: '滞胀紧缩',
          type: 'line',
          stack: 'regime',
          smooth: 0.28,
          showSymbol: false,
          lineStyle: { width: 1.2, color: regimeColors.STAGFLATION },
          itemStyle: { color: regimeColors.STAGFLATION },
          areaStyle: { opacity: theme === 'dark' ? 0.5 : 0.4, color: regimeColors.STAGFLATION },
          data: timeline.map((pt) => Number((pt.STAGFLATION * 100).toFixed(2))),
        },
        {
          name: '流动性危机',
          type: 'line',
          stack: 'regime',
          smooth: 0.28,
          showSymbol: false,
          lineStyle: { width: 1.4, color: regimeColors.CRISIS },
          itemStyle: { color: regimeColors.CRISIS },
          areaStyle: { opacity: theme === 'dark' ? 0.56 : 0.45, color: regimeColors.CRISIS },
          data: timeline.map((pt) => Number((pt.CRISIS * 100).toFixed(2))),
        },
      ],
    };
  }, [data, theme, tokens]);

  // --------------------------------------------------------------------------
  // Chart 2: Purged CV Elastic Net + LightGBM + BL-Shrunk Return Forecast
  // --------------------------------------------------------------------------
  const returnForecastOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const isDark = theme === 'dark';
    const items = data.returnForecast.assetForecasts;
    const tickers = items.map((a) => a.ticker);
    const enVals = items.map((a) => Number((a.elasticNetReturn * 100).toFixed(2)));
    const lgVals = items.map((a) => Number((a.lgbmReturn * 100).toFixed(2)));
    const blVals = items.map((a) => Number((a.blShrunkReturn * 100).toFixed(2)));
    const allVals = [...enVals, ...lgVals, ...blVals, 0];
    const bounds = computeNiceAxisBounds(allVals, 4, 0.04, 0.08);
    const yMin = Math.min(0, bounds.min);

    return {
      grid: {
        left: 46,
        right: 12,
        top: 36,
        bottom: 42,
      },
      legend: {
        top: 0,
        right: 4,
        itemWidth: 10,
        itemHeight: 8,
        icon: 'roundRect',
        textStyle: {
          color: tokens.textSecondary,
          fontSize: 10.5,
          fontFamily: tokens.fontSans,
        },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: {
          type: 'shadow',
          shadowStyle: {
            color: isDark ? 'rgba(214, 179, 106, 0.06)' : 'rgba(154, 117, 42, 0.06)',
          },
        },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const item = items[first?.dataIndex ?? 0];
          if (!item) return '';
          return renderLuxuryTooltipHtml({
            theme,
            title: `${item.ticker} · ${item.nameCn}`,
            subtitle: 'Purged CV 样本外年化收益预测',
            badge: `CMA ${(item.cmaPriorReturn * 100).toFixed(1)}%`,
            rows: [
              {
                label: 'Elastic Net (线性正则)',
                value: `${(item.elasticNetReturn * 100).toFixed(2)}%`,
                color: tokens.sapphire,
              },
              {
                label: 'LightGBM (树模型)',
                value: `${(item.lgbmReturn * 100).toFixed(2)}%`,
                color: tokens.emerald,
              },
              {
                label: 'BL 信息比率收缩后验',
                value: `${(item.blShrunkReturn * 100).toFixed(2)}%`,
                color: tokens.goldPrimary,
                highlight: 'gold',
                bold: true,
              },
            ],
            footer: '原始 ML 信号经 Grinold-Kahn IC 缩放后平滑收缩至均衡先验。',
          });
        },
      },
      xAxis: {
        type: 'category',
        data: tickers,
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textSecondary,
          fontFamily: tokens.fontMono,
          fontSize: 10,
          rotate: 28,
          interval: 0,
        },
      },
      yAxis: {
        type: 'value',
        min: yMin,
        max: bounds.max,
        interval: bounds.interval,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontMono,
          fontSize: 10,
          formatter: '{value}%',
        },
        splitLine: { lineStyle: { color: tokens.gridLine } },
      },
      series: [
        {
          name: 'Elastic Net',
          type: 'bar',
          barMaxWidth: 9,
          barGap: '15%',
          data: enVals,
          itemStyle: {
            color: tokens.sapphire,
            borderRadius: [3, 3, 0, 0],
          },
        },
        {
          name: 'LightGBM',
          type: 'bar',
          barMaxWidth: 9,
          data: lgVals,
          itemStyle: {
            color: tokens.emerald,
            borderRadius: [3, 3, 0, 0],
          },
        },
        {
          name: 'BL 收缩集成',
          type: 'bar',
          barMaxWidth: 9,
          data: blVals,
          itemStyle: {
            color: tokens.goldPrimary,
            borderRadius: [3, 3, 0, 0],
          },
        },
      ],
    };
  }, [data, theme, tokens]);

  // --------------------------------------------------------------------------
  // Chart 3A: GARCH(1,1) + HAR-RV + Blended Volatility Comparison
  // --------------------------------------------------------------------------
  const volCompareOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const isDark = theme === 'dark';
    const items = data.volCorr.assetVolForecasts;
    const tickers = items.map((a) => a.ticker);
    const garchVals = items.map((a) => Number((a.garch11Vol * 100).toFixed(2)));
    const harVals = items.map((a) => Number((a.harRvVol * 100).toFixed(2)));
    const blendVals = items.map((a) => Number((a.blendedVol * 100).toFixed(2)));
    const maxV = Math.ceil((Math.max(...garchVals, ...harVals, ...blendVals, 24) + 2) / 5) * 5;

    return {
      grid: {
        left: 46,
        right: 12,
        top: 36,
        bottom: 42,
      },
      legend: {
        top: 0,
        right: 4,
        itemWidth: 10,
        itemHeight: 8,
        icon: 'roundRect',
        textStyle: {
          color: tokens.textSecondary,
          fontSize: 10.5,
          fontFamily: tokens.fontSans,
        },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: {
          type: 'shadow',
          shadowStyle: {
            color: isDark ? 'rgba(214, 179, 106, 0.06)' : 'rgba(154, 117, 42, 0.06)',
          },
        },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const item = items[first?.dataIndex ?? 0];
          if (!item) return '';
          return renderLuxuryTooltipHtml({
            theme,
            title: `${item.ticker} · ${item.nameCn}`,
            subtitle: '多尺度条件波动率预测 (年化)',
            badge: `复合 ${(item.blendedVol * 100).toFixed(1)}%`,
            rows: [
              {
                label: 'GARCH(1,1) 冲击聚集',
                value: `${(item.garch11Vol * 100).toFixed(2)}%`,
                color: tokens.sapphire,
              },
              {
                label: 'HAR-RV 多周期长记忆',
                value: `${(item.harRvVol * 100).toFixed(2)}%`,
                color: tokens.amber,
              },
              {
                label: '复合融合预测 (55/45)',
                value: `${(item.blendedVol * 100).toFixed(2)}%`,
                color: tokens.goldPrimary,
                highlight: 'gold',
                bold: true,
              },
              {
                label: '长期已实现参考波动',
                value: `${(item.realizedVol * 100).toFixed(2)}%`,
                highlight: 'muted',
              },
            ],
          });
        },
      },
      xAxis: {
        type: 'category',
        data: tickers,
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textSecondary,
          fontFamily: tokens.fontMono,
          fontSize: 10,
          rotate: 28,
          interval: 0,
        },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: maxV,
        interval: 5,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontMono,
          fontSize: 10,
          formatter: '{value}%',
        },
        splitLine: { lineStyle: { color: tokens.gridLine } },
      },
      series: [
        {
          name: 'GARCH(1,1)',
          type: 'bar',
          barMaxWidth: 9,
          barGap: '15%',
          data: garchVals,
          itemStyle: { color: tokens.sapphire, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: 'HAR-RV',
          type: 'bar',
          barMaxWidth: 9,
          data: harVals,
          itemStyle: { color: tokens.amber, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: '复合波动率',
          type: 'bar',
          barMaxWidth: 9,
          data: blendVals,
          itemStyle: { color: tokens.goldPrimary, borderRadius: [3, 3, 0, 0] },
        },
      ],
    };
  }, [data, theme, tokens]);

  // --------------------------------------------------------------------------
  // Chart 3B: DCC-GARCH(1,1) Dynamic Correlation Heatmap (Per-Datum Label Contrast)
  // --------------------------------------------------------------------------
  const dccHeatmapOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const isDark = theme === 'dark';
    const mat = data.volCorr.dccCorrelationMatrix;
    const tickers = ASSETS.map((a) => a.ticker);
    const yTickers = [...tickers].reverse();
    const cells: Array<{ value: [number, number, number]; label: { color: string } }> = [];

    for (let i = 0; i < ASSETS.length; i++) {
      for (let j = 0; j < ASSETS.length; j++) {
        const val = Number((mat[i]?.[j] ?? (i === j ? 1 : 0)).toFixed(2));
        const textCol = isDark
          ? val >= 0.65
            ? '#07090E'
            : '#E2E8F0'
          : val >= 0.72 || val <= -0.15
            ? '#FFFFFF'
            : '#0F141F';
        cells.push({
          value: [j, ASSETS.length - 1 - i, val],
          label: { color: textCol },
        });
      }
    }

    return {
      grid: {
        left: 48,
        right: 10,
        top: 10,
        bottom: 54,
      },
      tooltip: {
        position: 'top',
        formatter: (params: unknown) => {
          const p = params as { value?: [number, number, number] };
          if (!p.value) return '';
          const colIdx = p.value[0];
          const rowIdx = ASSETS.length - 1 - p.value[1];
          const r = p.value[2];
          const a = ASSETS[rowIdx];
          const b = ASSETS[colIdx];
          return renderLuxuryTooltipHtml({
            theme,
            title: `${a.ticker} × ${b.ticker} (DCC 动态)`,
            subtitle: `${a.shortNameCn} vs ${b.shortNameCn}`,
            badge: `ρₜ = ${r >= 0 ? '+' : ''}${r.toFixed(2)}`,
            rows: [
              {
                label: 'DCC-GARCH 动态相关',
                value: `${r >= 0 ? '+' : ''}${r.toFixed(2)}`,
                highlight: r <= -0.05 ? 'emerald' : r >= 0.65 ? 'crimson' : 'gold',
                bold: true,
              },
              {
                label: 'Ledoit-Wolf 收缩',
                value: `${(data.volCorr.ledoitWolfShrinkage * 100).toFixed(1)}%`,
                highlight: 'sapphire',
              },
            ],
          });
        },
      },
      xAxis: {
        type: 'category',
        data: tickers,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textSecondary,
          fontFamily: tokens.fontMono,
          fontSize: 9.5,
          rotate: 35,
          interval: 0,
        },
      },
      yAxis: {
        type: 'category',
        data: yTickers,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textSecondary,
          fontFamily: tokens.fontMono,
          fontSize: 9.5,
          interval: 0,
        },
      },
      visualMap: {
        min: -0.3,
        max: 1.0,
        orient: 'horizontal',
        left: 'center',
        bottom: 0,
        itemWidth: 9,
        itemHeight: 130,
        precision: 2,
        text: ['+1.00', '-0.30'],
        textStyle: {
          color: tokens.textTertiary,
          fontSize: 9.5,
          fontFamily: tokens.fontMono,
        },
        inRange: {
          color: isDark
            ? ['#0284C7', '#0E4C75', '#151E31', '#4C4329', '#A6843E', '#D6B36A']
            : ['#0284C7', '#7DD3FC', '#F2EFE8', '#E5D1A1', '#B88E38', '#9A752A'],
        },
      },
      series: [
        {
          name: 'DCC 动态相关',
          type: 'heatmap',
          data: cells,
          itemStyle: {
            borderColor: isDark ? '#0D111A' : '#FFFFFF',
            borderWidth: 1.5,
            borderRadius: 3,
          },
          label: {
            show: true,
            formatter: (params: { value?: unknown }) => {
              const val = (params.value as number[] | undefined)?.[2];
              return val !== undefined ? val.toFixed(2) : '';
            },
            fontFamily: tokens.fontMono,
            fontSize: 8.5,
            fontWeight: 600,
            color: isDark ? '#E2E8F0' : '#0F141F',
          },
        },
      ],
    };
  }, [data, theme, tokens]);

  // --------------------------------------------------------------------------
  // Chart 4: 4-Strategy Weight Comparison Grouped Bar
  // --------------------------------------------------------------------------
  const strategyWeightsOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const isDark = theme === 'dark';
    const tickers = ASSETS.map((a) => a.ticker);
    const s = data.allocation.strategies;
    const toPct = (id: QuantMlStrategyId) =>
      ASSET_IDS.map((aid) => Number(((s[id].weights[aid] ?? 0) * 100).toFixed(1)));

    const metaW = toPct('regime_meta');
    const blW = toPct('bl_cvxpy');
    const hrpW = toPct('hrp');
    const b60W = toPct('benchmark_6040');
    const maxW = Math.ceil((Math.max(...metaW, ...blW, ...hrpW, ...b60W, 30) + 4) / 10) * 10;

    return {
      grid: {
        left: 46,
        right: 14,
        top: 36,
        bottom: 38,
      },
      legend: {
        top: 0,
        right: 4,
        itemWidth: 10,
        itemHeight: 8,
        icon: 'roundRect',
        textStyle: {
          color: tokens.textSecondary,
          fontSize: 10.5,
          fontFamily: tokens.fontSans,
        },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: {
          type: 'shadow',
          shadowStyle: {
            color: isDark ? 'rgba(214, 179, 106, 0.06)' : 'rgba(154, 117, 42, 0.06)',
          },
        },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const idx = first?.dataIndex ?? 0;
          const asset = ASSETS[idx];
          if (!asset) return '';
          return renderLuxuryTooltipHtml({
            theme,
            title: `${asset.ticker} · ${asset.shortNameCn}`,
            subtitle: `${asset.assetClassCn} · 单资产上限 ${(asset.maxWeight * 100).toFixed(0)}%`,
            rows: [
              {
                label: '体制元配置器 (Meta)',
                value: `${metaW[idx].toFixed(1)}%`,
                color: tokens.goldPrimary,
                highlight: 'gold',
                bold: true,
              },
              {
                label: 'BL-CVXPY 硬约束',
                value: `${blW[idx].toFixed(1)}%`,
                color: tokens.sapphire,
              },
              {
                label: 'HRP 层次风险平价',
                value: `${hrpW[idx].toFixed(1)}%`,
                color: tokens.emerald,
              },
              {
                label: '传统 60/40 基准',
                value: `${b60W[idx].toFixed(1)}%`,
                color: tokens.crimson,
                highlight: 'muted',
              },
            ],
          });
        },
      },
      xAxis: {
        type: 'category',
        data: tickers,
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textSecondary,
          fontFamily: tokens.fontMono,
          fontSize: 10,
          rotate: 28,
          interval: 0,
        },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: maxW,
        interval: 10,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontMono,
          fontSize: 10,
          formatter: '{value}%',
        },
        splitLine: { lineStyle: { color: tokens.gridLine } },
      },
      series: [
        {
          name: '体制元配置器',
          type: 'bar',
          barMaxWidth: 11,
          barGap: '14%',
          data: metaW,
          itemStyle: { color: tokens.goldPrimary, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: 'BL-CVXPY',
          type: 'bar',
          barMaxWidth: 11,
          data: blW,
          itemStyle: { color: tokens.sapphire, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: 'HRP 风险平价',
          type: 'bar',
          barMaxWidth: 11,
          data: hrpW,
          itemStyle: { color: tokens.emerald, borderRadius: [3, 3, 0, 0] },
        },
        {
          name: '传统 60/40',
          type: 'bar',
          barMaxWidth: 11,
          data: b60W,
          itemStyle: {
            color: isDark ? 'rgba(244, 63, 94, 0.58)' : 'rgba(225, 29, 72, 0.55)',
            borderRadius: [3, 3, 0, 0],
          },
        },
      ],
    };
  }, [data, theme, tokens]);

  // --------------------------------------------------------------------------
  // Chart 5: 156-Week Out-of-Sample Walk-Forward Equity + Underwater Drawdown
  // --------------------------------------------------------------------------
  const walkForwardChartOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const isDark = theme === 'dark';
    const series = data.walkForward.series;
    const dates = series.map((p) => p.date.slice(0, 7)); // YYYY-MM
    const metaNav = series.map((p) => p.regime_meta);
    const blNav = series.map((p) => p.bl_cvxpy);
    const hrpNav = series.map((p) => p.hrp);
    const benchNav = series.map((p) => p.benchmark_6040);
    const metaDd = series.map((p) => Number((p.metaDrawdown * 100).toFixed(2)));
    const benchDd = series.map((p) => Number((p.benchDrawdown * 100).toFixed(2)));

    const navBounds = computeNiceAxisBounds(
      [...metaNav, ...blNav, ...hrpNav, ...benchNav],
      4,
      0.03,
      0.05
    );
    const isUnitNav = navBounds.max <= 10;
    const minDd = Math.min(...metaDd, ...benchDd, -6);
    const absDd = Math.max(Math.abs(minDd), 6);
    const ddStep = absDd <= 9 ? 3 : absDd <= 15 ? 4 : absDd <= 24 ? 6 : 10;
    const ddFloor = -Math.ceil(absDd / ddStep) * ddStep;

    return {
      axisPointer: {
        link: [{ xAxisIndex: 'all' }],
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
        data: ['体制元配置器 (Meta)', 'BL-CVXPY 硬约束', 'HRP 层次风险平价', '传统 60/40 基准'],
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
          const pt = series[first?.dataIndex ?? 0];
          if (!pt) return '';
          const navDec = isUnitNav ? 3 : 2;
          return renderLuxuryTooltipHtml({
            theme,
            title: `第 ${pt.week} 周 · ${pt.date}`,
            subtitle: `156 周 Point-in-Time 样本外净值 (基期=${isUnitNav ? '1.00' : '100'})`,
            badge: `回撤 ${(pt.metaDrawdown * 100).toFixed(2)}%`,
            rows: [
              {
                label: '体制元配置器 (Meta)',
                value: `${pt.regime_meta.toFixed(navDec)}`,
                color: tokens.goldPrimary,
                highlight: 'gold',
                bold: true,
              },
              {
                label: 'BL-CVXPY 硬约束',
                value: `${pt.bl_cvxpy.toFixed(navDec)}`,
                color: tokens.sapphire,
              },
              {
                label: 'HRP 层次风险平价',
                value: `${pt.hrp.toFixed(navDec)}`,
                color: tokens.emerald,
              },
              {
                label: '传统 60/40 基准',
                value: `${pt.benchmark_6040.toFixed(navDec)}`,
                color: tokens.crimson,
              },
              {
                label: '水下回撤 (Meta / 60-40)',
                value: `${(pt.metaDrawdown * 100).toFixed(1)}% / ${(pt.benchDrawdown * 100).toFixed(1)}%`,
                highlight: 'muted',
              },
            ],
          });
        },
      },
      grid: [
        { left: 54, right: 20, top: 38, height: '56%' },
        { left: 54, right: 20, top: '73%', height: '19%' },
      ],
      xAxis: [
        {
          type: 'category',
          gridIndex: 0,
          boundaryGap: false,
          data: dates,
          axisLine: { lineStyle: { color: tokens.axisLine } },
          axisTick: { show: false },
          axisLabel: { show: false },
        },
        {
          type: 'category',
          gridIndex: 1,
          boundaryGap: false,
          data: dates,
          axisLine: { lineStyle: { color: tokens.axisLine } },
          axisTick: { show: false },
          axisLabel: {
            color: tokens.textTertiary,
            fontFamily: tokens.fontMono,
            fontSize: 10,
            interval: Math.max(1, Math.floor(dates.length / 7)),
          },
        },
      ],
      yAxis: [
        {
          type: 'value',
          gridIndex: 0,
          min: navBounds.min,
          max: navBounds.max,
          interval: navBounds.interval,
          axisLine: { show: false },
          axisTick: { show: false },
          axisLabel: {
            color: tokens.textTertiary,
            fontFamily: tokens.fontMono,
            fontSize: 10.5,
            formatter: (v: number) => (isUnitNav ? v.toFixed(2) : v.toFixed(0)),
          },
          splitLine: { lineStyle: { color: tokens.gridLine } },
        },
        {
          type: 'value',
          gridIndex: 1,
          min: ddFloor,
          max: 0,
          interval: ddStep,
          axisLine: { show: false },
          axisTick: { show: false },
          axisLabel: {
            color: tokens.textTertiary,
            fontFamily: tokens.fontMono,
            fontSize: 9.5,
            formatter: '{value}%',
          },
          splitLine: { lineStyle: { color: tokens.gridLine, type: 'dashed' } },
        },
      ],
      series: [
        {
          name: '体制元配置器 (Meta)',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          showSymbol: false,
          smooth: 0.25,
          lineStyle: { width: 2.6, color: tokens.goldPrimary },
          itemStyle: { color: tokens.goldPrimary },
          areaStyle: {
            color: createVerticalGradient(
              isDark ? 'rgba(214, 179, 106, 0.22)' : 'rgba(154, 117, 42, 0.16)',
              'rgba(214, 179, 106, 0.0)'
            ),
          },
          data: metaNav,
          z: 5,
        },
        {
          name: 'BL-CVXPY 硬约束',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          showSymbol: false,
          smooth: 0.25,
          lineStyle: { width: 1.8, color: tokens.sapphire },
          itemStyle: { color: tokens.sapphire },
          data: blNav,
          z: 4,
        },
        {
          name: 'HRP 层次风险平价',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          showSymbol: false,
          smooth: 0.25,
          lineStyle: { width: 1.7, color: tokens.emerald },
          itemStyle: { color: tokens.emerald },
          data: hrpNav,
          z: 3,
        },
        {
          name: '传统 60/40 基准',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          showSymbol: false,
          smooth: 0.25,
          lineStyle: { width: 1.5, type: 'dashed', color: tokens.crimson },
          itemStyle: { color: tokens.crimson },
          data: benchNav,
          z: 2,
        },
        {
          name: '60/40 水下回撤',
          type: 'line',
          xAxisIndex: 1,
          yAxisIndex: 1,
          showSymbol: false,
          smooth: 0.2,
          lineStyle: { width: 1.1, type: 'dashed', color: tokens.crimson },
          areaStyle: {
            color: isDark ? 'rgba(244, 63, 94, 0.16)' : 'rgba(225, 29, 72, 0.12)',
          },
          data: benchDd,
        },
        {
          name: 'Meta 水下回撤',
          type: 'line',
          xAxisIndex: 1,
          yAxisIndex: 1,
          showSymbol: false,
          smooth: 0.2,
          lineStyle: { width: 1.4, color: tokens.goldPrimary },
          areaStyle: {
            color: isDark ? 'rgba(214, 179, 106, 0.24)' : 'rgba(154, 117, 42, 0.18)',
          },
          data: metaDd,
        },
      ],
    };
  }, [data, theme, tokens]);

  const currentRegimeMeta = data
    ? REGIME_META[data.hmmRegime.currentRegime]
    : REGIME_META.EXPANSION;

  const metaAllocation = data?.allocation.strategies.regime_meta;
  const sharpeDeltaVsBench =
    metaWfStats && benchWfStats ? metaWfStats.sharpe - benchWfStats.sharpe : 0.25;

  return (
    <div
      className="space-y-6 pb-8"
      data-quant-ml-ready={data ? 'true' : 'false'}
      data-quant-ml-source={data?.source ?? 'loading'}
    >
      {/* Editorial Header */}
      <SectionHeader
        editorial
        title="量化回测"
        subtitle={`${persona.nameCn} · 对照市场状态、风险预测和策略表现，查看约束是否满足。`}
        badge={
          <StatusBadge
            tone={data?.source === 'python-backend' ? 'emerald' : 'gold'}
            size="sm"
            dot
            pulse={data?.source === 'python-backend'}
          >
            {data?.source === 'python-backend'
              ? `后端测算 · ${data.computeTimeMs}ms`
              : isLoading
                ? '本地预览 · 正在同步'
                : '本地试算'}
          </StatusBadge>
        }
        action={
          <>
            <GoldButton
              variant="secondary"
              size="sm"
              loading={isLoading}
              leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
              onClick={handleRecomputeCvxpy}
            >
              重新优化
            </GoldButton>
            <GoldButton
              variant="primary"
              size="sm"
              loading={isAdopting}
              disabled={!canAdoptMeta}
              leftIcon={<CheckCircle2 className="h-4 w-4" />}
              onClick={() => void handleAdoptMetaWeights()}
            >
              采纳模拟目标配置
            </GoldButton>
          </>
        }
      />

      <SectionIndex links={[
        {id:'quant-input', label:'风险参数'}, {id:'quant-forecast', label:'市场与预测'},
        {id:'quant-vol',label:'波动与行为'}, ...(data ? [{id:'quant-models',label:'策略比较'}] : []),
      ]} />
      <GlassCard id="quant-input" variant="default" padding="none" className="flex flex-col gap-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <details className="solver-details"><summary>求解器与模型版本</summary>
          <div className="flex flex-wrap items-center gap-1.5">
            <StatusBadge tone="gold" size="xs" icon={<Cpu className="h-3 w-3" />} className="num-tabular">
              CVXPY {data?.stackVersions.cvxpy ?? '1.10.0'} {data?.stackVersions.solver ?? 'CLARABEL'}
            </StatusBadge>
            <StatusBadge tone="emerald" size="xs" className="num-tabular">
              LightGBM {data?.stackVersions.lightgbm ?? '4.7.0'}
            </StatusBadge>
            <StatusBadge tone="sapphire" size="xs" className="num-tabular">
              HMM {data?.stackVersions.hmmlearn ?? '0.3.3'}
            </StatusBadge>
            <StatusBadge tone="amber" size="xs" className="num-tabular">
              ARCH {data?.stackVersions.arch ?? '8.0.0'}
            </StatusBadge>
            <StatusBadge tone="neutral" size="xs">
              DCC-GARCH + Ledoit-Wolf PSD
            </StatusBadge>
          </div></details>

          {metaAllocation && (
            <StatusBadge
              tone={metaAllocation.hardConstraintsPassed ? 'emerald' : 'crimson'}
              size="xs"
              dot
              className="num-tabular"
            >
              {data.source === 'python-backend' ? '测算' : '预览'} CVaR {(metaAllocation.cvar95 * 100).toFixed(2)}% · 设定值 −{cvarCeilingPct.toFixed(1)}%
            </StatusBadge>
          )}
        </div>

        {/* Risk Tier Selector + Hard 95% CVaR Ceiling Slider */}
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-5">
          <div className="space-y-1.5">
            <div className="micro-label">RISK TIER · 风险等级约束</div>
            <div
              role="tablist"
              aria-label="CVXPY 风险等级选择"
              className="grid grid-cols-4 sm:inline-flex items-center gap-1 p-1 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)]"
            >
              {RISK_TIERS.map((tier) => {
                const active = selectedTier === tier.code;
                return (
                  <button
                    key={tier.code}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => handleSelectTier(tier.code)}
                    className={cn(
                      'relative px-3 py-1.5 rounded-lg text-xs font-medium transition-colors whitespace-nowrap min-h-[36px]',
                      active
                        ? 'text-[var(--text-primary)]'
                        : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                    )}
                  >
                    {active && (
                      <motion.span
                        layoutId="quant-ml-tier-pill"
                        transition={SPRING_TACTILE}
                        className="absolute inset-0 rounded-lg bg-[var(--bg-surface-2)] border border-[var(--border-gold)] shadow-[0_4px_14px_-6px_var(--gold-glow)]"
                      />
                    )}
                    <span className="relative z-10 num-tabular">{tier.labelCn}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex flex-col sm:flex-row sm:items-center gap-3 flex-1 lg:max-w-[520px]">
            <div className="flex-1 min-w-[220px]">
              <LuxurySlider
                label="95% CVaR 硬上限"
                sublabel="Rockafellar-Uryasev"
                value={cvarCeilingPct}
                min={6}
                max={18}
                step={0.5}
                onChange={(v) => setCvarCeilingPct(v)}
                valueFormatter={(v) => `-${v.toFixed(1)}%`}
                tooltip={{ term: 'cvar' }}
                marks={[
                  { value: 6, label: '-6%' },
                  { value: 10, label: '-10%' },
                  { value: 14, label: '-14%' },
                  { value: 18, label: '-18%' },
                ]}
              />
            </div>
            <GoldButton
              variant="secondary"
              size="sm"
              loading={isLoading}
              leftIcon={<SlidersHorizontal className="h-3.5 w-3.5 text-[var(--gold-primary)]" />}
              onClick={handleRecomputeCvxpy}
              className="shrink-0 self-end sm:self-center"
            >
              立即求解
            </GoldButton>
          </div>
        </div>
      </GlassCard>

      {/* 4-KPI Institutional Quant Strip */}
      <div className="reading-metrics">
        <KpiMetric
          eyebrow="WALK-FORWARD SHARPE"
          label="元配置器样本外夏普"
          value={Number((metaWfStats?.sharpe ?? 1.45).toFixed(2))}
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={`${sharpeDeltaVsBench >= 0 ? '+' : ''}${sharpeDeltaVsBench.toFixed(2)} vs 60/40`}
          deltaLabel="滚动回测"
          deltaTone="positive"
          tooltip={{ term: 'sharpe' }}
          icon={<Target className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="DEFLATED SHARPE"
          label="防过拟合检验 DSR"
          value={Number((metaWfStats?.deflatedSharpeRatio ?? 0.965).toFixed(3))}
          format={{ minimumFractionDigits: 3, maximumFractionDigits: 3 }}
          delta="校正后夏普"
          deltaLabel="Bailey-López de Prado"
          deltaTone="positive"
          icon={<Sparkles className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="PURGED CV SIGNAL"
          label="集成预测 RankIC"
          value={Number((data?.returnForecast.ensembleRankIc ?? 0.066).toFixed(3))}
          prefix="+"
          format={{ minimumFractionDigits: 3, maximumFractionDigits: 3 }}
          delta={`ICIR +${(data?.returnForecast.ensembleIcir ?? 0.51).toFixed(2)}`}
          deltaLabel="Purge 4W · 0 泄漏"
          deltaTone="gold"
          icon={<TrendingUp className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="HARD CONSTRAINTS"
          label="CVXPY 硬约束满足"
          value={Math.round((data?.allocation.constraintSatisfactionRate ?? 1) * 100)}
          suffix="%"
          format={{ maximumFractionDigits: 0 }}
          delta={data.allocation.allHardConstraintsPassed ? '通过' : '待调整'}
          deltaLabel="边界 + 权重和 + CVaR"
          deltaTone={data.allocation.allHardConstraintsPassed ? 'positive' : 'negative'}
          tooltip={{ term: 'cvar' }}
          icon={<ShieldCheck className="h-4 w-4" />}
        />
      </div>

      {/* 2-Col Forecasting Grid: Causal Gaussian HMM + Purged CV Return Forecast */}
      <div id="quant-forecast" className="quant-split grid grid-cols-1 xl:grid-cols-2">
        {/* Left: Causal Gaussian HMM + Markov Regime Timeline */}
        <GlassCard variant="default" padding="md" className="flex flex-col justify-between gap-4 min-w-0">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-2 mb-1">
                <Activity className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                <span className="micro-label text-[var(--gold-primary)]">
                  CAUSAL GAUSSIAN HMM · FORWARD FILTERED
                </span>
              </div>
              <h3 className="text-base font-semibold text-[var(--text-primary)]">
                市场状态与转移概率
              </h3>
              <p className="text-xs text-[var(--text-secondary)] mt-0.5">
                以当期及此前的数据估计下一阶段的市场状态。
              </p>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <StatusBadge tone={currentRegimeMeta.tone} size="xs" dot>
                当前：{currentRegimeMeta.labelCn}{' '}
                {data
                  ? `${(data.hmmRegime.currentProbabilities[data.hmmRegime.currentRegime] * 100).toFixed(1)}%`
                  : '96.3%'}
              </StatusBadge>
            </div>
          </div>

          {data ? (
            <EChartContainer
              option={hmmTimelineOption}
              theme={theme}
              height={250}
              ariaLabel="因果高斯 HMM 市场体制概率堆叠面积图"
            />
          ) : (
            <div className="h-[250px] rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] animate-pulse" />
          )}

          {/* 4x4 Markov Transition Matrix Pill Table + Expected Duration */}
          {data && (
            <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="font-semibold text-[var(--text-secondary)]">
                  4×4 马尔可夫状态转移矩阵与预期持续周期
                </span>
                <span className="num-tabular text-[var(--text-tertiary)]">
                  压力体制总概率：
                  <strong className="text-[var(--gold-primary)]">
                    {(data.hmmRegime.stressProbability * 100).toFixed(2)}%
                  </strong>
                </span>
              </div>

              <div className="overflow-x-auto -mx-1 px-1">
                <table className="w-full min-w-[440px] text-[11px] border-collapse">
                  <thead>
                    <tr className="text-[var(--text-tertiary)] border-b border-[var(--border-subtle)]">
                      <th className="py-1.5 pr-2 text-left font-medium">当前 \ 转移至</th>
                      {REGIME_ORDER.map((r) => (
                        <th key={r} className="py-1.5 px-1.5 text-center font-medium">
                          {REGIME_META[r].shortCn}
                        </th>
                      ))}
                      <th className="py-1.5 pl-2 text-right font-medium">预期持续</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]/60">
                    {REGIME_ORDER.map((rowRegime, rIdx) => {
                      const rowVals = data.hmmRegime.transitionMatrix[rIdx] ?? [0.25, 0.25, 0.25, 0.25];
                      const dur = data.hmmRegime.expectedDurationWeeks[rowRegime] ?? 8;
                      return (
                        <tr key={rowRegime}>
                          <td className="py-1.5 pr-2 font-medium text-[var(--text-primary)] whitespace-nowrap">
                            {REGIME_META[rowRegime].labelCn}
                          </td>
                          {REGIME_ORDER.map((colRegime, cIdx) => {
                            const prob = rowVals[cIdx] ?? 0;
                            const isDiag = rIdx === cIdx;
                            return (
                              <td key={colRegime} className="py-1.5 px-1 text-center">
                                <span
                                  className={cn(
                                    'inline-block num-tabular px-1.5 py-0.5 rounded-md min-w-[44px]',
                                    isDiag
                                      ? 'bg-[var(--gold-wash)] text-[var(--gold-bright)] border border-[var(--border-gold)] font-semibold'
                                      : 'bg-[var(--bg-inset)] text-[var(--text-secondary)]'
                                  )}
                                >
                                  {(prob * 100).toFixed(1)}%
                                </span>
                              </td>
                            );
                          })}
                          <td className="py-1.5 pl-2 text-right num-tabular font-semibold text-[var(--text-secondary)] whitespace-nowrap">
                            {dur.toFixed(1)} 周
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </GlassCard>

        {/* Right: Purged CV Elastic Net + LightGBM Return Forecast + Feature Importance */}
        <GlassCard variant="default" padding="md" className="flex flex-col justify-between gap-4 min-w-0">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-2 mb-1">
                <TrendingUp className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                <span className="micro-label text-[var(--gold-primary)]">
                  PURGED CV · ELASTIC NET + LIGHTGBM
                </span>
              </div>
              <h3 className="text-base font-semibold text-[var(--text-primary)]">
                无泄漏交叉验证收益预测与因子贡献
              </h3>
              <p className="text-xs text-[var(--text-secondary)] mt-0.5">
                5 折 Purged Walk-Forward CV（4 周清洗 + 4 周隔离带），集成信号经 BL 信息比率收缩。
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-1.5 shrink-0">
              <StatusBadge tone="sapphire" size="xs" className="num-tabular">
                EN IC +{(data?.returnForecast.elasticNetRankIc ?? 0.059).toFixed(3)}
              </StatusBadge>
              <StatusBadge tone="emerald" size="xs" className="num-tabular">
                LGBM IC +{(data?.returnForecast.lgbmRankIc ?? 0.053).toFixed(3)}
              </StatusBadge>
            </div>
          </div>

          {data ? (
            <EChartContainer
              option={returnForecastOption}
              theme={theme}
              height={245}
              ariaLabel="Elastic Net 与 LightGBM 预期收益对比柱状图"
            />
          ) : (
            <div className="h-[245px] rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] animate-pulse" />
          )}

          {/* Top Feature Importance Mini-Bars */}
          {data && (
            <div className="space-y-2.5 pt-2 border-t border-[var(--border-subtle)]">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-semibold text-[var(--text-secondary)]">
                  核心预测因子重要度（样本外 {data.returnForecast.oosWeeksEvaluated} 周评估）
                </span>
                <StatusBadge tone="emerald" size="xs">
                  Zero Leakage ✓
                </StatusBadge>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-2">
                {data.returnForecast.featureImportances.slice(0, 6).map((fi) => {
                  const pct = Math.min(100, fi.importance * 100);
                  const barFill = Math.min(100, (fi.importance / 0.25) * 100);
                  return (
                    <div key={fi.featureKey} className="space-y-1">
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="text-[var(--text-secondary)] truncate">
                          {fi.labelCn}
                        </span>
                        <span className="num-tabular font-semibold text-[var(--gold-primary)] shrink-0">
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-[var(--bg-inset)] overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all duration-500"
                          style={{
                            width: `${barFill}%`,
                            background: 'var(--gold-gradient)',
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </GlassCard>
      </div>

      {/* 2-Col Risk & Volatility Grid: GARCH/HAR-RV/DCC + Bayesian/LightGBM Behavioral Risk Profiler */}
      <div id="quant-vol" className="quant-split grid grid-cols-1 xl:grid-cols-2">
        {/* Left: GARCH(1,1) + HAR-RV Volatility & DCC-GARCH Dynamic Correlation */}
        <GlassCard variant="default" padding="md" className="flex flex-col justify-between gap-4 min-w-0">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-2 mb-1">
                <Layers className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                <span className="micro-label text-[var(--gold-primary)]">
                  GARCH(1,1) + HAR-RV + DCC-GARCH
                </span>
              </div>
              <h3 className="text-base font-semibold text-[var(--text-primary)]">
                条件波动率融合与 DCC 动态协方差矩阵
              </h3>
              <p className="text-xs text-[var(--text-secondary)] mt-0.5">
                55% GARCH 短期冲击聚集 + 45% HAR-RV 长记忆，叠加 Ledoit-Wolf 收缩保障严格正定。
              </p>
            </div>

            <div className="inline-flex items-center gap-1 p-0.5 rounded-lg bg-[var(--bg-inset)] border border-[var(--border-subtle)] shrink-0">
              <button
                type="button"
                onClick={() => setVolViewMode('vol')}
                className={cn(
                  'px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors',
                  volViewMode === 'vol'
                    ? 'bg-[var(--bg-surface-2)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                )}
              >
                波动率对比
              </button>
              <button
                type="button"
                onClick={() => setVolViewMode('dcc')}
                className={cn(
                  'px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors',
                  volViewMode === 'dcc'
                    ? 'bg-[var(--bg-surface-2)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                )}
              >
                DCC 相关矩阵
              </button>
            </div>
          </div>

          {data ? (
            <EChartContainer
              option={volViewMode === 'vol' ? volCompareOption : dccHeatmapOption}
              theme={theme}
              height={305}
              ariaLabel={
                volViewMode === 'vol'
                  ? 'GARCH 与 HAR-RV 波动率对比图'
                  : 'DCC-GARCH 动态相关性矩阵热力图'
              }
            />
          ) : (
            <div className="h-[305px] rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] animate-pulse" />
          )}

          {/* DCC Persistence & PSD Telemetry Footer */}
          {data && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-[var(--border-subtle)] text-[11px]">
              <div className="rounded-xl bg-[var(--bg-inset)]/80 px-2.5 py-2 border border-[var(--border-subtle)]">
                <div className="text-[var(--text-tertiary)]">DCC 参数 (a / b)</div>
                <div className="num-tabular font-semibold text-[var(--text-primary)] mt-0.5">
                  {data.volCorr.dccA.toFixed(3)} / {data.volCorr.dccB.toFixed(3)}
                </div>
              </div>
              <div className="rounded-xl bg-[var(--bg-inset)]/80 px-2.5 py-2 border border-[var(--border-subtle)]">
                <div className="text-[var(--text-tertiary)]">相关持续性 a+b</div>
                <div className="num-tabular font-semibold text-[var(--gold-primary)] mt-0.5">
                  {data.volCorr.dccPersistence.toFixed(4)}
                </div>
              </div>
              <div className="rounded-xl bg-[var(--bg-inset)]/80 px-2.5 py-2 border border-[var(--border-subtle)]">
                <div className="text-[var(--text-tertiary)]">Ledoit-Wolf 收缩</div>
                <div className="num-tabular font-semibold text-[var(--analytics-sapphire)] mt-0.5">
                  {(data.volCorr.ledoitWolfShrinkage * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-xl bg-[var(--alpha-emerald-soft)] px-2.5 py-2 border border-[color:color-mix(in_srgb,var(--alpha-emerald)_28%,transparent)]">
                <div className="text-[var(--text-secondary)]">PSD 最小特征值</div>
                <div className="num-tabular font-semibold text-[var(--alpha-emerald)] mt-0.5">
                  {data.volCorr.minEigenvalue.toExponential(1)} &gt; 0
                </div>
              </div>
            </div>
          )}
        </GlassCard>

        {/* Right: Bayesian Conjugate Risk DNA + LightGBM Behavioral Panic Profiler */}
        <GlassCard variant="default" padding="md" className="flex flex-col justify-between gap-4 min-w-0">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-2 mb-1">
                <Brain className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                <span className="micro-label text-[var(--gold-primary)]">
                  BAYESIAN POSTERIOR + LIGHTGBM BEHAVIORAL SHAP
                </span>
              </div>
              <h3 className="text-base font-semibold text-[var(--text-primary)]">
                贝叶斯风险后验区间与恐慌行为画像
              </h3>
              <p className="text-xs text-[var(--text-secondary)] mt-0.5">
                Normal-Normal 共轭后验动态收窄风险不确定性，叠加 LightGBM 预测非理性恐慌与追高概率。
              </p>
            </div>
            {data && (
              <StatusBadge tone="emerald" size="xs" className="num-tabular">
                不确定性收窄 −{data.riskProfileMl.uncertaintyShrinkagePct.toFixed(1)}%
              </StatusBadge>
            )}
          </div>

          {data && (
            <div className="space-y-4 flex-1 flex flex-col justify-between">
              {/* Bayesian Prior -> Posterior Credible Interval Track */}
              <div className="rounded-2xl p-4 bg-[var(--bg-inset)]/80 border border-[var(--border-subtle)] space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="font-semibold text-[var(--text-primary)]">
                      贝叶斯后验风险分 μ_post
                    </span>
                    <span className="num-tabular text-base font-bold text-[var(--gold-bright)]">
                      {data.riskProfileMl.posteriorMean.toFixed(1)}
                    </span>
                    <StatusBadge tone="gold" size="xs">
                      {data.riskProfileMl.recommendedTier}
                    </StatusBadge>
                  </div>
                  <div className="text-[11px] num-tabular text-[var(--text-secondary)]">
                    90% 可信区间{' '}
                    <strong className="text-[var(--text-primary)]">
                      [{data.riskProfileMl.credibleInterval90[0].toFixed(1)},{' '}
                      {data.riskProfileMl.credibleInterval90[1].toFixed(1)}]
                    </strong>
                  </div>
                </div>

                {/* Visual 0-100 Credible Band Track */}
                <div className="space-y-1.5">
                  <div className="relative h-4 w-full rounded-full bg-[var(--bg-surface-3)] border border-[var(--border-subtle)] overflow-hidden">
                    {/* Prior 90% wide band */}
                    <div
                      className="absolute top-0 bottom-0 bg-[var(--analytics-sapphire)]/22 border-x border-[var(--analytics-sapphire)]/45"
                      style={{
                        left: `${Math.max(0, data.riskProfileMl.priorMean - 1.645 * data.riskProfileMl.priorStd)}%`,
                        width: `${Math.min(100, 2 * 1.645 * data.riskProfileMl.priorStd)}%`,
                      }}
                    />
                    {/* Posterior 90% credible band */}
                    <div
                      className="absolute top-0.5 bottom-0.5 rounded-full"
                      style={{
                        left: `${Math.max(0, data.riskProfileMl.credibleInterval90[0])}%`,
                        width: `${Math.max(4, data.riskProfileMl.credibleInterval90[1] - data.riskProfileMl.credibleInterval90[0])}%`,
                        background: 'var(--gold-gradient)',
                        opacity: 0.78,
                      }}
                    />
                    {/* Posterior Mean Pin */}
                    <div
                      className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 h-3.5 w-3.5 rounded-full bg-[var(--text-primary)] border-2 border-[var(--gold-primary)] shadow"
                      style={{ left: `${data.riskProfileMl.posteriorMean}%` }}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[10px] num-tabular text-[var(--text-tertiary)]">
                    <span>0 (C1 保守)</span>
                    <span>
                      先验 μ₀={data.riskProfileMl.priorMean.toFixed(1)} (±
                      {(1.645 * data.riskProfileMl.priorStd).toFixed(1)}) → 后验 σ=
                      {data.riskProfileMl.posteriorStd.toFixed(2)}
                    </span>
                    <span>100 (C5 进取)</span>
                  </div>
                </div>
              </div>

              {/* LightGBM Panic-Sell & FOMO Probabilities */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="rounded-xl p-3.5 bg-[var(--bg-surface-2)]/85 border border-[var(--border-subtle)] space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="text-[var(--text-secondary)] font-medium">
                      熊市恐慌卖出概率
                    </span>
                    <StatusBadge
                      tone={data.riskProfileMl.panicSellProb > 0.3 ? 'crimson' : 'emerald'}
                      size="xs"
                      className="num-tabular"
                    >
                      AUC {data.riskProfileMl.panicModelAuc.toFixed(2)}
                    </StatusBadge>
                  </div>
                  <div className="flex items-baseline justify-between">
                    <span className="num-tabular text-xl font-semibold text-[var(--text-primary)]">
                      {(data.riskProfileMl.panicSellProb * 100).toFixed(1)}%
                    </span>
                    <span className="text-[11px] num-tabular text-[var(--text-tertiary)]">
                      Brier {data.riskProfileMl.brierScore.toFixed(4)}
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-[var(--bg-inset)] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-[var(--risk-crimson)] transition-all duration-500"
                      style={{ width: `${Math.min(100, data.riskProfileMl.panicSellProb * 100)}%` }}
                    />
                  </div>
                </div>

                <div className="rounded-xl p-3.5 bg-[var(--bg-surface-2)]/85 border border-[var(--border-subtle)] space-y-2">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="text-[var(--text-secondary)] font-medium">
                      牛市追高冲动 (FOMO)
                    </span>
                    <StatusBadge tone="sapphire" size="xs" className="num-tabular">
                      AUC {data.riskProfileMl.fomoModelAuc.toFixed(2)}
                    </StatusBadge>
                  </div>
                  <div className="flex items-baseline justify-between">
                    <span className="num-tabular text-xl font-semibold text-[var(--text-primary)]">
                      {(data.riskProfileMl.fomoChaseProb * 100).toFixed(1)}%
                    </span>
                    <span className="text-[11px] text-[var(--text-tertiary)]">
                      {data.riskProfileMl.fiduciaryCapTriggered ? '信义上限已触发' : '纪律状态良好'}
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-[var(--bg-inset)] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-[var(--drift-amber)] transition-all duration-500"
                      style={{ width: `${Math.min(100, data.riskProfileMl.fomoChaseProb * 100)}%` }}
                    />
                  </div>
                </div>
              </div>

              {/* Top TreeSHAP Behavioral Drivers */}
              <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-[var(--text-secondary)]">
                    LightGBM TreeSHAP 行为脆弱度归因驱动
                  </span>
                  <span className="text-[var(--text-tertiary)]">绿：降低恐慌 · 红：抬升风险</span>
                </div>
                <div className="space-y-1.5">
                  {data.riskProfileMl.shapDrivers.slice(0, 5).map((drv) => {
                    const isReduces = drv.direction === 'reduces-risk';
                    const widthPct = Math.min(100, (Math.abs(drv.impact) / 0.18) * 100);
                    return (
                      <div
                        key={drv.featureKey}
                        className="flex items-center justify-between gap-3 text-[11px]"
                      >
                        <span className="text-[var(--text-secondary)] truncate w-40 sm:w-48 shrink-0">
                          {drv.featureCn}
                        </span>
                        <div className="flex-1 h-1.5 rounded-full bg-[var(--bg-inset)] overflow-hidden">
                          <div
                            className={cn(
                              'h-full rounded-full transition-all duration-500',
                              isReduces ? 'bg-[var(--alpha-emerald)]' : 'bg-[var(--risk-crimson)]'
                            )}
                            style={{ width: `${widthPct}%` }}
                          />
                        </div>
                        <span
                          className={cn(
                            'num-tabular font-semibold w-12 text-right shrink-0',
                            isReduces ? 'text-[var(--alpha-emerald)]' : 'text-[var(--risk-crimson)]'
                          )}
                        >
                          {drv.impact >= 0 ? '+' : ''}
                          {drv.impact.toFixed(3)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </GlassCard>
      </div>

      {/* Strategy Comparison: CVXPY Hard-CVaR vs HRP vs Regime Meta-Allocator */}
      {data && (
        <GlassCard id="quant-models" variant="gold-accent" padding="none" className="space-y-5">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="flex items-center gap-2 mb-1">
                <GitBranch className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                <span className="micro-label text-[var(--gold-primary)]">
                  CVXPY HARD-CVAR × HRP × REGIME META-ALLOCATOR
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-base sm:text-lg font-semibold text-[var(--text-primary)]">
                  多策略凸优化权重对照与 HRP 层次聚类谱系
                </h3>
                <StatusBadge tone="emerald" size="xs" dot>
                  Rockafellar-Uryasev CVaR 硬约束 100% 合规
                </StatusBadge>
              </div>
            </div>

            <GoldButton
              variant="primary"
              size="sm"
              loading={isAdopting}
              disabled={!canAdoptMeta}
              leftIcon={<CheckCircle2 className="h-4 w-4" />}
              onClick={() => void handleAdoptMetaWeights()}
              className="self-start lg:self-center shrink-0"
            >
              采纳为目标配置方案（非实盘交易）
            </GoldButton>
          </div>

          {/* 4 Strategy Summary Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
            {STRATEGY_ORDER.map((sid) => {
              const strat = data.allocation.strategies[sid];
              const isMeta = sid === 'regime_meta';
              return (
                <div
                  key={sid}
                  className={cn(
                    'rounded-2xl p-3.5 border space-y-2.5 transition-colors',
                    isMeta
                      ? 'bg-[var(--gold-wash)]/55 border-[var(--border-gold-strong)]'
                      : 'bg-[var(--bg-inset)]/75 border-[var(--border-subtle)]'
                  )}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={cn(
                        'text-xs font-semibold whitespace-nowrap',
                        isMeta ? 'text-[var(--gold-bright)]' : 'text-[var(--text-primary)]'
                      )}
                    >
                      {STRATEGY_SHORT_LABELS[sid]}
                    </span>
                    <StatusBadge
                      tone={strat.hardConstraintsPassed ? 'emerald' : 'crimson'}
                      size="xs"
                    >
                      {strat.hardConstraintsPassed ? 'CVaR ✓' : '超限'}
                    </StatusBadge>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[11px] num-tabular">
                    <div>
                      <div className="text-[var(--text-tertiary)]">预期收益</div>
                      <div className="font-semibold text-[var(--alpha-emerald)]">
                        {formatPercent(strat.expectedReturn)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[var(--text-tertiary)]">年化波动</div>
                      <div className="font-semibold text-[var(--text-primary)]">
                        {formatPercent(strat.volatility)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[var(--text-tertiary)]">组合夏普</div>
                      <div className="font-semibold text-[var(--gold-primary)]">
                        {formatNumber(strat.sharpe, 2)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[var(--text-tertiary)]">95% CVaR</div>
                      <div
                        className={cn(
                          'font-semibold',
                          strat.hardConstraintsPassed
                            ? 'text-[var(--text-primary)]'
                            : 'text-[var(--risk-crimson)]'
                        )}
                      >
                        {(strat.cvar95 * 100).toFixed(2)}%
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* 4-Strategy Weight Comparison Bar Chart */}
          <EChartContainer
            option={strategyWeightsOption}
            theme={theme}
            height={255}
            ariaLabel="体制元配置器、BL-CVXPY、HRP 与 60/40 权重对比柱状图"
          />

          {/* HRP Hierarchical Asset Cluster Order Pills */}
          <div className="pt-3 border-t border-[var(--border-subtle)] space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-[var(--text-secondary)]">
                HRP 层次风险平价准对角化聚类簇（无需协方差求逆）
              </span>
              <span className="text-[11px] text-[var(--text-tertiary)] num-tabular">
                叶序：{data.allocation.hrpClusterOrder.map((id) => ASSET_MAP[id].ticker).join(' → ')}
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-2.5">
              {data.allocation.hrpClusterGroups.map((grp) => (
                <div
                  key={grp.clusterNameCn}
                  className="rounded-xl p-3 bg-[var(--bg-inset)]/80 border border-[var(--border-subtle)] space-y-2"
                >
                  <div className="text-[11px] font-semibold text-[var(--gold-primary)]">
                    {grp.clusterNameCn}
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {grp.assets.map((aid: AssetId) => {
                      const a = ASSET_MAP[aid];
                      return (
                        <span
                          key={aid}
                          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10.5px] font-medium num-tabular bg-[var(--bg-surface-2)] border border-[var(--border-default)] text-[var(--text-primary)]"
                        >
                          <span
                            className="h-1.5 w-1.5 rounded-full"
                            style={{ background: getAssetColor(aid, theme) }}
                          />
                          {a.ticker}
                        </span>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </GlassCard>
      )}

      {/* 156-Week Out-of-Sample Walk-Forward Backtest & Scorecard */}
      {data && (
        <GlassCard variant="default" padding="lg" className="space-y-5">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="flex items-center gap-2 mb-1">
                <LineChart className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                <span className="micro-label text-[var(--gold-primary)]">
                  POINT-IN-TIME WALK-FORWARD BACKTEST · 156 WEEKS
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-base sm:text-lg font-semibold text-[var(--text-primary)]">
                  156 周样本外滚动回测净值与水下回撤验证
                </h3>
                <StatusBadge tone="emerald" size="xs" dot>
                  {data.walkForward.rebalanceCount} 次滚动重拟合 · 零前视偏差
                </StatusBadge>
              </div>
              <p className="text-xs text-[var(--text-secondary)] mt-0.5">
                每期仅使用截至当周的 Point-in-Time 历史数据滚动估计 HMM / Elastic Net / GARCH / DCC / CVXPY，真实扣除买卖价差与滑点成本。
              </p>
            </div>
            <GoldButton
              variant="ghost"
              size="xs"
              rightIcon={<ArrowRight className="h-3.5 w-3.5" />}
              onClick={() => setActivePage('simulation')}
              className="self-start md:self-center shrink-0"
            >
              前往动态闭环仿真
            </GoldButton>
          </div>

          <EChartContainer
            option={walkForwardChartOption}
            theme={theme}
            height={385}
            ariaLabel="156周样本外滚动回测净值与水下回撤双图"
          />

          {/* Institutional Performance Scorecard Table */}
          <div className="overflow-x-auto -mx-1 px-1 pt-2 border-t border-[var(--border-subtle)]">
            <table className="w-full min-w-[780px] text-left border-collapse">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[11px] font-semibold uppercase tracking-wider text-[var(--text-tertiary)]">
                  <th className="py-2.5 pr-3">量化策略模型</th>
                  <th className="py-2.5 px-2.5 text-right">年化收益</th>
                  <th className="py-2.5 px-2.5 text-right">年化波动</th>
                  <th className="py-2.5 px-2.5 text-right">夏普比率</th>
                  <th className="py-2.5 px-2.5 text-right">索提诺</th>
                  <th className="py-2.5 px-2.5 text-right">DSR 检验</th>
                  <th className="py-2.5 px-2.5 text-right">最大回撤</th>
                  <th className="py-2.5 px-2.5 text-right">Calmar</th>
                  <th className="py-2.5 px-2.5 text-right">年化换手</th>
                  <th className="py-2.5 pl-2.5 text-right">摩擦成本</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)] text-xs">
                {data.walkForward.scorecard.map((row) => {
                  const isMeta = row.strategyId === 'regime_meta';
                  return (
                    <tr
                      key={row.strategyId}
                      className={cn(
                        'transition-colors',
                        isMeta
                          ? 'bg-[var(--gold-wash)]/45 hover:bg-[var(--gold-wash)]/65'
                          : 'hover:bg-[var(--bg-surface-3)]/50'
                      )}
                    >
                      <td className="py-3 pr-3">
                        <div className="flex items-center gap-2">
                          <span
                            className="h-2.5 w-2.5 rounded-full shrink-0"
                            style={{
                              background:
                                row.strategyId === 'regime_meta'
                                  ? tokens.goldPrimary
                                  : row.strategyId === 'bl_cvxpy'
                                    ? tokens.sapphire
                                    : row.strategyId === 'hrp'
                                      ? tokens.emerald
                                      : tokens.crimson,
                            }}
                          />
                          <span
                            className={cn(
                              'font-semibold whitespace-nowrap',
                              isMeta ? 'text-[var(--gold-bright)]' : 'text-[var(--text-primary)]'
                            )}
                          >
                            {STRATEGY_SHORT_LABELS[row.strategyId] ?? row.nameCn}
                          </span>
                          {isMeta && (
                            <StatusBadge tone="gold" size="xs">
                              最优夏普
                            </StatusBadge>
                          )}
                        </div>
                      </td>
                      <td className="py-3 px-2.5 text-right num-tabular font-semibold text-[var(--alpha-emerald)]">
                        {formatPercent(row.annualReturn)}
                      </td>
                      <td className="py-3 px-2.5 text-right num-tabular text-[var(--text-secondary)]">
                        {formatPercent(row.annualVolatility)}
                      </td>
                      <td className="py-3 px-2.5 text-right num-tabular font-semibold text-[var(--gold-primary)]">
                        {formatNumber(row.sharpe, 2)}
                      </td>
                      <td className="py-3 px-2.5 text-right num-tabular text-[var(--text-primary)]">
                        {formatNumber(row.sortino, 2)}
                      </td>
                      <td className="py-3 px-2.5 text-right num-tabular font-semibold text-[var(--alpha-emerald)]">
                        {formatNumber(row.deflatedSharpeRatio, 3)}
                      </td>
                      <td className="py-3 px-2.5 text-right num-tabular font-medium text-[var(--risk-crimson)]">
                        {formatPercent(row.maxDrawdown)}
                      </td>
                      <td className="py-3 px-2.5 text-right num-tabular text-[var(--text-primary)]">
                        {formatNumber(row.calmar, 2)}
                      </td>
                      <td className="py-3 px-2.5 text-right num-tabular text-[var(--text-secondary)]">
                        {(row.annualTurnover * 100).toFixed(0)}%
                      </td>
                      <td className="py-3 pl-2.5 text-right num-tabular text-[var(--text-tertiary)]">
                        {row.costDragBps.toFixed(1)} bps
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </GlassCard>
      )}
    </div>
  );
};

export default QuantMlLabPage;
