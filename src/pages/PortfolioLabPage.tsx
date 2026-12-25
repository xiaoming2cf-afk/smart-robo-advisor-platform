import { SectionIndex } from '@/components/layout/WorkspaceSections';
import { Button } from '@/components/ui/button';
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuLabel,
  DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { motion } from 'motion/react';
import { toast } from 'sonner';
import type { ECElementEvent, EChartsOption } from 'echarts';
import {
  Activity,
  ArrowRight,
  Box,
  CheckCircle2,
  ChevronDown,
  Columns2,
  Compass,
  Grid3X3,
  Layers,
  Percent,
  RotateCcw,
  Scale,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Target,
  TrendingUp,
} from 'lucide-react';
import { cn, SPRING_TACTILE } from '@/lib/cn';
import {
  ASSETS,
  ASSET_IDS,
  ASSET_MAP,
  CORRELATION_MATRIX,
  PERSONA_MAP,
  RISK_FREE_RATE,
  TRADITIONAL_ACTIVE_TER,
} from '@/data/assets';
import { computePortfolioMetrics, computeRiskContributions } from '@/quant';
import { useWealthStore } from '@/store/useWealthStore';
import type {
  AssetId,
  FrontierPoint,
  PortfolioMetrics,
  StrategyEngine,
  WeightMap,
} from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  KpiMetric,
  LuxurySlider,
  MetricTooltip,
  SectionHeader,
  StatusBadge,
} from '@/components/ui';
import {
  EChartContainer,
  FrontierSurface3D,
  createVerticalGradient,
  formatBps,
  formatNumber,
  formatPercent,
  getAssetColor,
  getChartTheme,
  renderLuxuryTooltipHtml,
  type BeaconKind,
} from '@/components/viz';

type StrategyViewKey = 'current' | 'maxSharpe' | 'black-litterman' | 'risk-parity';
type FrontierDisplayMode = 'split' | '2d' | '3d';

interface StrategyTabSpec {
  key: StrategyViewKey;
  labelCn: string;
  shortCn: string;
  tagEn: string;
  descriptionCn: string;
  engineTarget?: StrategyEngine;
}

const STRATEGY_TABS: readonly StrategyTabSpec[] = [
  {
    key: 'current',
    labelCn: '当前持仓',
    shortCn: '当前持仓',
    tagEn: 'CURRENT',
    descriptionCn: '账户实际持仓现状（含历史涨跌漂移）',
  },
  {
    key: 'maxSharpe',
    labelCn: 'Markowitz 最大夏普',
    shortCn: '最大夏普 MVO',
    tagEn: 'MAX SHARPE',
    descriptionCn: '有效前沿切点最优组合，单位波动率收益最大化',
    engineTarget: 'mvo',
  },
  {
    key: 'black-litterman',
    labelCn: 'Black-Litterman 观点优化',
    shortCn: 'Black-Litterman',
    tagEn: 'BL MACRO',
    descriptionCn: '市场均衡先验叠加主观宏观观点与置信度贝叶斯后验求解',
    engineTarget: 'black-litterman',
  },
  {
    key: 'risk-parity',
    labelCn: '风险平价 (ERC)',
    shortCn: '风险平价 ERC',
    tagEn: 'ALL-WEATHER',
    descriptionCn: '全天候等风险贡献模型，均衡跨周期风险预算',
    engineTarget: 'risk-parity',
  },
];

const BENCHMARK_6040_WEIGHTS: WeightMap = {
  US_EQ: 0.42,
  US_TECH: 0.12,
  CN_A: 0.06,
  HK_TECH: 0,
  DEV_INTL: 0,
  US_BOND: 0.28,
  CN_BOND: 0.1,
  GOLD: 0,
  REITS: 0,
  CASH: 0.02,
};

function getCorrelationInsight(r: number): {
  label: string;
  highlight: 'emerald' | 'sapphire' | 'gold' | 'crimson';
} {
  if (r >= 0.999) {
    return { label: '资产自身完全相关', highlight: 'gold' };
  }
  if (r <= -0.1) {
    return { label: '负相关避险对冲 · 显著平滑组合回撤', highlight: 'emerald' };
  }
  if (r < 0.25) {
    return { label: '极低相关性 · 核心跨资产分散收益源', highlight: 'sapphire' };
  }
  if (r < 0.6) {
    return { label: '中度协同 · 跨区域结构性分散', highlight: 'gold' };
  }
  return { label: '高度正相关 · 需控制同源风险集中度', highlight: 'crimson' };
}

function getRiskTierFromScore(score: number): { code: string; nameCn: string } {
  if (score <= 20) return { code: 'C1', nameCn: '资本保全型' };
  if (score <= 40) return { code: 'C2', nameCn: '稳健收益型' };
  if (score <= 60) return { code: 'C3', nameCn: '均衡配置型' };
  if (score <= 80) return { code: 'C4', nameCn: '积极成长型' };
  return { code: 'C5', nameCn: '全球进取型' };
}

export const PortfolioLabPage: React.FC = () => {
  const theme = useWealthStore((s) => s.theme);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const activeEngine = useWealthStore((s) => s.activeEngine);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const riskDnaOverrideScore = useWealthStore((s) => s.riskDnaOverrideScore);
  const effectiveRiskScore = useWealthStore((s) => s.effectiveRiskScore);
  const currentWeights = useWealthStore((s) => s.currentWeights);
  const targetWeights = useWealthStore((s) => s.targetWeights);
  const currentMetrics = useWealthStore((s) => s.currentMetrics);
  const mvoResult = useWealthStore((s) => s.mvoResult);
  const blViews = useWealthStore((s) => s.blViews);
  const blResult = useWealthStore((s) => s.blResult);
  const riskParityResult = useWealthStore((s) => s.riskParityResult);

  const setActiveEngine = useWealthStore((s) => s.setActiveEngine);
  const setRiskDnaOverrideScore = useWealthStore((s) => s.setRiskDnaOverrideScore);
  const applyTargetWeights = useWealthStore((s) => s.applyTargetWeights);
  const submitUnifiedProposalFlow = useWealthStore((s) => s.submitUnifiedProposalFlow);
  const updateBlView = useWealthStore((s) => s.updateBlView);
  const resetBlViews = useWealthStore((s) => s.resetBlViews);
  const setActivePage = useWealthStore((s) => s.setActivePage);

  // Sync default strategy selection to store's active engine
  const [selectedStrategy, setSelectedStrategy] = useState<StrategyViewKey>(() => {
    if (activeEngine === 'black-litterman') return 'black-litterman';
    if (activeEngine === 'risk-parity') return 'risk-parity';
    return 'maxSharpe';
  });
  const [customFrontierPoint, setCustomFrontierPoint] = useState<FrontierPoint | null>(null);
  const [frontierDisplayMode, setFrontierDisplayMode] = useState<FrontierDisplayMode>('2d');
  const [activeViewIndex, setActiveViewIndex] = useState<number | null>(0);
  const [riskChartCompare6040, setRiskChartCompare6040] = useState(false);

  // Clear sampled frontier point when client persona changes
  useEffect(() => {
    setCustomFrontierPoint(null);
  }, [activePersonaId]);

  const tokens = useMemo(() => getChartTheme(theme), [theme]);
  const persona = PERSONA_MAP[activePersonaId];
  const effectiveTier = useMemo(
    () => getRiskTierFromScore(effectiveRiskScore),
    [effectiveRiskScore]
  );

  // Evaluate BL posterior weights on standard CMA metrics as well for fair cross-strategy comparison
  const blCmaMetrics = useMemo(
    () => computePortfolioMetrics(blResult.posteriorWeights),
    [blResult.posteriorWeights]
  );

  // Active strategy resolution (supports clicked custom frontier point preview)
  const activeSelection = useMemo<{
    labelCn: string;
    subtitleCn: string;
    weights: WeightMap;
    metrics: PortfolioMetrics;
    engineForStore: StrategyEngine;
    isCustomFrontier: boolean;
  }>(() => {
    if (customFrontierPoint) {
      return {
        labelCn: `有效前沿自定义档位 (σ ${(customFrontierPoint.volatility * 100).toFixed(1)}%)`,
        subtitleCn: '点击有效前沿曲线即时采样的帕累托最优权重配置',
        weights: customFrontierPoint.weights,
        metrics: computePortfolioMetrics(customFrontierPoint.weights),
        engineForStore: 'mvo',
        isCustomFrontier: true,
      };
    }
    switch (selectedStrategy) {
      case 'current':
        return {
          labelCn: '当前持仓 (Current Holdings)',
          subtitleCn: '当前真实持仓市值权重与风险绩效基准',
          weights: currentWeights,
          metrics: currentMetrics,
          engineForStore: activeEngine,
          isCustomFrontier: false,
        };
      case 'black-litterman':
        return {
          labelCn: 'Black-Litterman 观点优化',
          subtitleCn: `已启用 ${blResult.activeViewCount} 项宏观观点 · 后验贝叶斯均衡求解`,
          weights: blResult.posteriorWeights,
          metrics: blResult.metrics,
          engineForStore: 'black-litterman',
          isCustomFrontier: false,
        };
      case 'risk-parity':
        return {
          labelCn: '风险平价 (Risk Parity ERC)',
          subtitleCn: `全天候风险预算均衡 · 分散化比率 ${riskParityResult.metrics.diversificationRatio.toFixed(2)}×`,
          weights: riskParityResult.weights,
          metrics: riskParityResult.metrics,
          engineForStore: 'risk-parity',
          isCustomFrontier: false,
        };
      case 'maxSharpe':
      default:
        return {
          labelCn: 'Markowitz 最大夏普 (Max Sharpe)',
          subtitleCn: '有效前沿切点最优夏普组合，长期资本市场假设最优效率点',
          weights: mvoResult.maxSharpeWeights,
          metrics: mvoResult.maxSharpeMetrics,
          engineForStore: 'mvo',
          isCustomFrontier: false,
        };
    }
  }, [
    customFrontierPoint,
    selectedStrategy,
    currentWeights,
    currentMetrics,
    activeEngine,
    blResult,
    riskParityResult,
    mvoResult,
  ]);

  const handleSelectStrategy = useCallback(
    (key: StrategyViewKey) => {
      setCustomFrontierPoint(null);
      setSelectedStrategy(key);
      if (key === 'maxSharpe') setActiveEngine('mvo');
      else if (key === 'black-litterman') setActiveEngine('black-litterman');
      else if (key === 'risk-parity') setActiveEngine('risk-parity');
    },
    [setActiveEngine]
  );

  const handleAdoptStrategy = useCallback(async () => {
    const flow = await submitUnifiedProposalFlow({
      reason: `组合分析采纳「${activeSelection.labelCn}」目标配置方案（非实盘交易）`,
    });
    if (!flow.ok) {
      toast.error('未通过统一提案审核确认流程，禁止旁路采纳', {
        description: flow.messageCn,
      });
      return;
    }
    applyTargetWeights(activeSelection.weights, activeSelection.engineForStore);
    toast.success(`已通过审核确认并采纳「${activeSelection.labelCn}」为目标配置（非实盘交易）`, {
      description: `${flow.messageCn} · 预期年化 ${formatPercent(activeSelection.metrics.expectedReturn)} · 夏普 ${formatNumber(activeSelection.metrics.sharpe, 2)}`,
      action: {
        label: '前往组合调整',
        onClick: () => setActivePage('rebalance'),
      },
    });
  }, [activeSelection, applyTargetWeights, submitUnifiedProposalFlow, setActivePage]);

  // Memoized props for FrontierSurface3D so WebGL context never needlessly resets
  const frontierPoints3D = useMemo(
    () =>
      mvoResult.frontier.map((p) => ({
        volatility: p.volatility,
        expectedReturn: p.expectedReturn,
        sharpe: p.sharpe,
      })),
    [mvoResult.frontier]
  );

  const currentPoint3D = useMemo(
    () => ({
      volatility: currentMetrics.volatility,
      expectedReturn: currentMetrics.expectedReturn,
      sharpe: currentMetrics.sharpe,
    }),
    [currentMetrics.volatility, currentMetrics.expectedReturn, currentMetrics.sharpe]
  );

  const maxSharpePoint3D = useMemo(
    () => ({
      volatility: mvoResult.maxSharpeMetrics.volatility,
      expectedReturn: mvoResult.maxSharpeMetrics.expectedReturn,
      sharpe: mvoResult.maxSharpeMetrics.sharpe,
    }),
    [
      mvoResult.maxSharpeMetrics.volatility,
      mvoResult.maxSharpeMetrics.expectedReturn,
      mvoResult.maxSharpeMetrics.sharpe,
    ]
  );

  const blPoint3D = useMemo(
    () => ({
      volatility: blResult.metrics.volatility,
      expectedReturn: blResult.metrics.expectedReturn,
      sharpe: blResult.metrics.sharpe,
    }),
    [blResult.metrics.volatility, blResult.metrics.expectedReturn, blResult.metrics.sharpe]
  );

  const rpPoint3D = useMemo(
    () => ({
      volatility: riskParityResult.metrics.volatility,
      expectedReturn: riskParityResult.metrics.expectedReturn,
      sharpe: riskParityResult.metrics.sharpe,
    }),
    [
      riskParityResult.metrics.volatility,
      riskParityResult.metrics.expectedReturn,
      riskParityResult.metrics.sharpe,
    ]
  );

  const handleSelectBeacon3D = useCallback(
    (kind: BeaconKind) => {
      if (kind === 'current') handleSelectStrategy('current');
      else if (kind === 'maxSharpe') handleSelectStrategy('maxSharpe');
      else if (kind === 'blackLitterman') handleSelectStrategy('black-litterman');
      else if (kind === 'riskParity') handleSelectStrategy('risk-parity');
    },
    [handleSelectStrategy]
  );

  // Efficient frontier and its underlying strategy points
  const frontier2DOption = useMemo<EChartsOption>(() => {
    const isDark = theme === 'dark';
    const dimensions = ['波动率 (%)', '收益率 (%)', '夏普比率'];
    const scatterData = mvoResult.randomPortfolios.map((p) => [
      Number((p.volatility * 100).toFixed(3)),
      Number((p.expectedReturn * 100).toFixed(3)),
      Number(p.sharpe.toFixed(3)),
    ]);

    const frontierLineData = mvoResult.frontier.map((p, idx) => ({
      value: [
        Number((p.volatility * 100).toFixed(3)),
        Number((p.expectedReturn * 100).toFixed(3)),
        Number(p.sharpe.toFixed(3)),
        idx,
      ],
    }));

    const markers = [
      {
        id: 'current',
        name: '当前持仓',
        subtitle: 'Current Holdings',
        vol: currentMetrics.volatility * 100,
        ret: currentMetrics.expectedReturn * 100,
        sharpe: currentMetrics.sharpe,
        color: tokens.crimson,
        symbol: 'diamond',
        size: selectedStrategy === 'current' && !customFrontierPoint ? 15 : 12,
      },
      {
        id: 'gmvp',
        name: '最小方差',
        subtitle: 'Global Minimum Variance',
        vol: mvoResult.minVarMetrics.volatility * 100,
        ret: mvoResult.minVarMetrics.expectedReturn * 100,
        sharpe: mvoResult.minVarMetrics.sharpe,
        color: isDark ? '#94A3B8' : '#64748B',
        symbol: 'circle',
        size: 11,
      },
      {
        id: 'maxSharpe',
        name: '最大夏普',
        subtitle: 'Markowitz Tangent Peak',
        vol: mvoResult.maxSharpeMetrics.volatility * 100,
        ret: mvoResult.maxSharpeMetrics.expectedReturn * 100,
        sharpe: mvoResult.maxSharpeMetrics.sharpe,
        color: tokens.goldPrimary,
        symbol: 'circle',
        size: selectedStrategy === 'maxSharpe' && !customFrontierPoint ? 15 : 12,
      },
      {
        id: 'black-litterman',
        name: 'Black-Litterman',
        subtitle: `${blResult.activeViewCount}项宏观观点后验`,
        vol: blResult.metrics.volatility * 100,
        ret: blResult.metrics.expectedReturn * 100,
        sharpe: blResult.metrics.sharpe,
        color: tokens.sapphire,
        symbol: 'circle',
        size: selectedStrategy === 'black-litterman' && !customFrontierPoint ? 15 : 12,
      },
      {
        id: 'risk-parity',
        name: '风险平价',
        subtitle: '全天候等风险贡献',
        vol: riskParityResult.metrics.volatility * 100,
        ret: riskParityResult.metrics.expectedReturn * 100,
        sharpe: riskParityResult.metrics.sharpe,
        color: tokens.emerald,
        symbol: 'circle',
        size: selectedStrategy === 'risk-parity' && !customFrontierPoint ? 15 : 12,
      },
    ];

    const allVols = [
      ...scatterData.map((d) => d[0]),
      ...mvoResult.frontier.map((p) => p.volatility * 100),
      ...markers.map((m) => m.vol),
    ];
    const allRets = [
      ...scatterData.map((d) => d[1]),
      ...mvoResult.frontier.map((p) => p.expectedReturn * 100),
      ...markers.map((m) => m.ret),
    ];

    const xMin = Math.max(0, Math.floor(Math.min(...allVols) / 3) * 3);
    const xMax = Math.ceil((Math.max(...allVols) + 1.2) / 3) * 3;
    const yMin = Math.max(0, Math.floor((Math.min(...allRets) - 0.5) / 2) * 2);
    const yMax = Math.ceil((Math.max(...allRets) + 0.8) / 2) * 2;

    const activeMarker = customFrontierPoint
      ? {
          name: '前沿选中点',
          subtitle: '已选有效前沿点',
          vol: customFrontierPoint.volatility * 100,
          ret: customFrontierPoint.expectedReturn * 100,
          sharpe: customFrontierPoint.sharpe,
          color: tokens.goldBright,
        }
      : markers.find((m) => m.id === selectedStrategy) ?? markers[2];

    return {
      grid: {
        left: 56,
        right: 26,
        top: 32,
        bottom: 48,
      },
      tooltip: {
        trigger: 'item',
        formatter: (params: unknown) => {
          const p = params as {
            seriesName?: string;
            data?: {
              name?: string;
              subtitle?: string;
              value?: number[];
              markerColor?: string;
            } | number[];
          };
          const rawVal = Array.isArray(p.data) ? p.data : p.data?.value;
          if (!rawVal || rawVal.length < 2) return '';
          const vol = rawVal[0];
          const ret = rawVal[1];
          const sharpe = rawVal[2] ?? (ret / 100 - RISK_FREE_RATE) / Math.max(vol / 100, 0.001);

          const isAnchor = !Array.isArray(p.data) && Boolean(p.data?.name);
          const title = isAnchor
            ? (p.data as { name: string }).name
            : p.seriesName === '有效前沿曲线'
              ? 'Markowitz 有效前沿点'
              : '可行多资产组合样本';
          const subtitle = isAnchor
            ? (p.data as { subtitle?: string }).subtitle
            : p.seriesName === '有效前沿曲线'
              ? '点击即可预览并采纳该风险档位权重'
              : '满足单资产盒约束的可行组合';

          return renderLuxuryTooltipHtml({
            theme,
            title,
            subtitle,
            badge: `SHARPE ${formatNumber(sharpe, 2)}`,
            rows: [
              {
                label: '预期年化收益 μ',
                value: `${ret.toFixed(2)}%`,
                highlight: 'emerald',
                bold: true,
              },
              {
                label: '年化波动率 σ',
                value: `${vol.toFixed(2)}%`,
                bold: true,
              },
              {
                label: '超额收益 (μ − Rf)',
                value: `+${(ret - RISK_FREE_RATE * 100).toFixed(2)}%`,
                highlight: 'gold',
              },
            ],
          });
        },
      },
      xAxis: {
        type: 'value',
        name: '年化波动率 σ (%)',
        nameLocation: 'middle',
        nameGap: 30,
        nameTextStyle: {
          color: tokens.textSecondary,
          fontSize: 12,
          fontFamily: tokens.fontSans,
        },
        min: xMin,
        max: xMax,
        interval: 3,
        axisLine: { lineStyle: { color: tokens.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontSans,
          fontSize: 12,
          formatter: '{value}%',
        },
        splitLine: { lineStyle: { color: tokens.gridLine, type: 'dashed' } },
      },
      yAxis: {
        type: 'value',
        name: '预期年化收益 μ (%)',
        nameTextStyle: {
          color: tokens.textSecondary,
          fontSize: 12,
          fontFamily: tokens.fontSans,
          padding: [0, 0, 4, 24],
        },
        min: yMin,
        max: yMax,
        interval: 2,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontSans,
          fontSize: 12,
          formatter: '{value}%',
        },
        splitLine: { lineStyle: { color: tokens.gridLine } },
      },
      series: [
        {
          name: '可行组合密度云',
          dimensions,
          type: 'scatter',
          symbolSize: 5,
          data: scatterData,
          itemStyle: {
            color: (params: { data?: unknown }) => {
              const arr = params.data as number[] | undefined;
              const s = arr?.[2] ?? 0.3;
              if (s > 0.45) {
                return isDark ? 'rgba(141, 153, 255, 0.34)' : 'rgba(72, 70, 248, 0.34)';
              }
              return isDark ? 'rgba(148, 163, 184, 0.24)' : 'rgba(100, 116, 139, 0.25)';
            },
          },
          z: 1,
        },
        {
          name: '有效前沿曲线',
          dimensions,
          type: 'line',
          smooth: 0.35,
          showSymbol: true,
          symbol: 'circle',
          symbolSize: 5,
          cursor: 'pointer',
          data: frontierLineData,
          lineStyle: {
            width: 3,
            color: tokens.goldPrimary,
            shadowColor: isDark ? 'rgba(141, 153, 255, 0.55)' : 'rgba(72, 70, 248, 0.28)',
            shadowBlur: 4,
          },
          itemStyle: {
            color: tokens.goldBright,
            borderColor: tokens.bgSurface2,
            borderWidth: 1,
            opacity: 0.72,
          },
          emphasis: {
            scale: 1.8,
            itemStyle: {
              opacity: 1,
              color: tokens.goldBright,
              borderColor: tokens.goldPrimary,
              borderWidth: 2,
            },
          },
          areaStyle: {
            color: createVerticalGradient(
              isDark ? 'rgba(141, 153, 255, 0.14)' : 'rgba(72, 70, 248, 0.11)',
              'rgba(141, 153, 255, 0.0)'
            ),
          },
          z: 3,
        },
        {
          name: '核心策略锚点',
          dimensions,
          type: 'scatter',
          cursor: 'pointer',
          z: 6,
          labelLayout: {
            moveOverlap: 'shiftY',
          },
          data: markers.map((m) => ({
            id: m.id,
            name: m.name,
            subtitle: m.subtitle,
            value: [Number(m.vol.toFixed(3)), Number(m.ret.toFixed(3)), Number(m.sharpe.toFixed(3))],
            symbol: m.symbol,
            symbolSize: m.size,
            itemStyle: {
              color: m.color,
              borderColor: tokens.bgSurface2,
              borderWidth: 2,
              shadowColor: m.color,
              shadowBlur: 3,
            },
            label: {
              show: true,
              formatter: m.name,
              position:
                m.id === 'gmvp'
                  ? 'bottom'
                  : m.id === 'current'
                    ? 'bottom'
                    : m.id === 'risk-parity'
                      ? 'right'
                      : 'top',
              distance: 8,
              color: tokens.textPrimary,
              fontSize: 12,
              fontWeight: 600,
              fontFamily: tokens.fontSans,
              backgroundColor: isDark ? 'rgba(11, 15, 24, 0.78)' : 'rgba(255, 255, 255, 0.88)',
              borderRadius: 3,
              padding: [2, 6],
            },
          })),
        },
        {
          name: '选中策略',
          dimensions,
          type: 'effectScatter',
          rippleEffect: {
            brushType: 'stroke',
            scale: 3.1,
            period: 3.8,
          },
          symbolSize: 13,
          z: 7,
          data: [
            {
              name: activeMarker.name,
              subtitle: activeMarker.subtitle,
              value: [
                Number(activeMarker.vol.toFixed(3)),
                Number(activeMarker.ret.toFixed(3)),
                Number(activeMarker.sharpe.toFixed(3)),
              ],
              itemStyle: {
                color: activeMarker.color,
                shadowBlur: 3,
                shadowColor: activeMarker.color,
              },
            },
          ],
        },
      ],
    };
  }, [
    theme,
    tokens,
    mvoResult,
    currentMetrics,
    blResult,
    riskParityResult,
    selectedStrategy,
    customFrontierPoint,
  ]);

  const handleFrontier2DClick = useCallback(
    (params: ECElementEvent) => {
      if (params.seriesName === '有效前沿曲线') {
        const idx = params.dataIndex;
        const point = mvoResult.frontier[idx];
        if (point) {
          setCustomFrontierPoint(point);
        }
        return;
      }
      if (params.seriesName === '核心策略锚点') {
        const dataObj = params.data as { id?: string } | undefined;
        if (!dataObj?.id) return;
        if (dataObj.id === 'current') handleSelectStrategy('current');
        else if (dataObj.id === 'maxSharpe') handleSelectStrategy('maxSharpe');
        else if (dataObj.id === 'black-litterman') handleSelectStrategy('black-litterman');
        else if (dataObj.id === 'risk-parity') handleSelectStrategy('risk-parity');
        else if (dataObj.id === 'gmvp' && mvoResult.frontier[0]) {
          setCustomFrontierPoint(mvoResult.frontier[0]);
        }
      }
    },
    [mvoResult.frontier, handleSelectStrategy]
  );

  // 10×10 Asset Correlation Matrix Heatmap ECharts Option
  const correlationHeatmapOption = useMemo<EChartsOption>(() => {
    const isDark = theme === 'dark';
    const tickers = ASSETS.map((a) => a.ticker);
    const data: Array<{
      value: [number, number, number];
      label: { color: string };
    }> = [];
    for (let i = 0; i < CORRELATION_MATRIX.length; i++) {
      for (let j = 0; j < CORRELATION_MATRIX[i].length; j++) {
        const val = Number(CORRELATION_MATRIX[i][j].toFixed(2));
        const cellTextColor = isDark
          ? val >= 0.65
            ? '#07090E'
            : '#E2E8F0'
          : val >= 0.72 || val <= -0.15
            ? '#FFFFFF'
            : '#0F141F';
        // Flip y-index so diagonal runs top-left -> bottom-right naturally
        data.push({
          value: [j, ASSETS.length - 1 - i, val],
          label: { color: cellTextColor },
        });
      }
    }
    const yTickers = [...tickers].reverse();

    return {
      grid: {
        left: 48,
        right: 10,
        top: 12,
        bottom: 60,
      },
      tooltip: {
        position: 'top',
        formatter: (params: unknown) => {
          const p = params as { value?: [number, number, number] };
          if (!p.value) return '';
          const colIdx = p.value[0];
          const rowIdx = ASSETS.length - 1 - p.value[1];
          const r = p.value[2];
          const assetA = ASSETS[rowIdx];
          const assetB = ASSETS[colIdx];
          const insight = getCorrelationInsight(r);
          return renderLuxuryTooltipHtml({
            theme,
            title: `${assetA.ticker} × ${assetB.ticker}`,
            subtitle: `${assetA.shortNameCn} vs ${assetB.shortNameCn}`,
            badge: `r = ${r >= 0 ? '+' : ''}${r.toFixed(2)}`,
            rows: [
              {
                label: '相关系数 ρ',
                value: `${r >= 0 ? '+' : ''}${r.toFixed(2)}`,
                highlight: insight.highlight,
                bold: true,
              },
              {
                label: `${assetA.ticker} 波动率`,
                value: formatPercent(assetA.volatility, { decimals: 1 }),
              },
              {
                label: `${assetB.ticker} 波动率`,
                value: formatPercent(assetB.volatility, { decimals: 1 }),
              },
            ],
            footer: insight.label,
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
          fontSize: 10,
          rotate: 35,
          interval: 0,
        },
        splitArea: { show: false },
      },
      yAxis: {
        type: 'category',
        data: yTickers,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textSecondary,
          fontFamily: tokens.fontMono,
          fontSize: 10,
          interval: 0,
        },
        splitArea: { show: false },
      },
      visualMap: {
        min: -0.3,
        max: 1.0,
        orient: 'horizontal',
        left: 'center',
        bottom: 0,
        itemWidth: 10,
        itemHeight: 140,
        precision: 2,
        text: ['+1.00 高度协同', '-0.30 负相关对冲'],
        textStyle: {
          color: tokens.textTertiary,
          fontSize: 10,
          fontFamily: tokens.fontSans,
        },
        inRange: {
          color: isDark
            ? ['#0284C7', '#0E4C75', '#151E31', '#33315f', '#6b66cf', '#989dff']
            : ['#0284C7', '#7DD3FC', '#f5f6fa', '#c9caff', '#726bff', '#3733dc'],
        },
      },
      series: [
        {
          name: '相关性矩阵',
          type: 'heatmap',
          data,
          itemStyle: {
            borderColor: isDark ? '#0D111A' : '#FFFFFF',
            borderWidth: 1.5,
            borderRadius: 4,
          },
          label: {
            show: true,
            formatter: (params: { value?: unknown }) => {
              const val = (params.value as number[] | undefined)?.[2];
              return val !== undefined ? val.toFixed(2) : '';
            },
            fontFamily: tokens.fontMono,
            fontSize: 9,
            fontWeight: 600,
            color: isDark ? '#E2E8F0' : '#0F141F',
          },
          emphasis: {
            itemStyle: {
              borderColor: tokens.goldBright,
              borderWidth: 2,
              shadowBlur: 10,
              shadowColor: tokens.goldGlow,
            },
          },
        },
      ],
    };
  }, [theme, tokens]);

  // Risk Contribution Analysis (Selected Strategy vs Optional Classic 60/40 Demo)
  const riskDiagnosticWeights = useMemo(
    () => (riskChartCompare6040 ? BENCHMARK_6040_WEIGHTS : activeSelection.weights),
    [riskChartCompare6040, activeSelection.weights]
  );

  const riskContributions = useMemo(
    () => computeRiskContributions(riskDiagnosticWeights),
    [riskDiagnosticWeights]
  );

  const equityCapitalShare = useMemo(
    () =>
      riskContributions
        .filter((item) => ASSET_MAP[item.assetId].category === 'equity')
        .reduce((acc, item) => acc + item.weight, 0),
    [riskContributions]
  );

  const equityRiskShare = useMemo(
    () =>
      riskContributions
        .filter((item) => ASSET_MAP[item.assetId].category === 'equity')
        .reduce((acc, item) => acc + item.riskContributionPct, 0),
    [riskContributions]
  );

  const riskBreakdownOption = useMemo<EChartsOption>(() => {
    const isDark = theme === 'dark';
    const tickers = riskContributions.map((item) => ASSET_MAP[item.assetId].ticker);
    const weightPctData = riskContributions.map((item) => Number((item.weight * 100).toFixed(2)));
    const riskPctData = riskContributions.map((item) =>
      Number((item.riskContributionPct * 100).toFixed(2))
    );

    return {
      grid: {
        left: 46,
        right: 16,
        top: 38,
        bottom: 46,
      },
      legend: {
        top: 0,
        right: 6,
        itemWidth: 10,
        itemHeight: 10,
        icon: 'roundRect',
        textStyle: {
          color: tokens.textSecondary,
          fontSize: 11,
          fontFamily: tokens.fontSans,
        },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: {
          type: 'shadow',
          shadowStyle: {
            color: isDark ? 'rgba(141, 153, 255, 0.06)' : 'rgba(72, 70, 248, 0.06)',
          },
        },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { dataIndex?: number } | undefined;
          const idx = first?.dataIndex ?? 0;
          const item = riskContributions[idx];
          if (!item) return '';
          const asset = ASSET_MAP[item.assetId];
          const ratio = item.weight > 0.001 ? item.riskContributionPct / item.weight : 0;
          return renderLuxuryTooltipHtml({
            theme,
            title: `${asset.ticker} · ${asset.shortNameCn}`,
            subtitle: asset.assetClassCn,
            badge: ratio > 0 ? `风险倍率 ${ratio.toFixed(2)}×` : '零敞口',
            rows: [
              {
                label: '资金配置权重',
                value: formatPercent(item.weight, { decimals: 1 }),
                color: tokens.sapphire,
                bold: true,
              },
              {
                label: '风险贡献占比 (RC%)',
                value: formatPercent(item.riskContributionPct, { decimals: 1 }),
                color: tokens.goldPrimary,
                highlight: 'gold',
                bold: true,
              },
              {
                label: '边际风险贡献 (MRC)',
                value: formatPercent(item.marginalRiskContribution, { decimals: 2 }),
                highlight: 'muted',
              },
            ],
            footer:
              ratio > 1.35
                ? '风险集中度高于资金占比，属于组合主要波动来源。'
                : ratio < 0.75 && item.weight > 0.02
                  ? '具备显著低波缓冲或负相关对冲效应。'
                  : '资金与风险预算高度匹配均衡。',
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
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: tokens.textTertiary,
          fontFamily: tokens.fontMono,
          fontSize: 11,
          formatter: '{value}%',
        },
        splitLine: { lineStyle: { color: tokens.gridLine } },
      },
      series: [
        {
          name: '资金权重 (%)',
          type: 'bar',
          barMaxWidth: 14,
          barGap: '18%',
          data: weightPctData,
          itemStyle: {
            borderRadius: [4, 4, 0, 0],
            color: createVerticalGradient(
              tokens.sapphire,
              isDark ? 'rgba(56, 189, 248, 0.35)' : 'rgba(2, 132, 199, 0.42)'
            ),
          },
        },
        {
          name: '风险贡献 RC% (%)',
          type: 'bar',
          barMaxWidth: 14,
          data: riskPctData,
          itemStyle: {
            borderRadius: [4, 4, 0, 0],
            color: createVerticalGradient(
              tokens.goldBright,
              isDark ? 'rgba(141, 153, 255, 0.42)' : 'rgba(72, 70, 248, 0.48)'
            ),
          },
        },
      ],
    };
  }, [theme, tokens, riskContributions]);

  // KPI deltas comparing Selected Strategy vs Current Holdings
  const retDelta = (activeSelection.metrics.expectedReturn - currentMetrics.expectedReturn) * 100;
  const volDelta = (activeSelection.metrics.volatility - currentMetrics.volatility) * 100;
  const sharpeDelta = activeSelection.metrics.sharpe - currentMetrics.sharpe;
  const cvarDelta = (activeSelection.metrics.cvar95 - currentMetrics.cvar95) * 100;
  const terDeltaBps = (activeSelection.metrics.weightedTer - currentMetrics.weightedTer) * 10000;

  const isSelectedCurrent = selectedStrategy === 'current' && !customFrontierPoint;

  const handleBlSliderUpdate = useCallback(
    (
      viewId: string,
      patch: Partial<{ enabled: boolean; expectedDelta: number; confidence: number }>
    ) => {
      updateBlView(viewId, patch);
      if (selectedStrategy !== 'black-litterman' || customFrontierPoint) {
        setCustomFrontierPoint(null);
        setSelectedStrategy('black-litterman');
        setActiveEngine('black-litterman');
      }
    },
    [updateBlView, selectedStrategy, customFrontierPoint, setActiveEngine]
  );

  const handleResetBlViews = useCallback(() => {
    resetBlViews();
    toast.info('已恢复默认机构宏观观点参数', {
      description: 'Black-Litterman 后验预期收益率与最优配置权重已即时重算。',
    });
  }, [resetBlViews]);

  return (
    <div className="space-y-6 pb-8">
      {/* Editorial Header + 1-Click Adopt Target CTA */}
      <SectionHeader
        editorial
        title="投资组合"
        subtitle={`${persona.nameCn} · 比较不同策略的收益、波动与持仓权重`}
        badge={
          <StatusBadge tone="gold" size="sm" dot>
            {effectiveTier.code} {effectiveTier.nameCn} · Risk DNA {effectiveRiskScore}
          </StatusBadge>
        }
        action={
          <>
            <GoldButton
              variant="secondary"
              size="sm"
              rightIcon={<ArrowRight className="h-3.5 w-3.5" />}
              onClick={() => setActivePage('rebalance')}
            >
              查看调仓指令
            </GoldButton>
            <GoldButton
              variant="primary"
              size="sm"
              leftIcon={<CheckCircle2 className="h-4 w-4" />}
              onClick={handleAdoptStrategy}
            >
              采纳目标配置
            </GoldButton>
          </>
        }
      />

      <SectionIndex links={[
        { id:'allocation-strategy', label:'策略选择' }, { id:'efficient-frontier', label:'有效前沿' },
        { id:'macro-views', label:'宏观观点' }, { id:'risk-map', label:'风险相关性' },
        { id:'weight-matrix', label:'权重明细' },
      ]} />
      <GlassCard id="allocation-strategy" variant="elevated" padding="none" className="strategy-controls">
        <div className="strategy-options">
          {/* 4-Strategy Segmented Switcher */}
          <div
            role="tablist"
            aria-label="量化配置策略引擎切换"
            className="engine-chooser"
          >
            {STRATEGY_TABS.map((tab) => {
              const isActive = !customFrontierPoint && selectedStrategy === tab.key;
              return (
                <button
                  key={tab.key}
                  role="tab"
                  type="button"
                  aria-selected={isActive}
                  onClick={() => handleSelectStrategy(tab.key)}
                  className={cn(
                    'relative px-3 py-2 rounded-lg text-xs font-medium transition-colors text-left sm:text-center min-h-[38px] flex items-center justify-center gap-1.5',
                    isActive
                      ? 'text-[var(--text-primary)]'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  )}
                >
                  {isActive && (
                    <motion.span
                      layoutId="portfolio-lab-strategy-pill"
                      transition={SPRING_TACTILE}
                      className="absolute inset-0 rounded-lg bg-[var(--bg-surface-2)] border border-[var(--border-gold)] shadow-[0_4px_14px_-6px_var(--gold-glow)]"
                    />
                  )}
                <span className="relative z-10 truncate" title={tab.labelCn}>{tab.shortCn}</span>
                </button>
              );
            })}
          </div>

          {/* Risk DNA Fine-Tuning Slider */}
          <div className="flex flex-col sm:flex-row sm:items-center gap-3 xl:min-w-[360px] xl:max-w-[440px] flex-1">
            <div className="flex-1 min-w-[230px]">
              <LuxurySlider
                label="目标风险分"
                sublabel={`γ=${formatNumber(1.2 + 12 * Math.pow((100 - effectiveRiskScore) / 100, 1.6), 2)}`}
                value={effectiveRiskScore}
                min={10}
                max={95}
                step={1}
                onChange={(val) => setRiskDnaOverrideScore(val)}
                valueFormatter={(v) => `${v}分 (${getRiskTierFromScore(v).code})`}
              />
            </div>
            {riskDnaOverrideScore !== null && (
              <GoldButton
                variant="ghost"
                size="xs"
                leftIcon={<RotateCcw className="h-3 w-3" />}
                onClick={() => setRiskDnaOverrideScore(null)}
                className="self-end sm:self-center shrink-0"
              >
                恢复KYC ({riskDnaResult.score})
              </GoldButton>
            )}
            <GoldButton
              variant="secondary"
              size="xs"
              onClick={() =>
                setCustomFrontierPoint({
                  volatility: mvoResult.optimalMetrics.volatility,
                  expectedReturn: mvoResult.optimalMetrics.expectedReturn,
                  sharpe: mvoResult.optimalMetrics.sharpe,
                  gamma: 1.2 + 12 * Math.pow((100 - effectiveRiskScore) / 100, 1.6),
                  weights: mvoResult.optimalWeights,
                })
              }
              className="self-end sm:self-center shrink-0"
            >
              DNA 匹配最优
            </GoldButton>
          </div>
        </div>

        {/* Active Strategy Context Banner */}
        <div className="strategy-description">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <StatusBadge tone={customFrontierPoint ? 'amber' : 'gold'} size="xs" dot>
              {customFrontierPoint ? '前沿点采样预览' : '当前检视策略'}
            </StatusBadge>
            <span className="font-semibold text-[var(--text-primary)]">
              {activeSelection.labelCn}
            </span>
            <span className="text-[var(--text-tertiary)] hidden md:inline">
              · {activeSelection.subtitleCn}
            </span>
          </div>

          <div className="flex items-center gap-3 text-[11px] text-[var(--text-secondary)] num-tabular">
            <span>
              分散化比率{' '}
              <strong className="text-[var(--gold-primary)]">
                {formatNumber(activeSelection.metrics.diversificationRatio, 2)}×
              </strong>
            </span>
            <span className="text-[var(--border-default)]">|</span>
            <span>
              索提诺比率{' '}
              <strong className="text-[var(--text-primary)]">
                {formatNumber(activeSelection.metrics.sortino, 2)}
              </strong>
            </span>
            {customFrontierPoint && (
              <button
                type="button"
                onClick={() => setCustomFrontierPoint(null)}
                className="ml-1 text-[var(--gold-primary)] hover:underline font-medium"
              >
                清除采样点
              </button>
            )}
          </div>
        </div>
      </GlassCard>

      <div className={cn('frontier-editor', frontierDisplayMode === 'split' && 'wide-chart')}>
      <div className="reading-metrics strategy-metrics">
        <KpiMetric
          eyebrow="EXPECTED RETURN"
          label="预期年化收益"
          value={Number((activeSelection.metrics.expectedReturn * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={
            isSelectedCurrent
              ? `净股息 ${(currentMetrics.dividendYield * 100).toFixed(2)}%`
              : `${retDelta >= 0 ? '+' : ''}${retDelta.toFixed(2)}%`
          }
          deltaLabel={isSelectedCurrent ? undefined : 'vs 当前持仓'}
          deltaTone={
            isSelectedCurrent ? 'gold' : retDelta >= 0 ? 'positive' : 'negative'
          }
          icon={<TrendingUp className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="ANNUALIZED VOL"
          label="年化波动率 σ"
          value={Number((activeSelection.metrics.volatility * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={
            isSelectedCurrent
              ? `基准区间 ${(riskDnaResult.targetVolRange[0] * 100).toFixed(0)}–${(riskDnaResult.targetVolRange[1] * 100).toFixed(0)}%`
              : `${volDelta >= 0 ? '+' : ''}${volDelta.toFixed(2)}%`
          }
          deltaLabel={isSelectedCurrent ? undefined : 'vs 当前持仓'}
          deltaTone={
            isSelectedCurrent ? 'neutral' : volDelta <= 0 ? 'positive' : 'negative'
          }
          icon={<Activity className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="SHARPE RATIO"
          label="夏普比率 Sharpe"
          value={Number(activeSelection.metrics.sharpe.toFixed(2))}
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={
            isSelectedCurrent
              ? `无风险基准 ${(RISK_FREE_RATE * 100).toFixed(1)}%`
              : `${sharpeDelta >= 0 ? '+' : ''}${sharpeDelta.toFixed(2)}`
          }
          deltaLabel={isSelectedCurrent ? undefined : 'vs 当前持仓'}
          deltaTone={
            isSelectedCurrent ? 'gold' : sharpeDelta >= 0 ? 'positive' : 'negative'
          }
          tooltip={{ term: 'sharpe' }}
          icon={<Target className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="TAIL RISK · 95%"
          label="95% CVaR 风险"
          value={Number((-activeSelection.metrics.cvar95 * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={
            isSelectedCurrent
              ? `VaR -${(currentMetrics.var95 * 100).toFixed(1)}%`
              : `${cvarDelta <= 0 ? '收窄 ' : '扩大 '}${Math.abs(cvarDelta).toFixed(2)}%`
          }
          deltaLabel={isSelectedCurrent ? undefined : 'vs 当前'}
          deltaTone={
            isSelectedCurrent ? 'neutral' : cvarDelta <= 0 ? 'positive' : 'negative'
          }
          tooltip={{ term: 'cvar' }}
          icon={<ShieldAlert className="h-4 w-4" />}
        />

        <KpiMetric
          eyebrow="WEIGHTED TER"
          label="组合费率 TER"
          value={Number((activeSelection.metrics.weightedTer * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={
            isSelectedCurrent
              ? `省 ${((TRADITIONAL_ACTIVE_TER - currentMetrics.weightedTer) * 100).toFixed(2)}% vs 主动`
              : `${terDeltaBps >= 0 ? '+' : ''}${terDeltaBps.toFixed(1)} bps`
          }
          deltaLabel={isSelectedCurrent ? undefined : 'vs 当前'}
          deltaTone={
            isSelectedCurrent ? 'positive' : terDeltaBps <= 0 ? 'positive' : 'gold'
          }
          tooltip={{ term: 'ter' }}
          icon={<Percent className="h-4 w-4" />}
          className="col-span-2 md:col-span-1"
        />
      </div>

      <GlassCard id="efficient-frontier" padding="none" className="frontier-view">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base sm:text-lg font-semibold text-[var(--text-primary)]">
                收益与风险前沿
              </h3>
              <StatusBadge tone="neutral" size="xs">
                200 可行样本 · 38 阶前沿
              </StatusBadge>
            </div>
            <p className="text-xs text-[var(--text-secondary)] mt-0.5">
              选择曲线上的点查看对应权重，切换到三维视图比较夏普比率。
            </p>
          </div>

          {/* 2D / 3D / Dual Segmented View Switcher */}
          <div
            role="group"
            aria-label="有效前沿渲染维度切换"
            className="inline-flex items-center gap-1 p-1 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] self-start sm:self-center shrink-0"
          >
            {(
              [
                { id: '2d', label: '2D 曲线', icon: Compass },
                { id: '3d', label: '3D 曲面', icon: Box },
                { id: 'split', label: '并排对照', icon: Columns2 },
              ] as const
            ).map((opt) => {
              const Icon = opt.icon;
              const active = frontierDisplayMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setFrontierDisplayMode(opt.id)}
                  className={cn(
                    'relative inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition-colors',
                    active
                      ? 'text-[var(--text-primary)]'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  )}
                >
                  {active && (
                    <motion.span
                      layoutId="frontier-view-mode-pill"
                      transition={SPRING_TACTILE}
                      className="absolute inset-0 rounded-lg bg-[var(--bg-surface-2)] border border-[var(--border-gold)]"
                    />
                  )}
                  <Icon className="h-3.5 w-3.5 relative z-10 text-[var(--gold-primary)]" />
                  <span className="relative z-10">{opt.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        <div
          className={cn(
            'grid gap-4',
            frontierDisplayMode === 'split' ? 'grid-cols-1 xl:grid-cols-2' : 'grid-cols-1'
          )}
        >
          {(frontierDisplayMode === '2d' || frontierDisplayMode === 'split') && (
            <div className="min-w-0">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="flex flex-wrap items-center gap-4 text-[13px] text-[var(--text-secondary)]">
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-[var(--risk-crimson)]" />
                    当前持仓
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="size-2 rounded-full" style={{ background: tokens.goldPrimary }} />
                    最大夏普
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-[var(--analytics-sapphire)]" />
                    Black-Litterman
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-[var(--alpha-emerald)]" />
                    风险平价
                  </span>
                </div>
              </div>
              <EChartContainer
                option={frontier2DOption}
                theme={theme}
                height={frontierDisplayMode === '2d' ? 450 : 410}
                ariaLabel="收益与风险前沿"
                viewerControls={<p className="viewer-date">每个点代表一个可行组合。蓝线表示同等波动率下的最高预期收益。点击策略点可切换组合。</p>}
                onChartClick={handleFrontier2DClick}
              />
            </div>
          )}

          {(frontierDisplayMode === '3d' || frontierDisplayMode === 'split') && (
            <div className="min-w-0">
              <FrontierSurface3D
                frontierPoints={frontierPoints3D}
                currentPortfolio={currentPoint3D}
                maxSharpePortfolio={maxSharpePoint3D}
                blackLittermanPortfolio={blPoint3D}
                riskParityPortfolio={rpPoint3D}
                riskFreeRate={RISK_FREE_RATE}
                theme={theme}
                height={frontierDisplayMode === '3d' ? 474 : 444}
                onSelectBeacon={handleSelectBeacon3D}
              />
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-tertiary)] pt-1">
          <span>
            * 基于资本市场长期假设（CMAs，Rf = {(RISK_FREE_RATE * 100).toFixed(2)}%）与盒约束凸二次规划实时测算，历史模拟不代表未来收益保证。
          </span>
          <span className="num-tabular text-[var(--text-secondary)]">
            GMVP 最小波动率 {formatPercent(mvoResult.minVarMetrics.volatility)} · 切点最大夏普{' '}
            {formatNumber(mvoResult.maxSharpeMetrics.sharpe, 2)}
          </span>
        </div>
      </GlassCard>
      </div>
      <GlassCard id="macro-views" variant="default" padding="none" className="space-y-5">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2 mb-1.5">
              <Sparkles className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
              <span className="micro-label text-[var(--gold-primary)]">
                BLACK-LITTERMAN BAYESIAN MACRO STUDIO
              </span>
              <MetricTooltip term="blackLitterman" />
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h3 className="text-base sm:text-lg font-semibold text-[var(--text-primary)]">
                宏观观点与配置变化
              </h3>
              <StatusBadge tone="sapphire" size="xs" dot>
                已启用 {blResult.activeViewCount} / {blViews.length} 项观点
              </StatusBadge>
              <StatusBadge tone="gold" size="xs" className="num-tabular">
                后验夏普 {formatNumber(blResult.metrics.sharpe, 2)} · 预期收益{' '}
                {formatPercent(blResult.metrics.expectedReturn)}
              </StatusBadge>
            </div>
            <p className="text-xs text-[var(--text-secondary)] mt-1">
              选择一个观点，调整预期收益和置信度，查看 Black-Litterman 权重变化。
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0 flex-wrap">
            <GoldButton
              variant="secondary"
              size="xs"
              leftIcon={<RotateCcw className="h-3.5 w-3.5" />}
              onClick={handleResetBlViews}
            >
              重置观点
            </GoldButton>
            <GoldButton variant="secondary" size="xs"
              onClick={() => setActiveViewIndex(activeViewIndex === null ? 0 : null)}>
              {activeViewIndex === null ? '逐项调整' : '展开全部'}
            </GoldButton>
            <GoldButton
              variant="primary"
              size="xs"
              leftIcon={<CheckCircle2 className="h-3.5 w-3.5" />}
              onClick={() => {
                setCustomFrontierPoint(null);
                setSelectedStrategy('black-litterman');
                void submitUnifiedProposalFlow({
                  reason: '组合分析采纳 Black-Litterman 后验目标配置方案（非实盘交易）',
                }).then((flow) => {
                  if (!flow.ok) {
                    toast.error('未通过统一提案审核确认流程，禁止旁路采纳', {
                      description: flow.messageCn,
                    });
                    return;
                  }
                  applyTargetWeights(blResult.posteriorWeights, 'black-litterman');
                  toast.success('已通过审核确认并应用 Black-Litterman 目标配置（非实盘交易）', {
                    description: `${flow.messageCn} · 叠加 ${blResult.activeViewCount} 项宏观观点`,
                  });
                });
              }}
            >
              采纳 BL 后验权重
            </GoldButton>
          </div>
        </div>

        <div className={activeViewIndex === null ? 'macro-compare' : 'macro-editor'}>
          {activeViewIndex !== null && (
            <div className="macro-picker">
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button variant="outline" aria-label="切换宏观观点" className="w-full justify-between">
                    <span className="truncate">{blViews[activeViewIndex]?.nameCn ?? '选择宏观观点'}</span>
                    <ChevronDown data-icon="inline-end" />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="start" className="w-[var(--radix-dropdown-menu-trigger-width)]">
                  <DropdownMenuGroup>
                    <DropdownMenuLabel>切换宏观观点</DropdownMenuLabel>
                    <DropdownMenuRadioGroup value={String(activeViewIndex)} onValueChange={v => setActiveViewIndex(Number(v))}>
                      {blViews.map((item, index) => (
                        <DropdownMenuRadioItem key={item.id} value={String(index)}>
                          {item.nameCn}
                        </DropdownMenuRadioItem>
                      ))}
                    </DropdownMenuRadioGroup>
                  </DropdownMenuGroup>
                </DropdownMenuContent>
              </DropdownMenu>
            </div>
          )}
          {activeViewIndex !== null && (
            <div className="macro-index" role="group" aria-label="选择宏观观点">
              {blViews.map((item, i) => (
                <button type="button" key={item.id} onClick={() => setActiveViewIndex(i)}
                  aria-controls="macro-params" aria-pressed={activeViewIndex === i}>
                  <span data-enabled={item.enabled} />
                  <span>{item.nameCn}</span>
                  <strong>{item.enabled ? formatPercent(item.expectedDelta, {showSign:true}) : '未启用'}</strong>
                </button>
              ))}
            </div>
          )}
          {blViews.map((view, index) => {
            if (activeViewIndex !== null && activeViewIndex !== index) return null;
            const primaryAssetId = view.longAssets[0]?.assetId ?? 'US_TECH';
            const primaryAsset = ASSET_MAP[primaryAssetId];
            const eqRet = blResult.equilibriumReturns[primaryAssetId] ?? primaryAsset.expectedReturn;
            const postRet = blResult.posteriorReturns[primaryAssetId] ?? eqRet;
            const postDeltaWeight = blResult.weightDeltas[primaryAssetId] ?? 0;
            const accentColor = getAssetColor(primaryAssetId, theme);

            return (
              <div key={view.id} id={activeViewIndex === null ? undefined : 'macro-params'}
                className="macro-adjustment" data-enabled={view.enabled}>
                {/* View Header + Enable Switch */}
                <div className="space-y-2">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5 mb-1">
                        {view.longAssets.map((leg) => (
                          <span
                            key={`long-${leg.assetId}`}
                            className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[10px] font-semibold num-tabular bg-[var(--bg-surface-3)] border border-[var(--border-default)] text-[var(--text-primary)]"
                          >
                            <span
                              className="h-1.5 w-1.5 rounded-full"
                              style={{ background: getAssetColor(leg.assetId, theme) }}
                            />
                            {ASSET_MAP[leg.assetId].ticker}
                          </span>
                        ))}
                        {view.shortAssets && view.shortAssets.length > 0 && (
                          <>
                            <span className="text-[10px] text-[var(--text-tertiary)]">vs</span>
                            {view.shortAssets.map((leg) => (
                              <span
                                key={`short-${leg.assetId}`}
                                className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[10px] font-medium num-tabular bg-[var(--bg-inset)] border border-[var(--border-subtle)] text-[var(--text-secondary)]"
                              >
                                {ASSET_MAP[leg.assetId].ticker}
                              </span>
                            ))}
                          </>
                        )}
                        <span className="text-[10px] text-[var(--text-tertiary)] uppercase tracking-wider">
                          {view.type === 'relative' ? '相对观点' : '绝对观点'}
                        </span>
                      </div>
                      <h4 className="text-xs sm:text-[13px] font-semibold text-[var(--text-primary)] leading-snug">
                        {view.nameCn}
                      </h4>
                    </div>

                    <button
                      type="button"
                      role="switch"
                      aria-checked={view.enabled}
                      aria-label={`切换观点 ${view.nameCn}`}
                      onClick={() => handleBlSliderUpdate(view.id, { enabled: !view.enabled })}
                      className={cn(
                        'relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors',
                        view.enabled
                          ? 'bg-[var(--gold-primary)] border-[var(--border-gold-strong)]'
                          : 'bg-[var(--bg-surface-3)] border-[var(--border-default)]'
                      )}
                    >
                      <span
                        className={cn(
                          'inline-block h-3.5 w-3.5 rounded-full bg-[var(--bg-surface-2)] shadow-sm transition-transform',
                          view.enabled ? 'translate-x-[18px]' : 'translate-x-[2px]'
                        )}
                      />
                    </button>
                  </div>

                  <p className="text-[13px] leading-relaxed text-[var(--text-secondary)]">
                    {view.descriptionCn}
                  </p>
                </div>

                {/* Sliders: Expected Excess Return (-8% ~ +8%) & Confidence (10% ~ 95%) */}
                <div className="space-y-3">
                  <LuxurySlider
                    label={view.type === 'relative' ? '预期相对超额收益' : '预期超额收益偏移'}
                    value={Number((view.expectedDelta * 100).toFixed(2))}
                    min={-8}
                    max={8}
                    step={0.25}
                    disabled={!view.enabled}
                    onChange={(v) =>
                      handleBlSliderUpdate(view.id, {
                        expectedDelta: Number((v / 100).toFixed(4)),
                      })
                    }
                    valueFormatter={(v) => `${v > 0 ? '+' : ''}${v.toFixed(2)}%`}
                  />

                  <LuxurySlider
                    label="观点置信度 Ω⁻¹"
                    value={Math.round(view.confidence * 100)}
                    min={10}
                    max={95}
                    step={5}
                    disabled={!view.enabled}
                    onChange={(v) =>
                      handleBlSliderUpdate(view.id, {
                        confidence: Number((v / 100).toFixed(2)),
                      })
                    }
                    valueFormatter={(v) => `${v}%`}
                  />
                </div>

                {/* Posterior Return & Weight Impact Telemetry Footer */}
                <div className="pt-2.5 border-t border-[var(--border-subtle)] flex items-center justify-between gap-2 text-[11px] num-tabular">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span
                      className="h-2 w-2 rounded-full shrink-0"
                      style={{ background: accentColor }}
                    />
                    <span className="text-[var(--text-tertiary)] truncate">后验 μ:</span>
                    <span className="text-[var(--text-secondary)]">
                      {(eqRet * 100).toFixed(1)}%
                    </span>
                    <span className="text-[var(--text-tertiary)]">→</span>
                    <span
                      className={cn(
                        'font-semibold',
                        postRet >= eqRet
                          ? 'text-[var(--alpha-emerald)]'
                          : 'text-[var(--risk-crimson)]'
                      )}
                    >
                      {(postRet * 100).toFixed(1)}%
                    </span>
                  </div>
                  <StatusBadge
                    tone={
                      !view.enabled
                        ? 'neutral'
                        : postDeltaWeight > 0.002
                          ? 'emerald'
                          : postDeltaWeight < -0.002
                            ? 'crimson'
                            : 'gold'
                    }
                    size="xs"
                    className="num-tabular"
                  >
                    Δw {postDeltaWeight >= 0 ? '+' : ''}
                    {(postDeltaWeight * 100).toFixed(1)}%
                  </StatusBadge>
                </div>
              </div>
            );
          })}
        </div>
      </GlassCard>

      {/* Deep Institutional Diagnostics (2-Column: 10×10 Correlation Heatmap + Capital vs Risk Contribution) */}
      <div id="risk-map" className="quant-split grid grid-cols-1 xl:grid-cols-2">
        {/* Left: 10×10 Asset Correlation Matrix Heatmap */}
        <GlassCard variant="default" padding="md" className="flex flex-col justify-between gap-4 min-w-0">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-2 mb-1">
                <Grid3X3 className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                <span className="micro-label text-[var(--gold-primary)]">
                  CORRELATION MATRIX · 10×10
                </span>
                <MetricTooltip term="diversification" />
              </div>
              <h3 className="text-base font-semibold text-[var(--text-primary)]">
                全球 10 大资产相关性热力矩阵
              </h3>
              <p className="text-xs text-[var(--text-secondary)] mt-0.5">
                透视跨洲股债金负相关对冲结构，已通过 Cholesky 严格正定验证。
              </p>
            </div>
            <StatusBadge tone="emerald" size="xs" className="num-tabular">
              DR {formatNumber(activeSelection.metrics.diversificationRatio, 2)}×
            </StatusBadge>
          </div>

          <EChartContainer
            option={correlationHeatmapOption}
            theme={theme}
            height={375}
            ariaLabel="10×10 全球大类资产相关性矩阵热力图"
          />

          <div className="grid grid-cols-3 gap-2 pt-2 border-t border-[var(--border-subtle)] text-[11px]">
            <div className="rounded-xl bg-[var(--bg-inset)]/80 px-2.5 py-2 border border-[var(--border-subtle)]">
              <div className="text-[var(--text-tertiary)] truncate">美股 × 美债</div>
              <div className="num-tabular font-semibold text-[var(--alpha-emerald)] mt-0.5">
                VOO/TLT −0.18
              </div>
            </div>
            <div className="rounded-xl bg-[var(--bg-inset)]/80 px-2.5 py-2 border border-[var(--border-subtle)]">
              <div className="text-[var(--text-tertiary)] truncate">A股 × 中国国债</div>
              <div className="num-tabular font-semibold text-[var(--alpha-emerald)] mt-0.5">
                300/国债 −0.22
              </div>
            </div>
            <div className="rounded-xl bg-[var(--bg-inset)]/80 px-2.5 py-2 border border-[var(--border-subtle)]">
              <div className="text-[var(--text-tertiary)] truncate">纳指 × 黄金</div>
              <div className="num-tabular font-semibold text-[var(--analytics-sapphire)] mt-0.5">
                QQQ/GLD +0.05
              </div>
            </div>
          </div>
        </GlassCard>

        {/* Right: Capital Weight vs Risk Contribution Breakdown */}
        <GlassCard variant="default" padding="md" className="flex flex-col justify-between gap-4 min-w-0">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-2 mb-1">
                <Scale className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                <span className="micro-label text-[var(--gold-primary)]">
                  RISK BUDGET ATTRIBUTION
                </span>
                <MetricTooltip term="riskParity" />
              </div>
              <h3 className="text-base font-semibold text-[var(--text-primary)]">
                资金权重 vs 边际风险贡献拆解
              </h3>
              <p className="text-xs text-[var(--text-secondary)] mt-0.5">
                揭示权益风险集中度真相，切换风险平价可直观看见风险柱条齐平。
              </p>
            </div>

            <div className="inline-flex items-center gap-1 p-0.5 rounded-lg bg-[var(--bg-inset)] border border-[var(--border-subtle)] shrink-0">
              <button
                type="button"
                onClick={() => setRiskChartCompare6040(false)}
                className={cn(
                  'px-2 py-1 rounded-md text-[11px] font-medium transition-colors',
                  !riskChartCompare6040
                    ? 'bg-[var(--bg-surface-2)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                )}
              >
                当前所选策略
              </button>
              <button
                type="button"
                onClick={() => setRiskChartCompare6040(true)}
                className={cn(
                  'px-2 py-1 rounded-md text-[11px] font-medium transition-colors',
                  riskChartCompare6040
                    ? 'bg-[var(--bg-surface-2)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                )}
              >
                透视传统 60/40
              </button>
            </div>
          </div>

          <EChartContainer
            option={riskBreakdownOption}
            theme={theme}
            height={375}
            ariaLabel="组合资金权重与风险贡献对比柱状图"
          />

          <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border-subtle)] text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge
                tone={equityRiskShare > 0.82 ? 'crimson' : equityRiskShare < 0.65 ? 'emerald' : 'gold'}
                size="xs"
                className="num-tabular"
              >
                权益资金 {(equityCapitalShare * 100).toFixed(1)}% → 风险占比{' '}
                {(equityRiskShare * 100).toFixed(1)}%
              </StatusBadge>
              <span className="text-[11px] text-[var(--text-tertiary)]">
                {riskChartCompare6040
                  ? '传统 60/40 看似股债均衡，实则近 90% 风险由股票主导'
                  : selectedStrategy === 'risk-parity' && !customFrontierPoint
                    ? '全天候 ERC 已将风险预算均衡分配至各资产家族'
                    : '点击上方「风险平价 (ERC)」即可对比全天候风险平摊效果'}
              </span>
            </div>
          </div>
        </GlassCard>
      </div>

      {/* Institutional 10-Asset Weight & Posterior Comparison Matrix */}
      <GlassCard id="weight-matrix" variant="default" padding="none" className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-[var(--gold-primary)]" />
            <h3 className="text-sm sm:text-base font-semibold text-[var(--text-primary)]">
              10 大核心 ETF 目标配置权重明细对比
            </h3>
            <StatusBadge tone="neutral" size="xs">
              当前持仓 vs {activeSelection.labelCn}
            </StatusBadge>
          </div>
          <div className="flex items-center gap-2 text-xs text-[var(--text-tertiary)]">
            <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
            <span>已同步全局目标配置基准：</span>
            <span className="num-tabular text-[var(--text-secondary)]">
              TER {formatPercent(activeSelection.metrics.weightedTer)}
            </span>
          </div>
        </div>

        <div className="overflow-x-auto -mx-1 px-1">
          <table className="w-full min-w-[680px] text-left border-collapse">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] text-[11px] font-semibold uppercase tracking-wider text-[var(--text-tertiary)]">
                <th className="py-2.5 pr-3">标的 ETF</th>
                <th className="py-2.5 px-3">资产类别</th>
                <th className="py-2.5 px-3 text-right">当前权重</th>
                <th className="py-2.5 px-3 text-right">所选策略权重</th>
                <th className="py-2.5 px-3 text-right">配置变动 Δw</th>
                <th className="py-2.5 px-3 text-right">风险贡献 RC%</th>
                <th className="py-2.5 pl-3 text-right">BL后验收益</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)] text-xs">
              {ASSET_IDS.map((id: AssetId) => {
                const asset = ASSET_MAP[id];
                const currW = currentWeights[id] ?? 0;
                const selW = activeSelection.weights[id] ?? 0;
                const tgtW = targetWeights[id] ?? 0;
                const delta = selW - currW;
                const rcItem = riskContributions.find((r) => r.assetId === id);
                const postRet = blResult.posteriorReturns[id] ?? asset.expectedReturn;
                const color = getAssetColor(id, theme);

                return (
                  <tr
                    key={id}
                    className="hover:bg-[var(--bg-surface-3)]/55 transition-colors"
                  >
                    <td className="py-2.5 pr-3">
                      <div className="flex items-center gap-2.5">
                        <span
                          className="h-2.5 w-2.5 rounded-full shrink-0"
                          style={{ background: color, boxShadow: `0 0 8px ${color}66` }}
                        />
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5">
                            <span className="num-tabular font-semibold text-[var(--text-primary)]">
                              {asset.ticker}
                            </span>
                            <span className="text-[var(--text-secondary)] truncate">
                              {asset.shortNameCn}
                            </span>
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="py-2.5 px-3 text-[var(--text-tertiary)]">
                      {asset.assetClassCn}
                    </td>
                    <td className="py-2.5 px-3 text-right num-tabular text-[var(--text-secondary)]">
                      {(currW * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right">
                      <div className="inline-flex items-center justify-end gap-2">
                        <div className="hidden sm:block w-16 h-1.5 rounded-full bg-[var(--bg-inset)] overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${Math.min(100, (selW / 0.4) * 100)}%`,
                              background: color,
                            }}
                          />
                        </div>
                        <span className="num-tabular font-semibold text-[var(--text-primary)] w-11 text-right">
                          {(selW * 100).toFixed(1)}%
                        </span>
                      </div>
                    </td>
                    <td className="py-2.5 px-3 text-right num-tabular">
                      <span
                        className={cn(
                          'font-medium',
                          Math.abs(delta) < 0.002
                            ? 'text-[var(--text-tertiary)]'
                            : delta > 0
                              ? 'text-[var(--alpha-emerald)]'
                              : 'text-[var(--risk-crimson)]'
                        )}
                      >
                        {delta > 0.0005 ? '+' : ''}
                        {(delta * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right num-tabular text-[var(--gold-primary)] font-medium">
                      {((rcItem?.riskContributionPct ?? 0) * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 pl-3 text-right num-tabular text-[var(--text-secondary)]">
                      {(postRet * 100).toFixed(2)}%
                      {Math.abs(selW - tgtW) < 0.003 && (
                        <span className="ml-1.5 text-[10px] text-[var(--text-tertiary)]">
                          (目标)
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border-subtle)] text-[11px] text-[var(--text-tertiary)]">
          <span>
            当前策略较现有持仓加权费率变动：{formatBps(activeSelection.metrics.weightedTer - currentMetrics.weightedTer)}
          </span>
          <button
            type="button"
            onClick={handleAdoptStrategy}
            className="text-[var(--gold-primary)] hover:text-[var(--gold-bright)] font-medium inline-flex items-center gap-1 transition-colors"
          >
            <span>立即采纳「{activeSelection.labelCn}」并生成调仓方案</span>
            <ArrowRight className="h-3 w-3" />
          </button>
        </div>
      </GlassCard>
    </div>
  );
};

export default PortfolioLabPage;
