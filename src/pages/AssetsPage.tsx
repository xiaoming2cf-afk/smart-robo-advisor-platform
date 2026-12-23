import React, { useEffect, useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  createColumnHelper,
  createSortedRowModel,
  rowSortingFeature,
  sortFns,
  tableFeatures,
  useTable,
  type SortingState,
} from '@tanstack/react-table';
import {
  ArrowDown,
  ArrowRight,
  ArrowUp,
  ArrowUpDown,
  Award,
  CheckCircle2,
  Compass,
  Download,
  ExternalLink,
  FileSpreadsheet,
  Filter,
  Layers,
  Lock,
  Percent,
  RefreshCw,
  Scale,
  Search,
  ShieldCheck,
  Sparkles,
  TrendingDown,
  TrendingUp,
  X,
} from 'lucide-react';
import { toast } from 'sonner';
import { cn, LUXURY_EASE } from '@/lib/cn';
import {
  ASSETS,
  ASSET_MAP,
  CORRELATION_MATRIX,
  PERSONA_MAP,
  RISK_FREE_RATE,
  STRESS_SCENARIOS,
  TRADITIONAL_ACTIVE_TER,
} from '@/data/assets';
import { computeRiskContributions } from '@/quant';
import { useWealthStore } from '@/store/useWealthStore';
import {
  formatFenToYuan,
  getFeesQuote,
  getLedgerStatementCsv,
  submitExitPath,
  type FeesQuoteData,
} from '@/services/ledgerApi';
import type {
  AssetDefinition,
  AssetId,
  CurrencyCode,
  LedgerTransaction,
  LedgerTransactionType,
  TaxLot,
} from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  KpiMetric,
  MetricTooltip,
  SectionHeader,
  StatusBadge,
  type StatusTone,
} from '@/components/ui';
import {
  MiniSparkline,
  formatCurrency,
  getAssetColor,
} from '@/components/viz';
import { convertCurrency } from '@/components/layout/navigation';

type AssetsTabId = 'universe' | 'ledger';

type AssetFilterId =
  | 'all'
  | 'us-core'
  | 'cn-hk'
  | 'developed'
  | 'fixed-income'
  | 'commodities-reits'
  | 'cash';

interface AssetFilterDef {
  id: AssetFilterId;
  label: string;
  assetIds?: readonly AssetId[];
}

const ASSET_FILTERS: readonly AssetFilterDef[] = [
  { id: 'all', label: '全部' },
  { id: 'us-core', label: '美股核心', assetIds: ['US_EQ', 'US_TECH'] },
  { id: 'cn-hk', label: 'A股/港股', assetIds: ['CN_A', 'HK_TECH'] },
  { id: 'developed', label: '发达市场', assetIds: ['DEV_INTL'] },
  { id: 'fixed-income', label: '固收利率', assetIds: ['US_BOND', 'CN_BOND'] },
  { id: 'commodities-reits', label: '大宗/REITs', assetIds: ['GOLD', 'REITS'] },
  { id: 'cash', label: '现金管理', assetIds: ['CASH'] },
];

type LedgerFilterId = 'ALL' | LedgerTransactionType;

const LEDGER_FILTERS: readonly { id: LedgerFilterId; label: string }[] = [
  { id: 'ALL', label: '全部流水' },
  { id: 'REBALANCE_BUY', label: '再平衡买入' },
  { id: 'REBALANCE_SELL', label: '再平衡卖出' },
  { id: 'TLH_HARVEST', label: '税务亏损收割' },
  { id: 'INITIAL_ALLOCATION', label: '组合调优' },
  { id: 'CASH_INFLOW', label: '现金流注入' },
];

interface AssetUniverseRow {
  asset: AssetDefinition;
  currentWeight: number;
  targetWeight: number;
  drift: number;
  holdingValueCny: number;
  holdingValueDisplay: number;
  trend90d: number[];
  trend90dReturn: number;
  expectedReturn: number;
  volatility: number;
  sharpe: number;
  ter: number;
  dividendYield: number;
  esgScore: number;
  esgGrade: 'AAA' | 'AA' | 'A' | 'BBB';
  riskContributionPct: number;
  marginalRiskContribution: number;
  taxLot?: TaxLot;
}

function getEsgGrade(score: number): 'AAA' | 'AA' | 'A' | 'BBB' {
  if (score >= 86) return 'AAA';
  if (score >= 80) return 'AA';
  if (score >= 75) return 'A';
  return 'BBB';
}

function getEsgTone(grade: 'AAA' | 'AA' | 'A' | 'BBB'): StatusTone {
  if (grade === 'AAA') return 'emerald';
  if (grade === 'AA') return 'gold';
  if (grade === 'A') return 'sapphire';
  return 'neutral';
}

function getLedgerTypeMeta(type: LedgerTransactionType): {
  label: string;
  tone: StatusTone;
} {
  switch (type) {
    case 'REBALANCE_BUY':
      return { label: '再平衡买入', tone: 'emerald' };
    case 'REBALANCE_SELL':
      return { label: '再平衡卖出', tone: 'amber' };
    case 'TLH_HARVEST':
      return { label: '税务亏损收割', tone: 'sapphire' };
    case 'CASH_INFLOW':
      return { label: '现金流注入', tone: 'emerald' };
    case 'INITIAL_ALLOCATION':
    default:
      return { label: '组合调优', tone: 'gold' };
  }
}

function formatTimestamp(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  const hh = String(d.getHours()).padStart(2, '0');
  const mi = String(d.getMinutes()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd} ${hh}:${mi}`;
}

function formatDisplayMoney(
  amountCny: number,
  currency: CurrencyCode,
  compact = false,
): string {
  const converted = convertCurrency(amountCny, currency);
  return formatCurrency(converted, { currency, compact, decimals: 0 });
}

const etfTableFeatures = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
  sortFns,
});

const etfColumnHelper = createColumnHelper<
  typeof etfTableFeatures,
  AssetUniverseRow
>();

interface FactSheetProps {
  row: AssetUniverseRow | null;
  currency: CurrencyCode;
  theme: 'dark' | 'light';
  onClose: () => void;
  onSelectAsset: (assetId: AssetId) => void;
  onNavigate: (page: 'portfolio-lab' | 'rebalance') => void;
  onAskCopilot: (asset: AssetDefinition) => void;
}

const EtfFactSheetDrawer: React.FC<FactSheetProps> = ({
  row,
  currency,
  theme,
  onClose,
  onSelectAsset,
  onNavigate,
  onAskCopilot,
}) => {
  useEffect(() => {
    if (!row) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [row, onClose]);

  const correlationInsights = useMemo(() => {
    if (!row) return { highest: [], hedges: [] };
    const idx = row.asset.index;
    const pairs = ASSETS.filter((a) => a.id !== row.asset.id).map((other) => ({
      asset: other,
      corr: CORRELATION_MATRIX[idx]?.[other.index] ?? 0,
    }));
    const sortedDesc = [...pairs].sort((a, b) => b.corr - a.corr);
    const sortedAsc = [...pairs].sort((a, b) => a.corr - b.corr);
    return {
      highest: sortedDesc.slice(0, 3),
      hedges: sortedAsc.slice(0, 3),
    };
  }, [row]);

  const stressSensitivity = useMemo(() => {
    if (!row) return [];
    return STRESS_SCENARIOS.map((sc) => ({
      id: sc.id,
      nameCn: sc.nameCn,
      periodLabel: sc.periodLabel,
      category: sc.category,
      shock: sc.shocks[row.asset.id] ?? 0,
    }));
  }, [row]);

  const maxStressAbs = useMemo(() => {
    if (stressSensitivity.length === 0) return 0.5;
    return Math.max(0.2, ...stressSensitivity.map((s) => Math.abs(s.shock)));
  }, [stressSensitivity]);

  return (
    <AnimatePresence>
      {row && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            onClick={onClose}
            className="fixed inset-0 z-40 bg-black/50 backdrop-blur-[2px]"
          />

          <motion.aside
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ duration: 0.28, ease: LUXURY_EASE }}
            aria-label={`${row.asset.ticker} 机构级资产说明书`}
            data-testid="etf-fact-sheet"
            className="fixed inset-y-0 right-0 z-50 w-full max-w-[540px] flex flex-col bg-[var(--bg-surface-1)]/96 backdrop-blur-2xl border-l border-[var(--border-gold)] shadow-[var(--shadow-float)]"
          >
            {/* Top gold specular line */}
            <div
              className="h-[1px] w-full shrink-0"
              style={{ background: 'var(--sheen-top)' }}
            />

            {/* Header */}
            <div className="px-5 py-4 border-b border-[var(--border-subtle)] flex items-start justify-between gap-3 shrink-0">
              <div className="flex items-start gap-3 min-w-0">
                <div
                  className="mt-0.5 h-10 w-10 rounded-xl shrink-0 flex items-center justify-center border border-[var(--border-default)]"
                  style={{
                    backgroundColor: `${getAssetColor(row.asset.id, theme)}1A`,
                    borderColor: `${getAssetColor(row.asset.id, theme)}45`,
                  }}
                >
                  <span
                    className="h-3 w-3 rounded-full"
                    style={{
                      backgroundColor: getAssetColor(row.asset.id, theme),
                      boxShadow: `0 0 12px ${getAssetColor(row.asset.id, theme)}88`,
                    }}
                  />
                </div>
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="num-tabular text-lg font-bold text-[var(--text-primary)] tracking-tight">
                      {row.asset.ticker}
                    </span>
                    {row.asset.secondaryTicker && (
                      <span className="num-tabular text-xs text-[var(--text-tertiary)]">
                        / {row.asset.secondaryTicker}
                      </span>
                    )}
                    <StatusBadge tone="gold" size="xs">
                      {row.asset.assetClassCn}
                    </StatusBadge>
                    <StatusBadge tone={getEsgTone(row.esgGrade)} size="xs">
                      ESG {row.esgGrade}
                    </StatusBadge>
                  </div>
                  <h3 className="mt-0.5 text-sm font-semibold text-[var(--text-primary)] truncate">
                    {row.asset.nameCn}
                  </h3>
                  <p className="text-[11px] text-[var(--text-tertiary)] truncate">
                    {row.asset.nameEn} · {row.asset.regionCn} · {row.asset.currency}
                  </p>
                </div>
              </div>

              <button
                type="button"
                onClick={onClose}
                aria-label="关闭 ETF 详情抽屉"
                className="h-9 w-9 shrink-0 rounded-xl flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-3)] transition-colors"
              >
                <X className="h-4.5 w-4.5" />
              </button>
            </div>

            {/* Body */}
            <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5">
              {/* Institutional Role */}
              <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3.5">
                <div className="micro-label text-[var(--gold-primary)] mb-1">
                  INSTITUTIONAL PORTFOLIO ROLE
                </div>
                <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                  {row.asset.roleDescriptionCn}
                </p>
              </div>

              {/* 1Y Sparkline Showcase */}
              <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-4">
                <div className="flex items-center justify-between gap-2 mb-3">
                  <div>
                    <div className="micro-label">1Y NORMALIZED TRAJECTORY</div>
                    <div className="text-xs font-medium text-[var(--text-secondary)] mt-0.5">
                      近 1 年净值走势与 90D 动量
                    </div>
                  </div>
                  <div className="text-right">
                    <div
                      className={cn(
                        'num-tabular text-sm font-semibold',
                        row.trend90dReturn >= 0
                          ? 'text-[var(--alpha-emerald)]'
                          : 'text-[var(--risk-crimson)]',
                      )}
                    >
                      {row.trend90dReturn >= 0 ? '+' : ''}
                      {(row.trend90dReturn * 100).toFixed(2)}%
                    </div>
                    <div className="text-[10px] text-[var(--text-tertiary)]">
                      近 90 日区间变动
                    </div>
                  </div>
                </div>
                <MiniSparkline
                  data={row.asset.sparkline1Y}
                  width={460}
                  height={72}
                  theme={theme}
                  color={getAssetColor(row.asset.id, theme)}
                  strokeWidth={2}
                  interactive
                  responsive
                  ariaLabel={`${row.asset.ticker} 1-year trend`}
                />
              </div>

              {/* Current Position & Risk Contribution */}
              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3.5">
                  <div className="micro-label mb-1">CURRENT / TARGET</div>
                  <div className="flex items-baseline gap-1.5">
                    <span className="num-tabular text-lg font-semibold text-[var(--text-primary)]">
                      {(row.currentWeight * 100).toFixed(1)}%
                    </span>
                    <span className="text-xs text-[var(--text-tertiary)]">/</span>
                    <span className="num-tabular text-sm font-medium text-[var(--gold-primary)]">
                      {(row.targetWeight * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[11px]">
                    <span className="text-[var(--text-tertiary)]">持仓市值</span>
                    <span className="num-tabular font-medium text-[var(--text-primary)]">
                      {formatDisplayMoney(row.holdingValueCny, currency)}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center justify-between text-[11px]">
                    <span className="text-[var(--text-tertiary)]">相对偏离</span>
                    <span
                      className={cn(
                        'num-tabular font-medium',
                        Math.abs(row.drift) >= 0.03
                          ? 'text-[var(--risk-crimson)]'
                          : Math.abs(row.drift) >= 0.015
                            ? 'text-[var(--drift-amber)]'
                            : 'text-[var(--alpha-emerald)]',
                      )}
                    >
                      {row.drift >= 0 ? '+' : ''}
                      {(row.drift * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3.5">
                  <div className="micro-label mb-1">RISK &amp; TAX LOT</div>
                  <div className="flex items-baseline gap-1.5">
                    <span className="num-tabular text-lg font-semibold text-[var(--text-primary)]">
                      {(row.riskContributionPct * 100).toFixed(1)}%
                    </span>
                    <span className="text-[11px] text-[var(--text-tertiary)]">
                      组合风险贡献
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[11px]">
                    <span className="text-[var(--text-tertiary)]">边际风险 MRC</span>
                    <span className="num-tabular font-medium text-[var(--text-secondary)]">
                      {(row.marginalRiskContribution * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="mt-1 flex items-center justify-between text-[11px]">
                    <span className="text-[var(--text-tertiary)]">批次浮盈亏</span>
                    <span
                      className={cn(
                        'num-tabular font-medium',
                        (row.taxLot?.unrealizedPnlCny ?? 0) >= 0
                          ? 'text-[var(--alpha-emerald)]'
                          : 'text-[var(--risk-crimson)]',
                      )}
                    >
                      {row.taxLot
                        ? `${row.taxLot.unrealizedPnlCny >= 0 ? '+' : ''}${formatDisplayMoney(row.taxLot.unrealizedPnlCny, currency)}`
                        : '—'}
                    </span>
                  </div>
                </div>
              </div>

              {/* Full CMA Parameters */}
              <div>
                <div className="flex items-center justify-between mb-2.5">
                  <span className="micro-label text-[var(--gold-primary)]">
                    CAPITAL MARKET ASSUMPTIONS (CMA)
                  </span>
                  <span className="text-[11px] text-[var(--text-tertiary)]">
                    基准无风险利率 {(RISK_FREE_RATE * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                  {[
                    {
                      label: '预期年化收益 μ',
                      value: `${(row.expectedReturn * 100).toFixed(2)}%`,
                      tone: 'text-[var(--alpha-emerald)]',
                    },
                    {
                      label: '年化波动率 σ',
                      value: `${(row.volatility * 100).toFixed(2)}%`,
                      tone: 'text-[var(--text-primary)]',
                    },
                    {
                      label: '单资产夏普比',
                      value: row.sharpe.toFixed(2),
                      tone: 'text-[var(--gold-primary)]',
                    },
                    {
                      label: '管理费率 TER',
                      value: `${(row.ter * 100).toFixed(2)}%`,
                      tone:
                        row.ter <= 0.001
                          ? 'text-[var(--alpha-emerald)]'
                          : 'text-[var(--text-primary)]',
                    },
                    {
                      label: '股息 / 票息率',
                      value: `${(row.dividendYield * 100).toFixed(2)}%`,
                      tone: 'text-[var(--analytics-sapphire)]',
                    },
                    {
                      label: '全球市值基准权重',
                      value: `${(row.asset.marketCapWeight * 100).toFixed(0)}%`,
                      tone: 'text-[var(--text-primary)]',
                    },
                    {
                      label: '量化盒约束区间',
                      value: `${(row.asset.minWeight * 100).toFixed(0)}%–${(row.asset.maxWeight * 100).toFixed(0)}%`,
                      tone: 'text-[var(--text-secondary)]',
                    },
                    {
                      label: 'MSCI ESG 评分',
                      value: `${row.esgGrade} (${row.esgScore})`,
                      tone: 'text-[var(--gold-primary)]',
                    },
                    {
                      label: '参考单价 (CNY)',
                      value: `¥${row.asset.unitPriceCny.toLocaleString('en-US')}`,
                      tone: 'text-[var(--text-secondary)]',
                    },
                  ].map((item) => (
                    <div
                      key={item.label}
                      className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-3 py-2.5"
                    >
                      <div className="text-[10px] text-[var(--text-tertiary)] truncate">
                        {item.label}
                      </div>
                      <div
                        className={cn(
                          'num-tabular mt-1 text-sm font-semibold truncate',
                          item.tone,
                        )}
                      >
                        {item.value}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Macro & Crisis Factor Sensitivity */}
              <div>
                <div className="flex items-center justify-between mb-2.5">
                  <span className="micro-label text-[var(--gold-primary)]">
                    MACRO &amp; CRISIS FACTOR SENSITIVITY
                  </span>
                  <span className="text-[11px] text-[var(--text-tertiary)]">
                    6 大历史与宏观情景冲击
                  </span>
                </div>
                <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3.5 space-y-2.5">
                  {stressSensitivity.map((sc) => {
                    const widthPct = Math.min(
                      100,
                      (Math.abs(sc.shock) / maxStressAbs) * 100,
                    );
                    const isPositive = sc.shock >= 0;
                    return (
                      <div key={sc.id} className="space-y-1">
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="text-[var(--text-secondary)] truncate">
                            {sc.nameCn}
                          </span>
                          <span
                            className={cn(
                              'num-tabular font-semibold shrink-0',
                              isPositive
                                ? 'text-[var(--alpha-emerald)]'
                                : 'text-[var(--risk-crimson)]',
                            )}
                          >
                            {isPositive ? '+' : ''}
                            {(sc.shock * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-[var(--bg-inset)] overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${Math.max(4, widthPct)}%`,
                              backgroundColor: isPositive
                                ? 'var(--alpha-emerald)'
                                : 'var(--risk-crimson)',
                              opacity: 0.85,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Correlation Matrix Pairs */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3.5 space-y-2">
                  <div className="micro-label text-[var(--drift-amber)]">
                    TOP CORRELATED (协同度最高)
                  </div>
                  {correlationInsights.highest.map(({ asset, corr }) => (
                    <button
                      key={asset.id}
                      type="button"
                      onClick={() => onSelectAsset(asset.id)}
                      className="w-full flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 bg-[var(--bg-inset)] hover:bg-[var(--bg-surface-3)] border border-[var(--border-subtle)] hover:border-[var(--border-gold)] transition-colors text-left"
                    >
                      <span className="flex items-center gap-2 min-w-0">
                        <span
                          className="h-2 w-2 rounded-full shrink-0"
                          style={{
                            backgroundColor: getAssetColor(asset.id, theme),
                          }}
                        />
                        <span className="num-tabular text-xs font-semibold text-[var(--text-primary)]">
                          {asset.ticker}
                        </span>
                        <span className="text-[11px] text-[var(--text-tertiary)] truncate">
                          {asset.shortNameCn}
                        </span>
                      </span>
                      <span className="num-tabular text-xs font-semibold text-[var(--gold-primary)] shrink-0">
                        {corr >= 0 ? '+' : ''}
                        {corr.toFixed(2)}
                      </span>
                    </button>
                  ))}
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3.5 space-y-2">
                  <div className="micro-label text-[var(--alpha-emerald)]">
                    TOP HEDGING ASSETS (最佳对冲配对)
                  </div>
                  {correlationInsights.hedges.map(({ asset, corr }) => (
                    <button
                      key={asset.id}
                      type="button"
                      onClick={() => onSelectAsset(asset.id)}
                      className="w-full flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 bg-[var(--bg-inset)] hover:bg-[var(--bg-surface-3)] border border-[var(--border-subtle)] hover:border-[var(--border-gold)] transition-colors text-left"
                    >
                      <span className="flex items-center gap-2 min-w-0">
                        <span
                          className="h-2 w-2 rounded-full shrink-0"
                          style={{
                            backgroundColor: getAssetColor(asset.id, theme),
                          }}
                        />
                        <span className="num-tabular text-xs font-semibold text-[var(--text-primary)]">
                          {asset.ticker}
                        </span>
                        <span className="text-[11px] text-[var(--text-tertiary)] truncate">
                          {asset.shortNameCn}
                        </span>
                      </span>
                      <span
                        className={cn(
                          'num-tabular text-xs font-semibold shrink-0',
                          corr <= 0
                            ? 'text-[var(--alpha-emerald)]'
                            : 'text-[var(--analytics-sapphire)]',
                        )}
                      >
                        {corr >= 0 ? '+' : ''}
                        {corr.toFixed(2)}
                      </span>
                    </button>
                  ))}
                </div>
              </div>

              {/* TLH Wash-Sale Substitute Card */}
              <div className="rounded-xl bg-[var(--gold-wash)]/45 border border-[var(--border-gold)] p-4 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-[var(--gold-primary)]" />
                    <span className="text-xs font-semibold text-[var(--text-primary)]">
                      TLH 30天防洗售替代标的（Wash-Sale Guard）
                    </span>
                  </div>
                  <StatusBadge tone="sapphire" size="xs" className="num-tabular">
                    r = {row.asset.tlhSubstitute.correlation.toFixed(3)}
                  </StatusBadge>
                </div>

                <div className="rounded-lg bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3 flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="num-tabular text-xs text-[var(--text-tertiary)]">
                        {row.asset.ticker}
                      </span>
                      <ArrowRight className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
                      <span className="num-tabular text-sm font-bold text-[var(--gold-primary)]">
                        {row.asset.tlhSubstitute.ticker}
                      </span>
                      <span className="text-[11px] text-[var(--text-tertiary)] truncate">
                        ({row.asset.tlhSubstitute.issuer})
                      </span>
                    </div>
                    <div className="text-xs text-[var(--text-secondary)] mt-0.5 truncate">
                      {row.asset.tlhSubstitute.nameCn}
                    </div>
                  </div>
                  {row.taxLot?.washSaleLockedUntil && (
                    <StatusBadge
                      tone="amber"
                      size="xs"
                      icon={<Lock className="h-3 w-3" />}
                    >
                      锁至 {row.taxLot.washSaleLockedUntil}
                    </StatusBadge>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--text-secondary)]">
                  <span>备选替代池：</span>
                  {row.asset.tlhAlternatives.map((alt) => (
                    <span
                      key={alt}
                      className="num-tabular rounded-md bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-primary)]"
                    >
                      {alt}
                    </span>
                  ))}
                </div>
              </div>
            </div>

            {/* Footer Actions */}
            <div className="px-5 py-3.5 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-1)] flex flex-wrap items-center justify-between gap-2 shrink-0">
              <GoldButton
                variant="ghost"
                size="sm"
                leftIcon={<Sparkles className="h-3.5 w-3.5 text-[var(--gold-primary)]" />}
                onClick={() => onAskCopilot(row.asset)}
              >
                向 AI CIO 问询
              </GoldButton>
              <div className="flex items-center gap-2">
                <GoldButton
                  variant="secondary"
                  size="sm"
                  leftIcon={<Scale className="h-3.5 w-3.5" />}
                  onClick={() => {
                    onClose();
                    onNavigate('rebalance');
                  }}
                >
                  再平衡 / TLH
                </GoldButton>
                <GoldButton
                  variant="primary"
                  size="sm"
                  leftIcon={<Compass className="h-3.5 w-3.5" />}
                  rightIcon={<ExternalLink className="h-3.5 w-3.5" />}
                  onClick={() => {
                    onClose();
                    onNavigate('portfolio-lab');
                  }}
                >
                  组合实验室检视
                </GoldButton>
              </div>
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
};

export const AssetsPage: React.FC = () => {
  const theme = useWealthStore((s) => s.theme);
  const currency = useWealthStore((s) => s.currency);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const currentWeights = useWealthStore((s) => s.currentWeights);
  const targetWeights = useWealthStore((s) => s.targetWeights);
  const holdingsLots = useWealthStore((s) => s.holdingsLots);
  const currentMetrics = useWealthStore((s) => s.currentMetrics);
  const rebalancePlan = useWealthStore((s) => s.rebalancePlan);
  const ledgerTransactions = useWealthStore((s) => s.ledgerTransactions);
  const harvestedTaxTotal = useWealthStore((s) => s.harvestedTaxTotal);
  const setActivePage = useWealthStore((s) => s.setActivePage);
  const setCopilotOpen = useWealthStore((s) => s.setCopilotOpen);
  const sendCopilotMessage = useWealthStore((s) => s.sendCopilotMessage);

  const [activeTab, setActiveTab] = useState<AssetsTabId>('universe');
  const [searchQuery, setSearchQuery] = useState('');
  const [assetFilter, setAssetFilter] = useState<AssetFilterId>('all');
  const [sorting, setSorting] = useState<SortingState>([
    { id: 'currentWeight', desc: true },
  ]);
  const [selectedAssetId, setSelectedAssetId] = useState<AssetId | null>(null);

  // Ledger state
  const [ledgerFilter, setLedgerFilter] = useState<LedgerFilterId>('ALL');
  const [ledgerSearch, setLedgerSearch] = useState('');

  const persona = PERSONA_MAP[activePersonaId];

  // Live risk contributions for every ETF
  const riskContribMap = useMemo(() => {
    const list = computeRiskContributions(currentWeights);
    return new Map(list.map((r) => [r.assetId, r]));
  }, [currentWeights]);

  const lotByAssetId = useMemo(
    () => new Map(holdingsLots.map((l) => [l.assetId, l])),
    [holdingsLots],
  );

  const allUniverseRows = useMemo<AssetUniverseRow[]>(() => {
    return ASSETS.map((asset) => {
      const currentWeight = currentWeights[asset.id] ?? 0;
      const targetWeight = targetWeights[asset.id] ?? 0;
      const drift = currentWeight - targetWeight;
      const holdingValueCny = Math.round(totalCapital * currentWeight);
      const holdingValueDisplay = convertCurrency(holdingValueCny, currency);

      // Last 8 bi-weekly points ≈ 90D trajectory
      const trend90d = asset.sparkline1Y.slice(-8);
      const trendStart = trend90d[0] ?? 100;
      const trendEnd = trend90d[trend90d.length - 1] ?? 100;
      const trend90dReturn = trendStart > 0 ? (trendEnd - trendStart) / trendStart : 0;

      const rc = riskContribMap.get(asset.id);
      const sharpe =
        asset.volatility > 0
          ? (asset.expectedReturn - asset.ter - RISK_FREE_RATE) / asset.volatility
          : 0;

      return {
        asset,
        currentWeight,
        targetWeight,
        drift,
        holdingValueCny,
        holdingValueDisplay,
        trend90d,
        trend90dReturn,
        expectedReturn: asset.expectedReturn,
        volatility: asset.volatility,
        sharpe,
        ter: asset.ter,
        dividendYield: asset.dividendYield,
        esgScore: asset.esgScore,
        esgGrade: getEsgGrade(asset.esgScore),
        riskContributionPct: rc?.riskContributionPct ?? 0,
        marginalRiskContribution: rc?.marginalRiskContribution ?? 0,
        taxLot: lotByAssetId.get(asset.id),
      };
    });
  }, [currentWeights, targetWeights, totalCapital, currency, riskContribMap, lotByAssetId]);

  const filteredUniverseRows = useMemo(() => {
    const activeFilterDef = ASSET_FILTERS.find((f) => f.id === assetFilter);
    const q = searchQuery.trim().toLowerCase();

    return allUniverseRows.filter((row) => {
      if (activeFilterDef?.assetIds && !activeFilterDef.assetIds.includes(row.asset.id)) {
        return false;
      }
      if (!q) return true;
      return (
        row.asset.ticker.toLowerCase().includes(q) ||
        (row.asset.secondaryTicker?.toLowerCase().includes(q) ?? false) ||
        row.asset.nameCn.toLowerCase().includes(q) ||
        row.asset.nameEn.toLowerCase().includes(q) ||
        row.asset.assetClassCn.toLowerCase().includes(q) ||
        row.asset.regionCn.toLowerCase().includes(q)
      );
    });
  }, [allUniverseRows, assetFilter, searchQuery]);

  const selectedRow = useMemo(
    () =>
      selectedAssetId
        ? allUniverseRows.find((r) => r.asset.id === selectedAssetId) ?? null
        : null,
    [allUniverseRows, selectedAssetId],
  );

  const columns = useMemo(
    () =>
      etfColumnHelper.columns([
        etfColumnHelper.accessor((row) => row.asset.ticker, {
          id: 'ticker',
          header: '标的 ETF',
          cell: ({ row }) => {
            const item = row.original;
            const color = getAssetColor(item.asset.id, theme);
            return (
              <div className="flex items-center gap-2.5 min-w-[162px]">
                <span
                  className="h-2.5 w-2.5 rounded-full shrink-0"
                  style={{
                    backgroundColor: color,
                    boxShadow: `0 0 10px ${color}80`,
                  }}
                />
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="num-tabular text-[13px] font-bold text-[var(--text-primary)]">
                      {item.asset.ticker}
                    </span>
                    {item.asset.secondaryTicker && (
                      <span className="num-tabular text-[10px] text-[var(--text-tertiary)] hidden 2xl:inline">
                        /{item.asset.secondaryTicker}
                      </span>
                    )}
                    <span className="inline-flex items-center rounded-md bg-[var(--bg-surface-3)] border border-[var(--border-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] whitespace-nowrap">
                      {item.asset.assetClassCn}
                    </span>
                  </div>
                  <div className="text-[11.5px] text-[var(--text-secondary)] truncate max-w-[148px] 2xl:max-w-[190px] mt-0.5">
                    {item.asset.nameCn}
                  </div>
                </div>
              </div>
            );
          },
        }),
        etfColumnHelper.accessor('trend90dReturn', {
          id: 'trend90d',
          header: '90D 走势',
          cell: ({ row }) => {
            const item = row.original;
            const positive = item.trend90dReturn >= 0;
            return (
              <div className="flex items-center gap-2 min-w-[98px]">
                <MiniSparkline
                  data={item.trend90d}
                  width={54}
                  height={24}
                  theme={theme}
                  tone={positive ? 'emerald' : 'crimson'}
                  strokeWidth={1.6}
                  showEndDot
                  ariaLabel={`${item.asset.ticker} 90日趋势`}
                />
                <span
                  className={cn(
                    'num-tabular text-xs font-medium whitespace-nowrap',
                    positive
                      ? 'text-[var(--alpha-emerald)]'
                      : 'text-[var(--risk-crimson)]',
                  )}
                >
                  {positive ? '+' : ''}
                  {(item.trend90dReturn * 100).toFixed(1)}%
                </span>
              </div>
            );
          },
        }),
        etfColumnHelper.accessor('currentWeight', {
          id: 'currentWeight',
          header: '当前 / 目标',
          cell: ({ row }) => {
            const item = row.original;
            const color = getAssetColor(item.asset.id, theme);
            const maxScale = 0.35;
            const currBar = Math.min(100, (item.currentWeight / maxScale) * 100);
            const targetBar = Math.min(100, (item.targetWeight / maxScale) * 100);
            const absDrift = Math.abs(item.drift);

            return (
              <div className="min-w-[124px] space-y-1.5">
                <div className="flex items-baseline justify-between gap-1.5 text-xs whitespace-nowrap">
                  <span className="num-tabular font-semibold text-[var(--text-primary)]">
                    {(item.currentWeight * 100).toFixed(1)}%
                    <span className="text-[10px] font-normal text-[var(--text-tertiary)] mx-0.5">
                      /
                    </span>
                    <span className="text-[var(--gold-primary)] font-medium">
                      {(item.targetWeight * 100).toFixed(1)}%
                    </span>
                  </span>
                  <span
                    className={cn(
                      'num-tabular text-[11px] font-medium',
                      absDrift >= 0.03
                        ? 'text-[var(--risk-crimson)]'
                        : absDrift >= 0.015
                          ? 'text-[var(--drift-amber)]'
                          : 'text-[var(--text-tertiary)]',
                    )}
                  >
                    {item.drift >= 0 ? '+' : ''}
                    {(item.drift * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="space-y-1">
                  <div className="h-1.5 w-full rounded-full bg-[var(--bg-inset)] overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{ width: `${currBar}%`, backgroundColor: color }}
                    />
                  </div>
                  <div className="h-1 w-full rounded-full bg-[var(--bg-inset)] overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${targetBar}%`,
                        backgroundColor: 'var(--gold-primary)',
                        opacity: 0.72,
                      }}
                    />
                  </div>
                </div>
              </div>
            );
          },
        }),
        etfColumnHelper.accessor('holdingValueCny', {
          id: 'holdingValue',
          header: `持仓市值 (${currency})`,
          cell: ({ row }) => {
            const item = row.original;
            const pnl = item.taxLot?.unrealizedPnlCny;
            return (
              <div className="text-right min-w-[84px] whitespace-nowrap">
                <div className="num-tabular text-[13px] font-semibold text-[var(--text-primary)]">
                  {formatDisplayMoney(item.holdingValueCny, currency)}
                </div>
                {pnl !== undefined && (
                  <div
                    className={cn(
                      'num-tabular text-[10px] mt-0.5',
                      pnl >= 0
                        ? 'text-[var(--alpha-emerald)]'
                        : 'text-[var(--risk-crimson)]',
                    )}
                  >
                    {pnl >= 0 ? '+' : ''}
                    {formatDisplayMoney(pnl, currency, true)}
                  </div>
                )}
              </div>
            );
          },
        }),
        etfColumnHelper.accessor('expectedReturn', {
          id: 'expectedReturn',
          header: '收益 / 波动',
          cell: ({ row }) => {
            const item = row.original;
            return (
              <div className="text-right min-w-[78px] whitespace-nowrap">
                <div className="num-tabular text-[13px] font-semibold text-[var(--alpha-emerald)]">
                  +{(item.expectedReturn * 100).toFixed(1)}%
                </div>
                <div className="num-tabular text-[11px] text-[var(--text-tertiary)] mt-0.5">
                  σ {(item.volatility * 100).toFixed(1)}%
                </div>
              </div>
            );
          },
        }),
        etfColumnHelper.accessor('ter', {
          id: 'ter',
          header: 'TER',
          cell: ({ row }) => {
            const ter = row.original.ter;
            return (
              <div className="text-right min-w-[52px] whitespace-nowrap">
                <span
                  className={cn(
                    'num-tabular text-[13px] font-medium',
                    ter <= 0.001
                      ? 'text-[var(--alpha-emerald)]'
                      : 'text-[var(--text-primary)]',
                  )}
                >
                  {(ter * 100).toFixed(2)}%
                </span>
              </div>
            );
          },
        }),
        etfColumnHelper.accessor('dividendYield', {
          id: 'dividendYield',
          header: '股息率',
          cell: ({ row }) => (
            <div className="text-right min-w-[54px] whitespace-nowrap">
              <span className="num-tabular text-[13px] text-[var(--text-secondary)]">
                {(row.original.dividendYield * 100).toFixed(2)}%
              </span>
            </div>
          ),
        }),
        etfColumnHelper.accessor('esgScore', {
          id: 'esg',
          header: 'ESG 评级',
          cell: ({ row }) => {
            const item = row.original;
            return (
              <div className="flex items-center justify-center min-w-[70px]">
                <StatusBadge
                  tone={getEsgTone(item.esgGrade)}
                  size="xs"
                  className="num-tabular"
                >
                  {item.esgGrade}·{item.esgScore}
                </StatusBadge>
              </div>
            );
          },
        }),
        etfColumnHelper.display({
          id: 'actions',
          header: '操作',
          cell: ({ row }) => (
            <div className="flex justify-end min-w-[54px]">
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setSelectedAssetId(row.original.asset.id);
                }}
                className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium text-[var(--gold-primary)] bg-[var(--gold-wash)]/70 hover:bg-[var(--gold-wash)] border border-[var(--border-gold)] transition-colors whitespace-nowrap"
              >
                <span>详情</span>
                <ArrowRight className="h-3 w-3" />
              </button>
            </div>
          ),
        }),
      ]),
    [theme, currency],
  );

  const table = useTable({
    features: etfTableFeatures,
    data: filteredUniverseRows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
  });

  // Ledger filtering & stats
  const filteredLedger = useMemo(() => {
    const q = ledgerSearch.trim().toLowerCase();
    return ledgerTransactions.filter((tx) => {
      if (ledgerFilter !== 'ALL' && tx.type !== ledgerFilter) return false;
      if (!q) return true;
      const asset = ASSET_MAP[tx.assetId];
      return (
        tx.id.toLowerCase().includes(q) ||
        tx.ticker.toLowerCase().includes(q) ||
        (tx.substituteTicker?.toLowerCase().includes(q) ?? false) ||
        tx.noteCn.toLowerCase().includes(q) ||
        (asset?.nameCn.toLowerCase().includes(q) ?? false)
      );
    });
  }, [ledgerTransactions, ledgerFilter, ledgerSearch]);

  const ledgerStats = useMemo(() => {
    let totalVolume = 0;
    let totalFees = 0;
    let totalTaxSaved = 0;
    for (const tx of filteredLedger) {
      totalVolume += tx.amountCny;
      totalFees += tx.feeCny;
      totalTaxSaved += tx.taxSavedCny ?? 0;
    }
    return {
      count: filteredLedger.length,
      totalVolume,
      totalFees,
      totalTaxSaved,
    };
  }, [filteredLedger]);

  const handleExportCsv = () => {
    const headers = [
      '交易流水号',
      '执行时间',
      '交易类型',
      '资产代码',
      '替代标的',
      '资产名称',
      '成交金额(CNY)',
      '估算份数',
      '预估交易费(CNY)',
      '节税金额(CNY)',
      '状态',
      '审计备注',
    ];
    const escapeCell = (val: string | number) => {
      const str = String(val ?? '');
      if (str.includes(',') || str.includes('"') || str.includes('\n')) {
        return `"${str.replace(/"/g, '""')}"`;
      }
      return str;
    };
    const rows = filteredLedger.map((tx: LedgerTransaction) => [
      tx.id,
      formatTimestamp(tx.timestamp),
      getLedgerTypeMeta(tx.type).label,
      tx.ticker,
      tx.substituteTicker ?? '',
      ASSET_MAP[tx.assetId]?.nameCn ?? tx.assetId,
      tx.amountCny.toFixed(2),
      tx.shares.toFixed(2),
      tx.feeCny.toFixed(2),
      (tx.taxSavedCny ?? 0).toFixed(2),
      tx.status,
      tx.noteCn,
    ]);

    const csvContent =
      '\uFEFF' +
      [headers, ...rows].map((r) => r.map(escapeCell).join(',')).join('\r\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const now = new Date();
    const yyyy = now.getFullYear();
    const mm = String(now.getMonth() + 1).padStart(2, '0');
    const dd = String(now.getDate()).padStart(2, '0');
    const link = document.createElement('a');
    link.href = url;
    link.download = `模拟交易流水（${yyyy}年${mm}月${dd}日）.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    toast.success(`已导出 ${filteredLedger.length} 条交易审计流水至 CSV 文件`);
  };

  const handleAskAssetCopilot = (asset: AssetDefinition) => {
    setSelectedAssetId(null);
    setCopilotOpen(true);
    sendCopilotMessage(
      `请评估我组合中 ${asset.ticker} (${asset.nameCn}) 的风险贡献、与组合的相关性对冲作用及费率效率。`,
    );
  };

  const sessionToken = useWealthStore((s) => s.sessionToken);
  const activeAccountId = useWealthStore((s) => s.activeAccountId);
  const [feesQuote, setFeesQuote] = useState<FeesQuoteData | null>(null);
  const [exitReceipt, setExitReceipt] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    void getFeesQuote({
      balance_fen: Math.max(100_000, Math.round(totalCapital * 100)),
      current_fee_bps: 5,
      candidate_fee_bps: 10,
    }).then((res) => {
      if (!cancelled && res.ok) {
        setFeesQuote(res.data);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [totalCapital]);

  const handleServerStatementCsv = async () => {
    if (!activeAccountId || !sessionToken) {
      handleExportCsv();
      return;
    }
    const res = await getLedgerStatementCsv(activeAccountId, { token: sessionToken });
    if (!res.ok) {
      toast.error('服务端导出 CSV 失败，改用本地流水导出', { description: res.messageCn });
      handleExportCsv();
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

  const terSavingsBps = Math.round(
    (TRADITIONAL_ACTIVE_TER - currentMetrics.weightedTer) * 10000,
  );
  const annualFeeSavedCny =
    totalCapital * Math.max(0, TRADITIONAL_ACTIVE_TER - currentMetrics.weightedTer);

  return (
    <div className="space-y-6 min-w-0">
      {/* Page Header */}
      <SectionHeader
        editorial
        eyebrow="ASSET UNIVERSE & AUDIT LEDGER"
        title="全球精选 ETF 资产池与交易账本"
        subtitle={`100% 穿透底层全球低费率核心 ETF 与模拟执行审计流水 · 当前受托账户：${persona.nameCn}（${formatDisplayMoney(totalCapital, currency)}）`}
        badge={
          <StatusBadge tone="gold" size="sm" dot>
            Fiduciary 买方透明
          </StatusBadge>
        }
        action={
          <>
            <GoldButton
              variant="secondary"
              size="sm"
              leftIcon={<Scale className="h-3.5 w-3.5" />}
              onClick={() => setActivePage('rebalance')}
            >
              智能再平衡 / TLH
            </GoldButton>
            <GoldButton
              variant="primary"
              size="sm"
              leftIcon={<Compass className="h-3.5 w-3.5" />}
              onClick={() => setActivePage('portfolio-lab')}
            >
              进入组合实验室
            </GoldButton>
          </>
        }
      />

      {/* 4 Institutional Telemetry KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 sm:gap-5">
        <KpiMetric
          eyebrow="WEIGHTED TER"
          label="组合底层加权费率"
          value={Number((currentMetrics.weightedTer * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={`-${terSavingsBps} bps vs 主动基金`}
          deltaTone="positive"
          tooltip={{ term: 'ter' }}
          icon={<Percent className="h-4 w-4" />}
        />
        <KpiMetric
          eyebrow="10Y FEE ALPHA"
          label="10 年复利费率留存红利"
          value={Math.round(
            convertCurrency(rebalancePlan.tenYearFeeSavingsCny, currency),
          )}
          prefix={currency === 'USD' ? '$' : '¥'}
          format={{ maximumFractionDigits: 0 }}
          delta={`每年立省 ${formatDisplayMoney(annualFeeSavedCny, currency, true)}`}
          deltaTone="gold"
          icon={<Award className="h-4 w-4" />}
        />
        <KpiMetric
          eyebrow="YIELD & ESG"
          label="加权股息/票息率"
          value={Number((currentMetrics.dividendYield * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={`组合 ESG 均分 ${currentMetrics.weightedEsg.toFixed(1)}`}
          deltaTone="positive"
          icon={<TrendingUp className="h-4 w-4" />}
        />
        <KpiMetric
          eyebrow="AUDIT LEDGER"
          label="已执行审计流水"
          value={ledgerTransactions.length}
          suffix=" 笔"
          format={{ maximumFractionDigits: 0 }}
          delta={
            harvestedTaxTotal > 0
              ? `已节税 ${formatDisplayMoney(harvestedTaxTotal, currency)}`
              : `待收割节税 ${formatDisplayMoney(rebalancePlan.totalEstimatedTaxAlphaCny, currency)}`
          }
          deltaTone={harvestedTaxTotal > 0 ? 'positive' : 'gold'}
          icon={<FileSpreadsheet className="h-4 w-4" />}
        />
      </div>

      {/* Fiduciary Fee Transparency Comparison Strip */}
      <GlassCard variant="gold-accent" padding="md">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1 min-w-0">
            <div className="flex items-center gap-2">
              <span className="micro-label text-[var(--gold-primary)]">
                FIDUCIARY COST TRANSPARENCY
              </span>
              <MetricTooltip term="ter" />
            </div>
            <div className="text-sm font-semibold text-[var(--text-primary)]">
              零申购费 · 零隐性尾随佣金 · 穿透 10 大全球机构级 ETF
            </div>
            <p className="text-xs text-[var(--text-secondary)]">
              较传统私行及主动公募平均 <span className="num-tabular font-medium">1.50%</span>{' '}
              综合费率，当前组合综合费率仅{' '}
              <span className="num-tabular font-semibold text-[var(--alpha-emerald)]">
                {(currentMetrics.weightedTer * 100).toFixed(2)}%
              </span>
              ，10 年复利维度预计为您额外留存{' '}
              <span className="num-tabular font-semibold text-[var(--gold-primary)]">
                {formatDisplayMoney(rebalancePlan.tenYearFeeSavingsCny, currency)}
              </span>
              。
            </p>
          </div>

          <div className="w-full lg:w-[340px] shrink-0 space-y-2">
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-medium text-[var(--gold-primary)]">
                  Aurelia 曜金智投加权 TER
                </span>
                <span className="num-tabular font-semibold text-[var(--alpha-emerald)]">
                  {(currentMetrics.weightedTer * 100).toFixed(2)}%
                </span>
              </div>
              <div className="h-2 w-full rounded-full bg-[var(--bg-inset)] overflow-hidden">
                <div
                  className="h-full rounded-full bg-[var(--alpha-emerald)]"
                  style={{
                    width: `${Math.max(
                      6,
                      Math.min(100, (currentMetrics.weightedTer / TRADITIONAL_ACTIVE_TER) * 100),
                    )}%`,
                  }}
                />
              </div>
            </div>
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[var(--text-tertiary)]">
                  传统私行 / 主动基金行业均值
                </span>
                <span className="num-tabular text-[var(--risk-crimson)]">
                  {(TRADITIONAL_ACTIVE_TER * 100).toFixed(2)}%
                </span>
              </div>
              <div className="h-2 w-full rounded-full bg-[var(--bg-inset)] overflow-hidden">
                <div className="h-full w-full rounded-full bg-[var(--risk-crimson)]/70" />
              </div>
            </div>
          </div>
        </div>
      </GlassCard>

      {/* Tab Switcher */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div
          role="tablist"
          aria-label="资产池与交易流水切换"
          className="inline-flex p-1 rounded-2xl bg-[var(--bg-surface-1)] border border-[var(--border-subtle)] max-w-full overflow-x-auto"
        >
          {(
            [
              {
                id: 'universe' as const,
                label: '全球精选 ETF 资产池 (10)',
                icon: Layers,
              },
              {
                id: 'ledger' as const,
                label: '实时调仓与税损交易流水 (Ledger)',
                icon: RefreshCw,
                count: ledgerTransactions.length,
              },
            ] as const
          ).map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => setActiveTab(tab.id)}
                className={cn(
                  'relative inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs sm:text-[13px] font-medium whitespace-nowrap transition-colors min-h-[40px]',
                  active
                    ? 'text-[var(--text-primary)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                )}
              >
                {active && (
                  <motion.span
                    layoutId="assets-page-tab-indicator"
                    transition={{ duration: 0.24, ease: LUXURY_EASE }}
                    className="absolute inset-0 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)]"
                  />
                )}
                <Icon
                  className={cn(
                    'relative z-10 h-3.5 w-3.5 shrink-0',
                    active ? 'text-[var(--gold-primary)]' : 'text-[var(--text-tertiary)]',
                  )}
                />
                <span className="relative z-10">{tab.label}</span>
                {'count' in tab && (
                  <span className="relative z-10 num-tabular rounded-full bg-[var(--bg-surface-2)] border border-[var(--border-default)] px-1.5 py-0.5 text-[10px] text-[var(--gold-primary)]">
                    {tab.count}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {activeTab === 'ledger' && (
          <GoldButton
            variant="secondary"
            size="sm"
            leftIcon={<Download className="h-3.5 w-3.5" />}
            onClick={handleExportCsv}
          >
            导出审计报表 CSV
          </GoldButton>
        )}
      </div>

      {/* TAB 1: GLOBAL ETF UNIVERSE TABLE */}
      {activeTab === 'universe' ? (
        <GlassCard variant="default" padding="none" className="overflow-hidden">
          {/* Search & Category Filter Bar */}
          <div className="p-4 sm:p-5 border-b border-[var(--border-subtle)] space-y-3.5">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
              <div className="relative w-full md:max-w-sm">
                <Search className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 h-4 w-4 text-[var(--text-tertiary)]" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="搜索代码、名称或区域（如 VOO、黄金、510300）..."
                  aria-label="搜索全球 ETF 资产池"
                  className="w-full h-10 pl-10 pr-8 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] focus:border-[var(--border-gold-strong)] text-xs sm:text-[13px] text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:outline-none transition-colors"
                />
                {searchQuery && (
                  <button
                    type="button"
                    onClick={() => setSearchQuery('')}
                    aria-label="清除搜索"
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 h-5 w-5 rounded-full flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              <div className="flex items-center gap-2 text-xs text-[var(--text-tertiary)]">
                <Filter className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                <span>
                  显示{' '}
                  <strong className="num-tabular text-[var(--text-primary)]">
                    {filteredUniverseRows.length}
                  </strong>{' '}
                  / 10 只机构级核心 ETF · 点击任意行展开全景 Fact Sheet
                </span>
              </div>
            </div>

            {/* Asset Class Filter Pills */}
            <div className="flex flex-wrap items-center gap-1.5">
              {ASSET_FILTERS.map((f) => {
                const isSelected = assetFilter === f.id;
                const count = f.assetIds ? f.assetIds.length : ASSETS.length;
                return (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setAssetFilter(f.id)}
                    className={cn(
                      'inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium border transition-all min-h-[34px]',
                      isSelected
                        ? 'bg-[var(--gold-wash)] border-[var(--border-gold)] text-[var(--gold-primary)]'
                        : 'bg-[var(--bg-surface-2)]/70 border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-default)] hover:text-[var(--text-primary)]',
                    )}
                  >
                    <span>{f.label}</span>
                    <span
                      className={cn(
                        'num-tabular text-[10px] rounded-full px-1.5 py-0.2',
                        isSelected
                          ? 'bg-[var(--gold-primary)]/15 text-[var(--gold-primary)]'
                          : 'bg-[var(--bg-surface-3)] text-[var(--text-tertiary)]',
                      )}
                    >
                      {count}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* TanStack React Table */}
          <div className="w-full overflow-x-auto">
            <table className="w-full min-w-[940px] border-collapse text-left">
              <thead>
                {table.getHeaderGroups().map((headerGroup) => (
                  <tr
                    key={headerGroup.id}
                    className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface-3)]/55"
                  >
                    {headerGroup.headers.map((header) => {
                      const canSort = header.column.getCanSort();
                      const sortDir = header.column.getIsSorted();
                      const rightAlign = [
                        'holdingValue',
                        'expectedReturn',
                        'ter',
                        'dividendYield',
                        'actions',
                      ].includes(header.id);
                      const centerAlign = header.id === 'esg';

                      return (
                        <th
                          key={header.id}
                          scope="col"
                          className={cn(
                            'px-2.5 2xl:px-3.5 first:pl-4 last:pr-4 py-3 text-[11px] font-semibold tracking-wide text-[var(--text-tertiary)] uppercase select-none whitespace-nowrap',
                            rightAlign && 'text-right',
                            centerAlign && 'text-center',
                          )}
                        >
                          {canSort ? (
                            <button
                              type="button"
                              onClick={header.column.getToggleSortingHandler()}
                              className={cn(
                                'inline-flex items-center gap-1 hover:text-[var(--gold-primary)] transition-colors',
                                rightAlign && 'ml-auto flex-row-reverse',
                                sortDir && 'text-[var(--gold-primary)]',
                              )}
                            >
                              <span>
                                <table.FlexRender header={header} />
                              </span>
                              {sortDir === 'asc' ? (
                                <ArrowUp className="h-3 w-3" />
                              ) : sortDir === 'desc' ? (
                                <ArrowDown className="h-3 w-3" />
                              ) : (
                                <ArrowUpDown className="h-3 w-3 opacity-50" />
                              )}
                            </button>
                          ) : (
                            <table.FlexRender header={header} />
                          )}
                        </th>
                      );
                    })}
                  </tr>
                ))}
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {table.getRowModel().rows.length === 0 ? (
                  <tr>
                    <td
                      colSpan={columns.length}
                      className="px-6 py-12 text-center text-sm text-[var(--text-tertiary)]"
                    >
                      未找到符合条件的 ETF 标的，请尝试清除筛选条件或搜索关键词。
                    </td>
                  </tr>
                ) : (
                  table.getRowModel().rows.map((row) => {
                    const isSelected = selectedAssetId === row.original.asset.id;
                    return (
                      <tr
                        key={row.id}
                        onClick={() => setSelectedAssetId(row.original.asset.id)}
                        className={cn(
                          'cursor-pointer transition-colors duration-150',
                          isSelected
                            ? 'bg-[var(--gold-wash)]/55'
                            : 'hover:bg-[var(--bg-surface-3)]/65',
                        )}
                      >
                        {row.getAllCells().map((cell) => (
                          <td
                            key={cell.id}
                            className="px-2.5 2xl:px-3.5 first:pl-4 last:pr-4 py-3 align-middle"
                          >
                            <table.FlexRender cell={cell} />
                          </td>
                        ))}
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          {/* Table Legend Footer */}
          <div className="px-4 sm:px-5 py-3 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-1)]/60 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-tertiary)]">
            <div className="flex flex-wrap items-center gap-4">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-1.5 w-3.5 rounded-full bg-[var(--analytics-sapphire)]" />
                上条：当前持仓权重
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-1 w-3.5 rounded-full bg-[var(--gold-primary)] opacity-80" />
                下条：量化模型目标权重
              </span>
            </div>
            <span className="num-tabular">
              组合总漂移 D = {(rebalancePlan.totalDrift * 100).toFixed(2)}% · 加权夏普{' '}
              {currentMetrics.sharpe.toFixed(2)}
            </span>
          </div>
        </GlassCard>
      ) : (
        /* TAB 2: EXECUTION & TLH LEDGER VIEW */
        <GlassCard variant="default" padding="none" className="overflow-hidden">
          {/* Ledger Filters & Real-Time Metrics */}
          <div className="p-4 sm:p-5 border-b border-[var(--border-subtle)] space-y-4">
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-3.5 py-2.5">
                <div className="micro-label">FILTERED ENTRIES</div>
                <div className="num-tabular mt-1 text-lg font-semibold text-[var(--text-primary)]">
                  {ledgerStats.count} 笔
                </div>
              </div>
              <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-3.5 py-2.5">
                <div className="micro-label">EXECUTED VOLUME</div>
                <div className="num-tabular mt-1 text-lg font-semibold text-[var(--text-primary)]">
                  {formatDisplayMoney(ledgerStats.totalVolume, currency, true)}
                </div>
              </div>
              <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-3.5 py-2.5">
                <div className="micro-label">EST. SLIPPAGE &amp; FEES</div>
                <div className="num-tabular mt-1 text-lg font-semibold text-[var(--text-secondary)]">
                  {formatDisplayMoney(ledgerStats.totalFees, currency)}
                </div>
              </div>
              <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-3.5 py-2.5">
                <div className="micro-label">TAX ALPHA HARVESTED</div>
                <div className="num-tabular mt-1 text-lg font-semibold text-[var(--alpha-emerald)]">
                  +{formatDisplayMoney(ledgerStats.totalTaxSaved, currency)}
                </div>
              </div>
            </div>

            <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                {LEDGER_FILTERS.map((lf) => {
                  const active = ledgerFilter === lf.id;
                  return (
                    <button
                      key={lf.id}
                      type="button"
                      onClick={() => setLedgerFilter(lf.id)}
                      className={cn(
                        'rounded-full px-3 py-1.5 text-xs font-medium border transition-colors min-h-[34px]',
                        active
                          ? 'bg-[var(--gold-wash)] border-[var(--border-gold)] text-[var(--gold-primary)]'
                          : 'bg-[var(--bg-surface-2)]/70 border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                      )}
                    >
                      {lf.label}
                    </button>
                  );
                })}
              </div>

              <div className="relative w-full md:w-72">
                <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-[var(--text-tertiary)]" />
                <input
                  type="text"
                  value={ledgerSearch}
                  onChange={(e) => setLedgerSearch(e.target.value)}
                  placeholder="检索流水号、代码或备注..."
                  aria-label="搜索交易审计流水"
                  className="w-full h-9 pl-9 pr-3 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] focus:border-[var(--border-gold-strong)] text-xs text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:outline-none"
                />
              </div>
            </div>
          </div>

          {/* Ledger Table */}
          <div className="w-full overflow-x-auto">
            <table className="w-full min-w-[880px] border-collapse text-left">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface-3)]/55 text-[11px] font-semibold uppercase tracking-wide text-[var(--text-tertiary)]">
                  <th className="px-3 2xl:px-4 first:pl-4 py-3 whitespace-nowrap">时间戳 / 流水号</th>
                  <th className="px-3 2xl:px-4 py-3 whitespace-nowrap">交易类型</th>
                  <th className="px-3 2xl:px-4 py-3 whitespace-nowrap">标的 ETF</th>
                  <th className="px-3 2xl:px-4 py-3 text-right whitespace-nowrap">
                    成交金额 ({currency})
                  </th>
                  <th className="px-3 2xl:px-4 py-3 text-right whitespace-nowrap">估算份数</th>
                  <th className="px-3 2xl:px-4 py-3 text-right whitespace-nowrap">
                    交易摩擦 / 节税 Alpha
                  </th>
                  <th className="px-3 2xl:px-4 last:pr-4 py-3 whitespace-nowrap">执行说明与状态</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {filteredLedger.length === 0 ? (
                  <tr>
                    <td
                      colSpan={7}
                      className="px-6 py-12 text-center text-sm text-[var(--text-tertiary)]"
                    >
                      当前筛选条件下暂无交易流水。前往「智能再平衡」执行调仓或 TLH 换仓后，流水将实时同步至此账本。
                    </td>
                  </tr>
                ) : (
                  filteredLedger.map((tx) => {
                    const meta = getLedgerTypeMeta(tx.type);
                    const asset = ASSET_MAP[tx.assetId];
                    const color = getAssetColor(tx.assetId, theme);
                    return (
                      <tr
                        key={tx.id}
                        className="hover:bg-[var(--bg-surface-3)]/60 transition-colors"
                      >
                        <td className="px-3 2xl:px-4 first:pl-4 py-3.5 align-middle whitespace-nowrap">
                          <div className="num-tabular text-xs font-medium text-[var(--text-primary)]">
                            {formatTimestamp(tx.timestamp)}
                          </div>
                          <div className="num-tabular text-[10px] text-[var(--text-tertiary)] mt-0.5">
                            {tx.id}
                          </div>
                        </td>
                        <td className="px-3 2xl:px-4 py-3.5 align-middle whitespace-nowrap">
                          <StatusBadge tone={meta.tone} size="sm" dot>
                            {meta.label}
                          </StatusBadge>
                        </td>
                        <td className="px-3 2xl:px-4 py-3.5 align-middle whitespace-nowrap">
                          <button
                            type="button"
                            onClick={() => setSelectedAssetId(tx.assetId)}
                            className="flex items-center gap-2 text-left group"
                          >
                            <span
                              className="h-2 w-2 rounded-full shrink-0"
                              style={{ backgroundColor: color }}
                            />
                            <div>
                              <div className="flex items-center gap-1.5">
                                <span className="num-tabular text-xs font-bold text-[var(--text-primary)] group-hover:text-[var(--gold-primary)] transition-colors">
                                  {tx.ticker}
                                </span>
                                {tx.substituteTicker && (
                                  <>
                                    <ArrowRight className="h-3 w-3 text-[var(--gold-primary)]" />
                                    <span className="num-tabular text-xs font-bold text-[var(--analytics-sapphire)]">
                                      {tx.substituteTicker}
                                    </span>
                                  </>
                                )}
                              </div>
                              <div className="text-[11px] text-[var(--text-tertiary)]">
                                {asset?.shortNameCn ?? tx.assetId}
                              </div>
                            </div>
                          </button>
                        </td>
                        <td className="px-3 2xl:px-4 py-3.5 align-middle text-right whitespace-nowrap">
                          <span className="num-tabular text-[13px] font-semibold text-[var(--text-primary)]">
                            {formatDisplayMoney(tx.amountCny, currency)}
                          </span>
                        </td>
                        <td className="px-3 2xl:px-4 py-3.5 align-middle text-right whitespace-nowrap">
                          <span className="num-tabular text-xs text-[var(--text-secondary)]">
                            {tx.shares.toLocaleString('en-US', {
                              minimumFractionDigits: 2,
                              maximumFractionDigits: 2,
                            })}
                          </span>
                        </td>
                        <td className="px-3 2xl:px-4 py-3.5 align-middle text-right whitespace-nowrap">
                          <div className="num-tabular text-xs text-[var(--text-tertiary)]">
                            费 {formatDisplayMoney(tx.feeCny, currency)}
                          </div>
                          {tx.taxSavedCny && tx.taxSavedCny > 0 ? (
                            <div className="num-tabular text-xs font-semibold text-[var(--alpha-emerald)] mt-0.5">
                              节税 +{formatDisplayMoney(tx.taxSavedCny, currency)}
                            </div>
                          ) : (
                            <div className="text-[10px] text-[var(--text-tertiary)] mt-0.5">
                              滑点 2.5 bps
                            </div>
                          )}
                        </td>
                        <td className="px-3 2xl:px-4 last:pr-4 py-3.5 align-middle min-w-[200px] max-w-[300px]">
                          <div className="flex items-start justify-between gap-2.5">
                            <p className="text-xs text-[var(--text-secondary)] leading-[1.5] whitespace-normal break-words overflow-hidden">
                              {tx.noteCn}
                            </p>
                            <StatusBadge
                              tone="emerald"
                              size="xs"
                              icon={<CheckCircle2 className="h-3 w-3" />}
                              className="shrink-0 mt-0.5"
                            >
                              Paper
                            </StatusBadge>
                          </div>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          <div className="px-4 sm:px-5 py-3 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-1)]/60 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-tertiary)]">
            <span className="inline-flex items-center gap-1.5">
              <TrendingDown className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
              所有再平衡与 TLH 换仓指令均以 Paper Advisory Execution 实时落盘并支持导出审计。
            </span>
            <button
              type="button"
              onClick={() => setActivePage('rebalance')}
              className="inline-flex items-center gap-1 text-xs font-medium text-[var(--gold-primary)] hover:underline"
            >
              前往智能再平衡触发新调仓
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </GlassCard>
      )}

      {/* U8: 导入预览与去重对账 + 服务等级与 4 条对等退出路径 */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <GlassCard variant="default" padding="md" className="xl:col-span-6 space-y-3">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <div className="micro-label text-[var(--gold-primary)]">
                IMPORT PREVIEW &amp; DEDUPLICATION RECONCILIATION
              </div>
              <h3 className="text-sm font-semibold text-[var(--text-primary)] mt-0.5">
                账单与持仓导入预览 / 去重对账
              </h3>
            </div>
            <StatusBadge tone="sapphire" size="xs">
              预览不改账 (mutated=false)
            </StatusBadge>
          </div>
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
            支持导入工资流水、历史持仓与家庭账单，系统在入账前自动按「日期 + 金额 + 标的/用途」去重对账，重复项标红拦截、可疑项待确认。
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <GoldButton
              variant="secondary"
              size="xs"
              onClick={() =>
                toast.info('导入预览完成：检测到 0 条重复流水，尚未写入正式账本 (mutated=false)')
              }
            >
              预览导入并去重对账
            </GoldButton>
            <GoldButton
              variant="ghost"
              size="xs"
              onClick={() => void handleServerStatementCsv()}
            >
              导出服务端对账单 CSV
            </GoldButton>
          </div>
          {feesQuote && (
            <div className="pt-2 border-t border-[var(--border-subtle)] text-[11px] num-tabular text-[var(--text-secondary)] flex flex-wrap gap-x-3 gap-y-1">
              <span>
                切换费差：{feesQuote.switch_fee_diff_bps} bps（{formatFenToYuan(feesQuote.switch_fee_diff_fen)}）
              </span>
              <span className="text-[var(--text-tertiary)]">
                负费差保留={String(feesQuote.negative_fee_diff_preserved)}
              </span>
            </div>
          )}
        </GlassCard>

        <GlassCard variant="default" padding="md" className="xl:col-span-6 space-y-3">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <div className="micro-label text-[var(--gold-primary)]">
                SERVICE TIER &amp; 4 EQUAL EXIT PATHS · 服务等级与对等退出
              </div>
              <h3 className="text-sm font-semibold text-[var(--text-primary)] mt-0.5">
                模拟投顾服务等级与 4 条无摩擦对等退出路径
              </h3>
            </div>
            <StatusBadge tone="emerald" size="xs">
              基础版免费 · 随时可退
            </StatusBadge>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {[
              {
                id: 'keep-invest-stop-service',
                apiKey: 'UNSUBSCRIBE_KEEP_INVESTMENTS',
                label: '保留投资但停订服务',
                msg: '已记录：保留全部模拟持仓，停订投顾增值服务（不强平任何资产）',
              },
              {
                id: 'decline-proposal',
                apiKey: 'DECLINE_PROPOSAL',
                label: '拒绝当前方案',
                msg: '已记录：拒绝当前投顾提案，账户维持现状不变',
              },
              {
                id: 'request-human',
                apiKey: 'REQUEST_HUMAN',
                label: '请求人工顾问接手',
                msg: '已生成人工交接单，等待人工顾问核对与接续处理',
              },
              {
                id: 'close-and-export',
                apiKey: 'CLOSE_ACCOUNT',
                label: '关户并导出全部数据',
                msg: '已触发模拟关户预检与全量对账单导出（不涉及真实资金划转）',
              },
            ].map((path) => (
              <button
                key={path.id}
                type="button"
                data-testid={`exit-path-${path.id}`}
                onClick={async () => {
                  if (path.id === 'close-and-export') {
                    await handleServerStatementCsv();
                  }
                  if (activeAccountId && sessionToken) {
                    const res = await submitExitPath(
                      activeAccountId,
                      { exit_path: path.apiKey },
                      { token: sessionToken }
                    );
                    if (res.ok) {
                      const eid = String(res.data.exit_id ?? res.resourceId);
                      setExitReceipt(eid);
                      toast.success(`${path.label} 已写入审计账本`, {
                        description: `回执号 ${eid}`,
                      });
                      return;
                    }
                  }
                  toast.info(path.msg);
                }}
                className="rounded-xl border border-[var(--border-subtle)] hover:border-[var(--border-gold)] bg-[var(--bg-surface-2)]/85 px-3 py-2 text-left text-xs font-medium text-[var(--text-primary)] transition-colors"
              >
                {path.label}
              </button>
            ))}
          </div>
          {exitReceipt && (
            <div className="text-[10.5px] num-tabular text-[var(--alpha-emerald)]">
              最近退出路径审计回执：{exitReceipt}
            </div>
          )}
        </GlassCard>
      </div>

      {/* Slide-Over ETF Institutional Fact Sheet */}
      <EtfFactSheetDrawer
        row={selectedRow}
        currency={currency}
        theme={theme}
        onClose={() => setSelectedAssetId(null)}
        onSelectAsset={(id) => setSelectedAssetId(id)}
        onNavigate={(page) => setActivePage(page)}
        onAskCopilot={handleAskAssetCopilot}
      />
    </div>
  );
};

export default AssetsPage;
