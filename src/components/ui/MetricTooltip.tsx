import React, { useState, useRef, useEffect } from 'react';
import { HelpCircle } from 'lucide-react';
import { cn } from '@/lib/cn';

export interface FinancialTermEntry {
  title: string;
  en: string;
  description: string;
  formula?: string;
}

export const FINANCIAL_GLOSSARY: Record<string, FinancialTermEntry> = {
  sharpe: {
    title: '夏普比率',
    en: 'Sharpe Ratio',
    description: '衡量单位总波动率所换取的超额回报。通常 > 0.60 为优良，> 0.85 为机构级卓越配置效率。',
    formula: '(Rp − Rf) / σp',
  },
  sortino: {
    title: '索提诺比率',
    en: 'Sortino Ratio',
    description: '仅惩罚下行亏损波动的风险调整收益指标，比夏普比率更契合高净值客户对回撤的真实体感。',
    formula: '(Rp − Rf) / σ_downside',
  },
  cvar: {
    title: '条件在险价值',
    en: 'CVaR 95% (Expected Shortfall)',
    description: '在最极端 5% 黑天鹅年份下的平均预期亏损幅度，是衡量组合尾部抗压韧性的核心风控尺。',
    formula: 'E[Loss | Loss > VaR95%]',
  },
  var: {
    title: '在险价值',
    en: 'VaR 95% (1Y)',
    description: '在 95% 置信水平下，组合在未来 12 个月内预计不会超过的最大潜在亏损阈值。',
    formula: '−(μp − 1.645 · σp)',
  },
  blackLitterman: {
    title: 'Black-Litterman 模型',
    en: 'Black-Litterman Equilibrium',
    description: '以全球市场均衡收益为先验锚点，融合主观宏观观点及置信度，避免传统均值-方差模型产生极端角点权重。',
    formula: 'μBL = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹Π + PᵀΩ⁻¹Q]',
  },
  riskParity: {
    title: '全天候风险平价',
    en: 'Equal Risk Contribution (ERC)',
    description: '让每一类资产对组合总波动率的风险贡献趋于均衡，避免传统 60/40 组合 85% 风险集中于股票的结构隐患。',
    formula: 'wᵢ · (Σw)ᵢ / σp = bᵢ',
  },
  tlh: {
    title: '税务亏损收割',
    en: 'Tax-Loss Harvesting (TLH)',
    description: '卖出处于浮亏状态的持仓以确认抵税亏损，并立即换入高相关性但追踪不同指数的替代 ETF，兼顾防洗售与保持市场敞口。',
    formula: 'Tax Alpha ≈ Harvested Loss × Marginal Tax Rate',
  },
  drift: {
    title: '组合权重漂移度',
    en: 'Portfolio Weight Drift',
    description: '因各类资产涨跌分化导致当前实际持仓偏离目标策略权重的程度。当单资产偏离 ≥ 3% 时触发纪律再平衡。',
    formula: 'D = ½ · Σ |wᵢ_curr − wᵢ_target|',
  },
  ter: {
    title: '综合加权费率',
    en: 'Weighted Expense Ratio (TER)',
    description: '底层穿透所有 ETF 按权重加权计算的年度综合管理费率。曜金智投坚持买方透明立场，典型组合仅 0.12%–0.25%。',
    formula: 'Σ wᵢ · TERᵢ',
  },
  diversification: {
    title: '分散化比率',
    en: 'Diversification Ratio (DR)',
    description: '资产加权平均波动率与组合实际波动率之比。数值越高于 1.0，说明跨资产低相关/负相关对冲效果越强。',
    formula: '(wᵀ · σ) / √(wᵀ Σ w)',
  },
};

export interface MetricTooltipProps {
  term?: keyof typeof FINANCIAL_GLOSSARY;
  title?: string;
  subtitle?: string;
  description?: string;
  formula?: string;
  align?: 'left' | 'center' | 'right';
  className?: string;
  children?: React.ReactNode;
}

export const MetricTooltip: React.FC<MetricTooltipProps> = ({
  term,
  title,
  subtitle,
  description,
  formula,
  align = 'center',
  className,
  children,
}) => {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLSpanElement>(null);

  const entry = term ? FINANCIAL_GLOSSARY[term] : undefined;
  const resolvedTitle = title ?? entry?.title ?? '指标释义';
  const resolvedSub = subtitle ?? entry?.en;
  const resolvedDesc = description ?? entry?.description ?? '';
  const resolvedFormula = formula ?? entry?.formula;

  useEffect(() => {
    if (!open) return;
    const handleOutside = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent) {
        if (e.key === 'Escape') setOpen(false);
        return;
      }
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleOutside);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleOutside);
    };
  }, [open]);

  const alignClass =
    align === 'left'
      ? 'left-0'
      : align === 'right'
        ? 'right-0'
        : 'left-1/2 -translate-x-1/2';

  return (
    <span
      ref={containerRef}
      className={cn('relative inline-flex items-center', className)}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        aria-label={`查看 ${resolvedTitle} 解释`}
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((prev) => !prev);
        }}
        className="inline-flex items-center justify-center rounded-full text-[var(--text-tertiary)] hover:text-[var(--gold-primary)] transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--gold-primary)]"
      >
        {children ?? <HelpCircle className="h-3.5 w-3.5" strokeWidth={1.6} />}
      </button>

      {open && (
        <div
          role="tooltip"
          className={cn(
            'absolute bottom-full mb-2.5 z-50 w-64 max-w-[calc(100vw-2rem)] rounded-xl p-3.5 text-left',
            'bg-[var(--bg-glass-elevated)] backdrop-blur-xl border border-[var(--border-gold)]',
            'shadow-[var(--shadow-float)] pointer-events-auto',
            alignClass,
          )}
        >
          <div className="flex items-baseline justify-between gap-2 mb-1.5">
            <span className="text-xs font-semibold text-[var(--text-primary)]">
              {resolvedTitle}
            </span>
            {resolvedSub && (
              <span className="text-[10px] font-medium tracking-wide text-[var(--gold-primary)] truncate">
                {resolvedSub}
              </span>
            )}
          </div>
          <p className="text-[12px] leading-relaxed text-[var(--text-secondary)]">
            {resolvedDesc}
          </p>
          {resolvedFormula && (
            <div className="mt-2 rounded-lg bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-2.5 py-1.5">
              <code className="num-tabular text-[11px] text-[var(--gold-bright)] break-all">
                {resolvedFormula}
              </code>
            </div>
          )}
        </div>
      )}
    </span>
  );
};
