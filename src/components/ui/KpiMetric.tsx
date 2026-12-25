import React from 'react';
import NumberFlow, { type Format } from '@number-flow/react';
import { TrendingUp, TrendingDown, Minus } from 'lucide-react';
import { cn } from '@/lib/cn';
import { GlassCard, type GlassCardVariant } from './GlassCard';
import { StatusBadge, type StatusTone } from './StatusBadge';
import { MetricTooltip, type MetricTooltipProps } from './MetricTooltip';

export interface KpiMetricProps {
  label: string;
  eyebrow?: string;
  value: number | string;
  prefix?: string;
  suffix?: string;
  format?: Format;
  delta?: string | number;
  deltaLabel?: string;
  deltaTone?: 'positive' | 'negative' | 'neutral' | 'gold';
  subtitle?: string;
  tooltip?: MetricTooltipProps;
  sparkline?: React.ReactNode;
  icon?: React.ReactNode;
  variant?: GlassCardVariant;
  size?: 'sm' | 'md' | 'lg';
  valueClassName?: string;
  className?: string;
  onClick?: () => void;
}

const deltaToneMap: Record<NonNullable<KpiMetricProps['deltaTone']>, StatusTone> = {
  positive: 'emerald',
  negative: 'crimson',
  neutral: 'neutral',
  gold: 'gold',
};

const valueSizeMap: Record<NonNullable<KpiMetricProps['size']>, string> = {
  sm: 'text-xl sm:text-[22px]',
  md: 'text-2xl sm:text-[26px]',
  lg: 'text-3xl sm:text-[36px]',
};

export const KpiMetric: React.FC<KpiMetricProps> = ({
  label,
  eyebrow,
  value,
  prefix,
  suffix,
  format,
  delta,
  deltaLabel,
  deltaTone,
  subtitle,
  tooltip,
  sparkline,
  icon,
  variant = 'interactive',
  size = 'md',
  valueClassName,
  className,
  onClick,
}) => {
  const inferredTone: NonNullable<KpiMetricProps['deltaTone']> = (() => {
    if (deltaTone) return deltaTone;
    if (typeof delta === 'number') {
      if (delta > 0) return 'positive';
      if (delta < 0) return 'negative';
      return 'neutral';
    }
    if (typeof delta === 'string') {
      if (delta.trim().startsWith('+')) return 'positive';
      if (delta.trim().startsWith('-')) return 'negative';
    }
    return 'gold';
  })();

  const formattedDelta =
    typeof delta === 'number'
      ? `${delta > 0 ? '+' : ''}${delta.toFixed(2)}%`
      : delta;

  const DeltaIcon =
    inferredTone === 'positive'
      ? TrendingUp
      : inferredTone === 'negative'
        ? TrendingDown
        : Minus;

  return (
    <GlassCard
      variant={variant}
      padding="md"
      onClick={onClick}
      tabIndex={onClick ? 0 : undefined}
      role={onClick ? 'button' : undefined}
      onKeyDown={onClick ? (event) => {
        if (event.target === event.currentTarget && ['Enter', ' '].includes(event.key)) {
          event.preventDefault();
          onClick();
        }
      } : undefined}
      className={cn(
        'metric-readout flex flex-col justify-between gap-3 min-w-0',
        onClick && 'cursor-pointer',
        className,
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          {eyebrow && <div className="sr-only">{eyebrow}</div>}
          <div className="flex items-center gap-1.5">
            <span className="text-xs sm:text-[13px] font-medium text-[var(--text-secondary)] truncate">
              {label}
            </span>
            {tooltip && <MetricTooltip {...tooltip} />}
          </div>
        </div>
        {icon && (
          <div className="shrink-0 h-8 w-8 rounded-xl bg-[var(--bg-surface-3)]/90 border border-[var(--border-subtle)] flex items-center justify-center text-[var(--gold-primary)]">
            {icon}
          </div>
        )}
      </div>

      <div className="flex items-end justify-between gap-3 min-w-0">
        <div className="min-w-0">
          <div
            className={cn(
              'num-tabular font-semibold tracking-tight text-[var(--text-primary)] leading-none flex items-baseline gap-0.5',
              valueSizeMap[size],
              valueClassName,
            )}
          >
            {typeof value === 'number' ? (
              <>
                {prefix && (
                  <span className="text-[0.68em] font-medium text-[var(--text-secondary)] mr-0.5">
                    {prefix}
                  </span>
                )}
                <NumberFlow
                  value={value}
                  format={format}
                  locales="en-US"
                  className="num-tabular"
                />
                {suffix && (
                  <span className="text-[0.64em] font-medium text-[var(--text-secondary)] ml-0.5">
                    {suffix}
                  </span>
                )}
              </>
            ) : (
              <span className="truncate">
                {prefix}
                {value}
                {suffix}
              </span>
            )}
          </div>

          {(formattedDelta !== undefined || subtitle) && (
            <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
              {formattedDelta !== undefined && (
                <StatusBadge
                  tone={deltaToneMap[inferredTone]}
                  size="xs"
                  icon={<DeltaIcon className="h-3 w-3" strokeWidth={1.8} />}
                  className="num-tabular"
                >
                  {formattedDelta}
                </StatusBadge>
              )}
              {deltaLabel && (
                <span className="text-[11px] text-[var(--text-tertiary)] truncate">
                  {deltaLabel}
                </span>
              )}
              {subtitle && !deltaLabel && (
                <span className="text-[11px] text-[var(--text-tertiary)] truncate">
                  {subtitle}
                </span>
              )}
            </div>
          )}
        </div>

        {sparkline && (
          <div className="shrink-0 w-20 sm:w-24 h-8 flex items-end justify-end overflow-hidden">
            {sparkline}
          </div>
        )}
      </div>
    </GlassCard>
  );
};
