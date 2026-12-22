import React from 'react';
import { cn } from '@/lib/cn';

export type StatusTone = 'emerald' | 'gold' | 'crimson' | 'sapphire' | 'amber' | 'neutral';

export interface StatusBadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: StatusTone;
  size?: 'xs' | 'sm' | 'md';
  dot?: boolean;
  pulse?: boolean;
  icon?: React.ReactNode;
}

const toneStyles: Record<StatusTone, string> = {
  emerald:
    'bg-[var(--alpha-emerald-soft)] text-[var(--alpha-emerald)] border-[color:color-mix(in_srgb,var(--alpha-emerald)_28%,transparent)]',
  gold:
    'bg-[var(--gold-wash)] text-[var(--gold-primary)] border-[var(--border-gold)]',
  crimson:
    'bg-[var(--risk-crimson-soft)] text-[var(--risk-crimson)] border-[color:color-mix(in_srgb,var(--risk-crimson)_28%,transparent)]',
  sapphire:
    'bg-[var(--analytics-sapphire-soft)] text-[var(--analytics-sapphire)] border-[color:color-mix(in_srgb,var(--analytics-sapphire)_28%,transparent)]',
  amber:
    'bg-[var(--drift-amber-soft)] text-[var(--drift-amber)] border-[color:color-mix(in_srgb,var(--drift-amber)_28%,transparent)]',
  neutral:
    'bg-[var(--bg-surface-3)] text-[var(--text-secondary)] border-[var(--border-default)]',
};

const dotColors: Record<StatusTone, string> = {
  emerald: 'bg-[var(--alpha-emerald)]',
  gold: 'bg-[var(--gold-primary)]',
  crimson: 'bg-[var(--risk-crimson)]',
  sapphire: 'bg-[var(--analytics-sapphire)]',
  amber: 'bg-[var(--drift-amber)]',
  neutral: 'bg-[var(--text-tertiary)]',
};

const sizeStyles: Record<NonNullable<StatusBadgeProps['size']>, string> = {
  xs: 'px-1.5 py-0.5 text-[10px] gap-1',
  sm: 'px-2.5 py-0.5 text-[11px] gap-1.5',
  md: 'px-3 py-1 text-xs gap-1.5',
};

export const StatusBadge: React.FC<StatusBadgeProps> = ({
  tone = 'neutral',
  size = 'sm',
  dot = false,
  pulse = false,
  icon,
  className,
  children,
  ...props
}) => {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full border font-medium whitespace-nowrap leading-tight',
        toneStyles[tone],
        sizeStyles[size],
        className,
      )}
      {...props}
    >
      {dot && (
        <span className="relative flex h-1.5 w-1.5 shrink-0">
          {pulse && (
            <span
              className={cn(
                'animate-ping absolute inline-flex h-full w-full rounded-full opacity-65',
                dotColors[tone],
              )}
            />
          )}
          <span className={cn('relative inline-flex rounded-full h-1.5 w-1.5', dotColors[tone])} />
        </span>
      )}
      {icon && <span className="shrink-0 inline-flex items-center">{icon}</span>}
      <span>{children}</span>
    </span>
  );
};
