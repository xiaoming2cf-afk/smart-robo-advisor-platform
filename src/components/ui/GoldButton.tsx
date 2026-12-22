import React from 'react';
import { Loader2 } from 'lucide-react';
import { cn } from '@/lib/cn';

export type GoldButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger';
export type GoldButtonSize = 'xs' | 'sm' | 'md' | 'lg';

export interface GoldButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: GoldButtonVariant;
  size?: GoldButtonSize;
  loading?: boolean;
  leftIcon?: React.ReactNode;
  rightIcon?: React.ReactNode;
  fullWidth?: boolean;
}

const variantClasses: Record<GoldButtonVariant, string> = {
  primary: cn(
    'relative overflow-hidden text-[var(--text-inverse)] font-semibold border border-[var(--border-gold-strong)]',
    'bg-[image:var(--gold-gradient)] hover:bg-[image:var(--gold-gradient-hover)]',
    'shadow-[0_6px_22px_-8px_var(--gold-glow),inset_0_1px_0_rgba(255,255,255,0.35)]',
    'hover:shadow-[0_10px_28px_-8px_var(--gold-glow),inset_0_1px_0_rgba(255,255,255,0.45)]',
  ),
  secondary: cn(
    'text-[var(--text-primary)] font-medium bg-[var(--bg-surface-2)]/90 border border-[var(--border-default)]',
    'hover:border-[var(--border-gold)] hover:bg-[var(--bg-surface-3)] hover:text-[var(--gold-bright)]',
    'shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]',
  ),
  ghost: cn(
    'text-[var(--text-secondary)] font-medium bg-transparent border border-transparent',
    'hover:bg-[var(--bg-surface-3)]/80 hover:text-[var(--text-primary)] hover:border-[var(--border-subtle)]',
  ),
  danger: cn(
    'text-[var(--risk-crimson)] font-medium bg-[var(--risk-crimson-soft)] border border-[color:color-mix(in_srgb,var(--risk-crimson)_32%,transparent)]',
    'hover:bg-[color:color-mix(in_srgb,var(--risk-crimson)_22%,transparent)] hover:border-[var(--risk-crimson)]',
  ),
};

const sizeClasses: Record<GoldButtonSize, string> = {
  xs: 'h-7 px-2.5 text-xs rounded-lg gap-1.5',
  sm: 'h-8.5 px-3.5 text-xs rounded-xl gap-1.5',
  md: 'h-10 px-4 text-sm rounded-xl gap-2',
  lg: 'h-11 px-5.5 text-sm rounded-xl gap-2.5',
};

export const GoldButton = React.forwardRef<HTMLButtonElement, GoldButtonProps>(
  (
    {
      variant = 'primary',
      size = 'md',
      loading = false,
      leftIcon,
      rightIcon,
      fullWidth = false,
      disabled,
      className,
      children,
      type = 'button',
      ...props
    },
    ref,
  ) => {
    const isDisabled = disabled || loading;

    return (
      <button
        ref={ref}
        type={type}
        disabled={isDisabled}
        className={cn(
          'inline-flex items-center justify-center whitespace-nowrap select-none',
          'transition-all duration-200 ease-out active:scale-[0.985]',
          'disabled:opacity-50 disabled:pointer-events-none',
          variantClasses[variant],
          sizeClasses[size],
          fullWidth && 'w-full',
          className,
        )}
        {...props}
      >
        {loading ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" />
        ) : (
          leftIcon && <span className="shrink-0 inline-flex items-center">{leftIcon}</span>
        )}
        <span>{children}</span>
        {!loading && rightIcon && (
          <span className="shrink-0 inline-flex items-center">{rightIcon}</span>
        )}
      </button>
    );
  },
);

GoldButton.displayName = 'GoldButton';
