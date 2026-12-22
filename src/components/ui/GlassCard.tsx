import React, { useCallback } from 'react';
import { cn } from '@/lib/cn';

export type GlassCardVariant = 'default' | 'elevated' | 'gold-accent' | 'interactive';

export interface GlassCardProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: GlassCardVariant;
  padding?: 'none' | 'sm' | 'md' | 'lg';
  spotlight?: boolean;
}

const paddingMap: Record<NonNullable<GlassCardProps['padding']>, string> = {
  none: '',
  sm: 'p-4',
  md: 'p-5',
  lg: 'p-6',
};

const variantMap: Record<GlassCardVariant, string> = {
  default: 'vault-card',
  elevated: 'vault-card vault-card-elevated',
  'gold-accent': 'vault-card vault-card-gold',
  interactive: 'vault-card vault-card-interactive hover:-translate-y-[1px]',
};

export const GlassCard = React.forwardRef<HTMLDivElement, GlassCardProps>(
  (
    {
      variant = 'default',
      padding = 'md',
      spotlight,
      className,
      children,
      onMouseMove,
      ...props
    },
    ref,
  ) => {
    const enableSpotlight = spotlight ?? (variant === 'interactive' || variant === 'gold-accent');

    const handleMouseMove = useCallback(
      (e: React.MouseEvent<HTMLDivElement>) => {
        if (enableSpotlight) {
          const rect = e.currentTarget.getBoundingClientRect();
          const x = e.clientX - rect.left;
          const y = e.clientY - rect.top;
          e.currentTarget.style.setProperty('--mouse-x', `${x}px`);
          e.currentTarget.style.setProperty('--mouse-y', `${y}px`);
        }
        onMouseMove?.(e);
      },
      [enableSpotlight, onMouseMove],
    );

    return (
      <div
        ref={ref}
        onMouseMove={handleMouseMove}
        className={cn(
          variantMap[variant],
          enableSpotlight && variant !== 'interactive' && 'vault-card-interactive',
          paddingMap[padding],
          className,
        )}
        {...props}
      >
        {children}
      </div>
    );
  },
);

GlassCard.displayName = 'GlassCard';
