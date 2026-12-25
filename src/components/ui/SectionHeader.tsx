import React from 'react';
import { cn } from '@/lib/cn';

export interface SectionHeaderProps {
  eyebrow?: string;
  title: string;
  subtitle?: string;
  editorial?: boolean;
  badge?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}

export const SectionHeader: React.FC<SectionHeaderProps> = ({
  eyebrow,
  title,
  subtitle,
  editorial = false,
  badge,
  action,
  className,
}) => {
  return (
    <div
      className={cn(
        'section-heading flex flex-col md:flex-row md:items-center justify-between gap-4',
        editorial && 'editorial-heading',
        className,
      )}
    >
      <div className="min-w-0">
        {eyebrow && !editorial && (
          <div className="flex items-center gap-2 mb-1.5">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] shrink-0" />
            <span className="micro-label text-[var(--gold-primary)]">{eyebrow}</span>
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2.5">
          <h2
            className={cn(
              'text-[var(--text-primary)] tracking-tight',
              editorial
                ? 'font-editorial text-2xl sm:text-[30px] font-semibold leading-[1.18]'
                : 'text-base sm:text-[17px] font-semibold leading-[1.35]',
            )}
          >
            {title}
          </h2>
          {badge}
        </div>
        {subtitle && (
          <p className="mt-2 text-[13px] sm:text-sm leading-relaxed text-[var(--text-secondary)] max-w-2xl">
            {subtitle}
          </p>
        )}
      </div>

      {action && (
        <div className="section-actions flex items-center gap-2 flex-wrap">{action}</div>
      )}
    </div>
  );
};
