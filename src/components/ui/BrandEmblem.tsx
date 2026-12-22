import React from 'react';
import { cn } from '@/lib/cn';

export interface BrandEmblemProps {
  size?: number;
  className?: string;
  showWordmark?: boolean;
  collapsed?: boolean;
}

export const BrandEmblem: React.FC<BrandEmblemProps> = ({
  size = 36,
  className,
  showWordmark = false,
  collapsed = false,
}) => {
  const gradId = React.useId();

  return (
    <div className={cn('inline-flex items-center gap-3 select-none', className)}>
      <div
        className="relative shrink-0 flex items-center justify-center rounded-xl border border-[var(--border-gold)] bg-[var(--bg-inset)] shadow-[0_0_24px_-8px_var(--gold-glow)]"
        style={{ width: size, height: size }}
      >
        <svg
          width={Math.round(size * 0.72)}
          height={Math.round(size * 0.72)}
          viewBox="0 0 64 64"
          fill="none"
          aria-hidden="true"
        >
          <defs>
            <linearGradient id={gradId} x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="var(--gold-bright)" />
              <stop offset="52%" stopColor="var(--gold-primary)" />
              <stop offset="100%" stopColor="var(--gold-deep)" />
            </linearGradient>
          </defs>
          <polygon
            points="20,5 44,5 59,20 59,44 44,59 20,59 5,44 5,20"
            stroke={`url(#${gradId})`}
            strokeWidth="2.4"
            fill="none"
          />
          <circle
            cx="32"
            cy="32"
            r="17"
            stroke={`url(#${gradId})`}
            strokeWidth="1.2"
            strokeDasharray="2.5 3.5"
            opacity="0.72"
          />
          <path
            d="M32 10 L36.6 27.4 L54 32 L36.6 36.6 L32 54 L27.4 36.6 L10 32 L27.4 27.4 Z"
            fill={`url(#${gradId})`}
          />
          <circle cx="32" cy="32" r="3.6" fill="var(--bg-inset)" />
        </svg>
      </div>

      {showWordmark && !collapsed && (
        <div className="min-w-0 leading-none">
          <div className="flex items-baseline gap-1.5">
            <span className="font-editorial text-[19px] font-semibold tracking-tight text-[var(--text-primary)] truncate">
              Aurelia
            </span>
            <span className="text-[11px] font-medium tracking-[0.14em] uppercase text-[var(--gold-primary)]">
              Wealth
            </span>
          </div>
          <p className="mt-1 text-[11px] tracking-[0.08em] text-[var(--text-tertiary)] truncate">
            曜金智投 · Private AI
          </p>
        </div>
      )}
    </div>
  );
};
