import React from 'react';
import { cn } from '@/lib/cn';
import { MetricTooltip, type MetricTooltipProps } from './MetricTooltip';

export interface SliderMark {
  value: number;
  label: string;
}

export interface LuxurySliderProps {
  label?: string;
  sublabel?: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  valueFormatter?: (value: number) => string;
  marks?: SliderMark[];
  tooltip?: MetricTooltipProps;
  showValue?: boolean;
  disabled?: boolean;
  className?: string;
  id?: string;
}

export const LuxurySlider: React.FC<LuxurySliderProps> = ({
  label,
  sublabel,
  value,
  min,
  max,
  step = 1,
  onChange,
  valueFormatter = (v) => String(v),
  marks,
  tooltip,
  showValue = true,
  disabled = false,
  className,
  id,
}) => {
  const autoId = React.useId();
  const inputId = id ?? autoId;
  const clamped = Math.min(max, Math.max(min, value));
  const percent = max > min ? ((clamped - min) / (max - min)) * 100 : 0;

  return (
    <div className={cn('w-full space-y-2', disabled && 'opacity-55', className)}>
      {(Boolean(label) || showValue) && (
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            {label && (
              <label
                htmlFor={inputId}
                className="text-xs sm:text-[13px] font-medium text-[var(--text-secondary)] truncate"
              >
                {label}
              </label>
            )}
            {tooltip && <MetricTooltip {...tooltip} />}
            {sublabel && (
              <span className="text-[11px] text-[var(--text-tertiary)] hidden sm:inline truncate">
                · {sublabel}
              </span>
            )}
          </div>
          {showValue && (
            <span className="num-tabular shrink-0 rounded-md bg-[var(--gold-wash)] border border-[var(--border-gold)] px-2 py-0.5 text-xs font-semibold text-[var(--gold-bright)]">
              {valueFormatter(clamped)}
            </span>
          )}
        </div>
      )}

      <div className="relative flex items-center py-1.5">
        <div className="pointer-events-none absolute inset-x-0 h-1 rounded-full bg-[var(--bg-inset)] border border-[var(--border-subtle)] overflow-hidden">
          <div
            className="h-full rounded-full transition-[width] duration-75"
            style={{
              width: `${percent}%`,
              background: 'var(--gold-gradient)',
            }}
          />
        </div>
        <input
          id={inputId}
          type="range"
          min={min}
          max={max}
          step={step}
          value={clamped}
          disabled={disabled}
          aria-label={label ?? '精密数值滑块'}
          onChange={(e) => onChange(Number(e.target.value))}
          className="luxury-range relative z-10 bg-transparent"
          style={{ background: 'transparent' }}
        />
      </div>

      {marks && marks.length > 0 && (
        <div className="relative flex items-center justify-between pt-0.5 text-[10px] font-medium text-[var(--text-tertiary)] num-tabular">
          {marks.map((mark) => {
            const isActive = Math.abs(clamped - mark.value) <= step * 2;
            return (
              <button
                key={`${mark.value}-${mark.label}`}
                type="button"
                disabled={disabled}
                onClick={() => onChange(mark.value)}
                className={cn(
                  'px-1 py-0.5 rounded transition-colors hover:text-[var(--gold-primary)]',
                  isActive && 'text-[var(--gold-primary)] font-semibold',
                )}
              >
                {mark.label}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};
