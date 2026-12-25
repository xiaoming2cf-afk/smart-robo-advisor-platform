import React, { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Maximize2 } from 'lucide-react';
import { ChartViewer } from './ChartViewer';
import { useReducedMotion } from 'motion/react';
import * as echarts from 'echarts';
import type { ECElementEvent, ECharts, EChartsOption } from 'echarts';
import {
  getBaseEChartsOption,
  getLuxuryEChartsTooltipBase,
  type ThemeMode,
} from './chartTheme';

export interface EChartContainerProps {
  option: EChartsOption;
  viewerControls?: React.ReactNode;
  expandTarget?: HTMLElement | null;
  expanded?: boolean;
  theme?: ThemeMode;
  height?: number | string;
  className?: string;
  style?: React.CSSProperties;
  /** Whether to replace all previous options cleanly when updating (default: true) */
  notMerge?: boolean;
  /** Optional accessibility description */
  ariaLabel?: string;
  /** Optional click callback for interactive financial charts (e.g. Efficient Frontier, Stress Bars) */
  onChartClick?: (params: ECElementEvent) => void;
  /** Optional hover callback */
  onChartMouseOver?: (params: ECElementEvent) => void;
  /** Optional mouseout callback */
  onChartMouseOut?: (params: ECElementEvent) => void;
  /** Optional hook exposing the underlying ECharts instance once initialized */
  onChartReady?: (instance: ECharts) => void;
}

/**
 * Rock-solid React 19 wrapper for Apache ECharts v6.
 * Features ResizeObserver responsiveness, HiDPI clamping (<= 2), theme-reactive updates,
 * deterministic `data-chart-ready="true"` signaling for Playwright QA, and strict disposal.
 */
export const EChartContainer: React.FC<EChartContainerProps> = ({
  option,
  theme = 'dark',
  height = 320,
  className = '',
  style,
  notMerge = true,
  ariaLabel = '图表详情',
  viewerControls,
  expandTarget,
  expanded = false,
  onChartClick,
  onChartMouseOver,
  onChartMouseOut,
  onChartReady,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [isFull, setIsFull] = useState(false);
  const reduced = useReducedMotion();
  const chartRef = useRef<ECharts | null>(null);
  const rafRef = useRef<number | null>(null);
  const [isReady, setIsReady] = useState(false);

  // Latest event handlers stored in refs so listeners never re-subscribe unnecessarily
  const clickHandlerRef = useRef(onChartClick);
  const hoverHandlerRef = useRef(onChartMouseOver);
  const outHandlerRef = useRef(onChartMouseOut);
  const readyHandlerRef = useRef(onChartReady);
  const latestOptionRef = useRef<EChartsOption>(option);
  const latestThemeRef = useRef<ThemeMode>(theme);
  const latestNotMergeRef = useRef<boolean>(notMerge);

  clickHandlerRef.current = onChartClick;
  hoverHandlerRef.current = onChartMouseOver;
  outHandlerRef.current = onChartMouseOut;
  readyHandlerRef.current = onChartReady;
  latestOptionRef.current = option;
  latestThemeRef.current = theme;
  latestNotMergeRef.current = notMerge;

  const mergeWithThemeDefaults = (
    rawOption: EChartsOption,
    activeTheme: ThemeMode
  ): EChartsOption => {
    const base = getBaseEChartsOption(activeTheme);
    const hasCustomTooltipFormatter =
      rawOption.tooltip &&
      !Array.isArray(rawOption.tooltip) &&
      typeof rawOption.tooltip.formatter === 'function';

    const mergedTooltip = Array.isArray(rawOption.tooltip)
      ? rawOption.tooltip
      : rawOption.tooltip === undefined
        ? getLuxuryEChartsTooltipBase(activeTheme, false)
        : {
            ...getLuxuryEChartsTooltipBase(
              activeTheme,
              Boolean(hasCustomTooltipFormatter)
            ),
            ...rawOption.tooltip,
          };

    return {
      ...base,
      ...rawOption,
      ...(reduced ? { animation: false } : {}),
      textStyle: {
        ...base.textStyle,
        ...(rawOption.textStyle ?? {}),
      },
      tooltip: mergedTooltip,
    };
  };

  // Lifecycle: initialize chart instance, attach ResizeObserver & event listeners, dispose cleanly
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    let disposed = false;

    const initAndRender = () => {
      if (disposed || !el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width < 8 || rect.height < 8) return;

      if (!chartRef.current || chartRef.current.isDisposed()) {
        const dpr = Math.min(Math.max(window.devicePixelRatio || 1, 1.5), 2);
        const instance = echarts.init(el, undefined, {
          renderer: 'canvas',
          devicePixelRatio: dpr,
        });

        instance.on('click', (params: ECElementEvent) => {
          clickHandlerRef.current?.(params);
        });
        instance.on('mouseover', (params: ECElementEvent) => {
          hoverHandlerRef.current?.(params);
        });
        instance.on('mouseout', (params: ECElementEvent) => {
          outHandlerRef.current?.(params);
        });

        chartRef.current = instance;
        readyHandlerRef.current?.(instance);
      }

      const instance = chartRef.current;
      if (!instance || instance.isDisposed()) return;

      const merged = mergeWithThemeDefaults(
        latestOptionRef.current,
        latestThemeRef.current
      );
      instance.setOption(merged, {
        notMerge: latestNotMergeRef.current,
        lazyUpdate: false,
      });

      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = requestAnimationFrame(() => {
        if (!disposed && chartRef.current && !chartRef.current.isDisposed()) {
          setIsReady(true);
        }
      });
    };

    initAndRender();

    const resizeObserver = new ResizeObserver((entries) => {
      if (disposed) return;
      const entry = entries[0];
      if (!entry) return;
      const { width, height: h } = entry.contentRect;
      if (width < 8 || h < 8) return;

      if (!chartRef.current || chartRef.current.isDisposed()) {
        initAndRender();
      } else {
        chartRef.current.resize({
          width: Math.floor(width),
          height: Math.floor(h),
          animation: { duration: 0 },
        });
      }
    });

    resizeObserver.observe(el);

    return () => {
      disposed = true;
      resizeObserver.disconnect();
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (chartRef.current && !chartRef.current.isDisposed()) {
        chartRef.current.dispose();
      }
      chartRef.current = null;
      setIsReady(false);
    };
  }, []);

  // Reactive option & theme updates without destroying canvas instance
  useEffect(() => {
    const instance = chartRef.current;
    if (!instance || instance.isDisposed()) return;

    const merged = mergeWithThemeDefaults(option, theme);
    instance.setOption(merged, {
      notMerge,
      lazyUpdate: false,
    });

    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = requestAnimationFrame(() => {
      if (chartRef.current && !chartRef.current.isDisposed()) {
        setIsReady(true);
      }
    });
  }, [option, theme, notMerge, reduced]);

  const resolvedHeight =
    typeof height === 'number' ? `${height}px` : height;
  const expandButton = (
    <button type="button" className="expand-visual" aria-label="全屏查看图表"
      title="查看大图和数据" onClick={() => setIsFull(true)}><Maximize2 size={16} /></button>
  );

  return (
    <div className="visual-stage">
    <div
      ref={containerRef}
      role="img"
      aria-label={ariaLabel}
      data-chart-ready={isReady ? 'true' : 'false'}
      data-chart-theme={theme}
      className={`relative w-full select-none ${className}`}
      style={{
        height: resolvedHeight,
        minHeight: typeof height === 'number' ? `${Math.min(height, 120)}px` : undefined,
        ...style,
      }}
    />
    {!expanded && (typeof height !== 'number' || height >= 200) &&
      (expandTarget ? createPortal(expandButton, expandTarget) : expandButton)}
    {isFull && <ChartViewer title={ariaLabel} theme={theme} option={option}
      controls={viewerControls} close={() => setIsFull(false)}
      renderPlot={ready => <EChartContainer expanded option={option} theme={theme} height="100%"
        ariaLabel={ariaLabel} onChartReady={ready} onChartClick={onChartClick}
        onChartMouseOver={onChartMouseOver} onChartMouseOut={onChartMouseOut} />} />}

    </div>
  );
};

export default EChartContainer;
