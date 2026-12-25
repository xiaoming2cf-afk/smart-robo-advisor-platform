import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AreaSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  LineStyle,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type MouseEventParams,
  type Time,
} from 'lightweight-charts';
import {
  formatCurrency,
  formatPercent,
  getChartTheme,
  type CurrencyCode,
  type ThemeMode,
} from './chartTheme';
import type { HistoricalNavPoint } from '../../types/wealth';
import { HISTORICAL_NAV_SERIES, USD_CNY_RATE } from '../../data/assets';

export type EquityTimeframe = '1M' | '3M' | '6M' | '1Y' | '3Y' | 'ALL';
export type EquityBenchmarkKey = 'csi300' | 'sp500' | 'classic6040';
export type EquityValueMode = 'cny' | 'indexed';

export interface EquitySeriesPoint {
  /** ISO date string 'YYYY-MM-DD' */
  date: string;
  /** Portfolio NAV (index level e.g. 100..145 or CNY amount) */
  portfolio: number;
  /** CSI 300 benchmark level */
  csi300?: number;
  /** S&P 500 benchmark level */
  sp500?: number;
  /** Classic 60/40 benchmark level */
  classic6040?: number;
  /** Alias accepted from store/data if named benchmark6040 */
  benchmark6040?: number;
  /** Optional precomputed underwater drawdown ratio (negative, e.g. -0.085) */
  drawdown?: number;
}

export type EquityDataInput = HistoricalNavPoint | EquitySeriesPoint;

export interface LightweightEquityChartProps {
  /** Historical NAV points (accepts HistoricalNavPoint[] directly from store/data or custom EquitySeriesPoint[]) */
  data?: ReadonlyArray<EquityDataInput>;
  theme?: ThemeMode;
  /** Current total portfolio value in CNY used to scale absolute wealth view */
  totalCapital?: number;
  /** Chart canvas height in pixels */
  height?: number;
  /** Initial timeframe selection */
  defaultTimeframe?: EquityTimeframe;
  /** Initial visible benchmarks */
  defaultBenchmarks?: EquityBenchmarkKey[];
  /** Initial display mode: absolute CNY/USD wealth or base-100 index */
  defaultValueMode?: EquityValueMode;
  /** Whether to show underwater drawdown strip initially */
  defaultShowDrawdown?: boolean;
  /** Optional currency symbol display (auto-converts CNY capital to USD if 'USD') */
  currency?: CurrencyCode;
  className?: string;
}

const TIMEFRAMES: EquityTimeframe[] = ['1M', '3M', '6M', '1Y', '3Y', 'ALL'];

const BENCHMARK_META: Record<
  EquityBenchmarkKey,
  { label: string; shortLabel: string }
> = {
  classic6040: { label: '经典60/40', shortLabel: '60/40' },
  csi300: { label: '沪深300', shortLabel: '沪深300' },
  sp500: { label: 'S&P 500', shortLabel: '标普500' },
};

interface NormalizedPoint {
  time: string;
  portfolioVal: number;
  portfolioRet: number;
  drawdownPct: number;
  benchmarks: Record<
    EquityBenchmarkKey,
    { val: number; ret: number } | undefined
  >;
}

function getCutoffDate(latestIso: string, tf: EquityTimeframe): Date | null {
  if (tf === 'ALL') return null;
  const d = new Date(`${latestIso}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return null;
  const copy = new Date(d.getTime());
  switch (tf) {
    case '1M':
      copy.setUTCMonth(copy.getUTCMonth() - 1);
      break;
    case '3M':
      copy.setUTCMonth(copy.getUTCMonth() - 3);
      break;
    case '6M':
      copy.setUTCMonth(copy.getUTCMonth() - 6);
      break;
    case '1Y':
      copy.setUTCFullYear(copy.getUTCFullYear() - 1);
      break;
    case '3Y':
      copy.setUTCFullYear(copy.getUTCFullYear() - 3);
      break;
  }
  return copy;
}

function formatTimeKey(time: Time | undefined): string | null {
  if (!time) return null;
  if (typeof time === 'string') return time;
  if (typeof time === 'number') {
    const d = new Date(time * 1000);
    return d.toISOString().slice(0, 10);
  }
  if (typeof time === 'object' && 'year' in time) {
    const y = String(time.year);
    const m = String(time.month).padStart(2, '0');
    const day = String(time.day).padStart(2, '0');
    return `${y}-${m}-${day}`;
  }
  return null;
}

function toCanonicalPoint(pt: EquityDataInput): EquitySeriesPoint | null {
  if (!pt) return null;
  if ('portfolioNav' in pt) {
    if (typeof pt.time !== 'string' || !Number.isFinite(pt.portfolioNav)) {
      return null;
    }
    return {
      date: pt.time,
      portfolio: pt.portfolioNav,
      csi300: pt.csi300Nav,
      sp500: pt.sp500Nav,
      classic6040: pt.benchmark6040Nav,
      drawdown: pt.drawdownPct,
    };
  }
  if (typeof pt.date !== 'string' || !Number.isFinite(pt.portfolio)) {
    return null;
  }
  return pt;
}

/**
 * Institutional financial time-series equity chart powered by TradingView Lightweight Charts v5.
 * Supports multi-timeframe slicing, benchmark overlays (沪深300 / S&P 500 / 经典60/40),
 * CNY wealth vs Base-100 normalization, underwater drawdown strip, luxury floating crosshair HUD,
 * Dark/Light theme reactivity, and ResizeObserver responsiveness.
 */
export const LightweightEquityChart: React.FC<LightweightEquityChartProps> = ({
  data = HISTORICAL_NAV_SERIES,
  theme = 'dark',
  totalCapital = 2_480_000,
  height = 350,
  defaultTimeframe = '1Y',
  defaultBenchmarks = ['classic6040'],
  defaultValueMode = 'cny',
  defaultShowDrawdown = true,
  currency = 'CNY',
  className = '',
}) => {
  const tokens = getChartTheme(theme);

  const [timeframe, setTimeframe] = useState<EquityTimeframe>(defaultTimeframe);
  const [valueMode, setValueMode] = useState<EquityValueMode>(defaultValueMode);
  const [showDrawdown, setShowDrawdown] = useState<boolean>(defaultShowDrawdown);
  const [activeBenchmarks, setActiveBenchmarks] =
    useState<EquityBenchmarkKey[]>(defaultBenchmarks);
  const [hoveredTime, setHoveredTime] = useState<string | null>(null);
  const [isReady, setIsReady] = useState(false);

  const chartHostRef = useRef<HTMLDivElement | null>(null);
  const chartApiRef = useRef<IChartApi | null>(null);
  const portfolioSeriesRef = useRef<ISeriesApi<'Area'> | null>(null);
  const drawdownSeriesRef = useRef<ISeriesApi<'Histogram'> | null>(null);
  const benchmarkSeriesRef = useRef<
    Record<EquityBenchmarkKey, ISeriesApi<'Line'> | null>
  >({
    classic6040: null,
    csi300: null,
    sp500: null,
  });

  const benchmarkColors: Record<EquityBenchmarkKey, string> = useMemo(
    () => ({
      classic6040: tokens.sapphire,
      sp500: theme === 'dark' ? '#2DD4BF' : '#0D9488',
      csi300: theme === 'dark' ? '#FB7185' : '#E11D48',
    }),
    [tokens.sapphire, theme]
  );

  // Clean, deduplicated, strictly chronological dataset
  const sortedData = useMemo(() => {
    const source = data && data.length > 0 ? data : HISTORICAL_NAV_SERIES;
    const map = new Map<string, EquitySeriesPoint>();
    for (const raw of source) {
      const pt = toCanonicalPoint(raw);
      if (pt) {
        map.set(pt.date, pt);
      }
    }
    return Array.from(map.values()).sort((a, b) => a.date.localeCompare(b.date));
  }, [data]);

  // Slice to selected timeframe & normalize to CNY/USD wealth or Base 100
  const normalizedSeries = useMemo<NormalizedPoint[]>(() => {
    if (sortedData.length === 0) return [];

    const latest = sortedData[sortedData.length - 1];
    const cutoff = getCutoffDate(latest.date, timeframe);
    let sliced = cutoff
      ? sortedData.filter((p) => new Date(`${p.date}T00:00:00Z`) >= cutoff)
      : sortedData;

    if (sliced.length < 2) {
      sliced = sortedData.slice(-Math.min(sortedData.length, 30));
    }

    const first = sliced[0];
    const last = sliced[sliced.length - 1];
    const startPort = Math.max(first.portfolio, 1e-6);
    const endPort = Math.max(last.portfolio, 1e-6);

    // In wealth mode, scale full curve so the latest date equals totalCapital (converted if USD)
    const displayCapital =
      currency === 'USD' ? totalCapital / USD_CNY_RATE : totalCapital;
    const cnyMultiplier = displayCapital / endPort;
    const startCapitalInWindow = startPort * cnyMultiplier;

    const getRawBench = (
      pt: EquitySeriesPoint,
      key: EquityBenchmarkKey
    ): number | undefined => {
      if (key === 'classic6040') return pt.classic6040 ?? pt.benchmark6040;
      return pt[key];
    };

    const startBench: Record<EquityBenchmarkKey, number | undefined> = {
      classic6040: getRawBench(first, 'classic6040'),
      csi300: getRawBench(first, 'csi300'),
      sp500: getRawBench(first, 'sp500'),
    };

    let runningPeak = -Infinity;

    return sliced.map((pt) => {
      const ratio = pt.portfolio / startPort;
      const portfolioVal =
        valueMode === 'cny' ? pt.portfolio * cnyMultiplier : ratio * 100;
      const portfolioRet = ratio - 1;

      if (pt.portfolio > runningPeak) runningPeak = pt.portfolio;
      const computedDd =
        runningPeak > 0 ? (pt.portfolio - runningPeak) / runningPeak : 0;
      const drawdownPct = computedDd * 100;

      const benchmarks: NormalizedPoint['benchmarks'] = {
        classic6040: undefined,
        csi300: undefined,
        sp500: undefined,
      };

      (['classic6040', 'csi300', 'sp500'] as EquityBenchmarkKey[]).forEach(
        (key) => {
          const rawVal = getRawBench(pt, key);
          const baseVal = startBench[key];
          if (
            rawVal !== undefined &&
            baseVal !== undefined &&
            Number.isFinite(rawVal) &&
            baseVal > 0
          ) {
            const bRatio = rawVal / baseVal;
            benchmarks[key] = {
              val:
                valueMode === 'cny'
                  ? startCapitalInWindow * bRatio
                  : bRatio * 100,
              ret: bRatio - 1,
            };
          }
        }
      );

      return {
        time: pt.date,
        portfolioVal,
        portfolioRet,
        drawdownPct,
        benchmarks,
      };
    });
  }, [sortedData, timeframe, valueMode, totalCapital, currency]);

  const pointByTime = useMemo(() => {
    const map = new Map<string, NormalizedPoint>();
    for (const pt of normalizedSeries) {
      map.set(pt.time, pt);
    }
    return map;
  }, [normalizedSeries]);

  const toggleBenchmark = (key: EquityBenchmarkKey) => {
    setActiveBenchmarks((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
    );
  };

  // Initialize TradingView Lightweight Charts v5 instance once
  useEffect(() => {
    const el = chartHostRef.current;
    if (!el) return;

    const initialWidth = Math.max(el.clientWidth || 640, 220);

    const chart = createChart(el, {
      width: initialWidth,
      height,
      layout: {
        background: { type: ColorType.Solid, color: 'transparent' },
        textColor: tokens.textSecondary,
        fontFamily: tokens.fontSans,
        fontSize: 11,
        attributionLogo: false,
      },
      grid: {
        vertLines: { visible: false },
        horzLines: { color: tokens.gridLine, style: LineStyle.Solid },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          color: tokens.crosshair,
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor:
            theme === 'dark' ? '#182032' : '#4246ce',
        },
        horzLine: {
          color: tokens.crosshair,
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor:
            theme === 'dark' ? '#182032' : '#4246ce',
        },
      },
      rightPriceScale: {
        borderVisible: false,
        scaleMargins: { top: 0.14, bottom: showDrawdown ? 0.26 : 0.08 },
      },
      timeScale: {
        borderVisible: false,
        timeVisible: false,
        rightOffset: 3,
        fixLeftEdge: true,
        fixRightEdge: true,
      },
      handleScroll: {
        mouseWheel: false,
        pressedMouseMove: true,
        horzTouchDrag: true,
        vertTouchDrag: false,
      },
      handleScale: {
        axisPressedMouseMove: true,
        mouseWheel: false,
        pinch: true,
      },
    });

    // v5 API: chart.addSeries(AreaSeries, options)
    const portfolioSeries = chart.addSeries(AreaSeries, {
      lineColor: tokens.goldPrimary,
      lineWidth: 2,
      topColor:
        theme === 'dark'
          ? 'rgba(141, 153, 255, 0.28)'
          : 'rgba(72, 70, 248, 0.22)',
      bottomColor:
        theme === 'dark'
          ? 'rgba(141, 153, 255, 0.0)'
          : 'rgba(72, 70, 248, 0.0)',
      crosshairMarkerVisible: true,
      crosshairMarkerRadius: 4.5,
      crosshairMarkerBorderColor: tokens.goldBright,
      crosshairMarkerBackgroundColor: tokens.bgSurface2,
      priceLineVisible: false,
      lastValueVisible: true,
    });

    const drawdownSeries = chart.addSeries(HistogramSeries, {
      priceScaleId: 'drawdown',
      color:
        theme === 'dark'
          ? 'rgba(244, 63, 94, 0.34)'
          : 'rgba(225, 29, 72, 0.28)',
      priceFormat: {
        type: 'custom',
        formatter: (v: number) => `${v.toFixed(1)}%`,
      },
      priceLineVisible: false,
      lastValueVisible: false,
      visible: showDrawdown,
    });

    chart.priceScale('drawdown').applyOptions({
      scaleMargins: { top: 0.78, bottom: 0.0 },
      borderVisible: false,
      visible: false,
    });

    const createBench = (color: string) =>
      chart.addSeries(LineSeries, {
        color,
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        crosshairMarkerVisible: true,
        crosshairMarkerRadius: 3.5,
        priceLineVisible: false,
        lastValueVisible: false,
        visible: false,
      });

    benchmarkSeriesRef.current = {
      classic6040: createBench(benchmarkColors.classic6040),
      csi300: createBench(benchmarkColors.csi300),
      sp500: createBench(benchmarkColors.sp500),
    };

    portfolioSeriesRef.current = portfolioSeries;
    drawdownSeriesRef.current = drawdownSeries;
    chartApiRef.current = chart;

    const handleCrosshair = (param: MouseEventParams<Time>) => {
      if (!param.point || !param.time) {
        setHoveredTime(null);
        return;
      }
      setHoveredTime(formatTimeKey(param.time));
    };

    chart.subscribeCrosshairMove(handleCrosshair);

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry || !chartApiRef.current) return;
      const nextW = Math.floor(entry.contentRect.width);
      if (nextW >= 120) {
        chartApiRef.current.applyOptions({ width: nextW });
      }
    });
    resizeObserver.observe(el);

    return () => {
      resizeObserver.disconnect();
      chart.unsubscribeCrosshairMove(handleCrosshair);
      chart.remove();
      chartApiRef.current = null;
      portfolioSeriesRef.current = null;
      drawdownSeriesRef.current = null;
      benchmarkSeriesRef.current = {
        classic6040: null,
        csi300: null,
        sp500: null,
      };
      setIsReady(false);
    };
    // Intentionally mount once; theme, height & data update imperatively below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Reactive theme, height & drawdown layout updates
  useEffect(() => {
    const chart = chartApiRef.current;
    if (!chart) return;

    chart.applyOptions({
      height,
      layout: {
        background: { type: ColorType.Solid, color: 'transparent' },
        textColor: tokens.textSecondary,
        fontFamily: tokens.fontSans,
      },
      grid: {
        vertLines: { visible: false },
        horzLines: { color: tokens.gridLine },
      },
      crosshair: {
        vertLine: {
          color: tokens.crosshair,
          labelBackgroundColor: theme === 'dark' ? '#182032' : '#4246ce',
        },
        horzLine: {
          color: tokens.crosshair,
          labelBackgroundColor: theme === 'dark' ? '#182032' : '#4246ce',
        },
      },
      rightPriceScale: {
        scaleMargins: { top: 0.14, bottom: showDrawdown ? 0.26 : 0.08 },
      },
    });

    portfolioSeriesRef.current?.applyOptions({
      lineColor: tokens.goldPrimary,
      topColor:
        theme === 'dark'
          ? 'rgba(141, 153, 255, 0.28)'
          : 'rgba(72, 70, 248, 0.22)',
      bottomColor:
        theme === 'dark'
          ? 'rgba(141, 153, 255, 0.0)'
          : 'rgba(72, 70, 248, 0.0)',
      crosshairMarkerBorderColor: tokens.goldBright,
      crosshairMarkerBackgroundColor: tokens.bgSurface2,
      priceFormat:
        valueMode === 'cny'
          ? {
              type: 'custom',
              formatter: (v: number) =>
                formatCurrency(v, { currency, compact: true }),
            }
          : {
              type: 'custom',
              formatter: (v: number) => v.toFixed(1),
            },
    });

    drawdownSeriesRef.current?.applyOptions({
      visible: showDrawdown,
      color:
        theme === 'dark'
          ? 'rgba(244, 63, 94, 0.34)'
          : 'rgba(225, 29, 72, 0.26)',
    });

    (['classic6040', 'csi300', 'sp500'] as EquityBenchmarkKey[]).forEach(
      (key) => {
        benchmarkSeriesRef.current[key]?.applyOptions({
          color: benchmarkColors[key],
          visible: activeBenchmarks.includes(key),
        });
      }
    );
  }, [
    theme,
    tokens,
    height,
    showDrawdown,
    valueMode,
    currency,
    activeBenchmarks,
    benchmarkColors,
  ]);

  // Feed normalized series data into Lightweight Charts v5
  useEffect(() => {
    const chart = chartApiRef.current;
    const pSeries = portfolioSeriesRef.current;
    const ddSeries = drawdownSeriesRef.current;
    if (!chart || !pSeries || !ddSeries || normalizedSeries.length === 0) return;

    pSeries.setData(
      normalizedSeries.map((pt) => ({
        time: pt.time as Time,
        value: pt.portfolioVal,
      }))
    );

    ddSeries.setData(
      normalizedSeries.map((pt) => ({
        time: pt.time as Time,
        value: pt.drawdownPct,
        color:
          pt.drawdownPct < -8
            ? theme === 'dark'
              ? 'rgba(244, 63, 94, 0.52)'
              : 'rgba(225, 29, 72, 0.42)'
            : theme === 'dark'
              ? 'rgba(244, 63, 94, 0.28)'
              : 'rgba(225, 29, 72, 0.22)',
      }))
    );

    (['classic6040', 'csi300', 'sp500'] as EquityBenchmarkKey[]).forEach(
      (key) => {
        const series = benchmarkSeriesRef.current[key];
        if (!series) return;
        const pts = normalizedSeries
          .filter((pt) => pt.benchmarks[key] !== undefined)
          .map((pt) => ({
            time: pt.time as Time,
            value: pt.benchmarks[key]!.val,
          }));
        series.setData(pts);
        series.applyOptions({
          visible: activeBenchmarks.includes(key) && pts.length > 0,
        });
      }
    );

    chart.timeScale().fitContent();

    const raf = requestAnimationFrame(() => setIsReady(true));
    return () => cancelAnimationFrame(raf);
  }, [normalizedSeries, activeBenchmarks, theme]);

  // Active readout point (hovered or latest)
  const displayPoint = useMemo(() => {
    if (hoveredTime && pointByTime.has(hoveredTime)) {
      return pointByTime.get(hoveredTime)!;
    }
    return normalizedSeries[normalizedSeries.length - 1] ?? null;
  }, [hoveredTime, pointByTime, normalizedSeries]);

  const primaryBenchKey = activeBenchmarks[0] ?? null;
  const primaryBenchData =
    displayPoint && primaryBenchKey
      ? displayPoint.benchmarks[primaryBenchKey]
      : undefined;
  const alphaSpread =
    displayPoint && primaryBenchData
      ? displayPoint.portfolioRet - primaryBenchData.ret
      : null;

  const maxDrawdownInWindow = useMemo(() => {
    if (normalizedSeries.length === 0) return 0;
    return Math.min(...normalizedSeries.map((p) => p.drawdownPct));
  }, [normalizedSeries]);

  return (
    <div
      className={`flex flex-col gap-3 w-full ${className}`}
      data-chart-ready={isReady ? 'true' : 'false'}
      data-chart-engine="lightweight-charts-v5"
    >
      {/* Top Toolbar: Timeframes, Benchmark Toggles, Mode & Drawdown */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        {/* Timeframe Selector */}
        <div
          className="inline-flex items-center rounded-lg p-0.5"
          style={{
            background: tokens.bgInset,
            border: `1px solid ${tokens.borderSubtle}`,
          }}
        >
          {TIMEFRAMES.map((tf) => {
            const active = tf === timeframe;
            return (
              <button
                key={tf}
                type="button"
                aria-pressed={active}
                onClick={() => setTimeframe(tf)}
                className="px-3 py-1.5 text-[13px] font-medium rounded-lg transition-all cursor-pointer"
                style={{
                  fontFamily: tokens.fontSans,
                  background: active ? tokens.goldWash : 'transparent',
                  color: active ? tokens.goldPrimary : tokens.textSecondary,
                  border: active
                    ? `1px solid ${tokens.borderGold}`
                    : '1px solid transparent',
                }}
              >
                {tf}
              </button>
            );
          })}
        </div>

        {/* Benchmark Toggles + Mode Switch */}
        <div className="flex flex-wrap items-center gap-1.5">
          {(['classic6040', 'csi300', 'sp500'] as EquityBenchmarkKey[]).map(
            (key) => {
              const enabled = activeBenchmarks.includes(key);
              const color = benchmarkColors[key];
              return (
                <button
                  key={key}
                  type="button"
                  aria-pressed={enabled}
                  onClick={() => toggleBenchmark(key)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[13px] font-medium transition-all cursor-pointer"
                  style={{
                    background: enabled ? `${color}18` : tokens.bgInset,
                    color: enabled ? tokens.textPrimary : tokens.textTertiary,
                    border: `1px solid ${enabled ? `${color}66` : tokens.borderSubtle}`,
                  }}
                >
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{
                      background: color,
                      opacity: enabled ? 1 : 0.35,
                    }}
                  />
                  {BENCHMARK_META[key].label}
                </button>
              );
            }
          )}

          <div
            className="h-4 w-px mx-0.5 hidden sm:block"
            style={{ background: tokens.borderSubtle }}
          />

          {/* CNY vs Base 100 */}
          <button
            type="button"
            onClick={() =>
              setValueMode((m) => (m === 'cny' ? 'indexed' : 'cny'))
            }
            className="px-3 py-1.5 rounded-lg text-[13px] font-medium transition-all cursor-pointer"
            style={{
              fontFamily: tokens.fontSans,
              background: tokens.bgInset,
              color: tokens.textSecondary,
              border: `1px solid ${tokens.borderSubtle}`,
            }}
            title="切换绝对财富与归一化基准(100)"
          >
            {valueMode === 'cny'
              ? currency === 'USD'
                ? '$ 财富'
                : '¥ 财富'
              : '基期 100'}
          </button>

          {/* Underwater Drawdown Toggle */}
          <button
            type="button"
            aria-pressed={showDrawdown}
            onClick={() => setShowDrawdown((s) => !s)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[13px] font-medium transition-all cursor-pointer"
            style={{
              background: showDrawdown ? tokens.crimsonSoft : tokens.bgInset,
              color: showDrawdown ? tokens.crimson : tokens.textTertiary,
              border: `1px solid ${showDrawdown ? `${tokens.crimson}44` : tokens.borderSubtle}`,
            }}
          >
            水下回撤
          </button>
        </div>
      </div>

      {/* Chart Canvas Stage with Floating Luxury Crosshair HUD */}
      <div className="relative w-full">
        {displayPoint && (
          <div
            className="pointer-events-none flex flex-wrap items-center gap-x-4 gap-y-1.5 px-3 py-2 mb-1.5 rounded-lg"
            style={{
              background: tokens.bgGlass,
              border: `1px solid ${tokens.borderSubtle}`,
              backdropFilter: 'blur(12px)',
              WebkitBackdropFilter: 'blur(12px)',
            }}
          >
            <div className="flex items-center gap-2">
              <span
                className="text-[13px] tracking-tight"
                style={{
                  fontFamily: tokens.fontSans,
                  fontVariantNumeric: 'tabular-nums',
                  color: tokens.textTertiary,
                }}
              >
                {displayPoint.time}
              </span>
              <span
                className="inline-flex items-center gap-1.5 text-xs font-semibold"
                style={{
                  fontFamily: tokens.fontSans,
                  fontVariantNumeric: 'tabular-nums',
                  color: tokens.goldPrimary,
                }}
              >
                <span
                  className="w-2 h-2 rounded-full"
                  style={{
                    background: tokens.goldPrimary,
                    boxShadow: `0 0 8px ${tokens.goldPrimary}`,
                  }}
                />
                {valueMode === 'cny'
                  ? formatCurrency(displayPoint.portfolioVal, { currency })
                  : displayPoint.portfolioVal.toFixed(2)}
              </span>
              <span
                className="text-[13px] font-semibold px-1.5 py-0.5 rounded-md"
                style={{
                  fontFamily: tokens.fontSans,
                  fontVariantNumeric: 'tabular-nums',
                  background:
                    displayPoint.portfolioRet >= 0
                      ? tokens.emeraldSoft
                      : tokens.crimsonSoft,
                  color:
                    displayPoint.portfolioRet >= 0
                      ? tokens.emerald
                      : tokens.crimson,
                }}
              >
                {formatPercent(displayPoint.portfolioRet, {
                  showSign: true,
                  decimals: 2,
                })}
              </span>
            </div>

            {activeBenchmarks.map((key) => {
              const b = displayPoint.benchmarks[key];
              if (!b) return null;
              return (
                <div
                  key={key}
                  className="flex items-center gap-1.5 text-[13px]"
                  style={{
                    fontFamily: tokens.fontSans,
                    fontVariantNumeric: 'tabular-nums',
                  }}
                >
                  <span
                    className="w-2 h-0.5 rounded-full"
                    style={{ background: benchmarkColors[key] }}
                  />
                  <span style={{ color: tokens.textSecondary }}>
                    {BENCHMARK_META[key].shortLabel}
                  </span>
                  <span style={{ color: tokens.textPrimary }}>
                    {formatPercent(b.ret, { showSign: true, decimals: 2 })}
                  </span>
                </div>
              );
            })}

            {alphaSpread !== null && primaryBenchKey && (
              <div
                className="flex items-center gap-1 text-[13px] px-2 py-0.5 rounded-full"
                style={{
                  fontFamily: tokens.fontSans,
                  fontVariantNumeric: 'tabular-nums',
                  background:
                    alphaSpread >= 0 ? tokens.goldWash : tokens.crimsonSoft,
                  border: `1px solid ${alphaSpread >= 0 ? tokens.borderGold : `${tokens.crimson}44`}`,
                  color:
                    alphaSpread >= 0 ? tokens.goldPrimary : tokens.crimson,
                }}
              >
                <span>Alpha</span>
                <span className="font-semibold">
                  {formatPercent(alphaSpread, { showSign: true, decimals: 2 })}
                </span>
              </div>
            )}

            {showDrawdown && (
              <div
                className="ml-auto flex items-center gap-1.5 text-[13px]"
                style={{
                  fontFamily: tokens.fontSans,
                  fontVariantNumeric: 'tabular-nums',
                }}
              >
                <span style={{ color: tokens.textTertiary }}>回撤</span>
                <span
                  style={{
                    color:
                      displayPoint.drawdownPct < -0.05
                        ? tokens.crimson
                        : tokens.textSecondary,
                  }}
                >
                  {displayPoint.drawdownPct.toFixed(2)}%
                </span>
                <span
                  className="hidden md:inline"
                  style={{ color: tokens.textTertiary }}
                >
                  (区间最大 {maxDrawdownInWindow.toFixed(2)}%)
                </span>
              </div>
            )}
          </div>
        )}

        <div
          ref={chartHostRef}
          className="w-full overflow-hidden rounded-lg"
          style={{ height: `${height}px` }}
        />
      </div>
    </div>
  );
};

export default LightweightEquityChart;
