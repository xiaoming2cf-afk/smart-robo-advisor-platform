import React, { useId, useMemo, useState } from 'react';
import { getChartTheme, type ThemeMode } from './chartTheme';

export type SparklineTone = 'auto' | 'gold' | 'emerald' | 'crimson' | 'sapphire';

export interface MiniSparklineProps {
  data: number[];
  width?: number;
  height?: number;
  theme?: ThemeMode;
  tone?: SparklineTone;
  /** Optional explicit hex stroke color (overrides tone) */
  color?: string;
  strokeWidth?: number;
  /** Smooth cubic interpolation (default: true) */
  smooth?: boolean;
  /** Show subtle gradient area fill under curve (default: true) */
  showArea?: boolean;
  /** Show luminous halo dot at latest point (default: true) */
  showEndDot?: boolean;
  /** Optional interactive hover scrub hairline (default: false for compact tables) */
  interactive?: boolean;
  /** Optional responsive fill width (default: false -> fixed width prop) */
  responsive?: boolean;
  className?: string;
  ariaLabel?: string;
}

interface Point2D {
  x: number;
  y: number;
  val: number;
}

function buildSmoothPath(points: Point2D[], smooth: boolean): string {
  if (points.length === 0) return '';
  if (points.length === 1) {
    return `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;
  }
  if (!smooth || points.length === 2) {
    return points
      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(2)} ${p.y.toFixed(2)}`)
      .join(' ');
  }

  let d = `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;
  const tension = 0.22;

  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[Math.max(0, i - 1)];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[Math.min(points.length - 1, i + 2)];

    const cp1x = p1.x + (p2.x - p0.x) * tension;
    const cp1y = p1.y + (p2.y - p0.y) * tension;
    const cp2x = p2.x - (p3.x - p1.x) * tension;
    const cp2y = p2.y - (p3.y - p1.y) * tension;

    d += ` C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`;
  }

  return d;
}

/**
 * High-DPI crisp SVG sparkline with smooth cubic Bezier curve,
 * luxury gradient area fill, and luminous end-point glow dot.
 */
export const MiniSparkline: React.FC<MiniSparklineProps> = ({
  data,
  width = 104,
  height = 32,
  theme = 'dark',
  tone = 'auto',
  color,
  strokeWidth = 1.75,
  smooth = true,
  showArea = true,
  showEndDot = true,
  interactive = false,
  responsive = false,
  className = '',
  ariaLabel = 'Trend sparkline',
}) => {
  const uid = useId().replace(/:/g, '');
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const tokens = getChartTheme(theme);

  const sanitized = useMemo(
    () => (data ?? []).filter((v) => Number.isFinite(v)),
    [data]
  );

  const resolvedColor = useMemo(() => {
    if (color) return color;
    switch (tone) {
      case 'gold':
        return tokens.goldPrimary;
      case 'emerald':
        return tokens.emerald;
      case 'crimson':
        return tokens.crimson;
      case 'sapphire':
        return tokens.sapphire;
      case 'auto':
      default: {
        if (sanitized.length < 2) return tokens.goldPrimary;
        const delta = sanitized[sanitized.length - 1] - sanitized[0];
        if (Math.abs(delta) < 1e-9) return tokens.goldPrimary;
        return delta > 0 ? tokens.emerald : tokens.crimson;
      }
    }
  }, [color, tone, tokens, sanitized]);

  const geometry = useMemo(() => {
    const padX = showEndDot ? 5 : 2;
    const padY = 4;
    const innerW = Math.max(width - padX * 2, 12);
    const innerH = Math.max(height - padY * 2, 8);

    if (sanitized.length === 0) {
      return {
        points: [] as Point2D[],
        linePath: '',
        areaPath: '',
        baselineY: height - padY,
      };
    }

    const minVal = Math.min(...sanitized);
    const maxVal = Math.max(...sanitized);
    const span = maxVal - minVal;

    const points: Point2D[] = sanitized.map((val, idx) => {
      const ratioX =
        sanitized.length === 1 ? 0.5 : idx / (sanitized.length - 1);
      const ratioY = span < 1e-9 ? 0.5 : (val - minVal) / span;
      return {
        x: padX + ratioX * innerW,
        y: padY + (1 - ratioY) * innerH,
        val,
      };
    });

    const linePath = buildSmoothPath(points, smooth);
    const last = points[points.length - 1];
    const first = points[0];
    const baselineY = height - 1;
    const areaPath =
      points.length > 1
        ? `${linePath} L ${last.x.toFixed(2)} ${baselineY.toFixed(2)} L ${first.x.toFixed(2)} ${baselineY.toFixed(2)} Z`
        : '';

    return { points, linePath, areaPath, baselineY };
  }, [sanitized, width, height, smooth, showEndDot]);

  const activePoint =
    hoverIdx !== null && geometry.points[hoverIdx]
      ? geometry.points[hoverIdx]
      : geometry.points[geometry.points.length - 1];

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!interactive || geometry.points.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * width;
    let nearest = 0;
    let bestDist = Infinity;
    for (let i = 0; i < geometry.points.length; i++) {
      const d = Math.abs(geometry.points[i].x - relX);
      if (d < bestDist) {
        bestDist = d;
        nearest = i;
      }
    }
    setHoverIdx(nearest);
  };

  const gradientId = `spark-grad-${uid}`;
  const glowId = `spark-glow-${uid}`;

  if (geometry.points.length === 0) {
    return (
      <div
        className={`inline-flex items-center justify-center ${className}`}
        style={{ width: responsive ? '100%' : width, height }}
      />
    );
  }

  return (
    <svg
      role="img"
      aria-label={ariaLabel}
      viewBox={`0 0 ${width} ${height}`}
      width={responsive ? '100%' : width}
      height={height}
      preserveAspectRatio={responsive ? 'none' : 'xMidYMid meet'}
      className={`block overflow-visible ${interactive ? 'cursor-crosshair' : ''} ${className}`}
      onMouseMove={handleMouseMove}
      onMouseLeave={() => interactive && setHoverIdx(null)}
    >
      <defs>
        <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
          <stop
            offset="0%"
            stopColor={resolvedColor}
            stopOpacity={theme === 'dark' ? 0.28 : 0.22}
          />
          <stop offset="85%" stopColor={resolvedColor} stopOpacity={0.02} />
          <stop offset="100%" stopColor={resolvedColor} stopOpacity={0} />
        </linearGradient>
        <filter id={glowId} x="-60%" y="-60%" width="220%" height="220%">
          <feGaussianBlur stdDeviation="2.2" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      {showArea && geometry.areaPath && (
        <path d={geometry.areaPath} fill={`url(#${gradientId})`} />
      )}

      <path
        d={geometry.linePath}
        fill="none"
        stroke={resolvedColor}
        strokeWidth={strokeWidth}
        strokeLinecap="round"
        strokeLinejoin="round"
        vectorEffect="non-scaling-stroke"
      />

      {interactive && hoverIdx !== null && activePoint && (
        <line
          x1={activePoint.x}
          x2={activePoint.x}
          y1={2}
          y2={height - 2}
          stroke={resolvedColor}
          strokeOpacity={0.35}
          strokeWidth={1}
          strokeDasharray="2 2"
        />
      )}

      {showEndDot && activePoint && (
        <g>
          <circle
            cx={activePoint.x}
            cy={activePoint.y}
            r={5.2}
            fill={resolvedColor}
            fillOpacity={theme === 'dark' ? 0.22 : 0.16}
          />
          <circle
            cx={activePoint.x}
            cy={activePoint.y}
            r={2.6}
            fill={resolvedColor}
            filter={`url(#${glowId})`}
          />
          <circle
            cx={activePoint.x}
            cy={activePoint.y}
            r={1.05}
            fill={theme === 'dark' ? '#F4F6FA' : '#FFFFFF'}
          />
        </g>
      )}
    </svg>
  );
};

export default MiniSparkline;
