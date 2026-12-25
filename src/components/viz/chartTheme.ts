import type { EChartsOption } from 'echarts';
import type { AssetId, CurrencyCode, ThemeMode } from '../../types/wealth';

export type { AssetId, CurrencyCode, ThemeMode };

export interface AureliaChartTokens {
  mode: ThemeMode;
  bgCanvas: string;
  bgSurface1: string;
  bgSurface2: string;
  bgGlass: string;
  bgSurface3: string;
  bgInset: string;
  borderSubtle: string;
  borderDefault: string;
  borderGold: string;
  borderGoldStrong: string;
  goldPrimary: string;
  goldBright: string;
  goldDeep: string;
  goldWash: string;
  goldGlow: string;
  textPrimary: string;
  textSecondary: string;
  textTertiary: string;
  textInverse: string;
  emerald: string;
  emeraldSoft: string;
  crimson: string;
  crimsonSoft: string;
  sapphire: string;
  sapphireSoft: string;
  amber: string;
  amberSoft: string;
  gridLine: string;
  axisLine: string;
  crosshair: string;
  tooltipBg: string;
  tooltipBorder: string;
  tooltipShadow: string;
  fontDisplay: string;
  fontSans: string;
  fontMono: string;
}

const FONT_SANS = "'Inter', 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
const FONT_DISPLAY = FONT_SANS;
const FONT_MONO =
  "'JetBrains Mono', 'IBM Plex Mono', 'SFMono-Regular', Consolas, monospace";

export const AURELIA_CHART_THEMES: Record<ThemeMode, AureliaChartTokens> = {
  dark: {
    mode: 'dark',
    bgCanvas: '#0e1018',
    bgSurface1: '#13151f',
    bgSurface2: '#161924',
    bgGlass: 'rgba(22, 25, 36, 0.84)',
    bgSurface3: '#212534',
    bgInset: '#191c28',
    borderSubtle: 'rgba(255, 255, 255, 0.065)',
    borderDefault: 'rgba(255, 255, 255, 0.11)',
    borderGold: 'rgba(142, 148, 255, 0.32)',
    borderGoldStrong: 'rgba(163, 167, 255, 0.58)',
    goldPrimary: '#919aff',
    goldBright: '#b5bfff',
    goldDeep: '#7880f5',
    goldWash: 'rgba(142, 148, 255, 0.12)',
    goldGlow: 'rgba(142, 148, 255, 0.24)',
    textPrimary: '#f4f5fb',
    textSecondary: '#c2c7da',
    textTertiary: '#9098b1',
    textInverse: '#0e1018',
    emerald: '#10B981',
    emeraldSoft: 'rgba(16, 185, 129, 0.14)',
    crimson: '#F43F5E',
    crimsonSoft: 'rgba(244, 63, 94, 0.14)',
    sapphire: '#38BDF8',
    sapphireSoft: 'rgba(56, 189, 248, 0.14)',
    amber: '#F59E0B',
    amberSoft: 'rgba(245, 158, 11, 0.14)',
    gridLine: 'rgba(255, 255, 255, 0.055)',
    axisLine: 'rgba(255, 255, 255, 0.10)',
    crosshair: 'rgba(142, 148, 255, 0.48)',
    tooltipBg: 'rgba(11, 15, 24, 0.90)',
    tooltipBorder: 'rgba(142, 148, 255, 0.34)',
    tooltipShadow:
      '0 8px 26px -6px rgba(0,0,0,.42)',
    fontDisplay: FONT_DISPLAY,
    fontSans: FONT_SANS,
    fontMono: FONT_MONO,
  },
  light: {
    mode: 'light',
    bgCanvas: '#ffffff',
    bgSurface1: '#ffffff',
    bgSurface2: '#FFFFFF',
    bgGlass: 'rgba(255, 255, 255, 0.90)',
    bgSurface3: '#f0f2f9',
    bgInset: '#f5f6fa',
    borderSubtle: 'rgba(35, 42, 74, 0.075)',
    borderDefault: 'rgba(35, 42, 74, 0.13)',
    borderGold: 'rgba(70, 70, 255, 0.30)',
    borderGoldStrong: 'rgba(70, 70, 255, 0.56)',
    goldPrimary: '#4341f8',
    goldBright: '#4b47f8',
    goldDeep: '#3531d9',
    goldWash: 'rgba(70, 70, 255, 0.10)',
    goldGlow: 'rgba(70, 70, 255, 0.18)',
    textPrimary: '#10121b',
    textSecondary: '#494f62',
    textTertiary: '#6a7186',
    textInverse: '#FFFFFF',
    emerald: '#008558',
    emeraldSoft: 'rgba(5, 150, 105, 0.11)',
    crimson: '#E11D48',
    crimsonSoft: 'rgba(225, 29, 72, 0.10)',
    sapphire: '#0284C7',
    sapphireSoft: 'rgba(2, 132, 199, 0.10)',
    amber: '#a76710',
    amberSoft: 'rgba(217, 119, 6, 0.11)',
    gridLine: 'rgba(35, 42, 74, 0.065)',
    axisLine: 'rgba(35, 42, 74, 0.12)',
    crosshair: 'rgba(70, 70, 255, 0.45)',
    tooltipBg: 'rgba(255, 255, 255, 0.94)',
    tooltipBorder: 'rgba(30, 39, 70, .12)',
    tooltipShadow:
      '0 6px 24px -4px rgba(24, 29, 72, .14)',
    fontDisplay: FONT_DISPLAY,
    fontSans: FONT_SANS,
    fontMono: FONT_MONO,
  },
};

export const ASSET_PALETTE: Record<ThemeMode, Record<string, string>> = {
  dark: {
    US_EQ: '#969fff',
    US_TECH: '#60b6ff',
    CN_A: '#c7aeff',
    HK_TECH: '#f69bd9',
    DEV_INTL: '#65e0f7',
    US_BOND: '#8db5ff',
    CN_BOND: '#65cec9',
    GOLD: '#ffbc8c',
    REITS: '#ff9297',
    CASH: '#a6b2cc',
  },
  light: {
    US_EQ: '#4645f6',
    US_TECH: '#277bd5',
    CN_A: '#8065cf',
    HK_TECH: '#ba5f9e',
    DEV_INTL: '#1589aa',
    US_BOND: '#426999',
    CN_BOND: '#007f83',
    GOLD: '#bd652b',
    REITS: '#bb5257',
    CASH: '#687494',
  },
};

export const ASSET_ORDERED_COLORS: Record<ThemeMode, string[]> = {
  dark: Object.values(ASSET_PALETTE.dark),
  light: Object.values(ASSET_PALETTE.light),
};

export function getChartTheme(theme: ThemeMode = 'dark'): AureliaChartTokens {
  return AURELIA_CHART_THEMES[theme] ?? AURELIA_CHART_THEMES.dark;
}

export function getAssetColor(
  assetId: string,
  theme: ThemeMode = 'dark',
  fallbackIndex = 0
): string {
  const palette = ASSET_PALETTE[theme] ?? ASSET_PALETTE.dark;
  if (palette[assetId]) return palette[assetId];
  const ordered = ASSET_ORDERED_COLORS[theme] ?? ASSET_ORDERED_COLORS.dark;
  return ordered[Math.abs(fallbackIndex) % ordered.length];
}

export interface CurrencyFormatOptions {
  currency?: 'CNY' | 'USD';
  compact?: boolean;
  decimals?: number;
  showSign?: boolean;
}

export function formatCurrency(
  value: number,
  options: CurrencyFormatOptions = {}
): string {
  const {
    currency = 'CNY',
    compact = false,
    decimals = 0,
    showSign = false,
  } = options;
  if (!Number.isFinite(value)) return currency === 'USD' ? '$0' : '¥0';

  const symbol = currency === 'USD' ? '$' : '¥';
  const sign = value < 0 ? '-' : showSign && value > 0 ? '+' : '';
  const abs = Math.abs(value);

  if (compact) {
    if (currency === 'CNY') {
      if (abs >= 1e8) {
        return `${sign}${symbol}${(abs / 1e8).toFixed(2)}亿`;
      }
      if (abs >= 1e4) {
        return `${sign}${symbol}${(abs / 1e4).toFixed(abs >= 1e6 ? 1 : 2)}万`;
      }
    } else {
      if (abs >= 1e6) {
        return `${sign}${symbol}${(abs / 1e6).toFixed(2)}M`;
      }
      if (abs >= 1e3) {
        return `${sign}${symbol}${(abs / 1e3).toFixed(1)}K`;
      }
    }
  }

  const formatted = abs.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return `${sign}${symbol}${formatted}`;
}

export interface PercentFormatOptions {
  decimals?: number;
  showSign?: boolean;
  /** True when input is decimal ratio (e.g. 0.1482 -> 14.82%); false if already percentage (14.82 -> 14.82%) */
  isRatio?: boolean;
}

export function formatPercent(
  value: number,
  options: PercentFormatOptions = {}
): string {
  const { decimals = 2, showSign = false, isRatio = true } = options;
  if (!Number.isFinite(value)) return '0.00%';
  const pct = isRatio ? value * 100 : value;
  const sign = pct > 0 && showSign ? '+' : '';
  return `${sign}${pct.toFixed(decimals)}%`;
}

export function formatBps(value: number, isRatio = true): string {
  if (!Number.isFinite(value)) return '0 bps';
  const bps = Math.round(isRatio ? value * 10000 : value);
  const sign = bps > 0 ? '+' : '';
  return `${sign}${bps} bps`;
}

export function formatNumber(value: number, decimals = 2): string {
  if (!Number.isFinite(value)) return '0';
  return value.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export interface LuxuryTooltipRow {
  label: string;
  value: string;
  color?: string;
  highlight?: 'gold' | 'emerald' | 'crimson' | 'sapphire' | 'muted';
  bold?: boolean;
}

export interface LuxuryTooltipConfig {
  theme: ThemeMode;
  title: string;
  subtitle?: string;
  badge?: string;
  rows: LuxuryTooltipRow[];
  footer?: string;
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Shared luxury glass tooltip HTML renderer for Apache ECharts.
 * Uses crisp tabular numerals, gold accent header, hairline border & backdrop blur.
 */
export function renderLuxuryTooltipHtml(config: LuxuryTooltipConfig): string {
  const t = getChartTheme(config.theme);

  const valueColor = (highlight?: LuxuryTooltipRow['highlight']): string => {
    switch (highlight) {
      case 'gold':
        return t.goldPrimary;
      case 'emerald':
        return t.emerald;
      case 'crimson':
        return t.crimson;
      case 'sapphire':
        return t.sapphire;
      case 'muted':
        return t.textSecondary;
      default:
        return t.textPrimary;
    }
  };

  const rowsHtml = config.rows
    .map((row) => {
      const dot = row.color
        ? `<span style="display:inline-block;width:7px;height:7px;border-radius:999px;background:${escapeHtml(row.color)};box-shadow:0 0 8px ${escapeHtml(row.color)}66;margin-right:8px;flex-shrink:0;"></span>`
        : '';
      return `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:18px;padding:3px 0;">
          <span style="display:inline-flex;align-items:center;font-size:12px;color:${t.textSecondary};font-family:${t.fontSans};white-space:nowrap;">
            ${dot}${escapeHtml(row.label)}
          </span>
          <span style="font-size:12px;font-weight:${row.bold ? 600 : 500};color:${valueColor(row.highlight)};font-family:${t.fontMono};font-variant-numeric:tabular-nums lining-nums;letter-spacing:-0.015em;white-space:nowrap;">
            ${escapeHtml(row.value)}
          </span>
        </div>
      `;
    })
    .join('');

  const badgeHtml = config.badge
    ? `<span style="font-size:10px;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;color:${t.goldPrimary};background:${t.goldWash};border:1px solid ${t.borderGold};padding:1px 6px;border-radius:999px;font-family:${t.fontMono};">${escapeHtml(config.badge)}</span>`
    : '';

  const subtitleHtml = config.subtitle
    ? `<div style="font-size:11px;color:${t.textTertiary};margin-top:2px;font-family:${t.fontSans};">${escapeHtml(config.subtitle)}</div>`
    : '';

  const footerHtml = config.footer
    ? `<div style="margin-top:8px;padding-top:7px;border-top:1px solid ${t.borderSubtle};font-size:11px;color:${t.textSecondary};font-family:${t.fontSans};line-height:1.45;">${escapeHtml(config.footer)}</div>`
    : '';

  return `
    <div style="
      min-width:196px;
      max-width:300px;
      padding:11px 14px;
      border-radius:12px;
      background:${t.tooltipBg};
      backdrop-filter:blur(12px) saturate(145%);
      -webkit-backdrop-filter:blur(12px) saturate(145%);
      border:1px solid ${t.tooltipBorder};
      box-shadow:${t.tooltipShadow};
      color:${t.textPrimary};
      font-family:${t.fontSans};
      pointer-events:none;
    ">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;padding-bottom:7px;margin-bottom:6px;border-bottom:1px solid ${t.borderSubtle};">
        <div>
          <div style="font-size:12px;font-weight:600;color:${t.goldPrimary};letter-spacing:0.01em;font-family:${t.fontSans};">
            ${escapeHtml(config.title)}
          </div>
          ${subtitleHtml}
        </div>
        ${badgeHtml}
      </div>
      <div>${rowsHtml}</div>
      ${footerHtml}
    </div>
  `;
}

/**
 * Shared ECharts tooltip style configuration that removes ECharts default white box
 * when using `renderLuxuryTooltipHtml` or applies luxury glass chrome automatically.
 */
export function getLuxuryEChartsTooltipBase(
  theme: ThemeMode = 'dark',
  useCustomHtml = true
): NonNullable<EChartsOption['tooltip']> {
  const t = getChartTheme(theme);
  if (useCustomHtml) {
    return {
      backgroundColor: 'transparent',
      borderColor: 'transparent',
      borderWidth: 0,
      padding: 0,
      extraCssText: 'box-shadow: none; background: transparent;',
      confine: true,
    };
  }
  return {
    backgroundColor: t.tooltipBg,
    borderColor: t.tooltipBorder,
    borderWidth: 1,
    padding: [10, 14],
    textStyle: {
      color: t.textPrimary,
      fontFamily: t.fontSans,
      fontSize: 13,
    },
    extraCssText: `border-radius: 12px; backdrop-filter: blur(12px) saturate(145%); -webkit-backdrop-filter: blur(12px) saturate(145%); box-shadow: ${t.tooltipShadow};`,
    confine: true,
  };
}

/**
 * Reusable base ECharts defaults aligned with Aurelia Dark / Light design tokens.
 */
export function getBaseEChartsOption(theme: ThemeMode = 'dark'): EChartsOption {
  const t = getChartTheme(theme);
  return {
    backgroundColor: 'transparent',
    color: ASSET_ORDERED_COLORS[theme],
    animation: true,
    animationDuration: 520,
    animationDurationUpdate: 340,
    animationEasing: 'cubicOut',
    animationEasingUpdate: 'cubicOut',
    textStyle: {
      fontFamily: t.fontSans,
      color: t.textSecondary,
      fontSize: 12,
    },
  };
}

/**
 * Helper to create subtle vertical linear gradient fills for ECharts area/bar series.
 */
export function createVerticalGradient(
  topColor: string,
  bottomColor: string
): {
  type: 'linear';
  x: number;
  y: number;
  x2: number;
  y2: number;
  colorStops: Array<{ offset: number; color: string }>;
} {
  return {
    type: 'linear',
    x: 0,
    y: 0,
    x2: 0,
    y2: 1,
    colorStops: [
      { offset: 0, color: topColor },
      { offset: 1, color: bottomColor },
    ],
  };
}
