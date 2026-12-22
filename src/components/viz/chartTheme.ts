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

const FONT_DISPLAY =
  "'Cormorant Garamond', 'Playfair Display', 'Noto Serif SC', 'Songti SC', Georgia, serif";
const FONT_SANS =
  "'Plus Jakarta Sans', 'Inter', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif";
const FONT_MONO =
  "'JetBrains Mono', 'IBM Plex Mono', 'SFMono-Regular', Consolas, monospace";

export const AURELIA_CHART_THEMES: Record<ThemeMode, AureliaChartTokens> = {
  dark: {
    mode: 'dark',
    bgCanvas: '#07090E',
    bgSurface1: '#0D111A',
    bgSurface2: '#121826',
    bgGlass: 'rgba(18, 24, 38, 0.84)',
    bgSurface3: '#182032',
    bgInset: '#090C14',
    borderSubtle: 'rgba(255, 255, 255, 0.065)',
    borderDefault: 'rgba(255, 255, 255, 0.11)',
    borderGold: 'rgba(214, 179, 106, 0.32)',
    borderGoldStrong: 'rgba(240, 213, 147, 0.58)',
    goldPrimary: '#D6B36A',
    goldBright: '#F0D593',
    goldDeep: '#A6843E',
    goldWash: 'rgba(214, 179, 106, 0.12)',
    goldGlow: 'rgba(214, 179, 106, 0.24)',
    textPrimary: '#F4F6FA',
    textSecondary: '#9AA4B8',
    textTertiary: '#647087',
    textInverse: '#07090E',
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
    crosshair: 'rgba(214, 179, 106, 0.48)',
    tooltipBg: 'rgba(11, 15, 24, 0.90)',
    tooltipBorder: 'rgba(214, 179, 106, 0.34)',
    tooltipShadow:
      '0 20px 52px -12px rgba(0, 0, 0, 0.85), 0 0 0 1px rgba(214, 179, 106, 0.18)',
    fontDisplay: FONT_DISPLAY,
    fontSans: FONT_SANS,
    fontMono: FONT_MONO,
  },
  light: {
    mode: 'light',
    bgCanvas: '#F6F4EF',
    bgSurface1: '#EFECE5',
    bgSurface2: '#FFFFFF',
    bgGlass: 'rgba(255, 255, 255, 0.90)',
    bgSurface3: '#F2EFE8',
    bgInset: '#EAE6DC',
    borderSubtle: 'rgba(15, 20, 31, 0.075)',
    borderDefault: 'rgba(15, 20, 31, 0.13)',
    borderGold: 'rgba(154, 117, 42, 0.30)',
    borderGoldStrong: 'rgba(154, 117, 42, 0.56)',
    goldPrimary: '#9A752A',
    goldBright: '#B88E38',
    goldDeep: '#785A1E',
    goldWash: 'rgba(154, 117, 42, 0.10)',
    goldGlow: 'rgba(154, 117, 42, 0.18)',
    textPrimary: '#0F141F',
    textSecondary: '#4B5568',
    textTertiary: '#737E94',
    textInverse: '#FFFFFF',
    emerald: '#059669',
    emeraldSoft: 'rgba(5, 150, 105, 0.11)',
    crimson: '#E11D48',
    crimsonSoft: 'rgba(225, 29, 72, 0.10)',
    sapphire: '#0284C7',
    sapphireSoft: 'rgba(2, 132, 199, 0.10)',
    amber: '#D97706',
    amberSoft: 'rgba(217, 119, 6, 0.11)',
    gridLine: 'rgba(15, 20, 31, 0.065)',
    axisLine: 'rgba(15, 20, 31, 0.12)',
    crosshair: 'rgba(154, 117, 42, 0.45)',
    tooltipBg: 'rgba(255, 255, 255, 0.94)',
    tooltipBorder: 'rgba(154, 117, 42, 0.32)',
    tooltipShadow:
      '0 18px 44px -14px rgba(15, 20, 31, 0.18), 0 0 0 1px rgba(154, 117, 42, 0.20)',
    fontDisplay: FONT_DISPLAY,
    fontSans: FONT_SANS,
    fontMono: FONT_MONO,
  },
};

export const ASSET_PALETTE: Record<ThemeMode, Record<string, string>> = {
  dark: {
    US_EQ: '#38BDF8',
    US_TECH: '#818CF8',
    CN_A: '#FB7185',
    HK_TECH: '#C084FC',
    DEV_INTL: '#2DD4BF',
    US_BOND: '#10B981',
    CN_BOND: '#34D399',
    GOLD: '#D6B36A',
    REITS: '#F59E0B',
    CASH: '#94A3B8',
  },
  light: {
    US_EQ: '#0284C7',
    US_TECH: '#4F46E5',
    CN_A: '#E11D48',
    HK_TECH: '#9333EA',
    DEV_INTL: '#0D9488',
    US_BOND: '#059669',
    CN_BOND: '#047857',
    GOLD: '#B48422',
    REITS: '#D97706',
    CASH: '#64748B',
  },
};

export const ASSET_ORDERED_COLORS: Record<ThemeMode, string[]> = {
  dark: [
    '#38BDF8',
    '#818CF8',
    '#FB7185',
    '#C084FC',
    '#2DD4BF',
    '#10B981',
    '#34D399',
    '#D6B36A',
    '#F59E0B',
    '#94A3B8',
  ],
  light: [
    '#0284C7',
    '#4F46E5',
    '#E11D48',
    '#9333EA',
    '#0D9488',
    '#059669',
    '#047857',
    '#B48422',
    '#D97706',
    '#64748B',
  ],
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
      fontFamily: t.fontMono,
      fontSize: 12,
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
