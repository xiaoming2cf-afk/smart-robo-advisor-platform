import React, { useState, useRef, useEffect, useMemo } from 'react';
import NumberFlow from '@number-flow/react';
import {
  Check,
  ChevronDown,
  Clock,
  Command as CommandIcon,
  Menu,
  Moon,
  Sparkles,
  Sun,
  TrendingUp,
  TrendingDown,
  Cpu,
} from 'lucide-react';
import { toast } from 'sonner';
import { cn } from '@/lib/cn';
import {
  CLIENT_PERSONAS,
  HISTORICAL_NAV_SERIES,
  PERSONA_MAP,
} from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import type { PageId, PersonaId } from '@/types/wealth';
import { BrandEmblem, StatusBadge } from '@/components/ui';
import {
  ACCOUNT_SCOPE_LABELS,
  PORTAL_ROLE_LABELS,
  ROLE_VISIBLE_PAGES,
  convertCurrency,
  currencySymbol,
  formatMoneyCompact,
} from './navigation';
import type { AccountScope, ComputeSourceMode, PortalRole } from '@/services/ledgerApi';
import type { BackendHealthState } from './useBackendHealth';

export interface TopBarProps {
  onOpenMobileMenu: () => void;
  backendHealth: BackendHealthState;
}

export const TopBar: React.FC<TopBarProps> = ({
  onOpenMobileMenu,
  backendHealth,
}) => {
  const theme = useWealthStore((s) => s.theme);
  const toggleTheme = useWealthStore((s) => s.toggleTheme);
  const currency = useWealthStore((s) => s.currency);
  const toggleCurrency = useWealthStore((s) => s.toggleCurrency);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const switchPersona = useWealthStore((s) => s.switchPersona);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const currentMetrics = useWealthStore((s) => s.currentMetrics);
  const activePage = useWealthStore((s) => s.activePage);
  const setActivePage = useWealthStore((s) => s.setActivePage);
  const setCommandOpen = useWealthStore((s) => s.setCommandOpen);
  const copilotOpen = useWealthStore((s) => s.copilotOpen);
  const toggleCopilot = useWealthStore((s) => s.toggleCopilot);
  const portalRole = useWealthStore((s) => s.portalRole);
  const setPortalRole = useWealthStore((s) => s.setPortalRole);
  const accountScope = useWealthStore((s) => s.accountScope);
  const setAccountScope = useWealthStore((s) => s.setAccountScope);
  const clockAt = useWealthStore((s) => s.clockAt);
  const computeSource = useWealthStore((s) => s.computeSource);
  const lastRunId = useWealthStore((s) => s.lastRunId);
  const activeAccountId = useWealthStore((s) => s.activeAccountId);

  const [personaDropdownOpen, setPersonaDropdownOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);

  const persona = PERSONA_MAP[activePersonaId];

  // Sync theme-color meta tag cleanly
  useEffect(() => {
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute('content', theme === 'dark' ? '#07090E' : '#F6F4EF');
    }
  }, [theme]);

  // Close persona dropdown on outside click or Escape
  useEffect(() => {
    if (!personaDropdownOpen) return;
    const handleEvent = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent) {
        if (e.key === 'Escape') setPersonaDropdownOpen(false);
        return;
      }
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setPersonaDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', handleEvent);
    document.addEventListener('keydown', handleEvent);
    return () => {
      document.removeEventListener('mousedown', handleEvent);
      document.removeEventListener('keydown', handleEvent);
    };
  }, [personaDropdownOpen]);

  // Deterministic live daily P&L derived from latest historical NAV step + portfolio expected return
  const dailyPnl = useMemo(() => {
    const len = HISTORICAL_NAV_SERIES.length;
    const last = HISTORICAL_NAV_SERIES[len - 1];
    const prev = HISTORICAL_NAV_SERIES[len - 2];
    const weeklyRet =
      last && prev && prev.portfolioNav > 0
        ? (last.portfolioNav - prev.portfolioNav) / prev.portfolioNav
        : 0.0042;
    const scaledDailyPct = weeklyRet / 4.2 + (currentMetrics.expectedReturn - 0.065) * 0.04;
    const clampedPct = Math.max(-0.028, Math.min(0.032, scaledDailyPct));
    const pnlCny = totalCapital * clampedPct;
    return {
      pct: clampedPct,
      amountDisplay: convertCurrency(pnlCny, currency),
      positive: clampedPct >= 0,
    };
  }, [totalCapital, currency, currentMetrics.expectedReturn]);

  const displayCapital = Math.round(convertCurrency(totalCapital, currency));
  const sym = currencySymbol(currency);

  const handleSelectPersona = (id: PersonaId) => {
    setPersonaDropdownOpen(false);
    if (id === activePersonaId) return;
    switchPersona(id);
    const next = PERSONA_MAP[id];
    toast.success(`已切换示范客群：${next.nameCn}（${next.segmentCn}）`, {
      description: `受托资产 ${formatMoneyCompact(next.defaultCapitalCny, currency)} · 已同步重算有效前沿与蒙特卡洛路径`,
    });
  };

  const handleSelectRole = (role: PortalRole) => {
    setPortalRole(role);
    const allowed = ROLE_VISIBLE_PAGES[role];
    if (!allowed.includes(activePage)) {
      setActivePage(allowed[0]);
    }
    toast.info(`已切换视图角色：${PORTAL_ROLE_LABELS[role].labelCn}`);
  };

  const effectiveComputeSource: ComputeSourceMode =
    backendHealth.status === 'live'
      ? computeSource === 'backend_offline'
        ? 'backend_quant'
        : computeSource
      : computeSource === 'backend_quant'
        ? 'backend_offline'
        : computeSource;

  const computeBadgeMeta: Record<
    ComputeSourceMode,
    { labelCn: string; dotClass: string; textClass: string }
  > = {
    backend_quant: {
      labelCn: '后端实时求解',
      dotClass: 'bg-[var(--alpha-emerald)]',
      textClass: 'text-[var(--alpha-emerald)]',
    },
    local_preview: {
      labelCn: '本地试算预览',
      dotClass: 'bg-[var(--gold-primary)]',
      textClass: 'text-[var(--gold-primary)]',
    },
    backend_offline: {
      labelCn: '后端离线',
      dotClass: 'bg-[var(--risk-crimson)]',
      textClass: 'text-[var(--risk-crimson)]',
    },
  };
  const activeBadge = computeBadgeMeta[effectiveComputeSource];

  return (
    <header className="sticky top-0 z-30 h-14 lg:h-16 w-full max-w-full bg-[var(--bg-surface-1)]/82 backdrop-blur-xl border-b border-[var(--border-subtle)] overflow-x-clip">
      <div className="h-full max-w-[1620px] mx-auto px-2 sm:px-5 xl:px-8 flex items-center justify-between gap-1.5 sm:gap-3 min-w-0">
        {/* Left: Mobile Menu + Brand OR Desktop Live Net Worth Pill */}
        <div className="flex items-center gap-1.5 sm:gap-2.5 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileMenu}
            aria-label="打开导航菜单"
            className="lg:hidden h-8 w-8 sm:h-9 sm:w-9 shrink-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] flex items-center justify-center text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <Menu className="h-4 w-4 sm:h-4.5 sm:w-4.5" strokeWidth={1.7} />
          </button>

          <button
            type="button"
            onClick={() => setActivePage('cockpit')}
            className="hidden min-[360px]:inline-flex lg:hidden shrink-0"
            aria-label="Aurelia Wealth 曜金智投首页"
          >
            <BrandEmblem size={30} />
          </button>

          {/* Live Portfolio Net Worth & Daily P&L Pill */}
          <div className="flex items-center gap-1.5 sm:gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/85 px-2 sm:px-3 py-1 sm:py-1.5 shrink-0 whitespace-nowrap">
            <button
              type="button"
              onClick={toggleCurrency}
              title="点击切换 CNY ¥ / USD $ 计价币种"
              className="flex items-baseline gap-0.5 sm:gap-1 text-left group shrink-0 whitespace-nowrap"
            >
              <span className="hidden 2xl:inline text-[11px] text-[var(--text-tertiary)] mr-1 whitespace-nowrap">
                组合净值
              </span>
              <span className="text-[11px] sm:text-xs font-medium text-[var(--gold-primary)] shrink-0">{sym}</span>
              <span className="num-tabular text-xs sm:text-[14px] font-semibold text-[var(--text-primary)] group-hover:text-[var(--gold-bright)] transition-colors whitespace-nowrap">
                <NumberFlow value={displayCapital} locales="en-US" />
              </span>
            </button>

            <span className="hidden sm:inline-block h-3.5 w-px bg-[var(--border-default)] shrink-0" />

            <span
              className={cn(
                'hidden sm:inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium num-tabular shrink-0',
                dailyPnl.positive
                  ? 'bg-[var(--alpha-emerald-soft)] text-[var(--alpha-emerald)]'
                  : 'bg-[var(--risk-crimson-soft)] text-[var(--risk-crimson)]',
              )}
              title="模拟当日组合盈亏（按最新净值步长与持仓实时测算）"
            >
              {dailyPnl.positive ? (
                <TrendingUp className="h-3 w-3" strokeWidth={1.8} />
              ) : (
                <TrendingDown className="h-3 w-3" strokeWidth={1.8} />
              )}
              <span>
                {dailyPnl.positive ? '+' : ''}
                {(dailyPnl.pct * 100).toFixed(2)}%
              </span>
              <span className="hidden 2xl:inline opacity-85">
                ({dailyPnl.positive ? '+' : '-'}
                {sym}
                {Math.abs(Math.round(dailyPnl.amountDisplay)).toLocaleString('en-US')})
              </span>
            </span>
          </div>

          {/* Honest Compute Source Pill (后端实时求解 / 本地试算预览 / 后端离线) + RunId */}
          <button
            type="button"
            onClick={() => {
              backendHealth.refresh();
              toast.info(`计算来源：${activeBadge.labelCn}`, {
                description: `${backendHealth.detail}${lastRunId ? ` · 请求号 ${lastRunId}` : ''}${activeAccountId ? ` · 账户 ${activeAccountId}` : ''}`,
              });
            }}
            title={`${activeBadge.labelCn} · ${backendHealth.detail}${lastRunId ? ` · Run ${lastRunId}` : ''}`}
            data-testid="engine-status-pill"
            className="hidden xl:inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/75 hover:border-[var(--border-gold)] px-2.5 py-1 text-[11px] font-medium transition-colors shrink-0"
          >
            <span className="relative flex h-2 w-2 shrink-0">
              {effectiveComputeSource === 'backend_quant' && (
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[var(--alpha-emerald)] opacity-65" />
              )}
              <span className={cn('relative inline-flex rounded-full h-2 w-2', activeBadge.dotClass)} />
            </span>
            <Cpu className="h-3 w-3 text-[var(--text-tertiary)]" strokeWidth={1.7} />
            <span className={activeBadge.textClass}>{activeBadge.labelCn}</span>
            {lastRunId && (
              <span className="num-tabular text-[10px] text-[var(--text-tertiary)] max-w-[84px] truncate">
                #{lastRunId.slice(-8)}
              </span>
            )}
          </button>

          {/* Simulated Clock + 模拟交易 Paper Badge */}
          <div
            data-testid="simulated-clock-pill"
            title={`当前模拟账本时点：${clockAt} · 全程模拟交易（不连接真实券商）`}
            className="hidden 2xl:inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-inset)]/80 px-2.5 py-1 text-[10.5px] num-tabular text-[var(--text-secondary)] shrink-0"
          >
            <Clock className="h-3 w-3 text-[var(--gold-primary)] shrink-0" />
            <span>{clockAt.slice(0, 10)}</span>
            <span className="text-[var(--border-default)]">·</span>
            <span className="text-[var(--gold-primary)] font-semibold">模拟交易</span>
          </div>
        </div>

        {/* Right Controls */}
        <div className="flex items-center gap-1 sm:gap-2 shrink-0">
          {/* Account Scope Selector (个人账户 / 已授权家庭) */}
          <div
            role="group"
            aria-label="账户范围切换"
            data-testid="scope-selector"
            className="hidden xl:inline-flex items-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/85 p-0.5"
          >
            {(['personal', 'authorized_family'] as const).map((sc: AccountScope) => {
              const active = accountScope === sc;
              return (
                <button
                  key={sc}
                  type="button"
                  onClick={() => {
                    setAccountScope(sc);
                    toast.info(`已切换账户范围：${ACCOUNT_SCOPE_LABELS[sc].labelCn}`);
                  }}
                  className={cn(
                    'rounded-lg px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap',
                    active
                      ? 'bg-[var(--analytics-sapphire-soft)] text-[var(--analytics-sapphire)] border border-[color:color-mix(in_srgb,var(--analytics-sapphire)_35%,transparent)]'
                      : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)] border border-transparent'
                  )}
                >
                  <span className="2xl:hidden">{ACCOUNT_SCOPE_LABELS[sc].shortCn}</span>
                  <span className="hidden 2xl:inline">{ACCOUNT_SCOPE_LABELS[sc].labelCn}</span>
                </button>
              );
            })}
          </div>

          {/* Role Portal Switcher (client / advisor / researcher) */}
          <div
            role="group"
            aria-label="三端角色切换"
            data-testid="role-portal-switcher"
            className="hidden lg:inline-flex items-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/85 p-0.5"
          >
            {(['client', 'advisor', 'researcher'] as const).map((role) => {
              const active = portalRole === role;
              return (
                <button
                  key={role}
                  type="button"
                  onClick={() => handleSelectRole(role)}
                  className={cn(
                    'rounded-lg px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap',
                    active
                      ? 'bg-[var(--gold-wash)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                      : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)] border border-transparent'
                  )}
                >
                  {PORTAL_ROLE_LABELS[role].shortCn}
                </button>
              );
            })}
          </div>
          {/* Risk Tier C1-C5 Badge */}
          <button
            type="button"
            onClick={() => setActivePage('risk-dna' as PageId)}
            title={`风险等级：${riskDnaResult.tierCode} ${riskDnaResult.tierNameCn}（评分 ${riskDnaResult.score}/100）`}
            className="hidden md:inline-flex"
          >
            <StatusBadge
              tone="gold"
              size="md"
              className="num-tabular hover:border-[var(--border-gold-strong)] transition-colors"
            >
              {riskDnaResult.tierCode} · {riskDnaResult.score}分
            </StatusBadge>
          </button>

          {/* Persona Quick-Switcher Dropdown */}
          <div ref={dropdownRef} className="relative hidden sm:block">
            <button
              type="button"
              onClick={() => setPersonaDropdownOpen((o) => !o)}
              aria-expanded={personaDropdownOpen}
              aria-haspopup="listbox"
              data-testid="persona-switcher"
              className={cn(
                'h-9 inline-flex items-center gap-2 rounded-xl border px-2.5 text-xs font-medium transition-colors',
                'bg-[var(--bg-surface-2)]/90 border-[var(--border-subtle)] hover:border-[var(--border-gold)] text-[var(--text-primary)]',
              )}
            >
              <span className="h-5 w-5 rounded-md bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center font-editorial text-[11px] font-semibold text-[var(--gold-bright)]">
                {persona.avatarInitials}
              </span>
              <span className="max-w-[74px] truncate">{persona.nameCn}</span>
              <ChevronDown
                className={cn(
                  'h-3.5 w-3.5 text-[var(--text-tertiary)] transition-transform duration-200',
                  personaDropdownOpen && 'rotate-180',
                )}
              />
            </button>

            {personaDropdownOpen && (
              <div
                role="listbox"
                aria-label="切换示范客群画像"
                className="absolute right-0 mt-2 w-80 max-w-[calc(100vw-2rem)] rounded-2xl border border-[var(--border-gold)] bg-[var(--bg-glass-elevated)] backdrop-blur-2xl shadow-[var(--shadow-float)] p-2 z-50"
              >
                <div className="px-2.5 py-1.5 flex items-center justify-between border-b border-[var(--border-subtle)] mb-1">
                  <span className="text-xs font-semibold text-[var(--text-primary)]">
                    示范客群快捷切换
                  </span>
                  <span className="micro-label text-[9px]">4 Personas</span>
                </div>

                <div className="space-y-1">
                  {CLIENT_PERSONAS.map((item) => {
                    const isSelected = item.id === activePersonaId;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        role="option"
                        aria-selected={isSelected}
                        onClick={() => handleSelectPersona(item.id)}
                        className={cn(
                          'w-full flex items-start gap-2.5 rounded-xl p-2.5 text-left transition-colors',
                          isSelected
                            ? 'bg-[var(--gold-wash)] border border-[var(--border-gold)]'
                            : 'border border-transparent hover:bg-[var(--bg-surface-3)]',
                        )}
                      >
                        <div className="h-8 w-8 shrink-0 rounded-lg bg-[var(--bg-inset)] border border-[var(--border-gold)] flex items-center justify-center font-editorial text-sm font-semibold text-[var(--gold-bright)]">
                          {item.avatarInitials}
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-[var(--text-primary)]">
                              {item.nameCn} · {item.age}岁
                            </span>
                            <span className="num-tabular text-[11px] font-semibold text-[var(--gold-primary)]">
                              {formatMoneyCompact(item.defaultCapitalCny, currency)}
                            </span>
                          </div>
                          <p className="text-[11px] text-[var(--text-secondary)] truncate mt-0.5">
                            {item.segmentCn}
                          </p>
                          <p className="text-[10px] text-[var(--text-tertiary)] truncate mt-0.5">
                            {item.taglineCn}
                          </p>
                        </div>
                        {isSelected && (
                          <Check className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0 mt-1" />
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Ctrl+K Command Palette Trigger */}
          <button
            type="button"
            onClick={() => setCommandOpen(true)}
            aria-label="打开全局命令面板 (Ctrl+K)"
            data-testid="command-palette-trigger"
            className="h-9 inline-flex items-center gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/90 hover:border-[var(--border-gold)] px-2.5 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
          >
            <CommandIcon className="h-3.5 w-3.5 text-[var(--gold-primary)]" strokeWidth={1.8} />
            <span className="hidden lg:inline">指令</span>
            <kbd className="hidden lg:inline-flex items-center rounded bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-1.5 py-0.5 num-tabular text-[10px] text-[var(--text-tertiary)]">
              Ctrl K
            </kbd>
          </button>

          {/* Dark / Light Luxury Theme Toggle */}
          <button
            type="button"
            onClick={() => {
              const nextLabel = theme === 'dark' ? '雪花石膏典藏亮色' : '黑曜石私人金库暗色';
              toggleTheme();
              toast.message(`已切换主题：${nextLabel}`);
            }}
            aria-label={theme === 'dark' ? '切换至雪花石膏亮色主题' : '切换至黑曜石暗色主题'}
            title={theme === 'dark' ? '切换至雪花石膏画报白 (Light)' : '切换至黑曜石金库 (Dark)'}
            data-testid="theme-toggle"
            className="h-9 w-9 shrink-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/90 hover:border-[var(--border-gold)] flex items-center justify-center text-[var(--text-secondary)] hover:text-[var(--gold-primary)] transition-colors"
          >
            {theme === 'dark' ? (
              <Sun className="h-4 w-4" strokeWidth={1.7} />
            ) : (
              <Moon className="h-4 w-4" strokeWidth={1.7} />
            )}
          </button>

          {/* Floating AI Copilot Drawer Trigger */}
          <button
            type="button"
            onClick={toggleCopilot}
            aria-label="打开 AI 投顾专家抽屉"
            aria-expanded={copilotOpen}
            data-testid="copilot-drawer-trigger"
            className={cn(
              'h-9 inline-flex items-center gap-1.5 rounded-xl border px-2.5 sm:px-3 text-xs font-semibold transition-all',
              copilotOpen
                ? 'bg-[image:var(--gold-gradient)] text-[var(--text-inverse)] border-[var(--border-gold-strong)] shadow-[0_6px_20px_-6px_var(--gold-glow)]'
                : 'bg-[var(--gold-wash)] text-[var(--gold-bright)] border-[var(--border-gold)] hover:border-[var(--border-gold-strong)]',
            )}
          >
            <Sparkles className="h-3.5 w-3.5 shrink-0" strokeWidth={1.8} />
            <span className="hidden sm:inline">AI CIO</span>
          </button>
        </div>
      </div>
    </header>
  );
};
