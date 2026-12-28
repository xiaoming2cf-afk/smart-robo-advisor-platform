import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Check, Cpu, X } from 'lucide-react';
import { toast } from 'sonner';
import { cn, LUXURY_EASE } from '@/lib/cn';
import { CLIENT_PERSONAS, PERSONA_MAP } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import type { PageId } from '@/types/wealth';
import { BrandEmblem, StatusBadge } from '@/components/ui';
import { Sidebar } from './Sidebar';
import { TopBar } from './TopBar';
import { CommandPalette } from './CommandPalette';
import { CopilotDrawer } from '@/components/copilot/CopilotDrawer';
import { useBackendHealth } from './useBackendHealth';
import {
  ACCOUNT_SCOPE_LABELS,
  MOBILE_DOCK_IDS_BY_ROLE,
  NAV_ITEM_MAP,
  PORTAL_ROLE_LABELS,
  ROLE_VISIBLE_PAGES,
  formatMoneyCompact,
  getNavGroupsForRole,
  type NavPageId,
} from './navigation';

const researchHelp: Record<NavPageId, string> = {
  cockpit: '选择示范客群，查看净值曲线，再对照基准区分市场影响和配置影响。',
  'risk-dna': '逐题选择符合当前客群的选项，核对风险等级和投资目标。',
  'portfolio-lab': '选择资产与权重，对照预期收益、波动和风险贡献后再调整。',
  rebalance: '先查看持仓偏离，再核对调整方案的交易费用和现金余额。',
  assets: '选择基金查看穿透信息，用交易记录核对持仓和费用。',
  'agent-council': '围绕同一个资产配置问题发起讨论，比较各方依据和风险提示。',
  simulation: '选择市场情景，比较不同策略的路径与回撤。这里的试算不影响教学成绩。',
  copilot: '从持仓或资金安排提出问题，展开来源核对回答中引用的数字。',
  'quant-ml': '设置回测窗口并运行试算，比较样本外结果和基准表现。',
  'model-ops': '选择数据来源或模型评测，核对适用范围、样本和实验记录。',
};

export interface AppShellProps {
  children: React.ReactNode;
  /** Optional override for the floating AI Copilot drawer component */
  copilotDrawer?: React.ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({ children, copilotDrawer }) => {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(() => {
    try { return localStorage.getItem('aurelia-navigation') !== 'expanded'; } catch { return true; }
  });
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);

  const activePage = useWealthStore((s) => s.activePage) as NavPageId;
  const setActivePage = useWealthStore((s) => s.setActivePage);
  const portalRole = useWealthStore((s) => s.portalRole);
  const setPortalRole = useWealthStore((s) => s.setPortalRole);
  const accountScope = useWealthStore((s) => s.accountScope);
  const setAccountScope = useWealthStore((s) => s.setAccountScope);
  const initLedgerSession = useWealthStore((s) => s.initLedgerSession);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const switchPersona = useWealthStore((s) => s.switchPersona);
  const rebalancePlan = useWealthStore((s) => s.rebalancePlan);
  const currency = useWealthStore((s) => s.currency);

  const backendHealth = useBackendHealth();

  useEffect(() => {
    void initLedgerSession();
  }, [initLedgerSession]);

  const visibleGroups = getNavGroupsForRole(portalRole);
  const mobileDockIds = MOBILE_DOCK_IDS_BY_ROLE[portalRole];

  const handleNav = (id: NavPageId) => {
    setActivePage(id as PageId);
    setMobileDrawerOpen(false);
  };

  return (
    <div className="min-h-dvh w-full max-w-[100vw] flex bg-[var(--bg-canvas)] text-[var(--text-primary)] overflow-x-clip">
      {/* Desktop Sticky Sidebar */}
      <Sidebar collapsed={sidebarCollapsed} />

      {/* Main Content Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        <TopBar
          onOpenMobileMenu={() => setMobileDrawerOpen(true)}
          backendHealth={backendHealth}
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => {
            setSidebarCollapsed(!sidebarCollapsed);
            try { localStorage.setItem('aurelia-navigation', sidebarCollapsed ? 'expanded' : 'compact'); } catch { /* Session only */ }
          }}
        />

        <main className="workspace flex-1 w-full max-w-[1620px] mx-auto min-w-0" data-workspace={activePage}>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pb-4 text-sm text-[var(--text-secondary)]">
            <a href="/" className="font-semibold text-[var(--analytics-sapphire)]">← 返回教学平台</a>
            <span>{researchHelp[activePage]}</span>
          </div>
          {children}
        </main>

        {/* Fiduciary Compliance Footer */}
        <footer className="workspace-footer hidden lg:block w-full max-w-[1620px] mx-auto pb-6 pt-2">
          <div className="border-t border-[var(--border-subtle)] pt-4 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-tertiary)]">
            <span>
              智能投顾虚拟仿真实验平台 · 投研工具仅用于模拟分析，研究账本与学生成绩分开保存。
            </span>
            <span className="num-tabular flex items-center gap-2">
              <span>Paper Advisory Execution</span>
              <span>·</span>
              <span>Fiduciary Standard</span>
            </span>
          </div>
        </footer>
      </div>

      {/* Mobile Slide-Over Navigation Drawer (< lg) */}
      <AnimatePresence>
        {mobileDrawerOpen && (
          <>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.18 }}
              onClick={() => setMobileDrawerOpen(false)}
              className="fixed inset-0 z-40 bg-black/55 backdrop-blur-xs lg:hidden"
            />
            <motion.div
              initial={{ x: '-100%' }}
              animate={{ x: 0 }}
              exit={{ x: '-100%' }}
              transition={{ duration: 0.25, ease: LUXURY_EASE }}
              aria-label="移动端完整导航抽屉"
              className="fixed inset-y-0 left-0 z-50 w-[300px] max-w-[86vw] bg-[var(--bg-surface-1)] border-r border-[var(--border-gold)] shadow-[var(--shadow-float)] flex flex-col lg:hidden"
            >
              <div className="h-14 px-4 flex items-center justify-between border-b border-[var(--border-subtle)]">
                <BrandEmblem size={32} showWordmark />
                <button
                  type="button"
                  onClick={() => setMobileDrawerOpen(false)}
                  aria-label="关闭导航菜单"
                  className="h-9 w-9 rounded-xl flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
                >
                  <X className="h-4.5 w-4.5" />
                </button>
              </div>

              <div className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
                {/* Mobile Scope Selector (个人账户 / 已授权家庭) */}
                <div className="grid grid-cols-2 gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-1">
                  {(['personal', 'authorized_family'] as const).map((sc) => (
                    <button
                      key={sc}
                      type="button"
                      onClick={() => setAccountScope(sc)}
                      className={cn(
                        'rounded-lg py-1.5 text-[11px] font-medium transition-colors',
                        accountScope === sc
                          ? 'bg-[var(--analytics-sapphire-soft)] text-[var(--analytics-sapphire)] border border-[color:color-mix(in_srgb,var(--analytics-sapphire)_35%,transparent)]'
                          : 'text-[var(--text-tertiary)]'
                      )}
                    >
                      {ACCOUNT_SCOPE_LABELS[sc].labelCn}
                    </button>
                  ))}
                </div>

                {/* Mobile Role Portal Switcher */}
                <div className="grid grid-cols-3 gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-1">
                  {(['client', 'advisor', 'researcher'] as const).map((r) => (
                    <button
                      key={r}
                      type="button"
                      onClick={() => {
                        setPortalRole(r);
                        const allowed = ROLE_VISIBLE_PAGES[r];
                        if (!allowed.includes(activePage)) setActivePage(allowed[0]);
                      }}
                      className={cn(
                        'rounded-lg py-1.5 text-[11px] font-medium transition-colors',
                        portalRole === r
                          ? 'bg-[var(--gold-wash)] text-[var(--gold-primary)] border border-[var(--border-gold)]'
                          : 'text-[var(--text-tertiary)]'
                      )}
                    >
                      {PORTAL_ROLE_LABELS[r].shortCn}
                    </button>
                  ))}
                </div>

                {visibleGroups.map((group) => (
                  <div key={group.id} className="space-y-1">
                    <div className="px-2.5 pb-1 flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-[var(--text-tertiary)] whitespace-nowrap shrink-0">
                        {group.labelCn}
                      </span>
                      <span className="micro-label text-[9px] whitespace-nowrap truncate">
                        {group.labelEn}
                      </span>
                    </div>
                    {group.items.map((item) => {
                      const Icon = item.icon;
                      const isActive = activePage === item.id;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() => handleNav(item.id)}
                          className={cn(
                            'w-full min-h-[44px] flex items-center justify-between gap-2 rounded-xl px-3 py-2 text-left text-sm font-medium transition-colors',
                            isActive
                              ? 'bg-[var(--gold-wash)] border border-[var(--border-gold)] text-[var(--text-primary)]'
                              : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-3)]',
                          )}
                        >
                          <span className="flex items-center gap-2.5 min-w-0">
                            <Icon
                              className={cn(
                                'h-4 w-4 shrink-0',
                                isActive
                                  ? 'text-[var(--gold-primary)]'
                                  : 'text-[var(--text-tertiary)]',
                              )}
                            />
                            <span className="truncate">{item.labelCn}</span>
                          </span>
                          {item.id === 'rebalance' && rebalancePlan.status !== 'healthy' && (
                            <StatusBadge
                              tone={
                                rebalancePlan.status === 'action-required' ? 'crimson' : 'amber'
                              }
                              size="xs"
                              className="num-tabular"
                            >
                              {(rebalancePlan.totalDrift * 100).toFixed(1)}%
                            </StatusBadge>
                          )}
                          {item.badgeTag && (
                            <StatusBadge tone="gold" size="xs">
                              {item.badgeTag}
                            </StatusBadge>
                          )}
                        </button>
                      );
                    })}
                  </div>
                ))}

                {/* Mobile Persona Switcher */}
                <div className="pt-2 border-t border-[var(--border-subtle)] space-y-1.5">
                  <div className="px-2.5 text-[11px] font-semibold text-[var(--text-tertiary)]">
                    切换示范客群
                  </div>
                  {CLIENT_PERSONAS.map((p) => {
                    const selected = p.id === activePersonaId;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => {
                          switchPersona(p.id);
                          setMobileDrawerOpen(false);
                          toast.success(`已切换客群：${p.nameCn}`);
                        }}
                        className={cn(
                          'w-full min-h-[44px] flex items-center justify-between gap-2 rounded-xl px-3 py-2 text-xs text-left',
                          selected
                            ? 'bg-[var(--gold-wash)] border border-[var(--border-gold)] text-[var(--text-primary)]'
                            : 'text-[var(--text-secondary)] hover:bg-[var(--bg-surface-3)]',
                        )}
                      >
                        <span className="truncate">
                          <strong className="font-semibold text-[var(--text-primary)]">
                            {p.nameCn}
                          </strong>{' '}
                          · {p.segmentCn}
                        </span>
                        {selected ? (
                          <Check className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
                        ) : (
                          <span className="num-tabular text-[11px] text-[var(--text-tertiary)] shrink-0">
                            {formatMoneyCompact(p.defaultCapitalCny, currency)}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Engine Status Footer */}
              <div className="p-3 border-t border-[var(--border-subtle)] bg-[var(--bg-inset)]/70 flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-1.5 text-[var(--text-secondary)]">
                  <Cpu className="h-3.5 w-3.5 text-[var(--gold-primary)]" />
                  {backendHealth.label}
                </span>
                <span className="text-[10px] text-[var(--text-tertiary)]">
                  {PERSONA_MAP[activePersonaId].nameCn}
                </span>
              </div>
            </motion.div>
          </>
        )}
      </AnimatePresence>

      {/* Mobile Floating Glass Bottom Dock (< lg, 390px safe) */}
      <nav
        aria-label="移动端底部快捷导航"
        className="mobile-dock lg:hidden fixed bottom-0 inset-x-0 z-30 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-1)]/92 backdrop-blur-xl pb-[env(safe-area-inset-bottom)]"
      >
        <div className="grid grid-cols-5 h-16 px-1">
          {mobileDockIds.map((id) => {
            const item = NAV_ITEM_MAP[id];
            const Icon = item.icon;
            const isActive = activePage === id;
            const hasDriftAlert =
              id === 'rebalance' && rebalancePlan.status !== 'healthy';

            return (
              <button
                key={id}
                type="button"
                onClick={() => handleNav(id)}
                aria-current={isActive ? 'page' : undefined}
                className={cn(
                  'relative flex flex-col items-center justify-center gap-1 min-h-[44px] rounded-xl transition-colors',
                  isActive
                    ? 'text-[var(--gold-primary)]'
                    : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]',
                )}
              >
                <span className="relative">
                  <Icon className="h-5 w-5" strokeWidth={isActive ? 1.9 : 1.55} />
                  {hasDriftAlert && (
                    <span className="absolute -top-0.5 -right-1 h-2 w-2 rounded-full bg-[var(--risk-crimson)]" />
                  )}
                </span>
                <span className="text-[10px] font-medium leading-none truncate max-w-full px-0.5">
                  {item.shortLabelCn}
                </span>
              </button>
            );
          })}
        </div>
      </nav>

      {/* Global Overlays */}
      <CommandPalette />
      {copilotDrawer !== undefined ? copilotDrawer : <CopilotDrawer />}
    </div>
  );
};
