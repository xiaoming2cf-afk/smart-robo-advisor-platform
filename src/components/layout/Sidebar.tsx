import React from 'react';
import { motion } from 'motion/react';
import {
  ChevronRight,
  PanelLeftClose,
  PanelLeftOpen,
} from 'lucide-react';
import { cn, SPRING_TACTILE } from '@/lib/cn';
import { PERSONA_MAP } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import type { PageId } from '@/types/wealth';
import { BrandEmblem, StatusBadge } from '@/components/ui';
import {
  NAV_GROUPS,
  ROLE_VISIBLE_PAGES,
  formatMoneyCompact,
  type NavPageId,
} from './navigation';

export interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({ collapsed, onToggleCollapse }) => {
  const activePage = useWealthStore((s) => s.activePage) as NavPageId;
  const setActivePage = useWealthStore((s) => s.setActivePage);
  const portalRole = useWealthStore((s) => s.portalRole);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const rebalancePlan = useWealthStore((s) => s.rebalancePlan);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const currency = useWealthStore((s) => s.currency);

  const visiblePages = ROLE_VISIBLE_PAGES[portalRole];
  const visibleGroups = NAV_GROUPS.map((g) => ({
    ...g,
    items: g.items.filter((it) => visiblePages.includes(it.id)),
  })).filter((g) => g.items.length > 0);

  const persona = PERSONA_MAP[activePersonaId];
  const driftPct = (rebalancePlan.totalDrift * 100).toFixed(1);
  const driftTone =
    rebalancePlan.status === 'action-required'
      ? 'crimson'
      : rebalancePlan.status === 'mild'
        ? 'amber'
        : 'emerald';

  const handleNavigate = (pageId: NavPageId) => {
    setActivePage(pageId as PageId);
  };

  return (
    <aside
      aria-label="主导航侧边栏"
      className={cn(
        'hidden lg:flex flex-col shrink-0 sticky top-0 h-dvh z-30',
        'bg-[var(--bg-surface-1)]/92 backdrop-blur-xl border-r border-[var(--border-subtle)]',
        'transition-[width] duration-300 ease-[cubic-bezier(0.22,1,0.36,1)]',
        collapsed ? 'w-[76px]' : 'w-[252px]',
      )}
    >
      {/* Top Brand Rail */}
      <div
        className={cn(
          'h-16 flex items-center border-b border-[var(--border-subtle)] px-3.5',
          collapsed ? 'justify-center' : 'justify-between',
        )}
      >
        <button
          type="button"
          onClick={() => handleNavigate('cockpit')}
          className="text-left focus-visible:outline-none rounded-xl"
          title="返回总览驾驶舱"
        >
          <BrandEmblem size={36} showWordmark={!collapsed} collapsed={collapsed} />
        </button>

        {!collapsed && (
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label="收起侧边栏"
            title="收起导航栏"
            className="h-8 w-8 rounded-lg flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-3)] transition-colors"
          >
            <PanelLeftClose className="h-4 w-4" strokeWidth={1.6} />
          </button>
        )}
      </div>

      {/* Expand button when collapsed */}
      {collapsed && (
        <div className="flex justify-center pt-3">
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label="展开侧边栏"
            title="展开导航栏"
            className="h-8 w-8 rounded-lg flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--gold-primary)] hover:bg-[var(--bg-surface-3)] transition-colors"
          >
            <PanelLeftOpen className="h-4 w-4" strokeWidth={1.6} />
          </button>
        </div>
      )}

      {/* Grouped Navigation Sections filtered by Portal Role */}
      <nav className="flex-1 overflow-y-auto px-2.5 py-3 space-y-3.5">
        {visibleGroups.map((group, groupIdx) => (
          <div key={group.id} className="space-y-0.5">
            {!collapsed ? (
              <div className="px-2.5 pb-1 flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold tracking-wide text-[var(--text-tertiary)] whitespace-nowrap shrink-0">
                  {group.labelCn}
                </span>
                <span className="micro-label text-[9px] opacity-70 whitespace-nowrap truncate">
                  {group.labelEn}
                </span>
              </div>
            ) : (
              groupIdx > 0 && (
                <div className="mx-3 my-2 h-px bg-[var(--border-subtle)]" />
              )
            )}

            <ul className="space-y-0.5">
              {group.items.map((item) => {
                const Icon = item.icon;
                const isActive = activePage === item.id;
                const isRebalance = item.id === 'rebalance';

                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      onClick={() => handleNavigate(item.id)}
                      title={collapsed ? `${item.labelCn} · ${item.labelEn}` : undefined}
                      aria-current={isActive ? 'page' : undefined}
                      data-testid={`nav-${item.id}`}
                      className={cn(
                        'group relative w-full flex items-center rounded-xl transition-colors duration-180',
                        collapsed
                          ? 'justify-center h-10 px-0'
                          : 'justify-between gap-2 px-3 py-2 text-left',
                        isActive
                          ? 'text-[var(--text-primary)]'
                          : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-3)]/70',
                      )}
                    >
                      {isActive && (
                        <motion.span
                          layoutId="sidebar-active-bg"
                          transition={SPRING_TACTILE}
                          className="absolute inset-0 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)]"
                        />
                      )}
                      {isActive && (
                        <motion.span
                          layoutId="sidebar-active-bar"
                          transition={SPRING_TACTILE}
                          className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r-full bg-[var(--gold-primary)] shadow-[0_0_12px_var(--gold-glow)]"
                        />
                      )}

                      <span
                        className={cn(
                          'relative z-10 flex items-center min-w-0',
                          collapsed ? 'justify-center' : 'gap-2.5',
                        )}
                      >
                        <Icon
                          className={cn(
                            'h-[18px] w-[18px] shrink-0 transition-colors',
                            isActive
                              ? 'text-[var(--gold-primary)]'
                              : 'text-[var(--text-tertiary)] group-hover:text-[var(--text-primary)]',
                          )}
                          strokeWidth={1.65}
                        />
                        {!collapsed && (
                          <span className="text-[13px] font-medium truncate">
                            {item.labelCn}
                          </span>
                        )}
                      </span>

                      {/* Right Badges */}
                      {!collapsed && isRebalance && (
                        <StatusBadge
                          tone={driftTone}
                          size="xs"
                          dot
                          pulse={rebalancePlan.status === 'action-required'}
                          className="relative z-10 num-tabular"
                        >
                          {rebalancePlan.status === 'healthy' ? '均衡' : `${driftPct}%`}
                        </StatusBadge>
                      )}

                      {!collapsed && item.badgeTag && (
                        <StatusBadge tone="gold" size="xs" className="relative z-10">
                          {item.badgeTag}
                        </StatusBadge>
                      )}

                      {/* Collapsed Drift Dot */}
                      {collapsed && isRebalance && rebalancePlan.status !== 'healthy' && (
                        <span
                          className={cn(
                            'absolute top-2 right-2.5 h-2 w-2 rounded-full z-20',
                            rebalancePlan.status === 'action-required'
                              ? 'bg-[var(--risk-crimson)]'
                              : 'bg-[var(--drift-amber)]',
                          )}
                        />
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      {/* Bottom Client Persona Tier Card */}
      <div className="p-3 border-t border-[var(--border-subtle)]">
        <button
          type="button"
          onClick={() => handleNavigate('risk-dna')}
          title="查看客户风险 DNA 与目标资金桶"
          className={cn(
            'w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/80 hover:border-[var(--border-gold)] transition-all text-left',
            collapsed ? 'p-2 flex justify-center' : 'p-3',
          )}
        >
          {collapsed ? (
            <div className="h-9 w-9 rounded-lg bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center font-editorial text-sm font-semibold text-[var(--gold-bright)]">
              {persona.avatarInitials}
            </div>
          ) : (
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2.5 min-w-0">
                  <div className="h-9 w-9 shrink-0 rounded-lg bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center font-editorial text-sm font-semibold text-[var(--gold-bright)]">
                    {persona.avatarInitials}
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="text-[13px] font-semibold text-[var(--text-primary)] truncate">
                        {persona.nameCn}
                      </span>
                      <StatusBadge tone="gold" size="xs" className="num-tabular">
                        {riskDnaResult.tierCode}
                      </StatusBadge>
                    </div>
                    <p className="text-[11px] text-[var(--text-tertiary)] truncate">
                      {persona.segmentCn}
                    </p>
                  </div>
                </div>
                <ChevronRight className="h-3.5 w-3.5 text-[var(--text-tertiary)] shrink-0" />
              </div>

              <div className="flex items-center justify-between pt-2 border-t border-[var(--border-subtle)] text-[11px]">
                <span className="text-[var(--text-tertiary)]">受托净值</span>
                <span className="num-tabular font-semibold text-[var(--text-primary)]">
                  {formatMoneyCompact(totalCapital, currency)}
                </span>
              </div>
            </div>
          )}
        </button>
      </div>
    </aside>
  );
};
