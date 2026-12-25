import { useEffect } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { ChevronDown, Menu, Moon, Search, Sparkles, Sun } from 'lucide-react';
import { toast } from 'sonner';
import { useWealthStore } from '@/store/useWealthStore';
import type { AccountScope, PortalRole } from '@/services/ledgerApi';
import { BrandEmblem } from '@/components/ui';
import { Button } from '@/components/ui/button';
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuLabel,
  DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { NAV_ITEM_MAP, ACCOUNT_SCOPE_LABELS, PORTAL_ROLE_LABELS, ROLE_VISIBLE_PAGES, formatMoneyCompact } from './navigation';
import type { BackendHealthState } from './useBackendHealth';

export interface TopBarProps {
  onOpenMobileMenu: () => void;
  backendHealth: BackendHealthState;
  collapsed: boolean;
  onToggleCollapse: () => void;
}

export function TopBar({ onOpenMobileMenu, onToggleCollapse, collapsed, backendHealth }: TopBarProps) {
  const theme = useWealthStore(s => s.theme);
  const toggleTheme = useWealthStore(s => s.toggleTheme);
  const currency = useWealthStore(s => s.currency);
  const toggleCurrency = useWealthStore(s => s.toggleCurrency);
  const capital = useWealthStore(s => s.totalCapital);
  const page = useWealthStore(s => s.activePage);
  const navigate = useWealthStore(s => s.setActivePage);
  const setCommandOpen = useWealthStore(s => s.setCommandOpen);
  const copilotOpen = useWealthStore(s => s.copilotOpen);
  const toggleCopilot = useWealthStore(s => s.toggleCopilot);
  const role = useWealthStore(s => s.portalRole);
  const changeRole = useWealthStore(s => s.setPortalRole);
  const scope = useWealthStore(s => s.accountScope);
  const changeScope = useWealthStore(s => s.setAccountScope);
  const clockAt = useWealthStore(s => s.clockAt);
  const source = useWealthStore(s => s.computeSource);
  const lastRunId = useWealthStore(s => s.lastRunId);
  const activeAccountId = useWealthStore(s => s.activeAccountId);
  const live = backendHealth.status === 'live';
  const sourceTitle = live ? source === 'local_preview' ? '本地试算预览' : '后端已连接' : '账本离线';
  const dark = theme === 'dark';

  useEffect(() => {
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', dark ? '#0e1018' : '#ffffff');
  }, [dark]);

  function selectRole(value: string) {
    const next = value as PortalRole;
    if (next === role) return;
    changeRole(next);
    if (!ROLE_VISIBLE_PAGES[next].includes(page)) navigate('cockpit');
  }

  return (
    <header className="aurelia-toolbar">
      <div className="toolbar-layout">
        <div className="toolbar-start">
          <Button size="icon" variant="ghost" aria-label="打开导航菜单" className="lg:hidden" onClick={onOpenMobileMenu}><Menu /></Button>
          <Button size="icon" variant="ghost" className="hidden lg:inline-flex" onClick={onToggleCollapse}
            aria-label={collapsed ? '展开侧边栏' : '收起侧边栏'} aria-expanded={!collapsed}><Menu /></Button>
          <button className="lg:hidden" aria-label="曜金智投首页" onClick={() => navigate('cockpit')}><BrandEmblem size={30} /></button>
          <div className="toolbar-crumb hidden lg:flex">
            {collapsed && <><button onClick={() => navigate('cockpit')}>曜金智投</button><span>/</span></>}
            {NAV_ITEM_MAP[page].shortLabelCn}
          </div>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="ghost" aria-label="账户范围切换" data-testid="scope-selector" className="hidden sm:inline-flex">
                {ACCOUNT_SCOPE_LABELS[scope].labelCn}<ChevronDown data-icon="inline-end" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="start">
              <DropdownMenuGroup>
                <DropdownMenuLabel>账户范围</DropdownMenuLabel>
                <DropdownMenuRadioGroup value={scope} onValueChange={(value) => changeScope(value as AccountScope)}>
                  {Object.entries(ACCOUNT_SCOPE_LABELS).map(([key, value]) => (
                    <DropdownMenuRadioItem key={key} value={key}>{value.labelCn}</DropdownMenuRadioItem>
                  ))}
                </DropdownMenuRadioGroup>
              </DropdownMenuGroup>
            </DropdownMenuContent>
          </DropdownMenu>
          <span className="toolbar-divider hidden sm:block" />
          <button type="button" data-testid="engine-status-pill" className="source-status" data-online={live}
            title={`${sourceTitle} · 账本时点 ${clockAt.slice(0, 10)} · 点击刷新`}
            onClick={() => {
              backendHealth.refresh();
              toast.info(sourceTitle, { description: [backendHealth.detail, activeAccountId, lastRunId].filter(Boolean).join(' · ') });
            }}>
            <i /><span data-testid="simulated-clock-pill">模拟交易</span>{!live && <span className="hidden sm:inline">· 离线</span>}
          </button>
          {page !== 'cockpit' && (
            <button className="toolbar-capital hidden 2xl:block" onClick={toggleCurrency} title="切换显示币种">
              {formatMoneyCompact(capital, currency)}
            </button>
          )}
        </div>
        <div className="toolbar-end">
          <button type="button" className="toolbar-search" aria-label="搜索功能或标的 (Ctrl+K)"
            data-testid="command-palette-trigger" onClick={() => setCommandOpen(true)}>
            <Search /><kbd>Ctrl K</kbd>
          </button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="ghost" className="hidden md:inline-flex" aria-label="切换视图角色" data-testid="role-portal-switcher">
                {PORTAL_ROLE_LABELS[role].shortCn}<ChevronDown data-icon="inline-end" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuGroup>
                <DropdownMenuLabel>视图角色</DropdownMenuLabel>
                <DropdownMenuRadioGroup value={role} onValueChange={selectRole}>
                  {Object.entries(PORTAL_ROLE_LABELS).map(([key, value]) => (
                    <DropdownMenuRadioItem key={key} value={key}>{value.labelCn}</DropdownMenuRadioItem>
                  ))}
                </DropdownMenuRadioGroup>
              </DropdownMenuGroup>
            </DropdownMenuContent>
          </DropdownMenu>
          <Button size="icon" variant="ghost" aria-label={dark ? '切换至浅色主题' : '切换至深色主题'}
            data-testid="theme-toggle" onClick={toggleTheme}>
            <AnimatePresence initial={false} mode="wait">
              <motion.span key={theme} initial={{rotate:-36, opacity:0}} animate={{rotate:0,opacity:1}}
                exit={{rotate:32,opacity:0}} transition={{duration:0.14}}>{dark ? <Sun /> : <Moon />}</motion.span>
            </AnimatePresence>
          </Button>
          <Button data-testid="copilot-drawer-trigger" aria-label="咨询投顾" aria-expanded={copilotOpen}
            onClick={toggleCopilot} className="advice-trigger">
            <Sparkles data-icon="inline-start" /><span className="hidden min-[430px]:inline">咨询投顾</span>
          </Button>
        </div>
      </div>
    </header>
  );
}
