import { ChevronDown, ShieldCheck } from 'lucide-react';
import { motion } from 'motion/react';
import { cn, SPRING_TACTILE } from '@/lib/cn';
import { CLIENT_PERSONAS, PERSONA_MAP } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import { BrandEmblem } from '@/components/ui';
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuItem,
  DropdownMenuLabel, DropdownMenuRadioGroup, DropdownMenuRadioItem,
  DropdownMenuSeparator, DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { getNavGroupsForRole, formatMoneyCompact } from './navigation';
import type { PersonaId, PageId } from '@/types/wealth';

const shortTitles: Partial<Record<PageId, string>> = {
  'risk-dna': '风险与目标',
  'portfolio-lab': '投资组合',
  simulation: '市场模拟',
  'quant-ml': '量化回测',
};
const sectionNames: Record<string, string> = { 'agents-sim': '智能投顾', 'quant-ops': '量化研究' };

export interface SidebarProps { collapsed: boolean }

export function Sidebar({ collapsed }: SidebarProps) {
  const activePage = useWealthStore((s) => s.activePage);
  const navigate = useWealthStore((s) => s.setActivePage);
  const role = useWealthStore((s) => s.portalRole);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const switchPersona = useWealthStore((s) => s.switchPersona);
  const tier = useWealthStore((s) => s.riskDnaResult.tierCode);
  const currency = useWealthStore((s) => s.currency);
  const persona = PERSONA_MAP[activePersonaId];
  return (
    <aside aria-label="主导航侧边栏" className={cn('wealth-rail hidden lg:flex', collapsed && 'is-narrow')}>
      <button type="button" onClick={() => navigate('cockpit')} aria-label="曜金智投首页" className="rail-brand">
        <BrandEmblem size={collapsed ? 36 : 45} showWordmark={!collapsed} />
      </button>
      <nav aria-label="工作区" className="rail-nav">
        {getNavGroupsForRole(role).map((group) => (
          <section key={group.id}>
            <h2 className={cn(collapsed && 'sr-only')}>{sectionNames[group.id] ?? group.labelCn}</h2>
            <ul>
              {group.items.map(({ id, labelCn, icon: Icon }) => (
                <li key={id}>
                  <button type="button" title={labelCn} aria-label={labelCn} data-testid={`nav-${id}`}
                    aria-current={id === activePage ? 'page' : undefined} onClick={() => navigate(id)}>
                    {id === activePage && <motion.span layoutId="active-nav" className="nav-selection" transition={SPRING_TACTILE} />}
                    <Icon strokeWidth={id === activePage ? 2 : 1.65} />
                    {!collapsed && <span className="relative truncate">{role === 'client' ? labelCn : shortTitles[id] ?? labelCn}</span>}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </nav>
      <div className="rail-profile">
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button type="button" aria-label="切换示范客群画像" title="切换示范客群画像" data-testid="persona-switcher">
              <span className="profile-initial">{persona.avatarInitials}</span>
              {!collapsed && <>
                <span className="flex flex-1 flex-col gap-0.5 text-left">
                  <strong>{persona.nameCn}</strong><span>风险等级 {tier}</span>
                </span>
                <ChevronDown />
              </>}
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent side="top" align="start" sideOffset={10} className="w-64">
            <DropdownMenuGroup>
              <DropdownMenuLabel>切换示范客群</DropdownMenuLabel>
              <DropdownMenuRadioGroup value={activePersonaId} onValueChange={id => switchPersona(id as PersonaId)}>
                {CLIENT_PERSONAS.map(p => (
                  <DropdownMenuRadioItem key={p.id} value={p.id} data-testid={`persona-option-${p.id}`}>
                    <span className="flex flex-col gap-1">
                      <strong>{p.nameCn}</strong>
                      <span className="text-xs text-muted-foreground">{p.segmentCn} · {formatMoneyCompact(p.defaultCapitalCny, currency)}</span>
                    </span>
                  </DropdownMenuRadioItem>
                ))}
              </DropdownMenuRadioGroup>
            </DropdownMenuGroup>
            <DropdownMenuSeparator />
            <DropdownMenuGroup>
              <DropdownMenuItem onSelect={() => navigate('risk-dna')}><ShieldCheck /> 查看风险与目标</DropdownMenuItem>
            </DropdownMenuGroup>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </aside>
  );
}
