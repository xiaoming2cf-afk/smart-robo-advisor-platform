import type { LucideIcon } from 'lucide-react';
import {
  Activity,
  Bot,
  BrainCircuit,
  Compass,
  Cpu,
  Layers,
  LayoutDashboard,
  Scale,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type { CurrencyCode, PageId } from '@/types/wealth';
import type { AccountScope, PortalRole } from '@/services/ledgerApi';
import { USD_CNY_RATE } from '@/data/assets';

export type NavPageId = PageId;

export const PORTAL_ROLE_LABELS: Record<PortalRole, { labelCn: string; shortCn: string }> = {
  client: { labelCn: '客户入口', shortCn: '客户' },
  advisor: { labelCn: '顾问工作台', shortCn: '顾问' },
  researcher: { labelCn: '研究与全览', shortCn: '研究者' },
};

export const ACCOUNT_SCOPE_LABELS: Record<AccountScope, { labelCn: string; shortCn: string }> = {
  personal: { labelCn: '个人账户', shortCn: '个人' },
  authorized_family: { labelCn: '已授权家庭', shortCn: '家庭' },
};

export const ROLE_VISIBLE_PAGES: Record<PortalRole, readonly NavPageId[]> = {
  client: ['cockpit', 'assets', 'rebalance', 'portfolio-lab', 'risk-dna', 'copilot'],
  advisor: ['cockpit', 'portfolio-lab', 'rebalance', 'assets', 'agent-council', 'copilot'],
  researcher: [
    'cockpit',
    'risk-dna',
    'portfolio-lab',
    'rebalance',
    'assets',
    'agent-council',
    'simulation',
    'copilot',
    'quant-ml',
    'model-ops',
  ],
};

export const MOBILE_DOCK_IDS_BY_ROLE: Record<PortalRole, readonly NavPageId[]> = {
  client: ['cockpit', 'assets', 'portfolio-lab', 'risk-dna', 'copilot'],
  advisor: ['cockpit', 'rebalance', 'assets', 'agent-council', 'copilot'],
  researcher: ['cockpit', 'portfolio-lab', 'agent-council', 'simulation', 'rebalance'],
};

export interface NavItemConfig {
  id: NavPageId;
  labelCn: string;
  shortLabelCn: string;
  labelEn: string;
  descriptionCn: string;
  icon: LucideIcon;
  group: 'wealth-core' | 'agents-sim' | 'quant-ops';
  badgeTag?: string;
}

export interface NavGroupConfig {
  id: 'wealth-core' | 'agents-sim' | 'quant-ops';
  labelCn: string;
  labelEn: string;
  items: NavItemConfig[];
}

export const NAV_GROUPS: readonly NavGroupConfig[] = [
  {
    id: 'wealth-core',
    labelCn: '财富管理',
    labelEn: 'Wealth Core',
    items: [
      {
        id: 'cockpit',
        labelCn: '资产总览',
        shortLabelCn: '资产总览',
        labelEn: 'Wealth Cockpit',
        descriptionCn: '净值走势、3D 多资产资本星图与核心风控指标',
        icon: LayoutDashboard,
        group: 'wealth-core',
      },
      {
        id: 'risk-dna',
        labelCn: '风险承受能力与投资目标',
        shortLabelCn: '风险目标',
        labelEn: 'Risk DNA & Goals',
        descriptionCn: '行为金融 KYC 画像、C1–C5 短板护栏与多目标资金桶',
        icon: ShieldCheck,
        group: 'wealth-core',
      },
      {
        id: 'portfolio-lab',
        labelCn: '投资组合分析',
        shortLabelCn: '组合分析',
        labelEn: 'Portfolio Lab',
        descriptionCn: 'Markowitz 有效前沿、Black-Litterman 观点与风险平价',
        icon: Compass,
        group: 'wealth-core',
      },
      {
        id: 'rebalance',
        labelCn: '组合调整',
        shortLabelCn: '组合调整',
        labelEn: 'Smart Rebalance & TLH',
        descriptionCn: '漂移雷达监测、现金流无摩擦调仓与税务亏损收割',
        icon: Scale,
        group: 'wealth-core',
      },
      {
        id: 'assets',
        labelCn: '资产与基金',
        shortLabelCn: '资产基金',
        labelEn: 'Asset Universe & Ledger',
        descriptionCn: '10 大全球核心 ETF 穿透、费率归因与审计流水账本',
        icon: Layers,
        group: 'wealth-core',
      },
    ],
  },
  {
    id: 'agents-sim',
    labelCn: '智能体与仿真',
    labelEn: 'AI & SIM',
    items: [
      {
        id: 'agent-council',
        labelCn: '投研讨论',
        shortLabelCn: '投研讨论',
        labelEn: 'Aurelia Agent Council',
        descriptionCn: '5-Agent 投委会辩论、风控官否决权与实时工具推理链',
        icon: Bot,
        group: 'agents-sim',
        badgeTag: '5-Agent',
      },
      {
        id: 'simulation',
        labelCn: '市场模拟与压力测试',
        shortLabelCn: '市场模拟',
        labelEn: 'SimLab & Monte Carlo',
        descriptionCn: 'Markov+GARCH 闭环仿真、蒙特卡洛置信锥与 6 大危机穿透',
        icon: Activity,
        group: 'agents-sim',
      },
      {
        id: 'copilot',
        labelCn: '投顾对话',
        shortLabelCn: '投顾对话',
        labelEn: 'AI Wealth Copilot',
        descriptionCn: '绑定实时持仓的可解释虚拟 CIO 与一键执行建议卡',
        icon: Sparkles,
        group: 'agents-sim',
      },
    ],
  },
  {
    id: 'quant-ops',
    labelCn: '量化与模型',
    labelEn: 'QUANT & OPS',
    items: [
      {
        id: 'quant-ml',
        labelCn: '量化预测与回测',
        shortLabelCn: '量化回测',
        labelEn: 'Quant ML & Backtest',
        descriptionCn: 'HMM 状态、LightGBM 预测、DCC-GARCH、CVXPY 硬约束与样本外回测',
        icon: BrainCircuit,
        group: 'quant-ops',
        badgeTag: 'CVXPY',
      },
      {
        id: 'model-ops',
        labelCn: '模型与数据',
        shortLabelCn: '模型数据',
        labelEn: 'Qwen3.5 ModelOps Hub',
        descriptionCn: '模型训练与样本、知识检索与财报解析、投顾流程与记忆、评测与数据来源',
        icon: Cpu,
        group: 'quant-ops',
        badgeTag: '4B',
      },
    ],
  },
] as const;

export const NAV_ITEMS: readonly NavItemConfig[] = NAV_GROUPS.flatMap((g) => g.items);

export const NAV_ITEM_MAP: Record<NavPageId, NavItemConfig> = NAV_ITEMS.reduce(
  (acc, item) => {
    acc[item.id] = item;
    return acc;
  },
  {} as Record<NavPageId, NavItemConfig>,
);

export const MOBILE_DOCK_IDS: readonly NavPageId[] = [
  'cockpit',
  'portfolio-lab',
  'agent-council',
  'simulation',
  'rebalance',
] as const;

export interface RoleNavGroup {
  id: string;
  labelCn: string;
  labelEn: string;
  items: NavItemConfig[];
}

export function getNavGroupsForRole(role: PortalRole): RoleNavGroup[] {
  if (role === 'client') {
    const pick = (id: NavPageId, overrideLabel?: string, overrideShort?: string): NavItemConfig => {
      const base = NAV_ITEM_MAP[id];
      return {
        ...base,
        labelCn: overrideLabel ?? base.labelCn,
        shortLabelCn: overrideShort ?? base.shortLabelCn,
      };
    };
    return [
      {
        id: 'client-today',
        labelCn: '今天',
        labelEn: 'TODAY',
        items: [pick('cockpit', '今天 · 资产总览', '今天')],
      },
      {
        id: 'client-cashflow',
        labelCn: '收支',
        labelEn: 'CASHFLOW',
        items: [
          pick('assets', '收支 · 账户与流水', '收支'),
          pick('rebalance', '收支 · 调仓与提款', '调整'),
        ],
      },
      {
        id: 'client-invest',
        labelCn: '投资',
        labelEn: 'INVEST',
        items: [pick('portfolio-lab', '投资 · 组合分析', '投资')],
      },
      {
        id: 'client-goals',
        labelCn: '目标',
        labelEn: 'GOALS',
        items: [pick('risk-dna', '目标 · 风险与规划', '目标')],
      },
      {
        id: 'client-service',
        labelCn: '服务',
        labelEn: 'SERVICE',
        items: [pick('copilot', '服务 · 投顾对话', '服务')],
      },
    ];
  }

  const allowed = ROLE_VISIBLE_PAGES[role];
  return NAV_GROUPS.map((g) => ({
    id: g.id,
    labelCn: g.labelCn,
    labelEn: g.labelEn,
    items: g.items.filter((it) => allowed.includes(it.id)),
  })).filter((g) => g.items.length > 0);
}

export function convertCurrency(amountCny: number, currency: CurrencyCode): number {
  return currency === 'USD' ? amountCny / USD_CNY_RATE : amountCny;
}

export function currencySymbol(currency: CurrencyCode): string {
  return currency === 'USD' ? '$' : '¥';
}

export function formatMoneyCompact(amountCny: number, currency: CurrencyCode): string {
  const val = convertCurrency(amountCny, currency);
  const sym = currencySymbol(currency);
  const abs = Math.abs(val);
  const sign = val < 0 ? '-' : '';
  if (currency === 'CNY' && abs >= 10000) {
    return `${sign}${sym}${(abs / 10000).toFixed(2)}万`;
  }
  if (currency === 'USD' && abs >= 1_000_000) {
    return `${sign}${sym}${(abs / 1_000_000).toFixed(2)}M`;
  }
  if (currency === 'USD' && abs >= 10_000) {
    return `${sign}${sym}${(abs / 1_000).toFixed(1)}K`;
  }
  return `${sign}${sym}${Math.round(abs).toLocaleString('en-US')}`;
}
