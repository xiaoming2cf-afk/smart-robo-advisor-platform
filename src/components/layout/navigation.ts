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
import { USD_CNY_RATE } from '@/data/assets';

export type NavPageId = PageId;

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
        labelCn: '总览驾驶舱',
        shortLabelCn: '总览',
        labelEn: 'Wealth Cockpit',
        descriptionCn: '净值走势、3D 多资产资本星图与核心风控指标',
        icon: LayoutDashboard,
        group: 'wealth-core',
      },
      {
        id: 'risk-dna',
        labelCn: '风险DNA测评',
        shortLabelCn: '风险DNA',
        labelEn: 'Risk DNA & Goals',
        descriptionCn: '行为金融 KYC 画像、C1–C5 短板护栏与多目标资金桶',
        icon: ShieldCheck,
        group: 'wealth-core',
      },
      {
        id: 'portfolio-lab',
        labelCn: '组合实验室',
        shortLabelCn: '组合',
        labelEn: 'Portfolio Lab',
        descriptionCn: 'Markowitz 有效前沿、Black-Litterman 观点与风险平价',
        icon: Compass,
        group: 'wealth-core',
      },
      {
        id: 'rebalance',
        labelCn: '智能再平衡',
        shortLabelCn: '再平衡',
        labelEn: 'Smart Rebalance & TLH',
        descriptionCn: '漂移雷达监测、现金流无摩擦调仓与税务亏损收割',
        icon: Scale,
        group: 'wealth-core',
      },
      {
        id: 'assets',
        labelCn: '资产与ETF池',
        shortLabelCn: '资产池',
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
        labelCn: '多智能体投研室',
        shortLabelCn: '智能体',
        labelEn: 'Aurelia Agent Council',
        descriptionCn: '5-Agent 投委会辩论、风控官否决权与实时工具推理链',
        icon: Bot,
        group: 'agents-sim',
        badgeTag: '5-Agent',
      },
      {
        id: 'simulation',
        labelCn: '实时闭环仿真与压力测试',
        shortLabelCn: '仿真',
        labelEn: 'SimLab & Monte Carlo',
        descriptionCn: 'Markov+GARCH 闭环仿真、蒙特卡洛置信锥与 6 大危机穿透',
        icon: Activity,
        group: 'agents-sim',
      },
      {
        id: 'copilot',
        labelCn: 'AI投顾专家',
        shortLabelCn: 'AI专家',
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
        shortLabelCn: '量化ML',
        labelEn: 'Quant ML & Backtest',
        descriptionCn: 'HMM 状态、LightGBM 预测、DCC-GARCH、CVXPY 硬约束与样本外回测',
        icon: BrainCircuit,
        group: 'quant-ops',
        badgeTag: 'CVXPY',
      },
      {
        id: 'model-ops',
        labelCn: 'Qwen3.5模型工场',
        shortLabelCn: '模型工场',
        labelEn: 'Qwen3.5 ModelOps Hub',
        descriptionCn: 'Qwen3.5-4B 训练、65K 数据工场、混合 RAG、LangGraph 与 10 项 KPI',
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
