import React, { useEffect, useState } from 'react';
import { Command } from 'cmdk';
import {
  ArrowRight,
  BrainCircuit,
  Compass,
  Cpu,
  Moon,
  RefreshCw,
  Scale,
  Search,
  ShieldAlert,
  Sparkles,
  Sun,
  UserCheck,
  Coins,
  Receipt,
} from 'lucide-react';
import { toast } from 'sonner';
import { CLIENT_PERSONAS, STRESS_SCENARIOS } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import type { PageId } from '@/types/wealth';
import { NAV_ITEMS, formatMoneyCompact, type NavPageId } from './navigation';

export const CommandPalette: React.FC = () => {
  const commandOpen = useWealthStore((s) => s.commandOpen);
  const setCommandOpen = useWealthStore((s) => s.setCommandOpen);
  const setActivePage = useWealthStore((s) => s.setActivePage);
  const switchPersona = useWealthStore((s) => s.switchPersona);
  const setSelectedStressScenario = useWealthStore((s) => s.setSelectedStressScenario);
  const executeRebalance = useWealthStore((s) => s.executeRebalance);
  const executeTlhHarvest = useWealthStore((s) => s.executeTlhHarvest);
  const setActiveEngine = useWealthStore((s) => s.setActiveEngine);
  const toggleTheme = useWealthStore((s) => s.toggleTheme);
  const theme = useWealthStore((s) => s.theme);
  const toggleCurrency = useWealthStore((s) => s.toggleCurrency);
  const currency = useWealthStore((s) => s.currency);
  const setCopilotOpen = useWealthStore((s) => s.setCopilotOpen);
  const sendCopilotMessage = useWealthStore((s) => s.sendCopilotMessage);

  const [search, setSearch] = useState('');

  // Global Ctrl+K / Cmd+K shortcut
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandOpen(!commandOpen);
      } else if (e.key === 'Escape' && commandOpen) {
        setCommandOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [commandOpen, setCommandOpen]);

  useEffect(() => {
    if (!commandOpen) setSearch('');
  }, [commandOpen]);

  if (!commandOpen) return null;

  const runAndClose = (fn: () => void) => {
    setCommandOpen(false);
    fn();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[10vh] sm:pt-[14vh] px-4 bg-black/60 backdrop-blur-md"
      onClick={() => setCommandOpen(false)}
      data-testid="command-palette"
    >
      <div
        className="w-full max-w-[580px] rounded-2xl border border-[var(--border-gold)] bg-[var(--bg-glass-elevated)] backdrop-blur-2xl shadow-[var(--shadow-float)] overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <Command label="Aurelia Wealth 全局命令面板" className="w-full">
          {/* Input Header */}
          <div className="flex items-center gap-3 px-4 py-3.5 border-b border-[var(--border-subtle)]">
            <Search className="h-4 w-4 text-[var(--gold-primary)] shrink-0" strokeWidth={1.8} />
            <Command.Input
              autoFocus
              value={search}
              onValueChange={setSearch}
              placeholder="跳转页面、切换客群、运行压力测试或直接向 AI CIO 提问..."
              className="w-full bg-transparent text-sm text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:outline-none"
            />
            <kbd className="shrink-0 rounded-md bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-1.5 py-0.5 num-tabular text-[10px] text-[var(--text-tertiary)]">
              ESC
            </kbd>
          </div>

          <Command.List className="max-h-[62vh] overflow-y-auto p-2 space-y-1">
            <Command.Empty className="py-8 text-center text-xs text-[var(--text-tertiary)]">
              未匹配到预设指令，可直接点击下方发送至 AI 投顾专家
            </Command.Empty>

            {/* Free-text AI CIO Query if user typed something */}
            {search.trim().length > 1 && (
              <Command.Group heading="Ask AI CIO · 即时咨询">
                <Command.Item
                  value={`ask-ai ${search}`}
                  onSelect={() =>
                    runAndClose(() => {
                      sendCopilotMessage(search.trim());
                      setCopilotOpen(true);
                    })
                  }
                  className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer text-[var(--text-primary)]"
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <Sparkles className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
                    <span className="truncate">
                      向 AI 投顾专家提问：「{search.trim()}」
                    </span>
                  </span>
                  <ArrowRight className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
                </Command.Item>
              </Command.Group>
            )}

            {/* Group 1: 10 Navigation Pages */}
            <Command.Group heading="页面导航 · 10 Workspaces">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                return (
                  <Command.Item
                    key={item.id}
                    value={`${item.labelCn} ${item.labelEn} ${item.descriptionCn} ${item.id}`}
                    onSelect={() =>
                      runAndClose(() => {
                        setActivePage(item.id as PageId);
                      })
                    }
                    className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer text-[var(--text-secondary)]"
                  >
                    <span className="flex items-center gap-2.5 min-w-0">
                      <Icon className="h-4 w-4 text-[var(--gold-primary)] shrink-0" strokeWidth={1.65} />
                      <span className="font-medium text-[var(--text-primary)] shrink-0">
                        {item.labelCn}
                      </span>
                      <span className="text-[11px] text-[var(--text-tertiary)] truncate">
                        {item.labelEn}
                      </span>
                    </span>
                    <ArrowRight className="h-3.5 w-3.5 text-[var(--text-tertiary)] shrink-0" />
                  </Command.Item>
                );
              })}
            </Command.Group>

            {/* Group 2: 4 Client Personas */}
            <Command.Group heading="示范客群切换 · Personas">
              {CLIENT_PERSONAS.map((p) => (
                <Command.Item
                  key={p.id}
                  value={`客群 persona ${p.nameCn} ${p.segmentCn} ${p.segmentEn}`}
                  onSelect={() =>
                    runAndClose(() => {
                      switchPersona(p.id);
                      toast.success(`已切换示范客群：${p.nameCn}`, {
                        description: `${p.segmentCn} · ${formatMoneyCompact(p.defaultCapitalCny, currency)}`,
                      });
                    })
                  }
                  className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer text-[var(--text-secondary)]"
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <UserCheck className="h-4 w-4 text-[var(--gold-primary)] shrink-0" strokeWidth={1.65} />
                    <span className="font-medium text-[var(--text-primary)]">{p.nameCn}</span>
                    <span className="text-[11px] text-[var(--text-tertiary)] truncate">
                      {p.segmentCn}
                    </span>
                  </span>
                  <span className="num-tabular text-[11px] text-[var(--gold-primary)] shrink-0">
                    {formatMoneyCompact(p.defaultCapitalCny, currency)}
                  </span>
                </Command.Item>
              ))}
            </Command.Group>

            {/* Group 3: 6 Stress Test Scenarios */}
            <Command.Group heading="压力测试情景 · Stress Scenarios">
              {STRESS_SCENARIOS.map((sc) => (
                <Command.Item
                  key={sc.id}
                  value={`压力测试 stress ${sc.nameCn} ${sc.nameEn} ${sc.periodLabel}`}
                  onSelect={() =>
                    runAndClose(() => {
                      setSelectedStressScenario(sc.id);
                      setActivePage('simulation');
                      toast.info(`已定位压力情景：${sc.nameCn}`, {
                        description: sc.periodLabel,
                      });
                    })
                  }
                  className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer text-[var(--text-secondary)]"
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <ShieldAlert className="h-4 w-4 text-[var(--risk-crimson)] shrink-0" strokeWidth={1.65} />
                    <span className="font-medium text-[var(--text-primary)] truncate">
                      {sc.nameCn}
                    </span>
                  </span>
                  <span className="num-tabular text-[10px] text-[var(--text-tertiary)] shrink-0">
                    {sc.periodLabel}
                  </span>
                </Command.Item>
              ))}
            </Command.Group>

            {/* Group 4: Quick Actions */}
            <Command.Group heading="量化快捷指令 · Quick Actions">
              <Command.Item
                value="执行智能再平衡 full rebalance 归零漂移"
                onSelect={() =>
                  runAndClose(() => {
                    const res = executeRebalance('full');
                    if (res.executedOrders > 0) {
                      toast.success(`已完成 ${res.executedOrders} 笔智能再平衡调仓`, {
                        description: `组合总漂移度已收敛至 ${(res.newTotalDrift * 100).toFixed(2)}%，流水已记录至审计账本`,
                      });
                    } else {
                      toast.info('当前组合权重已处于均衡状态，无需调仓');
                    }
                  })
                }
                className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  <Scale className="h-4 w-4 text-[var(--alpha-emerald)]" />
                  <span className="font-medium text-[var(--text-primary)]">
                    一键执行标准完全再平衡 (Full Rebalance)
                  </span>
                </span>
                <span className="text-[10px] text-[var(--alpha-emerald)]">Paper Exec</span>
              </Command.Item>

              <Command.Item
                value="税务亏损收割 tlh tax loss harvesting 节税"
                onSelect={() =>
                  runAndClose(() => {
                    const res = executeTlhHarvest();
                    if (res.harvestedCount > 0) {
                      toast.success(`完成 ${res.harvestedCount} 笔 TLH 税务亏损收割`, {
                        description: `预估锁定节税 ¥${res.taxSavedCny.toLocaleString('en-US')}，已开启 30 天防洗售锁定期`,
                      });
                    } else {
                      toast.info('当前暂无可收割的未锁定期浮亏批次');
                    }
                  })
                }
                className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  <Receipt className="h-4 w-4 text-[var(--gold-primary)]" />
                  <span className="font-medium text-[var(--text-primary)]">
                    一键执行 TLH 税务亏损收割换仓
                  </span>
                </span>
                <span className="text-[10px] text-[var(--gold-primary)]">Tax Alpha</span>
              </Command.Item>

              <Command.Item
                value="切换 black litterman 宏观观点引擎"
                onSelect={() =>
                  runAndClose(() => {
                    setActiveEngine('black-litterman');
                    setActivePage('portfolio-lab');
                    toast.info('已切换至 Black-Litterman 宏观观点引擎');
                  })
                }
                className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  <Compass className="h-4 w-4 text-[var(--analytics-sapphire)]" />
                  <span className="font-medium text-[var(--text-primary)]">
                    切换至 Black-Litterman 宏观观点配置引擎
                  </span>
                </span>
              </Command.Item>

              <Command.Item
                value="切换 risk parity 全天候风险平价引擎"
                onSelect={() =>
                  runAndClose(() => {
                    setActiveEngine('risk-parity');
                    setActivePage('portfolio-lab');
                    toast.info('已切换至全天候风险平价 (ERC) 引擎');
                  })
                }
                className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  <RefreshCw className="h-4 w-4 text-[var(--analytics-sapphire)]" />
                  <span className="font-medium text-[var(--text-primary)]">
                    切换至全天候风险平价 (Risk Parity) 引擎
                  </span>
                </span>
              </Command.Item>

              <Command.Item
                value="切换主题 dark light 黑曜石暗色 雪花石膏亮色 theme"
                onSelect={() =>
                  runAndClose(() => {
                    const nextLabel =
                      theme === 'dark' ? '雪花石膏画报白 (Light)' : '黑曜石私人金库 (Dark)';
                    toggleTheme();
                    toast.message(`已切换视觉主题：${nextLabel}`);
                  })
                }
                className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  {theme === 'dark' ? (
                    <Sun className="h-4 w-4 text-[var(--gold-primary)]" />
                  ) : (
                    <Moon className="h-4 w-4 text-[var(--gold-primary)]" />
                  )}
                  <span className="font-medium text-[var(--text-primary)]">
                    切换暗色 / 亮色奢华双主题
                  </span>
                </span>
                <span className="text-[10px] text-[var(--text-tertiary)]">
                  当前：{theme === 'dark' ? 'Dark' : 'Light'}
                </span>
              </Command.Item>

              <Command.Item
                value="切换计价币种 cny usd 人民币 美元 currency"
                onSelect={() =>
                  runAndClose(() => {
                    toggleCurrency();
                    toast.message(
                      `已切换显示币种为 ${currency === 'CNY' ? 'USD ($)' : 'CNY (¥)'}`,
                    );
                  })
                }
                className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  <Coins className="h-4 w-4 text-[var(--gold-primary)]" />
                  <span className="font-medium text-[var(--text-primary)]">
                    切换显示币种 (CNY ¥ / USD $)
                  </span>
                </span>
                <span className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                  当前：{currency}
                </span>
              </Command.Item>

              <Command.Item
                value="打开 量化预测与回测 cvxpy lightgbm hmm dcc garch hrp walkforward quant-ml"
                onSelect={() =>
                  runAndClose(() => {
                    setActivePage('quant-ml');
                    toast.info('已进入量化预测与回测工作台 (CVXPY + LightGBM + HMM)');
                  })
                }
                className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  <BrainCircuit className="h-4 w-4 text-[var(--gold-primary)]" />
                  <span className="font-medium text-[var(--text-primary)]">
                    运行 CVXPY 硬约束优化与 156 周样本外回测
                  </span>
                </span>
                <span className="num-tabular text-[10px] text-[var(--gold-primary)]">CVXPY</span>
              </Command.Item>

              <Command.Item
                value="打开 qwen3.5 模型工场 modelops rag faiss bm25 langgraph sqlite 10 kpi model-ops"
                onSelect={() =>
                  runAndClose(() => {
                    setActivePage('model-ops');
                    toast.info('已进入 Qwen3.5-4B 模型工场与混合 RAG 评测中心');
                  })
                }
                className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  <Cpu className="h-4 w-4 text-[var(--gold-primary)]" />
                  <span className="font-medium text-[var(--text-primary)]">
                    打开 Qwen3.5-4B 模型工场、混合 RAG 与 10 项 KPI 验收台
                  </span>
                </span>
                <span className="num-tabular text-[10px] text-[var(--gold-primary)]">4B</span>
              </Command.Item>

              <Command.Item
                value="打开 AI 投顾专家 抽屉 copilot drawer"
                onSelect={() =>
                  runAndClose(() => {
                    setCopilotOpen(true);
                  })
                }
                className="flex items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-xs cursor-pointer"
              >
                <span className="flex items-center gap-2.5">
                  <Sparkles className="h-4 w-4 text-[var(--gold-primary)]" />
                  <span className="font-medium text-[var(--text-primary)]">
                    呼出 AI 投顾专家悬浮抽屉 (Virtual CIO)
                  </span>
                </span>
              </Command.Item>
            </Command.Group>
          </Command.List>

          {/* Footer hint */}
          <div className="flex items-center justify-between px-4 py-2 border-t border-[var(--border-subtle)] bg-[var(--bg-inset)]/70 text-[10px] text-[var(--text-tertiary)]">
            <span>↑↓ 导航 · Enter 执行 · Esc 关闭</span>
            <span className="font-editorial text-[11px] text-[var(--gold-primary)]">
              Aurelia Command
            </span>
          </div>
        </Command>
      </div>
    </div>
  );
};
