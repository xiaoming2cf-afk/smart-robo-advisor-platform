import React, { useEffect, useMemo, useRef, useState } from 'react';
import { motion } from 'motion/react';
import {
  Activity,
  ArrowRight,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  Cpu,
  Layers,
  RotateCcw,
  Scale,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  User,
  Zap,
} from 'lucide-react';
import { toast } from 'sonner';
import { cn, LUXURY_EASE } from '@/lib/cn';
import { ASSET_MAP, PERSONA_MAP } from '@/data/assets';
import { computeRiskContributions } from '@/quant';
import { useWealthStore } from '@/store/useWealthStore';
import { FundingPreviewButton } from '@/components/copilot/FundingPreviewButton';
import { openCandidateReview } from '@/components/copilot/reviewCandidate';
import type {
  CopilotActionCard,
  CopilotActionType,
  CopilotExecutionMode,
  CopilotMessage,
  StrategyEngine,
} from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  SectionHeader,
  StatusBadge,
  type StatusTone,
} from '@/components/ui';
import { formatCurrency } from '@/components/viz';
import { convertCurrency } from '@/components/layout/navigation';

interface QuickPromptChip {
  id: string;
  tag: string;
  label: string;
  prompt: string;
}

const TAILORED_QUICK_PROMPTS: readonly QuickPromptChip[] = [
  {
    id: 'chip-risk-drift',
    tag: '风控体检',
    label: '诊断当前持仓风险与漂移',
    prompt: '请全面诊断我当前持仓的风险敞口、边际风险贡献与权重漂移状态。',
  },
  {
    id: 'chip-fed-hike',
    tag: '加息压力',
    label: '如果美联储再次加息会回撤多少？',
    prompt: '如果美联储再次激进加息引发股债双杀或滞胀重演，我当前组合会回撤多少？',
  },
  {
    id: 'chip-tlh',
    tag: '节税 Alpha',
    label: '如何利用 TLH 合法节税？',
    prompt: '请扫描我账户当前浮亏批次，说明如何利用 TLH 合法节税并规避 30 天洗售规则？',
  },
  {
    id: 'chip-rp',
    tag: '全天候对比',
    label: '对比我的组合与风险平价策略',
    prompt: '对比我当前组合与全天候风险平价（Risk Parity）策略的风险贡献与波动率差异。',
  },
  {
    id: 'chip-briefing',
    tag: '私行简报',
    label: '生成本月私人银行投顾简报',
    prompt: '请基于我当前账户实时量化指标，生成本月私人银行 CIO 投顾综合诊断简报。',
  },
  {
    id: 'chip-bl',
    tag: '宏观观点',
    label: '评估 Black-Litterman 观点倾斜',
    prompt: '请对比 Markowitz MVO 与当前 Black-Litterman 宏观观点叠加在我组合上的收益与权重差异。',
  },
  {
    id: 'chip-mc85',
    tag: '目标达成',
    label: '如何将目标达成率提升至 85%？',
    prompt: '根据蒙特卡洛推演，我目前的财务目标达成概率是多少？如何提升到 85% 以上？',
  },
  {
    id: 'chip-fee',
    tag: '费率审计',
    label: '测算 10 年 ETF 复利节费红利',
    prompt: '测算我这套全球 ETF 组合的加权费率 TER，对比传统 1.50% 主动基金 10 年能省多少钱？',
  },
];

const EXECUTION_MODE_META: Record<
  CopilotExecutionMode,
  { labelCn: string; tone: StatusTone }
> = {
  local_model: { labelCn: '本地模型 Qwen3.5-4B', tone: 'emerald' },
  validator_intercepted: { labelCn: '本地校验修正', tone: 'amber' },
  model_unavailable: { labelCn: '本地模型暂不可用', tone: 'crimson' },
};

const ENGINE_LABEL_MAP: Record<StrategyEngine, string> = {
  mvo: 'Markowitz MVO',
  'black-litterman': 'Black-Litterman 观点',
  'risk-parity': 'Risk Parity 全天候',
};

function formatMessageTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

function getActionIcon(type: CopilotActionType) {
  switch (type) {
    case 'APPLY_REBALANCE':
      return Scale;
    case 'APPLY_BL_OPTIMAL':
      return Compass;
    case 'APPLY_RISK_PARITY':
      return ShieldCheck;
    case 'HARVEST_TAX_LOSS':
      return Sparkles;
    case 'NAVIGATE_SIMULATION':
      return Activity;
    case 'SWITCH_DEFENSIVE':
      return ShieldAlert;
    case 'BOOST_MONTHLY_SIP':
      return TrendingUp;
    default:
      return Zap;
  }
}

/**
 * Clean, zero-dependency inline Markdown renderer supporting **bold** and `inline code`.
 */
function renderInlineMarkdown(text: string): React.ReactNode[] {
  const tokens = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return tokens.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong
          key={idx}
          className="font-semibold text-[var(--text-primary)]"
        >
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code
          key={idx}
          className="num-tabular mx-0.5 rounded-md bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-1.5 py-0.5 text-[11.5px] font-medium text-[var(--gold-primary)]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

/**
 * Structured Private-Bank Memo Renderer for Copilot Markdown narrative blocks.
 */
const StructuredNarrative: React.FC<{ content: string }> = ({ content }) => {
  const lines = content.split('\n');
  const blocks: React.ReactNode[] = [];
  let listItems: { kind: 'ul' | 'ol'; text: string; num?: string }[] = [];

  const flushList = (keySeed: number) => {
    if (listItems.length === 0) return;
    const isOrdered = listItems[0].kind === 'ol';
    blocks.push(
      <ul key={`list-${keySeed}`} className="space-y-2 my-2">
        {listItems.map((item, i) => (
          <li
            key={i}
            className="flex items-start gap-2.5 text-[13px] leading-[1.68] text-[var(--text-secondary)]"
          >
            {isOrdered ? (
              <span className="num-tabular mt-0.5 h-5 w-5 shrink-0 rounded-full bg-[var(--gold-wash)] border border-[var(--border-gold)] text-[10px] font-semibold text-[var(--gold-primary)] flex items-center justify-center">
                {item.num ?? i + 1}
              </span>
            ) : (
              <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--gold-primary)]" />
            )}
            <span className="min-w-0 flex-1">{renderInlineMarkdown(item.text)}</span>
          </li>
        ))}
      </ul>,
    );
    listItems = [];
  };

  lines.forEach((rawLine, idx) => {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushList(idx);
      return;
    }

    const bulletMatch = trimmed.match(/^[-•]\s+(.*)$/);
    if (bulletMatch) {
      if (listItems.length > 0 && listItems[0].kind !== 'ul') flushList(idx);
      listItems.push({ kind: 'ul', text: bulletMatch[1] });
      return;
    }

    const orderedMatch = trimmed.match(/^(\d+)\.\s+(.*)$/);
    if (orderedMatch) {
      if (listItems.length > 0 && listItems[0].kind !== 'ol') flushList(idx);
      listItems.push({ kind: 'ol', num: orderedMatch[1], text: orderedMatch[2] });
      return;
    }

    flushList(idx);
    blocks.push(
      <p
        key={`p-${idx}`}
        className="text-[13.5px] leading-[1.7] text-[var(--text-secondary)]"
      >
        {renderInlineMarkdown(trimmed)}
      </p>,
    );
  });

  flushList(lines.length + 1);

  return <div className="space-y-2">{blocks}</div>;
};

interface MessageCardProps {
  message: CopilotMessage;
  onExecuteAction: (action: CopilotActionCard) => void;
  onOpenAgentCouncil: () => void;
}

const AssistantAdvisoryCard: React.FC<MessageCardProps> = ({
  message,
  onExecuteAction,
  onOpenAgentCouncil,
}) => {
  const [showMethod, setShowMethod] = useState(false);

  const metricToneBg: Record<StatusTone, string> = {
    gold: 'bg-[var(--gold-wash)] border-[var(--border-gold)] text-[var(--gold-primary)]',
    emerald:
      'bg-[var(--alpha-emerald-soft)] border-[color:color-mix(in_srgb,var(--alpha-emerald)_28%,transparent)] text-[var(--alpha-emerald)]',
    crimson:
      'bg-[var(--risk-crimson-soft)] border-[color:color-mix(in_srgb,var(--risk-crimson)_28%,transparent)] text-[var(--risk-crimson)]',
    sapphire:
      'bg-[var(--analytics-sapphire-soft)] border-[color:color-mix(in_srgb,var(--analytics-sapphire)_28%,transparent)] text-[var(--analytics-sapphire)]',
    amber:
      'bg-[var(--drift-amber-soft)] border-[color:color-mix(in_srgb,var(--drift-amber)_28%,transparent)] text-[var(--drift-amber)]',
    neutral:
      'bg-[var(--bg-inset)] border-[var(--border-subtle)] text-[var(--text-primary)]',
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.24, ease: LUXURY_EASE }}
      className="flex items-start gap-3 min-w-0"
    >
      {/* CIO Avatar */}
      <div className="mt-1 h-9 w-9 shrink-0 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center text-[var(--gold-primary)] shadow-[0_6px_20px_-8px_var(--gold-glow)]">
        <Sparkles className="h-4.5 w-4.5" strokeWidth={1.7} />
      </div>

      {/* Advisory Card */}
      <div className="flex-1 min-w-0 rounded-2xl bg-[var(--bg-surface-2)]/95 border border-[var(--border-subtle)] shadow-[var(--shadow-card)] overflow-hidden">
        {/* Card Top Strip */}
        <div className="px-4 py-2.5 border-b border-[var(--border-subtle)] bg-[var(--bg-surface-3)]/45 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-semibold text-[var(--text-primary)]">
              曜金本地投顾 CIO
            </span>
            {message.executionMode ? (
              <StatusBadge
                tone={EXECUTION_MODE_META[message.executionMode]?.tone ?? 'neutral'}
                size="xs"
                dot
              >
                {message.executionBadgeCn ??
                  EXECUTION_MODE_META[message.executionMode]?.labelCn}
              </StatusBadge>
            ) : (
              <StatusBadge tone="gold" size="xs">
                量化上下文快照
              </StatusBadge>
            )}
          </div>
          <span className="num-tabular text-[11px] text-[var(--text-tertiary)]">
            {formatMessageTime(message.timestamp)}
          </span>
        </div>

        <div className="p-4 sm:p-5 space-y-4">
          {/* Executive Summary Callout */}
          {message.summaryCn && (
            <div className="rounded-xl bg-[var(--gold-wash)]/55 border border-[var(--border-gold)]/75 px-3.5 py-3">
              <div className="micro-label text-[var(--gold-primary)] mb-1">
                EXECUTIVE CIO BRIEFING
              </div>
              <p className="text-[13.5px] font-medium leading-relaxed text-[var(--text-primary)]">
                {message.summaryCn}
              </p>
            </div>
          )}

          {/* Inline Quantitative Highlight Metrics Grid */}
          {message.metrics && message.metrics.length > 0 && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              {message.metrics.map((metric, i) => (
                <div
                  key={`${message.id}-metric-${i}`}
                  className={cn(
                    'rounded-xl border px-3 py-2.5 transition-colors',
                    metricToneBg[metric.tone],
                  )}
                >
                  <div className="text-[10.5px] text-[var(--text-secondary)] truncate">
                    {metric.labelCn}
                  </div>
                  <div className="num-tabular mt-1 text-sm sm:text-[15px] font-bold tracking-tight truncate">
                    {metric.value}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Rich Markdown Body */}
          <StructuredNarrative content={message.contentCn} />

          {/* Verified Tool Receipts & Evidence Badges */}
          {((message.toolReceipts && message.toolReceipts.length > 0) ||
            (message.evidenceIds && message.evidenceIds.length > 0)) && (
            <div className="pt-2.5 border-t border-[var(--border-subtle)] space-y-2">
              {message.toolReceipts && message.toolReceipts.length > 0 && (
                <div className="space-y-1.5">
                  <div className="micro-label text-[var(--gold-primary)]">
                    TOOL RECEIPTS · 确定性工具回执 ({message.toolReceipts.length})
                  </div>
                  <div className="space-y-1.5">
                    {message.toolReceipts.map((rc) => (
                      <div
                        key={rc.callId}
                        className="rounded-lg bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-2.5 py-2 text-[11px] space-y-0.5"
                      >
                        <div className="flex items-center justify-between gap-2 flex-wrap">
                          <span className="num-tabular font-semibold text-[var(--text-primary)]">
                            {rc.toolName}
                          </span>
                          <div className="flex items-center gap-1.5">
                            <StatusBadge
                              tone={
                                rc.status === 'ok'
                                  ? 'emerald'
                                  : rc.status === 'missing'
                                    ? 'amber'
                                    : 'crimson'
                              }
                              size="xs"
                            >
                              {rc.status}
                            </StatusBadge>
                            {rc.evidenceId && (
                              <StatusBadge tone="gold" size="xs" className="num-tabular">
                                {rc.evidenceId}
                              </StatusBadge>
                            )}
                          </div>
                        </div>
                        {(rc.displayFormula || rc.displaySummaryCn) && (
                          <div className="num-tabular text-[var(--text-secondary)]">
                            {rc.displayFormula ? `公式：${rc.displayFormula}` : ''}
                            {rc.displayFormula && rc.displaySummaryCn ? ' · ' : ''}
                            {rc.displaySummaryCn ?? ''}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {message.evidenceIds && message.evidenceIds.length > 0 && (
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-[10.5px] text-[var(--text-tertiary)]">证据编号：</span>
                  {message.evidenceIds.map((eid) => (
                    <StatusBadge key={eid} tone="gold" size="xs" className="num-tabular">
                      {eid}
                    </StatusBadge>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 1-Click Executable Action Cards */}
          {message.actions && message.actions.length > 0 && (
            <div className="pt-3 border-t border-[var(--border-subtle)] space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="micro-label text-[var(--gold-primary)]">
                  方案与后续操作
                </span>
              </div>
              <div className="grid grid-cols-1 gap-2.5">
                {message.actions.map((action) => {
                  const Icon = getActionIcon(action.type);
                  return (
                    <button
                      key={action.id}
                      type="button"
                      disabled={action.executed}
                      onClick={() => onExecuteAction(action)}
                      className={cn(
                        'w-full group flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 rounded-xl p-3.5 text-left border transition-all duration-200',
                        action.executed
                          ? 'bg-[var(--alpha-emerald-soft)] border-[color:color-mix(in_srgb,var(--alpha-emerald)_35%,transparent)] cursor-default'
                          : 'bg-[var(--bg-inset)] border-[var(--border-gold)] hover:bg-[var(--gold-wash)] hover:border-[var(--border-gold-strong)] active:scale-[0.995]',
                      )}
                    >
                      <div className="flex items-start gap-3 min-w-0">
                        <div
                          className={cn(
                            'mt-0.5 h-8 w-8 shrink-0 rounded-lg flex items-center justify-center border',
                            action.executed
                              ? 'bg-[var(--alpha-emerald-soft)] border-[var(--alpha-emerald)]/30 text-[var(--alpha-emerald)]'
                              : 'bg-[var(--gold-wash)] border-[var(--border-gold)] text-[var(--gold-primary)]',
                          )}
                        >
                          {action.executed ? (
                            <CheckCircle2 className="h-4 w-4" />
                          ) : (
                            <Icon className="h-4 w-4" />
                          )}
                        </div>
                        <div className="min-w-0">
                          <div className="text-[13px] font-semibold text-[var(--text-primary)] flex items-center gap-2">
                            <span>{action.labelCn}</span>
                          </div>
                          <p className="text-xs text-[var(--text-secondary)] mt-0.5 leading-relaxed">
                            {action.descriptionCn}
                          </p>
                        </div>
                      </div>

                      <div className="flex items-center gap-2 shrink-0 self-end sm:self-center">
                        <StatusBadge
                          tone={action.executed ? 'emerald' : 'gold'}
                          size="sm"
                          className="num-tabular"
                        >
                          {action.executed ? '已执行同步' : action.impactBadgeCn}
                        </StatusBadge>
                        {!action.executed && (
                          <ArrowRight className="h-4 w-4 text-[var(--gold-primary)] transition-transform group-hover:translate-x-0.5" />
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Methodology & Provenance Disclosure + Agent Council Link */}
          {message.methodologyNoteCn && (
            <div className="pt-2 border-t border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setShowMethod((v) => !v)}
                className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[var(--text-tertiary)] hover:text-[var(--gold-primary)] transition-colors"
              >
                <Cpu className="h-3.5 w-3.5" />
                <span>模型与公式溯源</span>
                {showMethod ? (
                  <ChevronUp className="h-3 w-3" />
                ) : (
                  <ChevronDown className="h-3 w-3" />
                )}
              </button>

              <button
                type="button"
                onClick={onOpenAgentCouncil}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--text-tertiary)] hover:text-[var(--gold-primary)] transition-colors"
              >
                <Bot className="h-3.5 w-3.5" />
                <span>提交 5-Agent 投委会深度辩论</span>
              </button>

              {showMethod && (
                <div className="w-full mt-1 rounded-lg bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-3 py-2 text-[11px] num-tabular text-[var(--text-secondary)] leading-relaxed">
                  {message.methodologyNoteCn}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </motion.div>
  );
};

export const CopilotPage: React.FC = () => {
  const currency = useWealthStore((s) => s.currency);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const activeEngine = useWealthStore((s) => s.activeEngine);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const currentWeights = useWealthStore((s) => s.currentWeights);
  const currentMetrics = useWealthStore((s) => s.currentMetrics);
  const rebalancePlan = useWealthStore((s) => s.rebalancePlan);
  const monteCarloResult = useWealthStore((s) => s.monteCarloResult);
  const stressResults = useWealthStore((s) => s.stressResults);
  const blResult = useWealthStore((s) => s.blResult);
  const riskParityResult = useWealthStore((s) => s.riskParityResult);
  const harvestedTaxTotal = useWealthStore((s) => s.harvestedTaxTotal);
  const copilotMessages = useWealthStore((s) => s.copilotMessages);
  const sendCopilotMessage = useWealthStore((s) => s.sendCopilotMessage);
  const executeCopilotAction = useWealthStore((s) => s.executeCopilotAction);
  const submitUnifiedProposalFlow = useWealthStore((s) => s.submitUnifiedProposalFlow);
  const clearCopilotHistory = useWealthStore((s) => s.clearCopilotHistory);
  const setActivePage = useWealthStore((s) => s.setActivePage);

  const [input, setInput] = useState('');
  const [pendingPrompt, setPendingPrompt] = useState<string | null>(null);
  const feedEndRef = useRef<HTMLDivElement>(null);
  const timerRef = useRef<number | null>(null);

  const persona = PERSONA_MAP[activePersonaId];

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [copilotMessages.length, pendingPrompt]);

  // T030: Clear unsent draft & pending bubble immediately when switching household/persona
  useEffect(() => {
    setInput('');
    setPendingPrompt(null);
  }, [activePersonaId]);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const telemetry = useMemo(() => {
    const riskContribs = computeRiskContributions(currentWeights);
    const equityWeight = riskContribs
      .filter((r) => ASSET_MAP[r.assetId].category === 'equity')
      .reduce((acc, r) => acc + r.weight, 0);
    const equityRisk = riskContribs
      .filter((r) => ASSET_MAP[r.assetId].category === 'equity')
      .reduce((acc, r) => acc + r.riskContributionPct, 0);
    const bondWeight = riskContribs
      .filter((r) => ASSET_MAP[r.assetId].category === 'fixed-income')
      .reduce((acc, r) => acc + r.weight, 0);
    const altCashWeight = Math.max(0, 1 - equityWeight - bondWeight);
    const worstStress = [...stressResults].sort(
      (a, b) => a.portfolioReturn - b.portfolioReturn,
    )[0];

    return {
      equityWeight,
      equityRisk,
      bondWeight,
      altCashWeight,
      worstStress,
    };
  }, [currentWeights, stressResults]);

  const formatMoney = (amountCny: number, compact = false) =>
    formatCurrency(convertCurrency(amountCny, currency), {
      currency,
      compact,
      decimals: 0,
    });

  const submitPrompt = async (rawText: string) => {
    const text = rawText.trim();
    if (!text || pendingPrompt) return;
    setInput('');
    setPendingPrompt(text);
    try {
      await sendCopilotMessage(text);
    } finally {
      setPendingPrompt(null);
    }
  };

  const handleComposerKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitPrompt(input);
    }
  };

  const handleExecuteAction = async (action: CopilotActionCard) => {
    if (openCandidateReview(action)) return;
    const isPortfolioMutation =
      action.type === 'APPLY_BL_OPTIMAL' ||
      action.type === 'APPLY_RISK_PARITY' ||
      action.type === 'SWITCH_DEFENSIVE';
    if (isPortfolioMutation) {
      const flow = await submitUnifiedProposalFlow({
        reason: `投顾对话采纳建议：${action.labelCn}（非实盘交易）`,
      });
      if (!flow.ok) {
        toast.error('未通过统一提案审核确认流程，禁止旁路采纳', {
          description: flow.messageCn,
        });
        return;
      }
      executeCopilotAction(action);
      toast.success(`已通过审核确认并执行：${action.labelCn}（非实盘交易）`, {
        description: flow.messageCn,
      });
      return;
    }
    executeCopilotAction(action);
    toast.success(`已执行策略指令：${action.labelCn}`);
  };

  const handleRailQuickAction = (
    type: CopilotActionType,
    labelCn: string,
    descriptionCn: string,
    impactBadgeCn: string,
  ) => {
    executeCopilotAction({
      id: `rail-act-${type}-${Date.now()}`,
      type,
      labelCn,
      descriptionCn,
      impactBadgeCn,
    });
    toast.success(`已执行策略动作：${labelCn}`);
  };

  return (
    <div className="space-y-6 min-w-0">
      {/* Page Header */}
      <SectionHeader
        editorial
        eyebrow="LOCAL QWEN3.5-4B ADVISORY WORKSPACE"
        title="投顾对话 · 本地模型与确定性工具协同"
        subtitle="咨询组合风险与配置，或按付款时间和到账状态试算资金缺口。"
        badge={
          (() => {
            const lastAssistant = [...copilotMessages]
              .reverse()
              .find((m) => m.role === 'assistant' && m.executionMode);
            const mode = lastAssistant?.executionMode;
            const meta = mode ? EXECUTION_MODE_META[mode] : null;
            return (
              <StatusBadge tone={meta?.tone ?? 'gold'} size="sm" dot pulse={mode === 'local_model'}>
                {lastAssistant?.executionBadgeCn ?? meta?.labelCn ?? '本地模型 Qwen3.5-4B 待命'}
              </StatusBadge>
            );
          })()
        }
        action={
          <>
            <FundingPreviewButton />
            <GoldButton
              variant="ghost"
              size="sm"
              leftIcon={<RotateCcw className="h-3.5 w-3.5" />}
              onClick={() => {
                clearCopilotHistory();
                toast.info('已重置 AI CIO 对话并刷新最新组合体检简报');
              }}
            >
              重置对话
            </GoldButton>
            <GoldButton
              variant="primary"
              size="sm"
              leftIcon={<Bot className="h-3.5 w-3.5" />}
              rightIcon={<ArrowRight className="h-3.5 w-3.5" />}
              onClick={() => setActivePage('agent-council')}
            >
              启动 5-Agent 投研室
            </GoldButton>
          </>
        }
      />

      {/* Main 2-Column Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* LEFT / MAIN CONVERSATIONAL ADVISORY STREAM */}
        <div className="xl:col-span-8 min-w-0 flex flex-col">
          <GlassCard
            variant="elevated"
            padding="none"
            className="flex flex-col overflow-hidden min-h-[640px] lg:min-h-[700px]"
          >
            {/* Stream Header */}
            <div className="px-4 sm:px-5 py-3.5 border-b border-[var(--border-subtle)] bg-[var(--bg-surface-1)]/70 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5 min-w-0">
                <span className="h-2 w-2 rounded-full bg-[var(--alpha-emerald)] shrink-0" />
                <span className="text-xs sm:text-[13px] font-semibold text-[var(--text-primary)] truncate">
                  私人银行投研对话流 · {persona.nameCn}（{riskDnaResult.tierCode}）
                </span>
              </div>
              <div className="flex items-center gap-2 text-[11px] text-[var(--text-tertiary)]">
                <span className="num-tabular">{copilotMessages.length} 条记录</span>
                <span>·</span>
                <span>{ENGINE_LABEL_MAP[activeEngine]}</span>
              </div>
            </div>

            {/* Messages Feed */}
            <div className="flex-1 overflow-y-auto px-4 sm:px-5 py-5 space-y-5 max-h-[680px]">
              {copilotMessages.map((msg) =>
                msg.role === 'user' ? (
                  <motion.div
                    key={msg.id}
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.2, ease: LUXURY_EASE }}
                    className="flex items-start justify-end gap-3"
                  >
                    <div className="max-w-[86%] sm:max-w-[78%] rounded-2xl rounded-tr-md bg-[var(--gold-wash)] border border-[var(--border-gold)] px-4 py-3 shadow-[var(--shadow-card)]">
                      <p className="text-[13.5px] leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap">
                        {msg.contentCn}
                      </p>
                      <div className="mt-1.5 text-right num-tabular text-[10px] text-[var(--text-tertiary)]">
                        {formatMessageTime(msg.timestamp)}
                      </div>
                    </div>
                    <div className="mt-1 h-8 w-8 shrink-0 rounded-xl bg-[var(--bg-surface-3)] border border-[var(--border-default)] flex items-center justify-center text-[var(--text-secondary)]">
                      <User className="h-4 w-4" />
                    </div>
                  </motion.div>
                ) : (
                  <AssistantAdvisoryCard
                    key={msg.id}
                    message={msg}
                    onExecuteAction={handleExecuteAction}
                    onOpenAgentCouncil={() => setActivePage('agent-council')}
                  />
                ),
              )}

              {/* Optimistic User Bubble + Live Typing Indicator */}
              {pendingPrompt && (
                <>
                  <div className="flex items-start justify-end gap-3">
                    <div className="max-w-[86%] sm:max-w-[78%] rounded-2xl rounded-tr-md bg-[var(--gold-wash)] border border-[var(--border-gold)] px-4 py-3">
                      <p className="text-[13.5px] leading-relaxed text-[var(--text-primary)]">
                        {pendingPrompt}
                      </p>
                    </div>
                    <div className="mt-1 h-8 w-8 shrink-0 rounded-xl bg-[var(--bg-surface-3)] border border-[var(--border-default)] flex items-center justify-center text-[var(--text-secondary)]">
                      <User className="h-4 w-4" />
                    </div>
                  </div>

                  <div
                    className="flex items-start gap-3"
                    aria-live="polite"
                    data-testid="copilot-typing-indicator"
                  >
                    <div className="mt-1 h-9 w-9 shrink-0 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center text-[var(--gold-primary)]">
                      <Sparkles className="h-4 w-4 animate-pulse" />
                    </div>
                    <div className="rounded-2xl bg-[var(--bg-surface-2)] border border-[var(--border-gold)]/55 px-4 py-3.5 flex items-center gap-3">
                      <div className="flex items-center gap-1">
                        <span className="h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] animate-bounce [animation-delay:0ms]" />
                        <span className="h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] animate-bounce [animation-delay:120ms]" />
                        <span className="h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] animate-bounce [animation-delay:240ms]" />
                      </div>
                      <span className="text-xs text-[var(--text-secondary)]">
                        Aurelia CIO 正在穿透协方差矩阵 Σ 与实时持仓归因...
                      </span>
                    </div>
                  </div>
                </>
              )}

              <div ref={feedEndRef} />
            </div>

            {/* Quick-Prompt Chips & Composer */}
            <div className="p-4 sm:p-5 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-1)]/85 space-y-3.5">
              {/* Tailored Quick-Prompt Chips */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="micro-label text-[var(--gold-primary)]">
                    LIVE PORTFOLIO QUICK PROMPTS · 点击即时穿透分析
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {TAILORED_QUICK_PROMPTS.map((chip) => (
                    <button
                      key={chip.id}
                      type="button"
                      disabled={Boolean(pendingPrompt)}
                      onClick={() => submitPrompt(chip.prompt)}
                      className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-default)] bg-[var(--bg-surface-2)] hover:border-[var(--border-gold)] hover:bg-[var(--gold-wash)]/55 px-3 py-1.5 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-all disabled:opacity-50"
                    >
                      <span className="text-[10px] font-semibold text-[var(--gold-primary)]">
                        {chip.tag}
                      </span>
                      <span className="truncate">{chip.label}</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* Prompt Composer */}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  submitPrompt(input);
                }}
                className="flex items-end gap-2.5"
              >
                <div className="flex-1 min-w-0 relative">
                  <textarea
                    rows={2}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleComposerKeyDown}
                    placeholder="向虚拟 CIO 提问：如“诊断当前持仓风险与漂移”、“对比我的组合与风险平价”、“测算 TLH 可节税空间”..."
                    aria-label="输入 AI 投顾咨询问题"
                    className="w-full resize-none rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] focus:border-[var(--border-gold-strong)] px-3.5 py-2.5 text-xs sm:text-[13px] text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:outline-none leading-relaxed"
                  />
                </div>
                <GoldButton
                  type="submit"
                  size="lg"
                  disabled={!input.trim() || Boolean(pendingPrompt)}
                  loading={Boolean(pendingPrompt)}
                  rightIcon={<Send className="h-3.5 w-3.5" />}
                  className="shrink-0 h-[56px] px-4 sm:px-5"
                >
                  发送
                </GoldButton>
              </form>
              <div className="flex items-center justify-between text-[11px] text-[var(--text-tertiary)]">
                <span>Enter 快速发送 · Shift+Enter 换行</span>
                <span>所有回复均锚定当前实时账户量化状态</span>
              </div>
            </div>
          </GlassCard>
        </div>

        {/* RIGHT CONTEXT TELEMETRY RAIL */}
        <div className="xl:col-span-4 min-w-0 space-y-5">
          {/* Live Context Telemetry Card */}
          <GlassCard variant="gold-accent" padding="md" className="space-y-4">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="micro-label text-[var(--gold-primary)]">
                  LIVE CONTEXT TELEMETRY
                </div>
                <h3 className="mt-1 text-[15px] font-semibold text-[var(--text-primary)]">
                  AI 投顾实时感知上下文
                </h3>
                <p className="text-[11px] text-[var(--text-tertiary)] mt-0.5">
                  以下实时量化数据正作为 CIO 推理的唯一事实底座
                </p>
              </div>
              <StatusBadge tone="emerald" size="xs" dot pulse>
                Synced
              </StatusBadge>
            </div>

            {/* Active Persona Identity */}
            <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] p-3 flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="h-9 w-9 shrink-0 rounded-full bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center font-editorial text-sm font-bold text-[var(--gold-primary)]">
                  {persona.avatarInitials}
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-[var(--text-primary)] truncate">
                    {persona.nameCn} · {persona.segmentCn}
                  </div>
                  <div className="text-[11px] text-[var(--text-tertiary)] truncate">
                    {ENGINE_LABEL_MAP[activeEngine]}
                  </div>
                </div>
              </div>
              <StatusBadge tone="gold" size="xs" className="num-tabular shrink-0">
                DNA {riskDnaResult.score}
              </StatusBadge>
            </div>

            {/* 6 Core Grounding Numbers */}
            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3">
                <div className="text-[10px] text-[var(--text-tertiary)]">
                  受托总资产 (AUM)
                </div>
                <div className="num-tabular mt-1 text-sm font-bold text-[var(--text-primary)] truncate">
                  {formatMoney(totalCapital)}
                </div>
              </div>

              <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3">
                <div className="text-[10px] text-[var(--text-tertiary)]">
                  风险 DNA 等级
                </div>
                <div className="num-tabular mt-1 text-sm font-bold text-[var(--gold-primary)] truncate">
                  {riskDnaResult.tierCode} · {riskDnaResult.tierNameCn}
                </div>
              </div>

              <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3">
                <div className="text-[10px] text-[var(--text-tertiary)]">
                  持仓总漂移 (Drift)
                </div>
                <div
                  className={cn(
                    'num-tabular mt-1 text-sm font-bold',
                    rebalancePlan.status === 'healthy'
                      ? 'text-[var(--alpha-emerald)]'
                      : rebalancePlan.status === 'mild'
                        ? 'text-[var(--drift-amber)]'
                        : 'text-[var(--risk-crimson)]',
                  )}
                >
                  {(rebalancePlan.totalDrift * 100).toFixed(2)}%
                </div>
              </div>

              <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3">
                <div className="text-[10px] text-[var(--text-tertiary)]">
                  组合夏普比率 (Sharpe)
                </div>
                <div className="num-tabular mt-1 text-sm font-bold text-[var(--alpha-emerald)]">
                  {currentMetrics.sharpe.toFixed(2)}
                </div>
              </div>

              <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3">
                <div className="text-[10px] text-[var(--text-tertiary)]">
                  可用 TLH 节税
                </div>
                <div className="num-tabular mt-1 text-sm font-bold text-[var(--analytics-sapphire)]">
                  {formatMoney(rebalancePlan.totalEstimatedTaxAlphaCny)}
                </div>
              </div>

              <div className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-3">
                <div className="text-[10px] text-[var(--text-tertiary)]">
                  目标达成概率 (MC)
                </div>
                <div className="num-tabular mt-1 text-sm font-bold text-[var(--gold-primary)]">
                  {monteCarloResult.goalAchievementProbability.toFixed(1)}%
                </div>
              </div>
            </div>

            {/* Equity Risk Concentration Bar */}
            <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-subtle)] p-3 space-y-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[var(--text-secondary)]">
                  大类敞口：权益 {(telemetry.equityWeight * 100).toFixed(0)}% / 固收{' '}
                  {(telemetry.bondWeight * 100).toFixed(0)}% / 黄金另类{' '}
                  {(telemetry.altCashWeight * 100).toFixed(0)}%
                </span>
              </div>
              <div className="h-2 w-full rounded-full overflow-hidden flex bg-[var(--bg-surface-3)]">
                <div
                  className="h-full bg-[var(--analytics-sapphire)]"
                  style={{ width: `${telemetry.equityWeight * 100}%` }}
                />
                <div
                  className="h-full bg-[var(--alpha-emerald)]"
                  style={{ width: `${telemetry.bondWeight * 100}%` }}
                />
                <div
                  className="h-full bg-[var(--gold-primary)]"
                  style={{ width: `${telemetry.altCashWeight * 100}%` }}
                />
              </div>
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[var(--text-tertiary)]">
                  权益风险贡献占比 (RC%)
                </span>
                <span className="num-tabular font-semibold text-[var(--drift-amber)]">
                  {(telemetry.equityRisk * 100).toFixed(1)}%
                </span>
              </div>
              {telemetry.worstStress && (
                <div className="flex items-center justify-between text-[11px] pt-1 border-t border-[var(--border-subtle)]">
                  <span className="text-[var(--text-tertiary)] truncate">
                    最差压力测试 ({telemetry.worstStress.scenario.nameCn})
                  </span>
                  <span className="num-tabular font-semibold text-[var(--risk-crimson)] shrink-0">
                    {(telemetry.worstStress.portfolioReturn * 100).toFixed(1)}%
                  </span>
                </div>
              )}
              {harvestedTaxTotal > 0 && (
                <div className="flex items-center justify-between text-[11px] pt-1 border-t border-[var(--border-subtle)]">
                  <span className="text-[var(--text-tertiary)]">本年累计已收割节税</span>
                  <span className="num-tabular font-semibold text-[var(--alpha-emerald)]">
                    +{formatMoney(harvestedTaxTotal)}
                  </span>
                </div>
              )}
            </div>
          </GlassCard>

          {/* 1-Click Playbook Execution Rail */}
          <GlassCard variant="default" padding="md" className="space-y-3">
            <div>
              <div className="micro-label text-[var(--gold-primary)]">
                1-CLICK CIO EXECUTION DESK
              </div>
              <h3 className="mt-1 text-sm font-semibold text-[var(--text-primary)]">
                快捷策略指令台
              </h3>
            </div>

            <div className="space-y-2">
              <button
                type="button"
                disabled={rebalancePlan.orders.length === 0}
                onClick={() =>
                  handleRailQuickAction(
                    'APPLY_REBALANCE',
                    '立即执行智能再平衡',
                    '恢复目标策略权重并将总漂移归零',
                    `漂移 ${(rebalancePlan.totalDrift * 100).toFixed(1)}% → 0%`,
                  )
                }
                className="w-full flex items-center justify-between gap-2 rounded-xl px-3.5 py-2.5 bg-[var(--bg-surface-2)] hover:bg-[var(--gold-wash)]/65 border border-[var(--border-subtle)] hover:border-[var(--border-gold)] transition-all text-left disabled:opacity-45"
              >
                <span className="flex items-center gap-2.5 min-w-0">
                  <Scale className="h-4 w-4 text-[var(--gold-primary)] shrink-0" />
                  <span className="text-xs font-medium text-[var(--text-primary)] truncate">
                    立即执行智能再平衡
                  </span>
                </span>
                <span className="num-tabular text-[11px] text-[var(--gold-primary)] shrink-0">
                  {rebalancePlan.orders.length > 0
                    ? `${rebalancePlan.orders.length} 笔调仓`
                    : '已均衡'}
                </span>
              </button>

              <button
                type="button"
                onClick={() =>
                  handleRailQuickAction(
                    'APPLY_BL_OPTIMAL',
                    '应用 Black-Litterman 配置',
                    '采纳宏观观点后验权重设为目标策略',
                    `预期 ${(blResult.metrics.expectedReturn * 100).toFixed(1)}%`,
                  )
                }
                className="w-full flex items-center justify-between gap-2 rounded-xl px-3.5 py-2.5 bg-[var(--bg-surface-2)] hover:bg-[var(--gold-wash)]/65 border border-[var(--border-subtle)] hover:border-[var(--border-gold)] transition-all text-left"
              >
                <span className="flex items-center gap-2.5 min-w-0">
                  <Compass className="h-4 w-4 text-[var(--analytics-sapphire)] shrink-0" />
                  <span className="text-xs font-medium text-[var(--text-primary)] truncate">
                    应用 Black-Litterman 配置
                  </span>
                </span>
                <span className="num-tabular text-[11px] text-[var(--analytics-sapphire)] shrink-0">
                  夏普 {blResult.metrics.sharpe.toFixed(2)}
                </span>
              </button>

              <button
                type="button"
                onClick={() =>
                  handleRailQuickAction(
                    'APPLY_RISK_PARITY',
                    '应用风险平价组合',
                    '切换全天候 ERC 均衡风险预算',
                    `波动 ${(riskParityResult.metrics.volatility * 100).toFixed(1)}%`,
                  )
                }
                className="w-full flex items-center justify-between gap-2 rounded-xl px-3.5 py-2.5 bg-[var(--bg-surface-2)] hover:bg-[var(--gold-wash)]/65 border border-[var(--border-subtle)] hover:border-[var(--border-gold)] transition-all text-left"
              >
                <span className="flex items-center gap-2.5 min-w-0">
                  <ShieldCheck className="h-4 w-4 text-[var(--alpha-emerald)] shrink-0" />
                  <span className="text-xs font-medium text-[var(--text-primary)] truncate">
                    应用风险平价组合
                  </span>
                </span>
                <span className="num-tabular text-[11px] text-[var(--alpha-emerald)] shrink-0">
                  DR {riskParityResult.metrics.diversificationRatio.toFixed(2)}x
                </span>
              </button>

              <button
                type="button"
                disabled={rebalancePlan.totalEstimatedTaxAlphaCny <= 0}
                onClick={() =>
                  handleRailQuickAction(
                    'HARVEST_TAX_LOSS',
                    '启动税务亏损收割 (TLH)',
                    '无损切换替代 ETF 并锁定 30 天防洗售',
                    `节税 ${formatMoney(rebalancePlan.totalEstimatedTaxAlphaCny)}`,
                  )
                }
                className="w-full flex items-center justify-between gap-2 rounded-xl px-3.5 py-2.5 bg-[var(--bg-surface-2)] hover:bg-[var(--gold-wash)]/65 border border-[var(--border-subtle)] hover:border-[var(--border-gold)] transition-all text-left disabled:opacity-45"
              >
                <span className="flex items-center gap-2.5 min-w-0">
                  <Layers className="h-4 w-4 text-[var(--drift-amber)] shrink-0" />
                  <span className="text-xs font-medium text-[var(--text-primary)] truncate">
                    启动税务亏损收割 (TLH)
                  </span>
                </span>
                <span className="num-tabular text-[11px] text-[var(--drift-amber)] shrink-0">
                  {rebalancePlan.totalEstimatedTaxAlphaCny > 0
                    ? `省 ${formatMoney(rebalancePlan.totalEstimatedTaxAlphaCny)}`
                    : '暂无浮亏'}
                </span>
              </button>
            </div>
          </GlassCard>

          {/* 5-Agent Investment Committee Launch Card */}
          <GlassCard variant="interactive" padding="md" className="space-y-3.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <div className="h-8 w-8 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center text-[var(--gold-primary)]">
                  <Bot className="h-4 w-4" />
                </div>
                <div>
                  <div className="micro-label text-[var(--gold-primary)]">
                    MULTI-AGENT DEBATE
                  </div>
                  <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                    5-Agent 多智能体投委会
                  </h3>
                </div>
              </div>
              <StatusBadge tone="gold" size="xs">
                5-Agent
              </StatusBadge>
            </div>

            <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
              需要深度博弈推演？一键召集宏观策略师、量化 CIO、具备一票否决权的首席风控官、税务架构师与行为金融教练，对您的资产配置展开结构化多轮辩论。
            </p>

            <GoldButton
              variant="primary"
              size="md"
              fullWidth
              leftIcon={<Bot className="h-4 w-4" />}
              rightIcon={<ArrowRight className="h-4 w-4" />}
              onClick={() => setActivePage('agent-council')}
            >
              前往多智能体投研室
            </GoldButton>
          </GlassCard>
        </div>
      </div>
    </div>
  );
};

export default CopilotPage;
