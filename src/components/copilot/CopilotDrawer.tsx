import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  Activity,
  ArrowRight,
  Bot,
  CheckCircle2,
  Compass,
  Maximize2,
  Scale,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  X,
  Zap,
} from 'lucide-react';
import { toast } from 'sonner';
import { cn, LUXURY_EASE } from '@/lib/cn';
import { PERSONA_MAP } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import { FundingPreviewButton } from './FundingPreviewButton';
import { openCandidateReview } from './reviewCandidate';
import type {
  CopilotActionCard,
  CopilotActionType,
  CopilotExecutionMode,
} from '@/types/wealth';
import { GoldButton, StatusBadge, type StatusTone } from '@/components/ui';

const DRAWER_EXECUTION_MODE_META: Record<
  CopilotExecutionMode,
  { labelCn: string; tone: StatusTone }
> = {
  local_model: { labelCn: '本地模型 Qwen3.5-4B', tone: 'emerald' },
  validator_intercepted: { labelCn: '本地校验修正', tone: 'amber' },
  rules: { labelCn: '业务规则复核', tone: 'sapphire' },
  model_unavailable: { labelCn: '本地模型暂不可用', tone: 'crimson' },
};
import { formatCurrency } from '@/components/viz';
import { convertCurrency } from '@/components/layout/navigation';

const DRAWER_QUICK_PROMPTS = [
  { label: '诊断风险与漂移', prompt: '诊断当前持仓风险与漂移' },
  { label: '加息回撤测算', prompt: '如果美联储再次加息会回撤多少？' },
  { label: 'TLH 节税方案', prompt: '如何利用 TLH 合法节税？' },
  { label: '对比风险平价', prompt: '对比我的组合与风险平价策略' },
] as const;

function getDrawerActionIcon(type: CopilotActionType) {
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

function renderInlineRichText(text: string): React.ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong key={idx} className="font-semibold text-[var(--text-primary)]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code
          key={idx}
          className="num-tabular mx-0.5 rounded bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-1 py-0.5 text-[11px] font-medium text-[var(--gold-primary)]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

const CompactMarkdown: React.FC<{ content: string }> = ({ content }) => {
  const lines = content.split('\n').filter((l) => l.trim().length > 0);
  return (
    <div className="space-y-1.5">
      {lines.map((line, idx) => {
        const trimmed = line.trim();
        const bullet = trimmed.match(/^[-•]\s+(.*)$/);
        if (bullet) {
          return (
            <div key={idx} className="flex items-start gap-2 text-xs leading-relaxed">
              <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] shrink-0" />
              <span className="min-w-0 flex-1">{renderInlineRichText(bullet[1])}</span>
            </div>
          );
        }
        return (
          <p key={idx} className="text-xs leading-relaxed">
            {renderInlineRichText(trimmed)}
          </p>
        );
      })}
    </div>
  );
};

export const CopilotDrawer: React.FC = () => {
  const copilotOpen = useWealthStore((s) => s.copilotOpen);
  const setCopilotOpen = useWealthStore((s) => s.setCopilotOpen);
  const setActivePage = useWealthStore((s) => s.setActivePage);
  const currency = useWealthStore((s) => s.currency);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const currentMetrics = useWealthStore((s) => s.currentMetrics);
  const rebalancePlan = useWealthStore((s) => s.rebalancePlan);
  const copilotMessages = useWealthStore((s) => s.copilotMessages);
  const sendCopilotMessage = useWealthStore((s) => s.sendCopilotMessage);
  const executeCopilotAction = useWealthStore((s) => s.executeCopilotAction);

  const [input, setInput] = useState('');
  const [pendingPrompt, setPendingPrompt] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const timerRef = useRef<number | null>(null);

  const persona = PERSONA_MAP[activePersonaId];

  useEffect(() => {
    if (!copilotOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setCopilotOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [copilotOpen, setCopilotOpen]);

  useEffect(() => {
    if (copilotOpen && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [copilotOpen, copilotMessages.length, pendingPrompt]);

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

  const submitQuery = async (raw: string) => {
    const text = raw.trim();
    if (!text || pendingPrompt) return;
    setInput('');
    setPendingPrompt(text);
    try {
      await sendCopilotMessage(text);
    } finally {
      setPendingPrompt(null);
    }
  };

  const handleActionClick = (act: CopilotActionCard) => {
    if (openCandidateReview(act)) return;
    executeCopilotAction(act);
    toast.success(`已执行 AI 策略指令：${act.labelCn}`);
  };

  const formatMoney = (cny: number) =>
    formatCurrency(convertCurrency(cny, currency), {
      currency,
      compact: true,
      decimals: 0,
    });

  return (
    <AnimatePresence>
      {copilotOpen && (
        <>
          {/* Scrim */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            onClick={() => setCopilotOpen(false)}
            className="fixed inset-0 z-40 bg-black/50 backdrop-blur-[2px]"
          />

          {/* Floating Obsidian / Alabaster Glass Slide-Over Drawer */}
          <motion.aside
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ duration: 0.28, ease: LUXURY_EASE }}
            aria-label="Aurelia AI 投顾专家悬浮抽屉"
            data-testid="copilot-drawer"
            className="fixed inset-y-0 right-0 z-50 w-full max-w-[460px] flex flex-col bg-[var(--bg-glass-elevated)] backdrop-blur-2xl border-l border-[var(--border-gold)] shadow-[var(--shadow-float)]"
          >
            {/* Subtle top gold specular sheen */}
            <div
              className="h-[1px] w-full shrink-0"
              style={{ background: 'var(--sheen-top)' }}
            />

            {/* Header */}
            <div className="px-4 sm:px-5 py-3.5 border-b border-[var(--border-subtle)] flex items-center justify-between gap-2.5 shrink-0">
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="h-9 w-9 shrink-0 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center text-[var(--gold-primary)]">
                  <Sparkles className="h-4.5 w-4.5" strokeWidth={1.7} />
                </div>
                <div className="min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <h2 className="text-sm font-semibold text-[var(--text-primary)] truncate">
                      投顾对话
                    </h2>
                    {(() => {
                      const lastAssistant = [...copilotMessages]
                        .reverse()
                        .find((m) => m.role === 'assistant' && m.executionMode);
                      const mode = lastAssistant?.executionMode;
                      const meta = mode ? DRAWER_EXECUTION_MODE_META[mode] : null;
                      return (
                        <StatusBadge
                          tone={meta?.tone ?? 'gold'}
                          size="xs"
                          dot
                          pulse={mode === 'local_model'}
                        >
                          {lastAssistant?.executionBadgeCn ??
                            meta?.labelCn ??
                            '本地模型 Qwen3.5-4B'}
                        </StatusBadge>
                      );
                    })()}
                  </div>
                  <p className="text-[11px] text-[var(--text-tertiary)] truncate">
                    {persona.nameCn} · {riskDnaResult.tierCode} · {formatMoney(totalCapital)}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    setCopilotOpen(false);
                    setActivePage('agent-council');
                  }}
                  title="前往 5-Agent 多智能体投研室"
                  aria-label="前往多智能体投研室"
                  className="h-8 w-8 rounded-lg flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--gold-primary)] hover:bg-[var(--bg-surface-3)] transition-colors"
                >
                  <Bot className="h-4 w-4" strokeWidth={1.65} />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setCopilotOpen(false);
                    setActivePage('copilot');
                  }}
                  title="展开至完整 AI 投顾工作台"
                  aria-label="展开至完整 AI 投顾工作台"
                  className="h-8 w-8 rounded-lg flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--gold-primary)] hover:bg-[var(--bg-surface-3)] transition-colors"
                >
                  <Maximize2 className="h-4 w-4" strokeWidth={1.65} />
                </button>
                <button
                  type="button"
                  onClick={() => setCopilotOpen(false)}
                  aria-label="关闭 AI 投顾抽屉"
                  className="h-8 w-8 rounded-lg flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-3)] transition-colors"
                >
                  <X className="h-4 w-4" strokeWidth={1.7} />
                </button>
              </div>
            </div>

            {/* Live Compact Context Strip */}
            <div className="px-4 sm:px-5 py-2.5 border-b border-[var(--border-subtle)] bg-[var(--bg-inset)]/70 grid grid-cols-3 gap-2 text-center shrink-0">
              <div>
                <div className="text-[10px] text-[var(--text-tertiary)]">夏普比率</div>
                <div className="num-tabular text-xs font-semibold text-[var(--alpha-emerald)]">
                  {currentMetrics.sharpe.toFixed(2)}
                </div>
              </div>
              <div className="border-x border-[var(--border-subtle)]">
                <div className="text-[10px] text-[var(--text-tertiary)]">组合漂移</div>
                <div
                  className={cn(
                    'num-tabular text-xs font-semibold',
                    rebalancePlan.status === 'healthy'
                      ? 'text-[var(--alpha-emerald)]'
                      : 'text-[var(--risk-crimson)]',
                  )}
                >
                  {(rebalancePlan.totalDrift * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[var(--text-tertiary)]">可节税 TLH</div>
                <div className="num-tabular text-xs font-semibold text-[var(--gold-primary)]">
                  {formatMoney(rebalancePlan.totalEstimatedTaxAlphaCny)}
                </div>
              </div>
            </div>

            {/* Conversation Feed */}
            <div
              ref={scrollRef}
              className="flex-1 overflow-y-auto px-4 py-4 space-y-3.5"
            >
              {copilotMessages.map((msg) => {
                const isUser = msg.role === 'user';
                return (
                  <div
                    key={msg.id}
                    className={cn(
                      'flex flex-col gap-1.5',
                      isUser ? 'items-end' : 'items-start',
                    )}
                  >
                    <div
                      className={cn(
                        'max-w-[94%] rounded-2xl px-3.5 py-3 border',
                        isUser
                          ? 'rounded-tr-md bg-[var(--gold-wash)] border-[var(--border-gold)] text-[var(--text-primary)]'
                          : 'rounded-tl-md bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)]',
                      )}
                    >
                      {!isUser && msg.executionMode && (
                        <div className="flex items-center gap-1.5 flex-wrap mb-2">
                          <StatusBadge
                            tone={DRAWER_EXECUTION_MODE_META[msg.executionMode]?.tone ?? 'neutral'}
                            size="xs"
                            dot
                          >
                            {msg.executionBadgeCn ??
                              DRAWER_EXECUTION_MODE_META[msg.executionMode]?.labelCn}
                          </StatusBadge>
                          {msg.evidenceIds?.map((eid) => (
                            <StatusBadge key={eid} tone="gold" size="xs" className="num-tabular">
                              {eid}
                            </StatusBadge>
                          ))}
                        </div>
                      )}

                      {msg.summaryCn && (
                        <div className="text-[12.5px] font-semibold text-[var(--text-primary)] leading-snug mb-2 pb-2 border-b border-[var(--border-subtle)]">
                          {msg.summaryCn}
                        </div>
                      )}

                      {msg.metrics && msg.metrics.length > 0 && (
                        <div className="flex flex-wrap gap-1.5 mb-2.5">
                          {msg.metrics.map((m, i) => (
                            <StatusBadge
                              key={`${msg.id}-dm-${i}`}
                              tone={m.tone}
                              size="xs"
                              className="num-tabular"
                            >
                              {m.labelCn} {m.value}
                            </StatusBadge>
                          ))}
                        </div>
                      )}

                      {isUser ? (
                        <p className="text-xs leading-relaxed whitespace-pre-wrap">
                          {msg.contentCn}
                        </p>
                      ) : (
                        <CompactMarkdown content={msg.contentCn} />
                      )}

                      {!isUser && msg.toolReceipts && msg.toolReceipts.length > 0 && (
                        <div className="mt-2 pt-2 border-t border-[var(--border-subtle)] space-y-1">
                          {msg.toolReceipts.map((rc) => (
                            <div
                              key={rc.callId}
                              className="flex items-center justify-between gap-1.5 text-[10.5px] num-tabular"
                            >
                              <span className="text-[var(--text-tertiary)] truncate">
                                工具 {rc.toolName}
                                {rc.displayFormula ? ` (${rc.displayFormula})` : ''}
                              </span>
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
                            </div>
                          ))}
                        </div>
                      )}

                      {msg.actions && msg.actions.length > 0 && (
                        <div className="mt-3 pt-2.5 border-t border-[var(--border-subtle)] space-y-1.5">
                          {msg.actions.map((act) => {
                            const Icon = getDrawerActionIcon(act.type);
                            return (
                              <button
                                key={act.id}
                                type="button"
                                disabled={act.executed}
                                onClick={() => handleActionClick(act)}
                                className={cn(
                                  'w-full group flex items-center justify-between gap-2 rounded-xl px-3 py-2 text-left text-[11px] border transition-colors',
                                  act.executed
                                    ? 'bg-[var(--alpha-emerald-soft)] border-[color:color-mix(in_srgb,var(--alpha-emerald)_35%,transparent)] text-[var(--alpha-emerald)]'
                                    : 'bg-[var(--bg-inset)] border-[var(--border-gold)] hover:bg-[var(--gold-wash)] text-[var(--text-primary)]',
                                )}
                              >
                                <span className="flex items-center gap-2 font-medium min-w-0 truncate">
                                  {act.executed ? (
                                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                                  ) : (
                                    <Icon className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
                                  )}
                                  <span className="truncate">{act.labelCn}</span>
                                </span>
                                <span className="num-tabular shrink-0 flex items-center gap-1 text-[10px] font-semibold text-[var(--gold-primary)]">
                                  <span>{act.executed ? '已执行' : act.impactBadgeCn}</span>
                                  {!act.executed && (
                                    <ArrowRight className="h-3 w-3 transition-transform group-hover:translate-x-0.5" />
                                  )}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}

              {/* Optimistic pending bubble + live typing indicator */}
              {pendingPrompt && (
                <>
                  <div className="flex flex-col items-end">
                    <div className="max-w-[90%] rounded-2xl rounded-tr-md px-3.5 py-2.5 text-xs bg-[var(--gold-wash)] border border-[var(--border-gold)] text-[var(--text-primary)]">
                      {pendingPrompt}
                    </div>
                  </div>
                  <div className="flex items-center gap-2 rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-gold)]/50 px-3 py-2.5 w-fit">
                    <span className="flex items-center gap-1">
                      <span className="h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] animate-bounce [animation-delay:0ms]" />
                      <span className="h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] animate-bounce [animation-delay:120ms]" />
                      <span className="h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] animate-bounce [animation-delay:240ms]" />
                    </span>
                    <span className="text-[11px] text-[var(--text-secondary)]">
                      正在演算组合量化上下文...
                    </span>
                  </div>
                </>
              )}
            </div>

            {/* Quick Prompt Chips & Input Composer */}
            <div className="p-4 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-1)]/95 space-y-2.5 shrink-0">
              <div className="flex flex-wrap gap-1.5">
                <FundingPreviewButton />
                {DRAWER_QUICK_PROMPTS.map((qp) => (
                  <button
                    key={qp.label}
                    type="button"
                    disabled={Boolean(pendingPrompt)}
                    onClick={() => submitQuery(qp.prompt)}
                    className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] hover:border-[var(--border-gold)] hover:bg-[var(--gold-wash)]/55 px-2.5 py-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors disabled:opacity-50"
                  >
                    {qp.label}
                  </button>
                ))}
              </div>

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  submitQuery(input);
                }}
                className="flex items-center gap-2"
              >
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="询问组合风控、压力测试、再平衡或 TLH 节税..."
                  aria-label="在抽屉中向 AI CIO 提问"
                  className="flex-1 min-w-0 h-10 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] focus:border-[var(--border-gold-strong)] px-3.5 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:outline-none"
                />
                <GoldButton
                  type="submit"
                  size="md"
                  disabled={!input.trim() || Boolean(pendingPrompt)}
                  loading={Boolean(pendingPrompt)}
                  aria-label="发送问题"
                  className="px-3.5"
                >
                  <Send className="h-3.5 w-3.5" />
                </GoldButton>
              </form>
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
};

export default CopilotDrawer;
