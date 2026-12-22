import React, { useState, useRef, useEffect } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  CheckCircle2,
  Maximize2,
  Send,
  Sparkles,
  X,
  Zap,
} from 'lucide-react';
import { toast } from 'sonner';
import { cn, LUXURY_EASE } from '@/lib/cn';
import { PERSONA_MAP } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import { GoldButton, StatusBadge } from '@/components/ui';

const QUICK_PROMPTS = [
  '诊断当前组合最大风险敞口与漂移',
  '2022 股债双杀重演会亏多少？',
  '帮我测算当前 TLH 可节税空间',
  '如何把目标达成率提升至 85%？',
] as const;

export const CopilotDrawer: React.FC = () => {
  const copilotOpen = useWealthStore((s) => s.copilotOpen);
  const setCopilotOpen = useWealthStore((s) => s.setCopilotOpen);
  const setActivePage = useWealthStore((s) => s.setActivePage);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const currentMetrics = useWealthStore((s) => s.currentMetrics);
  const rebalancePlan = useWealthStore((s) => s.rebalancePlan);
  const copilotMessages = useWealthStore((s) => s.copilotMessages);
  const sendCopilotMessage = useWealthStore((s) => s.sendCopilotMessage);
  const executeCopilotAction = useWealthStore((s) => s.executeCopilotAction);

  const [input, setInput] = useState('');
  const scrollRef = useRef<HTMLDivElement>(null);
  const persona = PERSONA_MAP[activePersonaId];

  useEffect(() => {
    if (copilotOpen && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [copilotOpen, copilotMessages.length]);

  const handleSend = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim()) return;
    sendCopilotMessage(input);
    setInput('');
  };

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
            className="fixed inset-0 z-40 bg-black/45 backdrop-blur-[2px]"
          />

          {/* Slide-over Panel */}
          <motion.aside
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ duration: 0.28, ease: LUXURY_EASE }}
            aria-label="AI 投顾专家悬浮抽屉"
            data-testid="copilot-drawer"
            className="fixed top-0 right-0 bottom-0 z-50 w-full max-w-[440px] flex flex-col bg-[var(--bg-surface-1)]/96 backdrop-blur-2xl border-l border-[var(--border-gold)] shadow-[var(--shadow-float)]"
          >
            {/* Header */}
            <div className="px-5 py-4 border-b border-[var(--border-subtle)] flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="h-9 w-9 shrink-0 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center text-[var(--gold-primary)]">
                  <Sparkles className="h-4.5 w-4.5" strokeWidth={1.7} />
                </div>
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <h2 className="text-sm font-semibold text-[var(--text-primary)] truncate">
                      Aurelia AI CIO
                    </h2>
                    <StatusBadge tone="emerald" size="xs" dot>
                      实时上下文绑定
                    </StatusBadge>
                  </div>
                  <p className="text-[11px] text-[var(--text-tertiary)] truncate">
                    {persona.nameCn} · {riskDnaResult.tierCode} · 夏普{' '}
                    <span className="num-tabular">{currentMetrics.sharpe.toFixed(2)}</span> · 漂移{' '}
                    <span className="num-tabular">
                      {(rebalancePlan.totalDrift * 100).toFixed(1)}%
                    </span>
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    setCopilotOpen(false);
                    setActivePage('copilot');
                  }}
                  title="展开至完整 AI 投顾工作台"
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

            {/* Conversation Feed */}
            <div ref={scrollRef} className="flex-1 overflow-y-auto px-4 py-4 space-y-3.5">
              {copilotMessages.map((msg) => {
                const isUser = msg.role === 'user';
                return (
                  <div
                    key={msg.id}
                    className={cn('flex flex-col gap-2', isUser ? 'items-end' : 'items-start')}
                  >
                    <div
                      className={cn(
                        'max-w-[92%] rounded-2xl px-3.5 py-3 text-xs leading-relaxed border',
                        isUser
                          ? 'bg-[var(--gold-wash)] border-[var(--border-gold)] text-[var(--text-primary)]'
                          : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)]',
                      )}
                    >
                      {msg.summaryCn && (
                        <div className="text-[12px] font-semibold text-[var(--text-primary)] mb-1.5">
                          {msg.summaryCn}
                        </div>
                      )}

                      {msg.metrics && msg.metrics.length > 0 && (
                        <div className="flex flex-wrap gap-1.5 mb-2">
                          {msg.metrics.map((m, i) => (
                            <StatusBadge
                              key={`${msg.id}-m-${i}`}
                              tone={m.tone}
                              size="xs"
                              className="num-tabular"
                            >
                              {m.labelCn} {m.value}
                            </StatusBadge>
                          ))}
                        </div>
                      )}

                      <p className="whitespace-pre-line">{msg.contentCn}</p>

                      {msg.actions && msg.actions.length > 0 && (
                        <div className="mt-3 pt-2.5 border-t border-[var(--border-subtle)] space-y-1.5">
                          {msg.actions.map((act) => (
                            <button
                              key={act.id}
                              type="button"
                              disabled={act.executed}
                              onClick={() => {
                                executeCopilotAction(act);
                                toast.success(`已执行 AI 策略指令：${act.labelCn}`);
                              }}
                              className={cn(
                                'w-full flex items-center justify-between gap-2 rounded-xl px-3 py-2 text-left text-[11px] border transition-colors',
                                act.executed
                                  ? 'bg-[var(--alpha-emerald-soft)] border-[var(--alpha-emerald)]/30 text-[var(--alpha-emerald)]'
                                  : 'bg-[var(--bg-inset)] border-[var(--border-gold)] hover:bg-[var(--gold-wash)] text-[var(--text-primary)]',
                              )}
                            >
                              <span className="flex items-center gap-1.5 font-medium min-w-0 truncate">
                                {act.executed ? (
                                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                                ) : (
                                  <Zap className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
                                )}
                                <span className="truncate">{act.labelCn}</span>
                              </span>
                              <span className="num-tabular shrink-0 text-[10px] text-[var(--gold-primary)]">
                                {act.executed ? '已执行' : act.impactBadgeCn}
                              </span>
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Quick Prompt Chips & Input */}
            <div className="p-4 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-1)] space-y-2.5">
              <div className="flex flex-wrap gap-1.5">
                {QUICK_PROMPTS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => sendCopilotMessage(q)}
                    className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] hover:border-[var(--border-gold)] px-2.5 py-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
                  >
                    {q}
                  </button>
                ))}
              </div>

              <form onSubmit={handleSend} className="flex items-center gap-2">
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="询问组合风控、压力测试、再平衡或税务优化..."
                  className="flex-1 min-w-0 h-10 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] focus:border-[var(--border-gold-strong)] px-3.5 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:outline-none"
                />
                <GoldButton
                  type="submit"
                  size="md"
                  disabled={!input.trim()}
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
