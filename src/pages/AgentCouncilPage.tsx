import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { toast } from 'sonner';
import {
  AlertOctagon,
  ArrowRight,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Eye,
  EyeOff,
  FileCheck2,
  Gavel,
  Globe2,
  KeyRound,
  Play,
  RefreshCw,
  Scale,
  Settings2,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  Terminal,
  TrendingUp,
  Wrench,
  X,
  Zap,
} from 'lucide-react';
import { cn, LUXURY_EASE } from '@/lib/cn';
import { ASSETS, ASSET_MAP, PERSONA_MAP, USD_CNY_RATE } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import {
  runAgentCommitteeApi,
  runLocalAgentCommittee,
  streamAgentCommittee,
} from '@/services/apiClient';
import type {
  AgentRole,
  AgentStance,
  AgentStepEvent,
  AgentToolCall,
  AuditVerdict,
  ByokLlmConfig,
  CommitteeConsensus,
  CommitteeRunRequest,
  CommitteeRunResponse,
  CommitteeStreamEvent,
  EngineSource,
  LlmProvider,
  MacroScenarioPreset,
  MarketRegime,
  RegimeAssessment,
} from '@/types/agentsSim';
import type { AssetId, CurrencyCode } from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  SectionHeader,
  StatusBadge,
  type StatusTone,
} from '@/components/ui';
import {
  formatCurrency,
  formatPercent,
  getAssetColor,
} from '@/components/viz';

// ============================================================================
// Constants & Metadata
// ============================================================================

interface ScenarioPresetItem {
  id: string;
  apiScenario: MacroScenarioPreset;
  labelCn: string;
  tagEn: string;
  defaultPrompt: string;
  tone: StatusTone;
}

const MACRO_PRESETS: readonly ScenarioPresetItem[] = [
  {
    id: 'baseline',
    apiScenario: 'auto',
    labelCn: '基准稳健',
    tagEn: 'BASELINE',
    defaultPrompt:
      '当前温和扩张伴随通胀尾部扰动，请投决会全面诊断我的组合漂移、夏普效率与 TLH 节税方案。',
    tone: 'gold',
  },
  {
    id: 'stagflation',
    apiScenario: 'stagflation',
    labelCn: '美联储鹰派滞胀',
    tagEn: 'STAGFLATION',
    defaultPrompt:
      '美联储维持高利率与核心通胀黏性共振，请投决会评估股债双杀风险并构建黄金与短久期防御堡垒。',
    tone: 'amber',
  },
  {
    id: 'ai_boom',
    apiScenario: 'ai_boom',
    labelCn: 'AI 生产力爆发',
    tagEn: 'AI BOOM',
    defaultPrompt:
      'AI 资本开支与企业盈利加速扩张，请在严守风控红线前提下审议增配纳指科技与算力成长敞口。',
    tone: 'sapphire',
  },
  {
    id: 'crisis_defense',
    apiScenario: 'crisis_defense',
    labelCn: '全球流动性冲击',
    tagEn: 'LIQUIDITY CRISIS',
    defaultPrompt:
      '演习全球流动性骤紧与信用利差飙升冲击，请风控官穿透 2008 危机回撤底线并启动全天候防御。',
    tone: 'crimson',
  },
  {
    id: 'china_recovery',
    apiScenario: 'rate_cut',
    labelCn: '中国政策强复苏',
    tagEn: 'POLICY RECOVERY',
    defaultPrompt:
      '全球预防式降息配合中国财政与货币强复苏，请投决会评估长债久期、A股及港股科技估值修复机会。',
    tone: 'emerald',
  },
];

interface AgentMeta {
  id: AgentRole;
  nameCn: string;
  roleEn: string;
  shortTag: string;
  defaultTool: string;
  icon: React.FC<{ className?: string }>;
  accentVar: string;
}

const COUNCIL_AGENTS: readonly AgentMeta[] = [
  {
    id: 'macro-agent',
    nameCn: '宏观策略官',
    roleEn: 'MacroStrategist',
    shortTag: '体制与观点',
    defaultTool: 'assess_macro_regime',
    icon: Globe2,
    accentVar: 'var(--analytics-sapphire)',
  },
  {
    id: 'quant-agent',
    nameCn: '量化配置官',
    roleEn: 'QuantAllocator',
    shortTag: 'SLSQP / BL',
    defaultTool: 'scipy.optimize.SLSQP',
    icon: Cpu,
    accentVar: 'var(--gold-primary)',
  },
  {
    id: 'risk-agent',
    nameCn: '风控合规官',
    roleEn: 'RiskGuardian',
    shortTag: '红线与 VETO',
    defaultTool: 'stress_cvar_95',
    icon: ShieldAlert,
    accentVar: 'var(--risk-crimson)',
  },
  {
    id: 'execution-agent',
    nameCn: '执行税务官',
    roleEn: 'ExecutionTax',
    shortTag: '拆单与 TLH',
    defaultTool: 'tlh_wash_sale_scan',
    icon: Scale,
    accentVar: 'var(--alpha-emerald)',
  },
  {
    id: 'cio-agent',
    nameCn: '首席投资官 CIO',
    roleEn: 'CIOSynthesizer',
    shortTag: '终审共识',
    defaultTool: 'issue_advisory_ticket',
    icon: Gavel,
    accentVar: 'var(--gold-bright)',
  },
];

const REGIME_META: Record<
  MarketRegime,
  { labelCn: string; color: string; tone: StatusTone }
> = {
  EXPANSION: { labelCn: '繁荣扩张', color: 'var(--alpha-emerald)', tone: 'emerald' },
  STAGFLATION: { labelCn: '滞胀紧缩', color: 'var(--drift-amber)', tone: 'amber' },
  CRISIS: { labelCn: '流动性危机', color: 'var(--risk-crimson)', tone: 'crimson' },
  RECOVERY: { labelCn: '复苏修复', color: 'var(--analytics-sapphire)', tone: 'sapphire' },
};

const BYOK_STORAGE_KEY = 'aurelia_council_byok_v1';

const LLM_PROVIDER_OPTIONS: Array<{
  id: LlmProvider;
  label: string;
  placeholderModel: string;
}> = [
  { id: 'none', label: '确定性实算引擎（零 API Key）', placeholderModel: 'Deterministic SciPy' },
  { id: 'openai', label: 'OpenAI (GPT-4o)', placeholderModel: 'gpt-4o-mini' },
  { id: 'gemini', label: 'Google Gemini', placeholderModel: 'gemini-2.5-flash' },
  { id: 'deepseek', label: 'DeepSeek', placeholderModel: 'deepseek-chat' },
];

// ============================================================================
// Pure Display Helpers
// ============================================================================

function formatMoney(cny: number, currency: CurrencyCode, compact = false): string {
  const converted = currency === 'USD' ? cny / USD_CNY_RATE : cny;
  return formatCurrency(converted, { currency, compact, decimals: 0 });
}

function getStanceBadge(
  stance: AgentStance,
  verdict?: AuditVerdict
): { label: string; tone: StatusTone } {
  if (verdict === 'VETO') return { label: 'VETO 驳回', tone: 'crimson' };
  if (verdict === 'APPROVED_WITH_CONDITIONS') return { label: '条件通过', tone: 'gold' };
  if (verdict === 'APPROVED') return { label: '审计通过', tone: 'emerald' };
  switch (stance) {
    case 'BULLISH':
      return { label: '看多进攻', tone: 'emerald' };
    case 'DEFENSIVE':
      return { label: '防御避险', tone: 'amber' };
    case 'BEAR_CHALLENGE':
      return { label: '空头挑战', tone: 'crimson' };
    case 'CONSENSUS':
      return { label: '共识签发', tone: 'gold' };
    case 'NEUTRAL':
    default:
      return { label: '均衡中性', tone: 'sapphire' };
  }
}

function getRoundBadgeLabel(step: AgentStepEvent): { label: string; tone: StatusTone } {
  if (step.verdict === 'VETO') {
    return { label: `Round ${step.round} · 风控驳回 VETO`, tone: 'crimson' };
  }
  if (step.agentId === 'quant-agent' && step.round >= 2) {
    return { label: `Round ${step.round} · 约束重算修订`, tone: 'gold' };
  }
  if (step.round === 1) return { label: 'Round 1 · 初始提案', tone: 'sapphire' };
  if (step.round === 2) return { label: 'Round 2 · 风控审计', tone: 'amber' };
  if (step.round === 3) return { label: 'Round 3 · 复核通过', tone: 'emerald' };
  if (step.round === 4) return { label: 'Round 4 · 执行与税务', tone: 'emerald' };
  return { label: `Round ${step.round} · CIO 终审共识`, tone: 'gold' };
}

function deriveAgentConfidence(
  agentId: AgentRole,
  step: AgentStepEvent | undefined,
  regime: RegimeAssessment
): number {
  if (!step) return 0;
  if (agentId === 'macro-agent') {
    const domProb = regime.probabilities[regime.dominantRegime] ?? 0.5;
    return Math.min(96, Math.round(62 + domProb * 55));
  }
  if (agentId === 'quant-agent') {
    return step.round >= 2 ? 93 : 88;
  }
  if (agentId === 'risk-agent') {
    return step.verdict === 'VETO' ? 97 : 94;
  }
  if (agentId === 'execution-agent') {
    return 95;
  }
  return step.verdict === 'APPROVED' ? 96 : 92;
}

/**
 * Sanitizes inline LaTeX ($...$) and nested markdown artifacts so Chinese institutional prose
 * always renders with crisp typography and zero raw syntax characters.
 */
function sanitizeInstitutionalLine(raw: string): string {
  // Replace inline LaTeX expressions ($...$) with clean readable notation
  let cleaned = raw.replace(/\$([^$]+)\$/g, (_, expr: string) => {
    return expr
      .replace(/\\mathbf\{([^}]+)\}/g, '$1')
      .replace(/\\text\{([^}]+)\}/g, '$1')
      .replace(/\\mathrm\{([^}]+)\}/g, '$1')
      .replace(/\\sigma_p/g, 'σp')
      .replace(/\\sigma/g, 'σ')
      .replace(/\\mu/g, 'μ')
      .replace(/\\gamma/g, 'γ')
      .replace(/\\tau/g, 'τ')
      .replace(/\\leq|\\le/g, '≤')
      .replace(/\\geq|\\ge/g, '≥')
      .replace(/\\times/g, '×')
      .replace(/\\rightarrow|\\to/g, '→')
      .replace(/_\{\s*0\s*\}/g, '₀')
      .replace(/_0\b/g, '₀')
      .replace(/_\{\s*([^}]+)\s*\}/g, '_$1')
      .replace(/[{}]/g, '')
      .trim();
  });

  // Unwrap nested backticks inside bold spans (**`0.53`** -> **0.53**)
  cleaned = cleaned.replace(/\*\*`([^`]+)`\*\*/g, '**$1**');
  // Unwrap bold inside backticks (`**0.53**` -> `0.53`)
  cleaned = cleaned.replace(/`\*\*([^*]+)\*\*`/g, '`$1`');

  return cleaned;
}

/**
 * Cleanly renders institutional Markdown snippets (**bold**, `code`, bullet lists) without raw syntax noise.
 */
function renderFormattedReasoning(text: string): React.ReactNode {
  const blocks = text.split(/\n\n+/);
  const renderInline = (line: string, keyPrefix: string) => {
    const normalized = sanitizeInstitutionalLine(line);
    const parts = normalized.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    return parts.map((part, idx) => {
      if (part.startsWith('**') && part.endsWith('**')) {
        const inner = part.slice(2, -2).replace(/`/g, '');
        return (
          <strong
            key={`${keyPrefix}-b-${idx}`}
            className="font-semibold text-[var(--text-primary)]"
          >
            {inner}
          </strong>
        );
      }
      if (part.startsWith('`') && part.endsWith('`')) {
        return (
          <code
            key={`${keyPrefix}-c-${idx}`}
            className="num-tabular mx-0.5 rounded bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--gold-primary)]"
          >
            {part.slice(1, -1)}
          </code>
        );
      }
      return <React.Fragment key={`${keyPrefix}-t-${idx}`}>{part}</React.Fragment>;
    });
  };

  return (
    <div className="space-y-2 text-[13px] leading-[1.68] text-[var(--text-secondary)]">
      {blocks.map((block, bIdx) => {
        const lines = block.split('\n').filter((l) => l.trim().length > 0);
        const isList = lines.every((l) => /^(\s*[-•*]|\s*\d+\.)\s+/.test(l));
        if (isList) {
          return (
            <ul key={`blk-${bIdx}`} className="space-y-1.5 pl-1">
              {lines.map((line, lIdx) => {
                const cleaned = line.replace(/^(\s*[-•*]|\s*\d+\.)\s+/, '');
                return (
                  <li key={`li-${bIdx}-${lIdx}`} className="flex items-start gap-2">
                    <span className="mt-2 h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] shrink-0" />
                    <span className="min-w-0">{renderInline(cleaned, `li-${bIdx}-${lIdx}`)}</span>
                  </li>
                );
              })}
            </ul>
          );
        }
        return (
          <p key={`p-${bIdx}`} className="break-words">
            {renderInline(block, `p-${bIdx}`)}
          </p>
        );
      })}
    </div>
  );
}

function loadByokFromSession(): ByokLlmConfig {
  if (typeof window === 'undefined') return { provider: 'none', apiKey: '', model: '' };
  try {
    const raw = window.sessionStorage.getItem(BYOK_STORAGE_KEY);
    if (!raw) return { provider: 'none', apiKey: '', model: '' };
    const parsed = JSON.parse(raw) as Partial<ByokLlmConfig>;
    return {
      provider: parsed.provider ?? 'none',
      apiKey: parsed.apiKey ?? '',
      model: parsed.model ?? '',
    };
  } catch {
    return { provider: 'none', apiKey: '', model: '' };
  }
}

// ============================================================================
// Sub-Component: Tool Call JSON Inspector Accordion
// ============================================================================

const ToolCallAccordion: React.FC<{ toolCalls: AgentToolCall[] }> = ({ toolCalls }) => {
  const [expanded, setExpanded] = useState(false);

  if (toolCalls.length === 0) return null;

  return (
    <div className="mt-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/75 overflow-hidden">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="w-full flex items-center justify-between gap-2 px-3 py-2 text-left hover:bg-[var(--bg-surface-3)]/50 transition-colors"
      >
        <div className="flex items-center gap-2 min-w-0 flex-wrap">
          <Terminal className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
          <span className="text-[11px] font-semibold text-[var(--text-secondary)]">
            查看工具调用 JSON (Tool Call Trace)
          </span>
          <div className="flex items-center gap-1.5 flex-wrap">
            {toolCalls.map((tc) => (
              <span
                key={tc.callId}
                className={cn(
                  'num-tabular inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] border',
                  tc.status === 'breach'
                    ? 'bg-[var(--risk-crimson-soft)] text-[var(--risk-crimson)] border-[color:color-mix(in_srgb,var(--risk-crimson)_30%,transparent)]'
                    : tc.status === 'warning'
                      ? 'bg-[var(--drift-amber-soft)] text-[var(--drift-amber)] border-[color:color-mix(in_srgb,var(--drift-amber)_30%,transparent)]'
                      : 'bg-[var(--bg-surface-2)] text-[var(--gold-primary)] border-[var(--border-subtle)]'
                )}
              >
                <Wrench className="h-2.5 w-2.5 shrink-0" />
                {tc.toolName}
                <span className="text-[var(--text-tertiary)]">{tc.durationMs}ms</span>
              </span>
            ))}
          </div>
        </div>
        <span className="shrink-0 text-[var(--text-tertiary)]">
          {expanded ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </span>
      </button>

      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1, transition: { duration: 0.22, ease: LUXURY_EASE } }}
            exit={{ height: 0, opacity: 0, transition: { duration: 0.16 } }}
            className="overflow-hidden border-t border-[var(--border-subtle)]"
          >
            <div className="p-3 space-y-3">
              {toolCalls.map((tc) => (
                <div
                  key={tc.callId}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-1)]/85 p-2.5 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <div className="flex items-center gap-2">
                      <code className="num-tabular text-xs font-semibold text-[var(--gold-bright)]">
                        {tc.toolName}()
                      </code>
                      <StatusBadge
                        tone={
                          tc.status === 'breach'
                            ? 'crimson'
                            : tc.status === 'warning'
                              ? 'amber'
                              : 'emerald'
                        }
                        size="xs"
                      >
                        {tc.status.toUpperCase()}
                      </StatusBadge>
                    </div>
                    <span className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                      {tc.callId} · {tc.durationMs} ms
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                    <div className="rounded-md bg-[var(--bg-inset)] p-2 border border-[var(--border-subtle)] overflow-x-auto">
                      <div className="micro-label mb-1">INPUTS</div>
                      <pre className="num-tabular text-[11px] leading-relaxed text-[var(--text-secondary)] whitespace-pre-wrap break-all">
                        {JSON.stringify(tc.inputs, null, 2)}
                      </pre>
                    </div>
                    <div className="rounded-md bg-[var(--bg-inset)] p-2 border border-[var(--border-subtle)] overflow-x-auto">
                      <div className="micro-label mb-1 text-[var(--gold-primary)]">OUTPUTS</div>
                      <pre className="num-tabular text-[11px] leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap break-all">
                        {JSON.stringify(tc.outputs, null, 2)}
                      </pre>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

// ============================================================================
// Sub-Component: Live 5-Agent Directed Topology Canvas
// ============================================================================

interface TopologyCanvasProps {
  steps: AgentStepEvent[];
  activeAgentId: AgentRole | null;
  activeStatusText: string;
  activeToolByAgent: Partial<Record<AgentRole, string>>;
  regimeAssessment: RegimeAssessment;
  vetoTriggered: boolean;
  isStreaming: boolean;
  totalDurationMs: number;
  selectedAgentFilter: AgentRole | 'all';
  onSelectAgent: (agentId: AgentRole | 'all') => void;
}

const AgentTopologyCanvas: React.FC<TopologyCanvasProps> = ({
  steps,
  activeAgentId,
  activeStatusText,
  activeToolByAgent,
  regimeAssessment,
  vetoTriggered,
  isStreaming,
  totalDurationMs,
  selectedAgentFilter,
  onSelectAgent,
}) => {
  const latestStepByAgent = useMemo(() => {
    const map: Partial<Record<AgentRole, AgentStepEvent>> = {};
    for (const s of steps) {
      map[s.agentId] = s;
    }
    return map;
  }, [steps]);

  const completedAgents = useMemo(() => new Set(steps.map((s) => s.agentId)), [steps]);

  const dominantMeta = REGIME_META[regimeAssessment.dominantRegime];

  // Segment activation states for luminous golden beams
  const edgeActive = [
    completedAgents.has('macro-agent'),
    completedAgents.has('quant-agent'),
    completedAgents.has('risk-agent') &&
      (completedAgents.has('execution-agent') || activeAgentId === 'execution-agent'),
    completedAgents.has('execution-agent'),
  ];

  const isVetoRevisingNow =
    isStreaming &&
    ((activeAgentId === 'risk-agent' && vetoTriggered) ||
      (activeAgentId === 'quant-agent' && steps.some((s) => s.verdict === 'VETO')));

  return (
    <GlassCard variant="elevated" padding="md" className="overflow-hidden">
      {/* Top Strip: Regime Probability Bar & Session Telemetry */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 pb-4 mb-4 border-b border-[var(--border-subtle)]">
        <div className="flex items-center gap-2.5 flex-wrap">
          <span className="micro-label text-[var(--gold-primary)] flex items-center gap-1.5">
            <Brain className="h-3.5 w-3.5" />
            5-AGENT DIRECTED TOPOLOGY
          </span>
          <StatusBadge tone={dominantMeta.tone} size="sm" dot pulse={isStreaming}>
            主导宏观体制：{dominantMeta.labelCn} ({regimeAssessment.dominantRegime})
          </StatusBadge>
          {vetoTriggered && (
            <StatusBadge tone="crimson" size="sm" icon={<AlertOctagon className="h-3 w-3" />}>
              VETO 触发回炉重算 ×1
            </StatusBadge>
          )}
          {selectedAgentFilter !== 'all' && (
            <button
              type="button"
              onClick={() => onSelectAgent('all')}
              className="inline-flex items-center gap-1 rounded-full bg-[var(--gold-wash)] border border-[var(--border-gold)] px-2 py-0.5 text-[11px] font-medium text-[var(--gold-bright)] hover:opacity-90"
            >
              筛选：{COUNCIL_AGENTS.find((a) => a.id === selectedAgentFilter)?.nameCn}
              <X className="h-3 w-3" />
            </button>
          )}
        </div>

        {/* 4-Regime Probability Micro-Bar */}
        <div className="flex items-center gap-3 flex-wrap">
          <div className="flex items-center gap-2 text-[11px] num-tabular">
            {(['EXPANSION', 'STAGFLATION', 'CRISIS', 'RECOVERY'] as MarketRegime[]).map((reg) => {
              const prob = regimeAssessment.probabilities[reg] ?? 0;
              const m = REGIME_META[reg];
              return (
                <span key={reg} className="inline-flex items-center gap-1 text-[var(--text-secondary)]">
                  <span
                    className="h-2 w-2 rounded-full shrink-0"
                    style={{ backgroundColor: m.color }}
                  />
                  <span className="hidden sm:inline">{m.labelCn}</span>
                  <span className="font-semibold text-[var(--text-primary)]">
                    {Math.round(prob * 100)}%
                  </span>
                </span>
              );
            })}
          </div>
          {totalDurationMs > 0 && !isStreaming && (
            <span className="num-tabular text-[11px] text-[var(--text-tertiary)] hidden xl:inline">
              耗时 {totalDurationMs} ms
            </span>
          )}
        </div>
      </div>

      {/* Desktop Directed Flow Beam Ribbon (SVG) + VETO Feedback Arc */}
      <div className="relative">
        <div className="hidden lg:block relative h-[84px] mb-1.5 select-none pointer-events-none">
          {/* Crisp HTML Overlay Label positioned cleanly ABOVE the VETO curve apex */}
          <div className="absolute left-[40%] -translate-x-1/2 top-0 z-10">
            <span
              className={cn(
                'inline-flex items-center gap-1 whitespace-nowrap rounded-full px-2.5 py-0.5 text-[10px] font-semibold border transition-all',
                vetoTriggered
                  ? 'bg-[var(--risk-crimson-soft)] text-[var(--risk-crimson)] border-[color:color-mix(in_srgb,var(--risk-crimson)_40%,transparent)] shadow-[0_0_16px_var(--risk-crimson-soft)]'
                  : 'bg-[var(--bg-surface-2)] text-[var(--text-tertiary)] border-[var(--border-subtle)]'
              )}
            >
              <RefreshCw className={cn('h-2.5 w-2.5', isVetoRevisingNow && 'animate-spin')} />
              VETO 驳回重算回路 (Risk → Quant Round 2)
            </span>
          </div>

          <svg
            viewBox="0 0 1000 84"
            preserveAspectRatio="none"
            className="w-full h-full overflow-visible"
            aria-hidden="true"
          >
            <defs>
              <linearGradient id="goldBeamGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="var(--gold-deep)" stopOpacity="0.4" />
                <stop offset="50%" stopColor="var(--gold-bright)" stopOpacity="0.95" />
                <stop offset="100%" stopColor="var(--gold-primary)" stopOpacity="0.7" />
              </linearGradient>
              <linearGradient id="vetoArcGrad" x1="100%" y1="0%" x2="0%" y2="0%">
                <stop offset="0%" stopColor="var(--risk-crimson)" stopOpacity="0.95" />
                <stop offset="50%" stopColor="var(--drift-amber)" stopOpacity="0.9" />
                <stop offset="100%" stopColor="var(--gold-primary)" stopOpacity="0.9" />
              </linearGradient>
              <marker
                id="arrowGold"
                viewBox="0 0 10 10"
                refX="7"
                refY="5"
                markerWidth="5"
                markerHeight="5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--gold-primary)" />
              </marker>
              <marker
                id="arrowCrimson"
                viewBox="0 0 10 10"
                refX="7"
                refY="5"
                markerWidth="5.5"
                markerHeight="5.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--risk-crimson)" />
              </marker>
            </defs>

            {/* Forward Beams between 5 nodes (centers at 100, 300, 500, 700, 900) */}
            {[
              { x1: 112, x2: 286, active: edgeActive[0] },
              { x1: 312, x2: 486, active: edgeActive[1] },
              { x1: 512, x2: 686, active: edgeActive[2] },
              { x1: 712, x2: 886, active: edgeActive[3] },
            ].map((seg, idx) => (
              <g key={`beam-${idx}`}>
                <line
                  x1={seg.x1}
                  y1={70}
                  x2={seg.x2}
                  y2={70}
                  stroke="var(--border-default)"
                  strokeWidth="1.5"
                  strokeDasharray="4 4"
                />
                {seg.active && (
                  <motion.line
                    x1={seg.x1}
                    y1={70}
                    x2={seg.x2}
                    y2={70}
                    stroke="url(#goldBeamGrad)"
                    strokeWidth="2.4"
                    markerEnd="url(#arrowGold)"
                    initial={{ pathLength: 0, opacity: 0.3 }}
                    animate={{ pathLength: 1, opacity: 1 }}
                    transition={{ duration: 0.45, ease: LUXURY_EASE }}
                  />
                )}
              </g>
            ))}

            {/* VETO Feedback Loop Arc: Risk (500) -> Quant (300), apex at y=39px well below pill */}
            <path
              d="M 495 64 C 462 31, 338 31, 305 64"
              fill="none"
              stroke={vetoTriggered ? 'url(#vetoArcGrad)' : 'var(--border-default)'}
              strokeWidth={vetoTriggered ? 2.4 : 1.2}
              strokeDasharray={vetoTriggered ? '6 3' : '4 5'}
              opacity={vetoTriggered ? 1 : 0.45}
              markerEnd={vetoTriggered ? 'url(#arrowCrimson)' : undefined}
            />
            {vetoTriggered && (
              <motion.path
                d="M 495 64 C 462 31, 338 31, 305 64"
                fill="none"
                stroke="var(--risk-crimson)"
                strokeWidth="3.2"
                strokeOpacity={isVetoRevisingNow ? 0.65 : 0.22}
                initial={{ pathLength: 0 }}
                animate={{ pathLength: 1 }}
                transition={{ duration: 0.65, ease: LUXURY_EASE }}
              />
            )}

            {/* Node anchor dots on baseline */}
            {[100, 300, 500, 700, 900].map((cx, idx) => {
              const id = COUNCIL_AGENTS[idx].id;
              const isAct = activeAgentId === id;
              const isDone = completedAgents.has(id);
              return (
                <circle
                  key={`anchor-${id}`}
                  cx={cx}
                  cy={70}
                  r={isAct ? 5.5 : 4}
                  fill={
                    isAct
                      ? 'var(--gold-bright)'
                      : isDone
                        ? 'var(--gold-primary)'
                        : 'var(--bg-surface-3)'
                  }
                  stroke={isAct || isDone ? 'var(--gold-bright)' : 'var(--border-default)'}
                  strokeWidth="1.5"
                />
              );
            })}
          </svg>
        </div>

        {/* 5 Autonomous Agent Glass Seat Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {COUNCIL_AGENTS.map((agent, idx) => {
            const Icon = agent.icon;
            const latestStep = latestStepByAgent[agent.id];
            const isThinking = activeAgentId === agent.id;
            const isCompleted = Boolean(latestStep);
            const isSelected = selectedAgentFilter === agent.id;
            const isVetoCard =
              agent.id === 'risk-agent' &&
              steps.some((s) => s.agentId === 'risk-agent' && s.verdict === 'VETO');

            const liveTool =
              activeToolByAgent[agent.id] ??
              latestStep?.toolCalls[0]?.toolName ??
              agent.defaultTool;

            const stanceBadge = latestStep
              ? getStanceBadge(latestStep.stance, latestStep.verdict)
              : isThinking
                ? { label: '实时推演中', tone: 'gold' as StatusTone }
                : { label: '待命', tone: 'neutral' as StatusTone };

            const confidence = deriveAgentConfidence(agent.id, latestStep, regimeAssessment);

            return (
              <motion.button
                key={agent.id}
                type="button"
                onClick={() =>
                  onSelectAgent(selectedAgentFilter === agent.id ? 'all' : agent.id)
                }
                whileHover={{ y: -2 }}
                transition={{ duration: 0.18 }}
                className={cn(
                  'relative text-left rounded-2xl p-3.5 border transition-all duration-200 overflow-hidden',
                  'bg-[var(--bg-surface-2)]/85 backdrop-blur-md',
                  isThinking
                    ? 'border-[var(--gold-bright)] ring-2 ring-[var(--gold-glow)] shadow-[0_0_28px_-8px_var(--gold-glow)]'
                    : isSelected
                      ? 'border-[var(--border-gold-strong)] bg-[var(--gold-wash)]/40'
                      : isVetoCard && latestStep?.verdict === 'VETO'
                        ? 'border-[color:color-mix(in_srgb,var(--risk-crimson)_55%,transparent)] shadow-[0_0_24px_-10px_var(--risk-crimson-soft)]'
                        : isCompleted
                          ? 'border-[var(--border-gold)]/70 hover:border-[var(--border-gold-strong)]'
                          : 'border-[var(--border-subtle)] opacity-75 hover:opacity-100'
                )}
              >
                {/* Top specular accent bar */}
                <div
                  className="absolute inset-x-4 top-0 h-[1.5px] opacity-80"
                  style={{
                    background: isThinking
                      ? 'var(--gold-gradient)'
                      : isVetoCard && latestStep?.verdict === 'VETO'
                        ? 'linear-gradient(90deg, transparent, var(--risk-crimson), transparent)'
                        : isCompleted
                          ? 'var(--sheen-top)'
                          : 'transparent',
                  }}
                />

                {/* Seat Header */}
                <div className="flex items-start justify-between gap-2 mb-2.5">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <div
                      className={cn(
                        'relative h-9 w-9 rounded-xl flex items-center justify-center shrink-0 border',
                        isThinking
                          ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-bright)]'
                          : 'bg-[var(--bg-surface-3)] border-[var(--border-subtle)]'
                      )}
                      style={{ color: isThinking ? undefined : agent.accentVar }}
                    >
                      {isThinking && (
                        <span className="absolute -inset-1 rounded-xl border border-[var(--gold-primary)] animate-ping opacity-40" />
                      )}
                      <Icon className="h-4 w-4 relative z-10" />
                    </div>
                    <div className="min-w-0">
                      <div className="flex items-center gap-1">
                        <span className="num-tabular text-[10px] font-semibold text-[var(--text-tertiary)]">
                          0{idx + 1}
                        </span>
                        <span className="text-[13px] font-semibold text-[var(--text-primary)] truncate">
                          {agent.nameCn}
                        </span>
                      </div>
                      <div className="text-[10px] text-[var(--text-tertiary)] truncate">
                        {agent.roleEn}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Stance + Confidence Row */}
                <div className="flex items-center justify-between gap-1.5 mb-2.5">
                  <StatusBadge
                    tone={stanceBadge.tone}
                    size="xs"
                    dot={isThinking || isCompleted}
                    pulse={isThinking}
                  >
                    {stanceBadge.label}
                  </StatusBadge>
                  <span className="num-tabular text-[11px] font-semibold text-[var(--text-secondary)]">
                    {confidence > 0 ? `置信 ${confidence}%` : '—'}
                  </span>
                </div>

                {/* Live Tool Call Pill */}
                <div className="rounded-lg bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-2 py-1.5 flex items-center gap-1.5 min-w-0">
                  <Wrench
                    className={cn(
                      'h-3 w-3 shrink-0',
                      isThinking
                        ? 'text-[var(--gold-bright)] animate-pulse'
                        : 'text-[var(--text-tertiary)]'
                    )}
                  />
                  <code className="num-tabular text-[10.5px] text-[var(--text-secondary)] truncate">
                    {liveTool}
                  </code>
                </div>
              </motion.button>
            );
          })}
        </div>

        {/* Live Stream Ticker Footer when active */}
        {isStreaming && activeStatusText && (
          <div className="mt-3 flex items-center gap-2 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] px-3.5 py-2 text-xs text-[var(--gold-bright)]">
            <Sparkles className="h-3.5 w-3.5 animate-pulse shrink-0" />
            <span className="truncate font-medium">{activeStatusText}</span>
          </div>
        )}
      </div>
    </GlassCard>
  );
};

// ============================================================================
// Main Page Component: AgentCouncilPage
// ============================================================================

export const AgentCouncilPage: React.FC = () => {
  const theme = useWealthStore((s) => s.theme);
  const currency = useWealthStore((s) => s.currency);
  const backendConnected = useWealthStore((s) => s.backendConnected);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const effectiveRiskScore = useWealthStore((s) => s.effectiveRiskScore);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const currentWeights = useWealthStore((s) => s.currentWeights);
  const targetWeights = useWealthStore((s) => s.targetWeights);
  const holdingsLots = useWealthStore((s) => s.holdingsLots);
  const marginalTaxRate = useWealthStore((s) => s.marginalTaxRate);
  const applyTargetWeights = useWealthStore((s) => s.applyTargetWeights);
  const submitUnifiedProposalFlow = useWealthStore((s) => s.submitUnifiedProposalFlow);
  const setActivePage = useWealthStore((s) => s.setActivePage);

  const persona = PERSONA_MAP[activePersonaId];

  // Command Strip State
  const [selectedPresetId, setSelectedPresetId] = useState<string>('stagflation');
  const [userPrompt, setUserPrompt] = useState<string>(MACRO_PRESETS[1].defaultPrompt);
  const [strictRiskAudit, setStrictRiskAudit] = useState<boolean>(true);

  // BYOK LLM Popover State
  const [byokOpen, setByokOpen] = useState<boolean>(false);
  const [byok, setByok] = useState<ByokLlmConfig>(() => loadByokFromSession());
  const [showApiKey, setShowApiKey] = useState<boolean>(false);
  const byokRef = useRef<HTMLDivElement | null>(null);

  // Build request helper
  const buildCommitteeRequest = useCallback(
    (overrides?: {
      presetId?: string;
      prompt?: string;
      strict?: boolean;
    }): CommitteeRunRequest => {
      const pid = overrides?.presetId ?? selectedPresetId;
      const preset = MACRO_PRESETS.find((p) => p.id === pid) ?? MACRO_PRESETS[0];
      return {
        personaId: activePersonaId,
        riskScore: effectiveRiskScore,
        totalCapitalCny: totalCapital,
        currentWeights,
        targetWeights,
        macroScenario: preset.apiScenario,
        userPrompt: (overrides?.prompt ?? userPrompt).trim() || preset.defaultPrompt,
        forceStrictRiskAudit: overrides?.strict ?? strictRiskAudit,
        marginalTaxRate,
        taxLots: holdingsLots.slice(0, 6).map((lt) => ({
          lotId: lt.id,
          assetId: lt.assetId,
          ticker: lt.ticker,
          costBasisCny: lt.costBasisCny,
          currentValueCny: lt.currentValueCny,
        })),
        llmConfig: {
          provider: byok.provider,
          model: byok.model?.trim() || null,
        },
      };
    },
    [
      activePersonaId,
      effectiveRiskScore,
      totalCapital,
      currentWeights,
      targetWeights,
      selectedPresetId,
      userPrompt,
      strictRiskAudit,
      marginalTaxRate,
      holdingsLots,
      byok.provider,
      byok.model,
    ]
  );

  // Immediate Rich Initial Showcase (zero blank screen on first paint / screenshot!)
  const [initialRun] = useState<CommitteeRunResponse>(() =>
    runLocalAgentCommittee({
      personaId: activePersonaId,
      riskScore: effectiveRiskScore,
      totalCapitalCny: totalCapital,
      currentWeights,
      targetWeights,
      macroScenario: 'stagflation',
      userPrompt: MACRO_PRESETS[1].defaultPrompt,
      forceStrictRiskAudit: true,
      marginalTaxRate,
      taxLots: holdingsLots.slice(0, 6).map((lt) => ({
        lotId: lt.id,
        assetId: lt.assetId,
        ticker: lt.ticker,
        costBasisCny: lt.costBasisCny,
        currentValueCny: lt.currentValueCny,
      })),
    })
  );

  // Live War Room Streaming State
  const [steps, setSteps] = useState<AgentStepEvent[]>(initialRun.steps);
  const [consensus, setConsensus] = useState<CommitteeConsensus | null>(initialRun.finalConsensus);
  const [regimeAssessment, setRegimeAssessment] = useState<RegimeAssessment>(
    initialRun.regimeAssessment
  );
  const [engineSource, setEngineSource] = useState<EngineSource>(
    backendConnected ? 'python-backend' : initialRun.engineSource
  );
  const [councilMode, setCouncilMode] = useState<'deterministic-quant' | 'llm-enhanced'>(
    initialRun.mode
  );
  const [vetoTriggered, setVetoTriggered] = useState<boolean>(initialRun.vetoTriggered);
  const [totalDurationMs, setTotalDurationMs] = useState<number>(initialRun.totalDurationMs);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [activeAgentId, setActiveAgentId] = useState<AgentRole | null>(null);
  const [activeStatusText, setActiveStatusText] = useState<string>('');
  const [activeToolByAgent, setActiveToolByAgent] = useState<Partial<Record<AgentRole, string>>>(
    {}
  );
  const [selectedAgentFilter, setSelectedAgentFilter] = useState<AgentRole | 'all'>('all');
  const [onlyVetoRounds, setOnlyVetoRounds] = useState<boolean>(false);
  const [appliedTicketId, setAppliedTicketId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const hasHydratedBackendRef = useRef<boolean>(false);

  // Close BYOK popover on outside click / Esc
  useEffect(() => {
    if (!byokOpen) return;
    const handleOutside = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent) {
        if (e.key === 'Escape') setByokOpen(false);
        return;
      }
      if (byokRef.current && !byokRef.current.contains(e.target as Node)) {
        setByokOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleOutside);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleOutside);
    };
  }, [byokOpen]);

  // Persist BYOK to sessionStorage only (never localStorage/logs)
  useEffect(() => {
    if (typeof window === 'undefined') return;
    try {
      window.sessionStorage.setItem(BYOK_STORAGE_KEY, JSON.stringify(byok));
    } catch {
      // Ignore storage quota errors
    }
  }, [byok]);

  // Silently hydrate from Python SciPy backend once on mount if backend is online
  useEffect(() => {
    if (!backendConnected || hasHydratedBackendRef.current) return;
    hasHydratedBackendRef.current = true;
    let cancelled = false;

    const req = buildCommitteeRequest();
    runAgentCommitteeApi(req, byok.provider !== 'none' ? byok : undefined)
      .then((res) => {
        if (cancelled) return;
        setSteps(res.steps);
        setConsensus(res.finalConsensus);
        setRegimeAssessment(res.regimeAssessment);
        setEngineSource(res.engineSource);
        setCouncilMode(res.mode);
        setVetoTriggered(res.vetoTriggered);
        setTotalDurationMs(res.totalDurationMs);
      })
      .catch(() => {
        // Keep initial showcase seamlessly
      });

    return () => {
      cancelled = true;
    };
  }, [backendConnected, buildCommitteeRequest, byok]);

  // Cleanup any in-flight SSE stream on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  // Re-run smoothly when persona changes so numbers stay grounded in active client
  const prevPersonaRef = useRef(activePersonaId);
  useEffect(() => {
    if (prevPersonaRef.current === activePersonaId) return;
    prevPersonaRef.current = activePersonaId;
    const fresh = runLocalAgentCommittee(buildCommitteeRequest());
    setSteps(fresh.steps);
    setConsensus(fresh.finalConsensus);
    setRegimeAssessment(fresh.regimeAssessment);
    setVetoTriggered(fresh.vetoTriggered);
    setTotalDurationMs(fresh.totalDurationMs);
    setAppliedTicketId(null);
  }, [activePersonaId, buildCommitteeRequest]);

  // Trigger Live SSE Multi-Agent Committee Stream
  const handleConveneCommittee = useCallback(
    async (overrides?: { presetId?: string; prompt?: string; strict?: boolean }) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const req = buildCommitteeRequest(overrides);
      setIsStreaming(true);
      setSteps([]);
      setConsensus(null);
      setVetoTriggered(false);
      setActiveAgentId('macro-agent');
      setActiveStatusText('正在召集五智能体投研委员会，建立实时 SSE 推演通道...');
      setActiveToolByAgent({});
      setSelectedAgentFilter('all');
      setOnlyVetoRounds(false);
      setAppliedTicketId(null);

      try {
        const res = await streamAgentCommittee(
          req,
          (evt: CommitteeStreamEvent) => {
            if (evt.type === 'session_start') {
              setRegimeAssessment(evt.data.regimeAssessment);
              setEngineSource(evt.data.engineSource);
              setCouncilMode(evt.data.mode);
            } else if (evt.type === 'agent_thinking') {
              setActiveAgentId(evt.data.agentId);
              setActiveStatusText(evt.data.statusCn);
            } else if (evt.type === 'tool_call') {
              setActiveToolByAgent((prev) => ({
                ...prev,
                [evt.data.agentId]: evt.data.toolCall.toolName,
              }));
            } else if (evt.type === 'agent_step') {
              const step = evt.data;
              setSteps((prev) => [...prev, step]);
              if (step.verdict === 'VETO') {
                setVetoTriggered(true);
              }
            } else if (evt.type === 'consensus') {
              setConsensus(evt.data);
            } else if (evt.type === 'done') {
              setTotalDurationMs(evt.data.totalDurationMs);
              setVetoTriggered(evt.data.vetoTriggered);
              setEngineSource(evt.data.engineSource);
            }
          },
          {
            byok: byok.provider !== 'none' && byok.apiKey?.trim() ? byok : undefined,
            signal: controller.signal,
            localStepDelayMs: 220,
          }
        );

        setEngineSource(res.engineSource);
        setCouncilMode(res.mode);
        setTotalDurationMs(res.totalDurationMs);
        toast.success('五智能体投研委员会推演完成', {
          description: res.vetoTriggered
            ? `风控官触发 VETO 驳回并完成 Round 2 约束重算，CIO 已签发可执行配置票据 (${res.finalConsensus.executableTicket.ticketId})。`
            : `全流程通过风控适当性校验，CIO 已签发可执行配置票据 (${res.finalConsensus.executableTicket.ticketId})。`,
        });
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          toast.info('已中止当前投委会实时推演');
        }
      } finally {
        setIsStreaming(false);
        setActiveAgentId(null);
        setActiveStatusText('');
      }
    },
    [buildCommitteeRequest, byok]
  );

  const handleStopStream = () => {
    abortRef.current?.abort();
  };

  const handleSelectPreset = (preset: ScenarioPresetItem) => {
    setSelectedPresetId(preset.id);
    setUserPrompt(preset.defaultPrompt);
  };

  const handleApplyConsensus = async () => {
    if (!consensus) return;
    const flow = await submitUnifiedProposalFlow({
      reason: `投研讨论采纳投委会决议 ${consensus.executableTicket.ticketId}（非实盘交易）`,
    });
    if (!flow.ok) {
      toast.error('未通过统一提案审核确认流程，禁止旁路采纳', {
        description: flow.messageCn,
      });
      return;
    }
    applyTargetWeights(
      consensus.executableTicket.targetWeights,
      consensus.recommendedEngine
    );
    setAppliedTicketId(consensus.executableTicket.ticketId);
    toast.success('已通过审核确认并采纳投委会决议（非实盘交易）', {
      description: `${flow.messageCn} · 策略 ${consensus.recommendedEngine.toUpperCase()}（预期年化 ${formatPercent(consensus.postMetrics.expectedReturn)} · 夏普 ${consensus.postMetrics.sharpe.toFixed(2)}）`,
    });
  };

  // Filtered steps for Debate Timeline
  const visibleSteps = useMemo(() => {
    return steps.filter((step) => {
      if (onlyVetoRounds && step.verdict !== 'VETO' && !(step.agentId === 'quant-agent' && step.round >= 2)) {
        return false;
      }
      if (selectedAgentFilter !== 'all' && step.agentId !== selectedAgentFilter) {
        return false;
      }
      return true;
    });
  }, [steps, onlyVetoRounds, selectedAgentFilter]);

  // Initial candidate step (w_0) vs revised step (w_rev) for Quant revision comparison
  const initialQuantStep = useMemo(
    () => steps.find((s) => s.agentId === 'quant-agent' && s.round === 1),
    [steps]
  );

  // Weight delta table rows
  const weightDeltaRows = useMemo(() => {
    if (!consensus) return [];
    return ASSETS.map((asset) => {
      const curr = currentWeights[asset.id] ?? 0;
      const prop = consensus.recommendedWeights[asset.id] ?? 0;
      const delta = prop - curr;
      return {
        asset,
        curr,
        prop,
        delta,
      };
    }).sort((a, b) => Math.max(b.curr, b.prop) - Math.max(a.curr, a.prop));
  }, [consensus, currentWeights]);

  const byokActive = byok.provider !== 'none' && Boolean(byok.apiKey?.trim());
  const isPythonLive = engineSource === 'python-backend';

  return (
    <div className="space-y-5 sm:space-y-6 pb-8">
      {/* Page Editorial Header */}
      <SectionHeader
        editorial
        eyebrow="AURELIA MULTI-AGENT INVESTMENT COMMITTEE"
        title="五智能体投研指挥室"
        subtitle={`瑞士私行制衡机制 · 当前受托客户：${persona.nameCn}（${riskDnaResult.tierCode} ${riskDnaResult.tierNameCn} · ${formatMoney(totalCapital, currency, true)}）`}
        badge={
          <div className="flex items-center gap-2 flex-wrap">
            <StatusBadge
              tone={isPythonLive ? 'emerald' : 'gold'}
              size="sm"
              dot
              pulse={isPythonLive}
            >
              {isPythonLive
                ? 'Python FastAPI + SciPy 多智能体引擎'
                : 'Local Quant 多智能体内核'}
            </StatusBadge>
            <StatusBadge tone={byokActive ? 'sapphire' : 'neutral'} size="sm">
              {byokActive
                ? `BYOK LLM: ${byok.provider.toUpperCase()}`
                : councilMode === 'llm-enhanced'
                  ? 'LLM 深度润色已启用'
                  : 'Tool-First 确定性零幻觉'}
            </StatusBadge>
          </div>
        }
      />

      {/* Top Command Strip */}
      <GlassCard variant="gold-accent" padding="md" className="relative z-20">
        <div className="space-y-4">
          {/* Row 1: Macro Scenario Preset Selector + Controls */}
          <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-3">
            <div className="space-y-1.5 min-w-0">
              <div className="micro-label text-[var(--gold-primary)]">
                MACRO SCENARIO PRESETS · 宏观议题预设
              </div>
              <div className="flex items-center gap-1.5 flex-wrap">
                {MACRO_PRESETS.map((preset) => {
                  const active = selectedPresetId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleSelectPreset(preset)}
                      className={cn(
                        'inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium border transition-all',
                        active
                          ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-bright)] shadow-[0_0_16px_-6px_var(--gold-glow)]'
                          : 'bg-[var(--bg-surface-2)]/80 border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)] hover:text-[var(--text-primary)]'
                      )}
                    >
                      <span
                        className={cn(
                          'h-1.5 w-1.5 rounded-full',
                          active ? 'bg-[var(--gold-bright)]' : 'bg-[var(--text-tertiary)]'
                        )}
                      />
                      {preset.labelCn}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Right Controls: Risk Audit Mode Toggle + BYOK Popover */}
            <div className="flex items-center gap-2.5 flex-wrap shrink-0">
              {/* Risk Audit Mode Segmented Toggle */}
              <div
                className="inline-flex items-center rounded-xl bg-[var(--bg-inset)] p-1 border border-[var(--border-subtle)]"
                role="group"
                aria-label="风控审计严格程度"
              >
                <button
                  type="button"
                  onClick={() => setStrictRiskAudit(false)}
                  className={cn(
                    'px-2.5 py-1 rounded-lg text-[11px] font-medium transition-all',
                    !strictRiskAudit
                      ? 'bg-[var(--bg-surface-2)] text-[var(--text-primary)] shadow-sm border border-[var(--border-default)]'
                      : 'text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]'
                  )}
                >
                  标准风控
                </button>
                <button
                  type="button"
                  onClick={() => setStrictRiskAudit(true)}
                  className={cn(
                    'px-2.5 py-1 rounded-lg text-[11px] font-medium transition-all flex items-center gap-1',
                    strictRiskAudit
                      ? 'bg-[var(--risk-crimson-soft)] text-[var(--risk-crimson)] border border-[color:color-mix(in_srgb,var(--risk-crimson)_36%,transparent)]'
                      : 'text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]'
                  )}
                >
                  <ShieldAlert className="h-3 w-3" />
                  严格风控 · 易触发 VETO 复议
                </button>
              </div>

              {/* BYOK LLM Settings Popover */}
              <div ref={byokRef} className="relative">
                <GoldButton
                  variant="secondary"
                  size="sm"
                  leftIcon={<KeyRound className="h-3.5 w-3.5 text-[var(--gold-primary)]" />}
                  rightIcon={<Settings2 className="h-3 w-3 opacity-70" />}
                  onClick={() => setByokOpen((v) => !v)}
                  aria-expanded={byokOpen}
                >
                  {byokActive ? `BYOK · ${byok.provider.toUpperCase()}` : 'BYOK LLM 设置'}
                </GoldButton>

                <AnimatePresence>
                  {byokOpen && (
                    <motion.div
                      initial={{ opacity: 0, y: 8, scale: 0.98 }}
                      animate={{ opacity: 1, y: 0, scale: 1, transition: { duration: 0.18, ease: LUXURY_EASE } }}
                      exit={{ opacity: 0, y: 6, scale: 0.98, transition: { duration: 0.14 } }}
                      className="absolute right-0 mt-2 w-[320px] sm:w-[360px] max-w-[calc(100vw-2rem)] z-50 rounded-2xl bg-[var(--bg-glass-elevated)] backdrop-blur-xl border border-[var(--border-gold)] shadow-[var(--shadow-float)] p-4 space-y-3.5"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="micro-label text-[var(--gold-primary)]">
                            OPTIONAL BYOK LLM ADAPTER
                          </div>
                          <h4 className="text-sm font-semibold text-[var(--text-primary)] mt-0.5">
                            自定义大模型叙事增强（可选）
                          </h4>
                        </div>
                        <button
                          type="button"
                          onClick={() => setByokOpen(false)}
                          className="p-1 rounded-lg text-[var(--text-tertiary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-surface-3)]"
                          aria-label="关闭 BYOK 设置"
                        >
                          <X className="h-4 w-4" />
                        </button>
                      </div>

                      <div className="space-y-2">
                        <label className="block text-[11px] font-medium text-[var(--text-secondary)]">
                          推理增强提供方 (Provider)
                        </label>
                        <select
                          value={byok.provider}
                          onChange={(e) => {
                            const provider = e.target.value as LlmProvider;
                            const opt = LLM_PROVIDER_OPTIONS.find((o) => o.id === provider);
                            setByok((prev) => ({
                              ...prev,
                              provider,
                              model:
                                provider === 'none'
                                  ? ''
                                  : prev.model || opt?.placeholderModel || '',
                            }));
                          }}
                          className="w-full rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--border-gold-strong)] outline-none"
                        >
                          {LLM_PROVIDER_OPTIONS.map((opt) => (
                            <option key={opt.id} value={opt.id}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </div>

                      {byok.provider !== 'none' && (
                        <>
                          <div className="space-y-1.5">
                            <label className="block text-[11px] font-medium text-[var(--text-secondary)]">
                              API Key（仅存于当前浏览器会话内存，不落盘）
                            </label>
                            <div className="relative">
                              <input
                                type={showApiKey ? 'text' : 'password'}
                                value={byok.apiKey ?? ''}
                                onChange={(e) =>
                                  setByok((prev) => ({ ...prev, apiKey: e.target.value }))
                                }
                                placeholder="sk-... / AIza..."
                                className="num-tabular w-full rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] pl-3 pr-9 py-2 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--border-gold-strong)] outline-none"
                              />
                              <button
                                type="button"
                                onClick={() => setShowApiKey((v) => !v)}
                                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[var(--text-tertiary)] hover:text-[var(--text-primary)]"
                                aria-label="切换密钥可见性"
                              >
                                {showApiKey ? (
                                  <EyeOff className="h-3.5 w-3.5" />
                                ) : (
                                  <Eye className="h-3.5 w-3.5" />
                                )}
                              </button>
                            </div>
                          </div>

                          <div className="space-y-1.5">
                            <label className="block text-[11px] font-medium text-[var(--text-secondary)]">
                              模型标识 (Model ID)
                            </label>
                            <input
                              type="text"
                              value={byok.model ?? ''}
                              onChange={(e) =>
                                setByok((prev) => ({ ...prev, model: e.target.value }))
                              }
                              placeholder={
                                LLM_PROVIDER_OPTIONS.find((o) => o.id === byok.provider)
                                  ?.placeholderModel
                              }
                              className="num-tabular w-full rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] px-3 py-2 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--border-gold-strong)] outline-none"
                            />
                          </div>
                        </>
                      )}

                      <div className="rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] p-2.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                        <strong className="text-[var(--gold-bright)]">防幻觉保障：</strong>
                        全部权重、夏普、VETO 判定与滑点均由量化求解器确定性实算；无 API Key 即可 100% 完整运行。
                      </div>

                      <div className="flex items-center justify-between pt-1">
                        <button
                          type="button"
                          onClick={() => setByok({ provider: 'none', apiKey: '', model: '' })}
                          className="text-[11px] text-[var(--text-tertiary)] hover:text-[var(--risk-crimson)] transition-colors"
                        >
                          重置为免密钥默认
                        </button>
                        <GoldButton size="xs" onClick={() => setByokOpen(false)}>
                          保存并关闭
                        </GoldButton>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>
          </div>

          {/* Row 2: Custom Directive Input + Primary Convene CTA */}
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2.5">
            <div className="relative flex-1 min-w-0">
              <Sparkles className="h-4 w-4 text-[var(--gold-primary)] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={userPrompt}
                onChange={(e) => setUserPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !isStreaming) {
                    void handleConveneCommittee();
                  }
                }}
                placeholder="输入定制投研议题，例如：当前科技仓位偏高且担心滞胀，请审议调仓与避险方案..."
                className="w-full h-11 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] focus:border-[var(--border-gold-strong)] pl-10 pr-4 text-xs sm:text-[13px] text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] outline-none transition-colors"
              />
            </div>

            {isStreaming ? (
              <GoldButton
                variant="danger"
                size="lg"
                leftIcon={<Square className="h-3.5 w-3.5 fill-current" />}
                onClick={handleStopStream}
                className="shrink-0"
              >
                中止实时推演
              </GoldButton>
            ) : (
              <GoldButton
                variant="primary"
                size="lg"
                leftIcon={<Play className="h-3.5 w-3.5 fill-current" />}
                onClick={() => void handleConveneCommittee()}
                className="shrink-0"
              >
                召集团队投委会实时推演
              </GoldButton>
            )}
          </div>
        </div>
      </GlassCard>

      {/* Live 5-Agent Directed Topology Canvas */}
      <AgentTopologyCanvas
        steps={steps}
        activeAgentId={activeAgentId}
        activeStatusText={activeStatusText}
        activeToolByAgent={activeToolByAgent}
        regimeAssessment={regimeAssessment}
        vetoTriggered={vetoTriggered}
        isStreaming={isStreaming}
        totalDurationMs={totalDurationMs}
        selectedAgentFilter={selectedAgentFilter}
        onSelectAgent={setSelectedAgentFilter}
      />

      {/* Main War Room Split Grid: 7 cols Debate Timeline | 5 cols CIO Consensus Memo & Ticket */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* LEFT 7 COLS: Streaming Debate Timeline & Tool Call Inspector */}
        <div className="xl:col-span-7 space-y-4 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex items-center gap-2">
              <h3 className="text-[15px] font-semibold text-[var(--text-primary)]">
                实时多空辩论与量化工具调用时间线
              </h3>
              <StatusBadge tone="neutral" size="xs" className="num-tabular">
                {visibleSteps.length} / {steps.length} 条记录
              </StatusBadge>
            </div>

            <div className="flex items-center gap-1.5 flex-wrap">
              <button
                type="button"
                onClick={() => {
                  setOnlyVetoRounds(false);
                  setSelectedAgentFilter('all');
                }}
                className={cn(
                  'rounded-lg px-2.5 py-1 text-[11px] font-medium border transition-colors',
                  !onlyVetoRounds && selectedAgentFilter === 'all'
                    ? 'bg-[var(--gold-wash)] border-[var(--border-gold)] text-[var(--gold-bright)]'
                    : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                )}
              >
                全部轮次
              </button>
              {vetoTriggered && (
                <button
                  type="button"
                  onClick={() => setOnlyVetoRounds((v) => !v)}
                  className={cn(
                    'rounded-lg px-2.5 py-1 text-[11px] font-medium border transition-colors',
                    onlyVetoRounds
                      ? 'bg-[var(--risk-crimson-soft)] border-[color:color-mix(in_srgb,var(--risk-crimson)_40%,transparent)] text-[var(--risk-crimson)]'
                      : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--risk-crimson)]'
                  )}
                >
                  聚焦 VETO 与修订
                </button>
              )}
            </div>
          </div>

          {/* Debate Cards Stack */}
          <div className="space-y-3.5">
            <AnimatePresence initial={false}>
              {visibleSteps.map((step) => {
                const agentMeta =
                  COUNCIL_AGENTS.find((a) => a.id === step.agentId) ?? COUNCIL_AGENTS[0];
                const AgentIcon = agentMeta.icon;
                const roundBadge = getRoundBadgeLabel(step);
                const stanceBadge = getStanceBadge(step.stance, step.verdict);
                const isVeto = step.verdict === 'VETO';
                const isRevision = step.agentId === 'quant-agent' && step.round >= 2;

                return (
                  <motion.div
                    key={`${step.stepIndex}-${step.agentId}-${step.round}`}
                    initial={{ opacity: 0, y: 12 }}
                    animate={{
                      opacity: 1,
                      y: 0,
                      transition: { duration: 0.28, ease: LUXURY_EASE },
                    }}
                    exit={{ opacity: 0, y: -6 }}
                  >
                    <GlassCard
                      variant={isVeto ? 'elevated' : 'interactive'}
                      padding="md"
                      className={cn(
                        'transition-all',
                        isVeto &&
                          'border-[color:color-mix(in_srgb,var(--risk-crimson)_52%,transparent)] bg-[color:color-mix(in_srgb,var(--risk-crimson)_5%,var(--bg-surface-2))]',
                        isRevision &&
                          'border-[var(--border-gold-strong)] bg-[color:color-mix(in_srgb,var(--gold-primary)_4%,var(--bg-surface-2))]'
                      )}
                    >
                      {/* Step Header */}
                      <div className="flex flex-wrap items-start justify-between gap-2.5 mb-2.5">
                        <div className="flex items-center gap-2.5 min-w-0">
                          <div
                            className="h-9 w-9 rounded-xl flex items-center justify-center shrink-0 bg-[var(--bg-surface-3)] border border-[var(--border-subtle)]"
                            style={{ color: isVeto ? 'var(--risk-crimson)' : agentMeta.accentVar }}
                          >
                            <AgentIcon className="h-4 w-4" />
                          </div>
                          <div className="min-w-0">
                            <div className="flex items-center gap-2 flex-wrap">
                              <span className="text-sm font-semibold text-[var(--text-primary)]">
                                {step.agentNameCn}
                              </span>
                              <span className="text-[11px] text-[var(--text-tertiary)] hidden sm:inline">
                                {step.agentRoleEn}
                              </span>
                            </div>
                            <div className="flex items-center gap-1.5 mt-0.5 flex-wrap">
                              <StatusBadge tone={roundBadge.tone} size="xs">
                                {roundBadge.label}
                              </StatusBadge>
                              <StatusBadge tone={stanceBadge.tone} size="xs" dot>
                                {stanceBadge.label}
                              </StatusBadge>
                            </div>
                          </div>
                        </div>

                        <span className="num-tabular text-[11px] text-[var(--text-tertiary)] shrink-0">
                          STEP #{String(step.stepIndex).padStart(2, '0')} ·{' '}
                          {step.timestamp.slice(11, 19)}
                        </span>
                      </div>

                      {/* Headline */}
                      <h4
                        className={cn(
                          'text-[14px] font-semibold leading-snug mb-2',
                          isVeto ? 'text-[var(--risk-crimson)]' : 'text-[var(--text-primary)]'
                        )}
                      >
                        {sanitizeInstitutionalLine(step.headlineCn)}
                      </h4>

                      {/* Institutional Reasoning Narrative */}
                      {renderFormattedReasoning(step.reasoningCn)}

                      {/* VETO Breach Alert Box + Binding Constraints */}
                      {isVeto && step.vetoReasonsCn && step.vetoReasonsCn.length > 0 && (
                        <div className="mt-3 rounded-xl border border-[color:color-mix(in_srgb,var(--risk-crimson)_40%,transparent)] bg-[var(--risk-crimson-soft)] p-3 space-y-2">
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--risk-crimson)]">
                            <AlertOctagon className="h-3.5 w-3.5 shrink-0" />
                            风控硬红线越界清单（强制驳回量化官重算）
                          </div>
                          <ul className="space-y-1 text-xs text-[var(--text-primary)]">
                            {step.vetoReasonsCn.map((reason, idx) => (
                              <li key={`veto-r-${idx}`} className="flex items-start gap-2">
                                <span className="num-tabular text-[10px] font-bold text-[var(--risk-crimson)] mt-0.5">
                                  0{idx + 1}
                                </span>
                                <span>{sanitizeInstitutionalLine(reason)}</span>
                              </li>
                            ))}
                          </ul>
                          {step.bindingConstraints && (
                            <div className="pt-2 border-t border-[color:color-mix(in_srgb,var(--risk-crimson)_24%,transparent)] flex flex-wrap items-center gap-1.5">
                              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-secondary)] mr-1">
                                下发紧缩约束:
                              </span>
                              {Object.entries(step.bindingConstraints).map(([k, v]) => (
                                <span
                                  key={k}
                                  className="num-tabular rounded-md bg-[var(--bg-surface-2)]/90 border border-[var(--border-default)] px-2 py-0.5 text-[10.5px] text-[var(--text-primary)]"
                                >
                                  {k}: {v < 1 ? `${(v * 100).toFixed(1)}%` : v}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      )}

                      {/* Quant Revision Pre vs Post Weight Shift Highlights */}
                      {isRevision &&
                        step.candidateWeights &&
                        initialQuantStep?.candidateWeights && (
                          <div className="mt-3 rounded-xl border border-[var(--border-gold)] bg-[var(--gold-wash)]/55 p-3">
                            <div className="flex items-center justify-between gap-2 mb-2">
                              <span className="text-[11px] font-semibold text-[var(--gold-bright)] flex items-center gap-1.5">
                                <RefreshCw className="h-3 w-3" />
                                Round 2 约束重算：核心资产权重调整（修正前 w₀ → 修正后 w_rev）
                              </span>
                            </div>
                            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                              {(['US_TECH', 'US_BOND', 'CN_BOND', 'GOLD'] as AssetId[]).map(
                                (id) => {
                                  const before = initialQuantStep.candidateWeights?.[id] ?? 0;
                                  const after = step.candidateWeights?.[id] ?? 0;
                                  const diff = after - before;
                                  const asset = ASSET_MAP[id];
                                  return (
                                    <div
                                      key={`rev-${id}`}
                                      className="rounded-lg bg-[var(--bg-surface-2)]/85 border border-[var(--border-subtle)] px-2.5 py-1.5"
                                    >
                                      <div className="text-[10px] text-[var(--text-tertiary)] truncate">
                                        {asset.shortNameCn} ({asset.ticker})
                                      </div>
                                      <div className="num-tabular text-xs font-semibold text-[var(--text-primary)] mt-0.5">
                                        {(before * 100).toFixed(1)}% → {(after * 100).toFixed(1)}%
                                      </div>
                                      <div
                                        className={cn(
                                          'num-tabular text-[10px] font-medium',
                                          diff > 0.001
                                            ? 'text-[var(--alpha-emerald)]'
                                            : diff < -0.001
                                              ? 'text-[var(--risk-crimson)]'
                                              : 'text-[var(--text-tertiary)]'
                                        )}
                                      >
                                        {diff >= 0 ? '+' : ''}
                                        {(diff * 100).toFixed(1)}%
                                      </div>
                                    </div>
                                  );
                                }
                              )}
                            </div>
                          </div>
                        )}

                      {/* Quantitative KPI Pills */}
                      {step.keyMetrics.length > 0 && (
                        <div className="mt-3 flex flex-wrap items-center gap-2">
                          {step.keyMetrics.map((m, mIdx) => (
                            <div
                              key={`km-${step.stepIndex}-${mIdx}`}
                              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--bg-surface-3)]/85 border border-[var(--border-subtle)] px-2.5 py-1"
                            >
                              <span className="text-[11px] text-[var(--text-tertiary)]">
                                {m.labelCn}
                              </span>
                              <span
                                className={cn(
                                  'num-tabular text-xs font-semibold',
                                  m.tone === 'gold'
                                    ? 'text-[var(--gold-bright)]'
                                    : m.tone === 'emerald'
                                      ? 'text-[var(--alpha-emerald)]'
                                      : m.tone === 'crimson'
                                        ? 'text-[var(--risk-crimson)]'
                                        : m.tone === 'sapphire'
                                          ? 'text-[var(--analytics-sapphire)]'
                                          : 'text-[var(--text-primary)]'
                                )}
                              >
                                {m.value}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}

                      {/* Expandable Tool Call JSON Trace */}
                      <ToolCallAccordion toolCalls={step.toolCalls} />
                    </GlassCard>
                  </motion.div>
                );
              })}
            </AnimatePresence>

            {/* Live Thinking Skeleton Card while streaming */}
            {isStreaming && (
              <GlassCard variant="gold-accent" padding="md">
                <div className="flex items-center gap-3">
                  <div className="h-9 w-9 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center">
                    <Sparkles className="h-4 w-4 text-[var(--gold-bright)] animate-pulse" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-semibold text-[var(--gold-bright)]">
                      {activeStatusText || '智能体正在调用量化求解器与风控引擎...'}
                    </div>
                    <div className="mt-1.5 h-1.5 w-full max-w-md rounded-full bg-[var(--bg-inset)] overflow-hidden">
                      <motion.div
                        className="h-full rounded-full"
                        style={{ background: 'var(--gold-gradient)' }}
                        initial={{ x: '-60%', width: '45%' }}
                        animate={{ x: '180%' }}
                        transition={{ repeat: Infinity, duration: 1.25, ease: 'easeInOut' }}
                      />
                    </div>
                  </div>
                </div>
              </GlassCard>
            )}
          </div>
        </div>

        {/* RIGHT 5 COLS: CIO Consensus Memo & Executable Ticket Rail */}
        <div className="xl:col-span-5 xl:sticky xl:top-20 space-y-4 min-w-0">
          {consensus ? (
            <GlassCard variant="gold-accent" padding="lg" className="space-y-4">
              {/* Verdict Header */}
              <div className="space-y-2 pb-3.5 border-b border-[var(--border-subtle)]">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <span className="micro-label text-[var(--gold-primary)] flex items-center gap-1.5">
                    <FileCheck2 className="h-3.5 w-3.5" />
                    CIO CONSENSUS MEMO &amp; TICKET
                  </span>
                  <StatusBadge
                    tone={
                      consensus.verdict === 'APPROVED'
                        ? 'emerald'
                        : consensus.verdict === 'APPROVED_WITH_CONDITIONS'
                          ? 'gold'
                          : 'crimson'
                    }
                    size="sm"
                    dot
                  >
                    {consensus.verdict}
                  </StatusBadge>
                </div>

                <h3 className="font-editorial text-xl font-semibold text-[var(--text-primary)] leading-snug">
                  {consensus.memoTitleCn}
                </h3>

                <div className="flex items-center gap-2 flex-wrap text-[11px] text-[var(--text-tertiary)] num-tabular">
                  <span>票据号：{consensus.executableTicket.ticketId}</span>
                  <span>·</span>
                  <span>推荐引擎：{consensus.recommendedEngine.toUpperCase()}</span>
                  <span>·</span>
                  <span>拆单 {consensus.executionSummary.orderCount} 笔</span>
                </div>
              </div>

              {/* Executive Summary & Bull vs Bear */}
              <div className="space-y-2.5">
                <div className="rounded-xl bg-[var(--bg-inset)]/75 border border-[var(--border-subtle)] p-3">
                  <div className="micro-label mb-1 text-[var(--gold-primary)]">
                    EXECUTIVE SUMMARY · 投委会核心决议
                  </div>
                  {renderFormattedReasoning(consensus.executiveSummaryCn)}
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-3)]/55 border border-[var(--border-subtle)] p-3">
                  <div className="micro-label mb-1">BULL VS BEAR · 多空辩论收敛</div>
                  {renderFormattedReasoning(consensus.bullVsBearSummaryCn)}
                </div>
              </div>

              {/* 6-Metric Quantitative Impact Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-2.5">
                  <div className="text-[10.5px] text-[var(--text-tertiary)]">预期年化收益</div>
                  <div className="num-tabular text-base font-semibold text-[var(--gold-bright)] mt-0.5">
                    {formatPercent(consensus.postMetrics.expectedReturn, { decimals: 2 })}
                  </div>
                  <div className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                    原 {formatPercent(consensus.preMetrics.expectedReturn, { decimals: 2 })}
                  </div>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-2.5">
                  <div className="text-[10.5px] text-[var(--text-tertiary)]">年化波动率</div>
                  <div className="num-tabular text-base font-semibold text-[var(--analytics-sapphire)] mt-0.5">
                    {formatPercent(consensus.postMetrics.volatility, { decimals: 2 })}
                  </div>
                  <div className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                    原 {formatPercent(consensus.preMetrics.volatility, { decimals: 2 })}
                  </div>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-2.5">
                  <div className="text-[10.5px] text-[var(--text-tertiary)]">夏普比率</div>
                  <div className="num-tabular text-base font-semibold text-[var(--alpha-emerald)] mt-0.5">
                    {consensus.postMetrics.sharpe.toFixed(2)}
                  </div>
                  <div className="num-tabular text-[10px] text-[var(--alpha-emerald)]">
                    {consensus.postMetrics.sharpe - consensus.preMetrics.sharpe >= 0 ? '+' : ''}
                    {(consensus.postMetrics.sharpe - consensus.preMetrics.sharpe).toFixed(2)} vs 现状
                  </div>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-2.5">
                  <div className="text-[10.5px] text-[var(--text-tertiary)]">95% 尾部 CVaR</div>
                  <div className="num-tabular text-base font-semibold text-[var(--risk-crimson)] mt-0.5">
                    -{formatPercent(consensus.postMetrics.cvar95, { decimals: 1 })}
                  </div>
                  <div className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                    原 -{formatPercent(consensus.preMetrics.cvar95, { decimals: 1 })}
                  </div>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-2.5">
                  <div className="text-[10.5px] text-[var(--text-tertiary)]">预估执行滑点</div>
                  <div className="num-tabular text-base font-semibold text-[var(--text-primary)] mt-0.5">
                    {consensus.executionSummary.estimatedSlippageBps.toFixed(1)} bps
                  </div>
                  <div className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                    约 {formatMoney(consensus.executionSummary.estimatedCostCny, currency)}
                  </div>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-2.5">
                  <div className="text-[10.5px] text-[var(--text-tertiary)]">TLH 节税红利</div>
                  <div className="num-tabular text-base font-semibold text-[var(--alpha-emerald)] mt-0.5">
                    +{formatMoney(consensus.executionSummary.tlhTaxSavingsCny, currency)}
                  </div>
                  <div className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                    {consensus.executableTicket.tlhSwaps.length} 笔防洗售换仓
                  </div>
                </div>
              </div>

              {/* Weight Delta Comparison Table (Current -> Proposed) */}
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="micro-label text-[var(--gold-primary)]">
                    WEIGHT DELTA · 配置权重变动明细
                  </span>
                  <span className="num-tabular text-[11px] text-[var(--text-tertiary)]">
                    总换手 {formatMoney(consensus.executionSummary.totalTurnoverCny, currency, true)}
                  </span>
                </div>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/65 overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-[var(--border-subtle)] text-[10.5px] text-[var(--text-tertiary)]">
                        <th className="py-2 px-3 font-medium">大类 ETF</th>
                        <th className="py-2 px-2 text-right font-medium">当前</th>
                        <th className="py-2 px-2 text-right font-medium">投委会建议</th>
                        <th className="py-2 px-3 text-right font-medium">变动 Δ</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)] text-xs">
                      {weightDeltaRows.map(({ asset, curr, prop, delta }) => {
                        const color = getAssetColor(asset.id, theme);
                        return (
                          <tr
                            key={asset.id}
                            className="hover:bg-[var(--bg-surface-3)]/40 transition-colors"
                          >
                            <td className="py-1.5 px-3">
                              <div className="flex items-center gap-2 min-w-0">
                                <span
                                  className="h-2 w-2 rounded-full shrink-0"
                                  style={{ backgroundColor: color }}
                                />
                                <span className="font-medium text-[var(--text-primary)] truncate">
                                  {asset.shortNameCn}
                                </span>
                                <span className="num-tabular text-[10.5px] text-[var(--text-tertiary)]">
                                  {asset.ticker}
                                </span>
                              </div>
                            </td>
                            <td className="py-1.5 px-2 text-right num-tabular text-[var(--text-secondary)]">
                              {(curr * 100).toFixed(1)}%
                            </td>
                            <td className="py-1.5 px-2 text-right num-tabular font-semibold text-[var(--text-primary)]">
                              {(prop * 100).toFixed(1)}%
                            </td>
                            <td
                              className={cn(
                                'py-1.5 px-3 text-right num-tabular font-semibold',
                                delta > 0.002
                                  ? 'text-[var(--alpha-emerald)]'
                                  : delta < -0.002
                                    ? 'text-[var(--risk-crimson)]'
                                    : 'text-[var(--text-tertiary)]'
                              )}
                            >
                              {delta > 0.0005 ? '+' : ''}
                              {(delta * 100).toFixed(1)}%
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* TLH Swaps Preview */}
              {consensus.executableTicket.tlhSwaps.length > 0 && (
                <div className="rounded-xl bg-[var(--alpha-emerald-soft)] border border-[color:color-mix(in_srgb,var(--alpha-emerald)_28%,transparent)] p-3 space-y-1.5">
                  <div className="text-[11px] font-semibold text-[var(--alpha-emerald)] flex items-center gap-1.5">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    同步锁定 TLH 税务亏损收割换仓方案
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {consensus.executableTicket.tlhSwaps.map((sw) => (
                      <span
                        key={`${sw.assetId}-${sw.sellTicker}`}
                        className="num-tabular inline-flex items-center gap-1 rounded-lg bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] px-2 py-0.5 text-[11px] text-[var(--text-primary)]"
                      >
                        {sw.sellTicker} → {sw.buyTicker}
                        <span className="text-[var(--alpha-emerald)] font-semibold">
                          +{formatMoney(sw.estimatedTaxSavedCny, currency)}
                        </span>
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {/* 1-Click Apply Consensus CTA */}
              <div className="space-y-2 pt-1">
                <GoldButton
                  variant="primary"
                  size="lg"
                  fullWidth
                  leftIcon={
                    appliedTicketId === consensus.executableTicket.ticketId ? (
                      <CheckCircle2 className="h-4 w-4" />
                    ) : (
                      <Zap className="h-4 w-4" />
                    )
                  }
                  onClick={handleApplyConsensus}
                >
                  {appliedTicketId === consensus.executableTicket.ticketId
                    ? '已应用投委会目标配置 · 点击可再次同步'
                    : '采纳投委会决议并应用配置'}
                </GoldButton>

                {appliedTicketId === consensus.executableTicket.ticketId && (
                  <GoldButton
                    variant="secondary"
                    size="sm"
                    fullWidth
                    rightIcon={<ArrowRight className="h-3.5 w-3.5" />}
                    onClick={() => setActivePage('rebalance')}
                  >
                    前往智能再平衡中心一键执行调仓
                  </GoldButton>
                )}
              </div>
            </GlassCard>
          ) : (
            <GlassCard variant="elevated" padding="lg" className="text-center space-y-3 py-12">
              <div className="mx-auto h-12 w-12 rounded-2xl bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center text-[var(--gold-bright)]">
                <TrendingUp className="h-5 w-5 animate-pulse" />
              </div>
              <div className="font-editorial text-lg font-semibold text-[var(--text-primary)]">
                等待 CIO 终审共识票据签发
              </div>
              <p className="text-xs text-[var(--text-secondary)] max-w-xs mx-auto leading-relaxed">
                五位投研智能体正在实时推演并交叉检验风控红线，终审通过后将在此签发可执行配置票据。
              </p>
            </GlassCard>
          )}
        </div>
      </div>
    </div>
  );
};

export default AgentCouncilPage;
