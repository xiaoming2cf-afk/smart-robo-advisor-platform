import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { toast } from 'sonner';
import type { EChartsOption } from 'echarts';
import {
  AlertOctagon,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  Database,
  FileSearch,
  FileText,
  FolderTree,
  GitBranch,
  HardDrive,
  Layers,
  Lock,
  MessageSquarePlus,
  Play,
  Plus,
  RefreshCw,
  Search,
  Server,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
  Workflow,
  Zap,
} from 'lucide-react';
import { cn, LUXURY_EASE, SPRING_TACTILE } from '@/lib/cn';
import { PERSONA_MAP, USD_CNY_RATE } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import { getModelRegistry, type ModelRegistryData } from '@/services/ledgerApi';
import {
  adoptPortfolioApi,
  analyzeFinancialReportApi,
  computePortfolioDigestHex,
  getInvestorMemoryApi,
  getModelOpsStatusApi,
  getReportSamplesApi,
  getWarehouseSummaryApi,
  ingestRagDocumentApi,
  recordMemoryFeedbackApi,
  runLangGraphApi,
  searchHybridRagApi,
} from '@/services/enterpriseApi';
import type {
  ApprovalStatus,
  EnterpriseSource,
  InvestorMemoryResponse,
  LangGraphRunResponse,
  MemoryFeedbackResponse,
  ModelOpsStatusResponse,
  RagSearchResponse,
  ReportAnalyzeResponse,
  ReportInputSourceKind,
  ReportSampleSummary,
  WarehouseSummaryResponse,
} from '@/types/enterprise';
import type { CurrencyCode } from '@/types/wealth';
import {
  GlassCard,
  GoldButton,
  SectionHeader,
  StatusBadge,
  type StatusTone,
} from '@/components/ui';
import {
  EChartContainer,
  formatCurrency,
  getChartTheme,
  renderLuxuryTooltipHtml,
} from '@/components/viz';

// ============================================================================
// Constants & Tab Metadata
// ============================================================================

type ModelOpsTabId = 'training-65k' | 'rag-parser' | 'langgraph-memory' | 'kpi-warehouse';

interface ModelOpsTabSpec {
  id: ModelOpsTabId;
  labelCn: string;
  subCn: string;
  icon: React.FC<{ className?: string }>;
}

const MODELOPS_TABS: readonly ModelOpsTabSpec[] = [
  {
    id: 'training-65k',
    labelCn: '模型训练与样本',
    subCn: 'RTX 4060 训练 · E: HP P900 数据盘',
    icon: Cpu,
  },
  {
    id: 'rag-parser',
    labelCn: '知识检索与财报解析',
    subCn: '混合检索 · PyMuPDF 会计勾稽',
    icon: BookOpen,
  },
  {
    id: 'langgraph-memory',
    labelCn: '投顾流程与记忆',
    subCn: '5态风控审批 · WAL 记忆 · DPO',
    icon: Workflow,
  },
  {
    id: 'kpi-warehouse',
    labelCn: '评测与数据来源',
    subCn: '按实测结果展示 · Parquet 血缘',
    icon: ShieldCheck,
  },
];

const APPROVAL_STATUS_META: Record<
  ApprovalStatus,
  { labelCn: string; tone: StatusTone; hintCn: string }
> = {
  needsInput: {
    labelCn: '待补充信息',
    tone: 'amber',
    hintCn: '缺少必要风险/资金参数，补充后再发起计算',
  },
  revising: {
    labelCn: '重新计算中',
    tone: 'sapphire',
    hintCn: '风控回路正在修订约束方案，暂不可采纳',
  },
  approved: {
    labelCn: '已通过',
    tone: 'emerald',
    hintCn: '硬约束复核通过，可采纳为目标配置方案（非实盘交易）',
  },
  infeasible: {
    labelCn: '没有可行组合',
    tone: 'crimson',
    hintCn: '当前约束下无可行解，已禁止采纳，请调整下方约束选项',
  },
  unavailable: {
    labelCn: '暂不可用',
    tone: 'neutral',
    hintCn: '审批引擎未就绪或行情过期，暂不可采纳',
  },
};

const INPUT_SOURCE_KIND_META: Record<
  ReportInputSourceKind,
  { labelCn: string; tone: StatusTone }
> = {
  uploaded_file: { labelCn: '上传文件', tone: 'emerald' },
  pasted_text: { labelCn: '粘贴文本', tone: 'sapphire' },
  builtin_demo: { labelCn: '内置示例', tone: 'gold' },
};

const QUICK_RAG_QUERIES: readonly string[] = [
  '30天洗售规则与TLH合规',
  '资管新规适当性匹配要求',
  'Black-Litterman 与 HRP 优劣',
  '美联储滞胀周期黄金配置',
];

const RAG_CATEGORIES: readonly string[] = [
  '监管与适当性法规',
  '税务优化与合规',
  '量化资产配置',
  '宏观周期研究',
  '风险管理与风控',
  '行为金融学',
];

const QUICK_LANGGRAPH_PROMPTS: readonly string[] = [
  '当前科技仓位偏高且担心滞胀风险，请结合法规知识库与实时数仓生成严格风控合规配置。',
  '请检验组合在 30 天洗售规则下的 TLH 节税方案并输出零幻觉溯源建议。',
  '面向稳健增值的全球配置方案如何平衡 Black-Litterman 与 HRP 风险预算？',
];

// ============================================================================
// Formatting & Clean Institutional Markdown Helpers
// ============================================================================

function formatMoney(cny: number, currency: CurrencyCode, compact = false): string {
  const val = currency === 'USD' ? cny / USD_CNY_RATE : cny;
  return formatCurrency(val, { currency, compact, decimals: 0 });
}

function sanitizeProse(raw: string): string {
  return raw
    .replace(/\$([^$]+)\$/g, (_, expr: string) =>
      expr
        .replace(/\\mathbf\{([^}]+)\}/g, '$1')
        .replace(/\\text\{([^}]+)\}/g, '$1')
        .replace(/\\leq|\\le/g, '≤')
        .replace(/\\geq|\\ge/g, '≥')
        .replace(/[{}]/g, '')
        .trim()
    )
    .replace(/\*\*`([^`]+)`\*\*/g, '**$1**')
    .replace(/`\*\*([^*]+)\*\*`/g, '`$1`');
}

function renderFormattedNarrative(text: string): React.ReactNode {
  const blocks = text.split(/\n\n+/);
  const renderInline = (line: string, prefix: string) => {
    const cleaned = sanitizeProse(line);
    const parts = cleaned.split(/(\*\*[^*]+\*\*|`[^`]+`|\[SRC-[A-Z0-9-]+\])/g);
    return parts.map((part, i) => {
      if (part.startsWith('**') && part.endsWith('**')) {
        return (
          <strong key={`${prefix}-b-${i}`} className="font-semibold text-[var(--text-primary)]">
            {part.slice(2, -2).replace(/`/g, '')}
          </strong>
        );
      }
      if (part.startsWith('`') && part.endsWith('`')) {
        return (
          <code
            key={`${prefix}-c-${i}`}
            className="num-tabular mx-0.5 rounded bg-[var(--bg-inset)] border border-[var(--border-subtle)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--gold-primary)]"
          >
            {part.slice(1, -1)}
          </code>
        );
      }
      if (/^\[SRC-[A-Z0-9-]+\]$/.test(part)) {
        return (
          <span
            key={`${prefix}-s-${i}`}
            className="num-tabular mx-0.5 inline-flex items-center rounded-md bg-[var(--gold-wash)] border border-[var(--border-gold)] px-1.5 py-0.5 text-[10.5px] font-semibold text-[var(--gold-primary)]"
          >
            {part}
          </span>
        );
      }
      return <React.Fragment key={`${prefix}-t-${i}`}>{part}</React.Fragment>;
    });
  };

  return (
    <div className="space-y-2 text-[13px] leading-[1.68] text-[var(--text-secondary)]">
      {blocks.map((blk, bIdx) => {
        const lines = blk.split('\n').filter((l) => l.trim().length > 0);
        const isList = lines.length > 1 && lines.every((l) => /^(\s*[-•*]|\s*\d+\.)\s+/.test(l));
        if (isList) {
          return (
            <ul key={`blk-${bIdx}`} className="space-y-1.5 pl-1">
              {lines.map((ln, lIdx) => (
                <li key={`li-${bIdx}-${lIdx}`} className="flex items-start gap-2">
                  <span className="mt-2 h-1.5 w-1.5 rounded-full bg-[var(--gold-primary)] shrink-0" />
                  <span className="min-w-0">
                    {renderInline(ln.replace(/^(\s*[-•*]|\s*\d+\.)\s+/, ''), `li-${bIdx}-${lIdx}`)}
                  </span>
                </li>
              ))}
            </ul>
          );
        }
        return (
          <p key={`p-${bIdx}`} className="break-words">
            {renderInline(blk, `p-${bIdx}`)}
          </p>
        );
      })}
    </div>
  );
}

// ============================================================================
// Main Page Component: ModelOpsHubPage (Workspace 10)
// ============================================================================

export const ModelOpsHubPage: React.FC = () => {
  const theme = useWealthStore((s) => s.theme);
  const currency = useWealthStore((s) => s.currency);
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const portalRole = useWealthStore((s) => s.portalRole);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const applyTargetWeights = useWealthStore((s) => s.applyTargetWeights);
  const [modelRegistry, setModelRegistry] = useState<ModelRegistryData | null>(null);

  useEffect(() => {
    if (portalRole !== 'researcher') {
      setModelRegistry(null);
      return;
    }
    let cancelled = false;
    void getModelRegistry().then((res) => {
      if (!cancelled && res.ok) {
        setModelRegistry(res.data);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [portalRole]);

  const persona = PERSONA_MAP[activePersonaId];
  const chartTheme = getChartTheme(theme);

  const [activeTab, setActiveTab] = useState<ModelOpsTabId>('training-65k');

  // ---- Core ModelOps & Warehouse State ----
  const [modelOps, setModelOps] = useState<ModelOpsStatusResponse | null>(null);
  const [warehouse, setWarehouse] = useState<WarehouseSummaryResponse | null>(null);
  const [refreshingOps, setRefreshingOps] = useState<boolean>(false);
  const [show20Dirs, setShow20Dirs] = useState<boolean>(false);

  // ---- Tab 2: Hybrid RAG & Parser State ----
  const [ragQuery, setRagQuery] = useState<string>(QUICK_RAG_QUERIES[0]);
  const [ragResult, setRagResult] = useState<RagSearchResponse | null>(null);
  const [ragLoading, setRagLoading] = useState<boolean>(false);
  const [showIngestForm, setShowIngestForm] = useState<boolean>(false);
  const [ingestTitle, setIngestTitle] = useState<string>('');
  const [ingestCategory, setIngestCategory] = useState<string>(RAG_CATEGORIES[0]);
  const [ingestAuthority, setIngestAuthority] = useState<string>('Aurelia 合规研究部');
  const [ingestContent, setIngestContent] = useState<string>('');
  const [ingestSubmitting, setIngestSubmitting] = useState<boolean>(false);

  const [reportSamples, setReportSamples] = useState<ReportSampleSummary[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string>('moutai_2025');
  const [useCustomReportText, setUseCustomReportText] = useState<boolean>(false);
  const [customReportText, setCustomReportText] = useState<string>('');
  const [reportResult, setReportResult] = useState<ReportAnalyzeResponse | null>(null);
  const [reportLoading, setReportLoading] = useState<boolean>(false);

  // ---- Tab 3: LangGraph & SQLite Memory State ----
  const [lgQuery, setLgQuery] = useState<string>(QUICK_LANGGRAPH_PROMPTS[0]);
  const [lgStrictAudit, setLgStrictAudit] = useState<boolean>(true);
  const [lgResult, setLgResult] = useState<LangGraphRunResponse | null>(null);
  const [lgRunning, setLgRunning] = useState<boolean>(false);
  const [lgAdopting, setLgAdopting] = useState<boolean>(false);

  const [memoryData, setMemoryData] = useState<InvestorMemoryResponse | null>(null);
  const [fbRating, setFbRating] = useState<number>(5);
  const [fbPrompt, setFbPrompt] = useState<string>(
    '滞胀周期下，如何调整美股科技与实物黄金权重以控制 95% CVaR？'
  );
  const [fbOriginal, setFbOriginal] = useState<string>(
    '建议维持较高科技敞口等待估值修复，黄金仅作为少量补充。'
  );
  const [fbCorrection, setFbCorrection] = useState<string>(
    '应严格依据 [SRC-KB-018] 与 CVXPY 95% CVaR 硬约束，滞胀阶段将实物黄金上调至 12%-15% 并将单一高波科技仓位控制在 18% 以内。'
  );
  const [fbSubmitting, setFbSubmitting] = useState<boolean>(false);
  const [lastDpoResponse, setLastDpoResponse] = useState<MemoryFeedbackResponse | null>(null);

  // ==========================================================================
  // Initial Parallel Hydration (Fast, Zero Blank States)
  // ==========================================================================
  const loadCoreData = useCallback(async (showToast = false) => {
    setRefreshingOps(true);
    try {
      const [ops, wh, rag, samplesResp, rep] = await Promise.all([
        getModelOpsStatusApi(),
        getWarehouseSummaryApi(),
        searchHybridRagApi({ query: QUICK_RAG_QUERIES[0], top_k: 4 }),
        getReportSamplesApi(),
        analyzeFinancialReportApi({ sample_id: 'moutai_2025' }),
      ]);
      setModelOps(ops);
      setWarehouse(wh);
      setRagResult(rag);
      setReportSamples(samplesResp.samples);
      if (samplesResp.samples[0]) {
        setCustomReportText(samplesResp.samples[0].previewText);
      }
      setReportResult(rep);
      if (showToast) {
        const evalText =
          ops.eval10Kpi.testSamplesEvaluated > 0
            ? `实测评测：${ops.eval10Kpi.passedKpis}/${ops.eval10Kpi.totalKpis}`
            : '尚未评测';
        toast.success('已同步最新模型与数据状态快照', {
          description: `${evalText} · 溯源率 ${(wh.traceabilityRate * 100).toFixed(0)}%`,
        });
      }
    } finally {
      setRefreshingOps(false);
    }
  }, []);

  useEffect(() => {
    void loadCoreData(false);
  }, [loadCoreData]);

  // Hydrate Persona-Bound SQLite Memory & Initial LangGraph Trace
  useEffect(() => {
    let cancelled = false;
    Promise.all([
      getInvestorMemoryApi(activePersonaId),
      runLangGraphApi({
        persona_id: activePersonaId,
        query: QUICK_LANGGRAPH_PROMPTS[0],
        strict_audit: true,
      }),
    ]).then(([mem, lg]) => {
      if (cancelled) return;
      setMemoryData(mem);
      setLgResult(lg);
    });
    return () => {
      cancelled = true;
    };
  }, [activePersonaId]);

  // ==========================================================================
  // Interactive Handlers
  // ==========================================================================

  const handleCopyBootstrapCmd = () => {
    const cmd =
      modelOps?.layout20Dirs.provisioningCommand ??
      'python scripts/layout.py --target "E:\\曜金智投资料"';
    if (typeof navigator !== 'undefined' && navigator.clipboard) {
      navigator.clipboard.writeText(cmd).catch(() => {});
    }
    toast.success('已复制 20 目录初始化命令', { description: cmd });
  };

  const handleSearchRag = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? ragQuery).trim();
    if (!q) return;
    if (overrideQuery) setRagQuery(overrideQuery);
    setRagLoading(true);
    try {
      const res = await searchHybridRagApi({ query: q, top_k: 4 });
      setRagResult(res);
    } finally {
      setRagLoading(false);
    }
  };

  const handleIngestRag = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ingestTitle.trim() || !ingestContent.trim()) {
      toast.error('请填写完整的文档标题与金融知识正文');
      return;
    }
    setIngestSubmitting(true);
    try {
      const res = await ingestRagDocumentApi({
        title: ingestTitle.trim(),
        category: ingestCategory,
        authority: ingestAuthority.trim() || 'Aurelia 投研合规部',
        content: ingestContent.trim(),
      });
      toast.success(`新金融知识已入库 ${res.citationTag}`, {
        description: `SHA-256 ${res.sha256.slice(0, 12)} · 知识库当前共 ${res.totalDocCount} 篇权威文档`,
      });
      const nextQuery = ingestTitle.trim();
      setIngestTitle('');
      setIngestContent('');
      setShowIngestForm(false);
      await handleSearchRag(nextQuery);
    } finally {
      setIngestSubmitting(false);
    }
  };

  const handleAnalyzeSample = async (sampleId: string) => {
    setSelectedSampleId(sampleId);
    setUseCustomReportText(false);
    const found = reportSamples.find((s) => s.sampleId === sampleId);
    if (found) setCustomReportText(found.previewText);
    setReportLoading(true);
    try {
      const res = await analyzeFinancialReportApi({ sample_id: sampleId });
      setReportResult(res);
    } finally {
      setReportLoading(false);
    }
  };

  const handleAnalyzeCustomText = async (overrideText?: string) => {
    const txt = (overrideText ?? customReportText).trim();
    if (!txt) return;
    setReportLoading(true);
    try {
      const res = await analyzeFinancialReportApi({ text: txt });
      setReportResult(res);
      if (!res.allIdentitiesPassed) {
        toast.warning('会计恒等式校验门拦截到异常数据！', {
          description: `总资产 ≠ 总负债 + 股东权益（误差 ${res.identityErrorPct.toFixed(2)}%），已自动阻断写入数仓。`,
        });
      } else {
        toast.success('财报解析与会计勾稽校验全部通过');
      }
    } finally {
      setReportLoading(false);
    }
  };

  const handleInjectOcrTypoTest = () => {
    const baseSample =
      reportSamples.find((s) => s.sampleId === selectedSampleId) ?? reportSamples[0];
    const baseText = baseSample?.previewText ?? customReportText;
    // Intentionally corrupt Total Assets digit to demonstrate live Accounting Identity Gate interception
    const corrupted = baseText.replace(
      /(总资产[：:\s]*)([\d,.]+)/,
      (_, prefix: string, val: string) => {
        const numVal = Number(val.replace(/,/g, ''));
        const wrongVal = Number.isFinite(numVal) ? (numVal * 1.18).toFixed(2) : '9999.00';
        return `${prefix}${wrongVal}`;
      }
    );
    setUseCustomReportText(true);
    setCustomReportText(corrupted);
    void handleAnalyzeCustomText(corrupted);
  };

  const handleAdoptLangGraphWeights = async () => {
    if (!lgResult) return;
    if (lgResult.approvalStatus !== 'approved' || !lgResult.canAdopt) {
      toast.error('当前方案未通过风控审批，禁止采纳');
      return;
    }
    setLgAdopting(true);
    try {
      const digest =
        lgResult.portfolioDigest ??
        (await computePortfolioDigestHex(lgResult.recommendedWeights));
      const resp = await adoptPortfolioApi({
        owner_id: lgResult.personaId,
        proposal_id: lgResult.runId,
        weights: lgResult.recommendedWeights,
        portfolio_digest: digest,
        account_version: lgResult.accountVersion,
        constraint_version: lgResult.constraintVersion,
        idempotency_key: `lg-${lgResult.runId}-${digest.slice(0, 12)}`,
        fiduciary_limits: lgResult.fiduciaryLimits ?? {},
        market_snapshot: lgResult.marketSnapshot,
        total_capital_cny: totalCapital,
        approval_status: lgResult.approvalStatus,
      });
      if (!resp.ok || !resp.adopted) {
        toast.error('后端风控复核未通过，未采纳目标配置方案', {
          description: resp.messageCn,
        });
        return;
      }
      applyTargetWeights(lgResult.recommendedWeights, 'black-litterman');
      toast.success('已采纳为目标配置方案（非实盘交易）', {
        description: resp.adoptionId
          ? `审批回执 ${resp.adoptionId} · 仅更新目标配置方案，未连接券商下单`
          : resp.messageCn,
      });
    } finally {
      setLgAdopting(false);
    }
  };

  const handleRunLangGraph = async (overridePrompt?: string) => {
    const q = (overridePrompt ?? lgQuery).trim();
    if (!q) return;
    if (overridePrompt) setLgQuery(overridePrompt);
    setLgRunning(true);
    try {
      const res = await runLangGraphApi({
        persona_id: activePersonaId,
        query: q,
        strict_audit: lgStrictAudit,
      });
      setLgResult(res);
      const statusLabel = APPROVAL_STATUS_META[res.approvalStatus]?.labelCn ?? res.approvalStatusCn;
      toast.success(`投顾流程执行完成 · 审批状态：${statusLabel}`, {
        description: `${res.nodes.length} 节点 · ${res.totalDurationMs}ms · 外部 LLM 依赖 ${res.externalLlmDependency}`,
      });
    } finally {
      setLgRunning(false);
    }
  };

  const handleSubmitDpoFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!fbCorrection.trim()) {
      toast.error('请填写专家纠偏或优选回复内容以生成 DPO 偏好对');
      return;
    }
    setFbSubmitting(true);
    try {
      const res = await recordMemoryFeedbackApi({
        persona_id: activePersonaId,
        rating: fbRating,
        prompt: fbPrompt.trim(),
        original_response: fbOriginal.trim(),
        correction: fbCorrection.trim(),
      });
      setLastDpoResponse(res);
      if (res.status !== 'recorded' || res.source !== 'python-backend') {
        toast.error('反馈持久化失败：后端 SQLite 服务离线', {
          description:
            res.errorCn ?? '未写入 SQLite 数据库，也未导出 DPO 偏好对，请启动后端后重试。',
        });
        return;
      }
      const updatedMem = await getInvestorMemoryApi(activePersonaId);
      setMemoryData(updatedMem);
      toast.success('反馈保存回执与 DPO 导出回执已分别确认', {
        description: `SQLite 反馈回执 #${res.feedbackId} · DPO 导出状态：${res.dpoPairGenerated ? `已导出（累计 ${res.dpoExportCount} 对）` : '未导出'}`,
      });
    } finally {
      setFbSubmitting(false);
    }
  };

  // ==========================================================================
  // ECharts Option: 65,000-Sample 12-Domain Stacked Horizontal Bar Chart
  // ==========================================================================
  const dataset65kChartOption = useMemo<EChartsOption>(() => {
    const t = chartTheme;
    const domains = [...(modelOps?.datasetFactory.domains ?? [])].reverse();
    const DOMAIN_SHORT_LABELS: Record<string, string> = {
      D01: '经济学与金融学基础',
      D02: '宏观经济与货币政策',
      D03: '股票估值与公司分析',
      D04: '基金ETF与债券产品',
      D05: '财务报表与指标分析',
      D06: '行为金融与风险画像',
      D07: '资产配置与组合优化',
      D08: '金融风险与压力测试',
      D09: '金融工具调用与执行',
      D10: '多轮个性化投顾咨询',
      D11: '决策解释与绩效归因',
      D12: '金融纠错与自我修正',
    };
    const labels = domains.map((d) => {
      const concise = DOMAIN_SHORT_LABELS[d.domainId] ?? d.domainName.replace(/^\d+\s+/, '');
      return `${d.domainId} ${concise}`;
    });

    return {
      color: [t.goldPrimary, t.sapphire, t.emerald],
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (rawParams: unknown) => {
          const list = Array.isArray(rawParams)
            ? (rawParams as Array<{ dataIndex?: number }>)
            : [];
          const idx = list[0]?.dataIndex ?? 0;
          const d = domains[idx];
          if (!d) return '';
          return renderLuxuryTooltipHtml({
            theme,
            title: d.domainName,
            subtitle: `65K 生产配比占比 ${d.sharePct.toFixed(2)}% · Starter 样本 ${d.starterCount} 条`,
            badge: d.domainId,
            rows: [
              {
                label: '训练集 Train (85%)',
                value: `${d.targetTrain.toLocaleString('en-US')} 条`,
                color: t.goldPrimary,
                highlight: 'gold',
                bold: true,
              },
              {
                label: '验证集 Val (10%)',
                value: `${d.targetVal.toLocaleString('en-US')} 条`,
                color: t.sapphire,
                highlight: 'sapphire',
              },
              {
                label: '独立测试集 Test (5%)',
                value: `${d.targetTest.toLocaleString('en-US')} 条`,
                color: t.emerald,
                highlight: 'emerald',
              },
              {
                label: '该领域总配额',
                value: `${d.targetTotal.toLocaleString('en-US')} 条`,
                bold: true,
              },
            ],
            footer: '4 轴组隔离切分 (entity / time / source / case) · 0 跨集泄漏',
          });
        },
      },
      legend: {
        top: 0,
        left: 0,
        itemWidth: 12,
        itemHeight: 8,
        itemGap: 14,
        textStyle: { color: t.textSecondary, fontSize: 11.5, fontFamily: t.fontSans },
        data: ['Train 55,250 (85%)', 'Val 6,500 (10%)', 'Test 3,250 (5%)'],
      },
      grid: { left: 176, right: 24, top: 36, bottom: 26 },
      xAxis: {
        type: 'value',
        min: 0,
        max: 9000,
        interval: 3000,
        splitLine: { lineStyle: { color: t.gridLine } },
        axisLabel: {
          color: t.textTertiary,
          fontSize: 10.5,
          fontFamily: t.fontMono,
          formatter: (v: number) => (v === 0 ? '0' : `${(v / 1000).toFixed(0)}k`),
        },
      },
      yAxis: {
        type: 'category',
        data: labels,
        axisLine: { lineStyle: { color: t.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: t.textSecondary, fontSize: 11, margin: 10 },
      },
      series: [
        {
          name: 'Train 55,250 (85%)',
          type: 'bar',
          stack: 'corpus',
          barMaxWidth: 15,
          itemStyle: { color: t.goldPrimary },
          data: domains.map((d) => d.targetTrain),
        },
        {
          name: 'Val 6,500 (10%)',
          type: 'bar',
          stack: 'corpus',
          barMaxWidth: 15,
          itemStyle: { color: t.sapphire },
          data: domains.map((d) => d.targetVal),
        },
        {
          name: 'Test 3,250 (5%)',
          type: 'bar',
          stack: 'corpus',
          barMaxWidth: 15,
          itemStyle: { color: t.emerald, borderRadius: [0, 4, 4, 0] },
          data: domains.map((d) => d.targetTest),
        },
      ],
    };
  }, [modelOps, theme, chartTheme]);

  const liveSource: EnterpriseSource =
    modelOps?.source === 'python-backend' || warehouse?.source === 'python-backend'
      ? 'python-backend'
      : 'local-snapshot';

  const isBackendLive = liveSource === 'python-backend';

  return (
    <div className="space-y-5 sm:space-y-6 pb-8">
      {/* Page Editorial Header */}
      <SectionHeader
        editorial
        eyebrow="AURELIA MODEL & DATA CENTER"
        title="模型与数据"
        subtitle={`全本地闭环 AI 底座 · 锁定 ${modelOps?.lockedBaseModel ?? 'Qwen/Qwen3.5-4B'} · 当前受托客群：${persona.nameCn}`}
        badge={
          <div className="flex items-center gap-2 flex-wrap">
            <StatusBadge
              tone={isBackendLive ? 'emerald' : 'gold'}
              size="sm"
              dot
              pulse={isBackendLive}
            >
              {isBackendLive ? 'FastAPI 实时连接' : '离线参考快照'}
            </StatusBadge>
            <StatusBadge tone="emerald" size="sm" icon={<Lock className="h-3 w-3" />}>
              外部 LLM 依赖: {modelOps?.externalLlmDependency ?? 0}
            </StatusBadge>
            <StatusBadge
              tone={
                modelOps && modelOps.eval10Kpi.testSamplesEvaluated > 0
                  ? modelOps.eval10Kpi.passedKpis === modelOps.eval10Kpi.totalKpis
                    ? 'emerald'
                    : 'amber'
                  : 'neutral'
              }
              size="sm"
            >
              {modelOps && modelOps.eval10Kpi.testSamplesEvaluated > 0
                ? `实测结果：${modelOps.eval10Kpi.passedKpis}/${modelOps.eval10Kpi.totalKpis}`
                : '尚未评测'}
            </StatusBadge>
          </div>
        }
        action={
          <GoldButton
            variant="secondary"
            size="sm"
            loading={refreshingOps}
            leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
            onClick={() => void loadCoreData(true)}
          >
            同步实时工件与数仓
          </GoldButton>
        }
      />

      {/* Crisp 4-Tab Pill Switcher with Framer Motion layoutId */}
      <div
        role="tablist"
        aria-label="模型工场与知识评测四大模块"
        className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-2 p-1.5 rounded-2xl bg-[var(--bg-surface-1)]/90 border border-[var(--border-subtle)] backdrop-blur-md"
      >
        {MODELOPS_TABS.map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(tab.id)}
              className={cn(
                'relative flex items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-left transition-colors min-w-0',
                active
                  ? 'text-[var(--text-primary)]'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              )}
            >
              {active && (
                <motion.div
                  layoutId="modelops-active-tab"
                  transition={SPRING_TACTILE}
                  className="absolute inset-0 rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-gold)] shadow-[var(--shadow-card)]"
                />
              )}
              <div
                className={cn(
                  'relative z-10 h-8 w-8 rounded-xl flex items-center justify-center shrink-0 border transition-colors',
                  active
                    ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-bright)]'
                    : 'bg-[var(--bg-surface-3)]/80 border-[var(--border-subtle)] text-[var(--text-tertiary)]'
                )}
              >
                <Icon className="h-4 w-4" />
              </div>
              <div className="relative z-10 min-w-0">
                <div className="text-xs font-semibold truncate">{tab.labelCn}</div>
                <div className="text-[10.5px] text-[var(--text-tertiary)] truncate">{tab.subCn}</div>
              </div>
            </button>
          );
        })}
      </div>

      {/* Loading State Placeholder during initial hydration */}
      {!modelOps && (
        <GlassCard variant="gold-accent" padding="lg">
          <div className="flex items-center gap-3">
            <RefreshCw className="h-4 w-4 text-[var(--gold-primary)] animate-spin shrink-0" />
            <span className="text-xs font-medium text-[var(--text-secondary)]">
              正在同步 Qwen3.5-4B 模型工场、65K 数据清单与 DuckDB 数仓血缘...
            </span>
          </div>
        </GlassCard>
      )}

      {/* ====================================================================
          TAB 1: QWEN3.5-4B TRAINING & 65K DATA FACTORY
         ==================================================================== */}
      <AnimatePresence mode="wait">
        {activeTab === 'training-65k' && modelOps && (
          <motion.div
            key="tab-training-65k"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.24, ease: LUXURY_EASE } }}
            exit={{ opacity: 0, y: -4, transition: { duration: 0.14 } }}
            className="space-y-5"
          >
            {/* Model Lock & Dual-GPU Profile Banner */}
            <GlassCard variant="gold-accent" padding="lg" className="space-y-4">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 pb-3.5 border-b border-[var(--border-subtle)]">
                <div className="space-y-1">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="micro-label text-[var(--gold-primary)] flex items-center gap-1.5">
                      <Lock className="h-3.5 w-3.5" />
                      SHA-256 MODEL LOCK · ZERO DOWNGRADE POLICY
                    </span>
                    <StatusBadge tone="emerald" size="xs" dot>
                      External LLM = {modelOps.externalLlmDependency}
                    </StatusBadge>
                    <StatusBadge tone="gold" size="xs">
                      15 套 XGrammar 工具约束
                    </StatusBadge>
                  </div>
                  <h3 className="font-editorial text-xl sm:text-2xl font-semibold text-[var(--text-primary)]">
                    {modelOps.lockedBaseModel} · 两阶段 SFT/DoRA + Fin-R1 可验证奖励 GRPO
                  </h3>
                  <div className="num-tabular text-[11px] text-[var(--text-tertiary)] break-all">
                    Unified Router SHA-256: {modelOps.quantExport.unifiedRouterSha256.slice(0, 32)}…
                  </div>
                </div>

                <div className="flex items-center gap-2 flex-wrap shrink-0">
                  {modelOps.quantExport.targetFormats.map((fmt) => (
                    <span
                      key={fmt}
                      className="num-tabular rounded-lg bg-[var(--bg-inset)] border border-[var(--border-default)] px-2.5 py-1 text-[11px] font-medium text-[var(--gold-primary)]"
                    >
                      {fmt}
                    </span>
                  ))}
                  {modelRegistry && (
                    <StatusBadge
                      tone={modelRegistry.v4_corpus_trained ? 'emerald' : 'amber'}
                      size="xs"
                      className="num-tabular"
                    >
                      注册表已加载 · v4_corpus_trained={String(modelRegistry.v4_corpus_trained)}
                    </StatusBadge>
                  )}
                </div>
              </div>

              {/* 4 Hardware & Training Telemetry Cards */}
              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="micro-label">训练设备 · LOCAL GPU</span>
                    <StatusBadge tone={modelOps.smokeTrain.passed ? 'emerald' : 'amber'} size="xs">
                      {modelOps.smokeTrain.passed ? '按实测结果展示' : '待验证'}
                    </StatusBadge>
                  </div>
                  <div className="text-xs font-semibold text-[var(--text-primary)] truncate">
                    RTX 4060 Laptop 8GB
                  </div>
                  <div className="num-tabular text-xl font-bold text-[var(--gold-bright)]">
                    {modelOps.gpuProfile.smokePeakVramGb.toFixed(2)} GB{' '}
                    <span className="text-xs font-normal text-[var(--text-tertiary)]">
                      / {modelOps.gpuProfile.vramTotalGb.toFixed(0)} GB NF4 QLoRA
                    </span>
                  </div>
                  <div className="text-[11px] text-[var(--text-secondary)] num-tabular">
                    100 步 Loss {modelOps.smokeTrain.initialLoss.toFixed(2)} →{' '}
                    {modelOps.smokeTrain.finalLoss.toFixed(2)} (-
                    {modelOps.smokeTrain.lossDescentPct.toFixed(1)}%) · 0 NaN
                  </div>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="micro-label">数据盘 · STORAGE DRIVE</span>
                    <StatusBadge tone="sapphire" size="xs">
                      外置 NVMe 数据盘
                    </StatusBadge>
                  </div>
                  <div className="text-xs font-semibold text-[var(--text-primary)]">
                    E: HP P900（仅用于模型/数据/日志存储）
                  </div>
                  <div className="num-tabular text-xl font-bold text-[var(--analytics-sapphire)]">
                    E:\曜金智投资料
                  </div>
                  <div className="text-[11px] text-[var(--text-secondary)]">
                    承载环境、权重缓存、样本库与运行记录（非 GPU 算力节点）
                  </div>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="micro-label">FIN-R1 VERIFIABLE GRPO</span>
                    <StatusBadge tone="emerald" size="xs">
                      G={modelOps.grpoAudit.groupSizeG}
                    </StatusBadge>
                  </div>
                  <div className="text-xs font-semibold text-[var(--text-primary)]">
                    5 维 Python 确定性奖励区分度
                  </div>
                  <div className="num-tabular text-xl font-bold text-[var(--alpha-emerald)]">
                    +{modelOps.grpoAudit.discriminationMargin.toFixed(3)}
                  </div>
                  <div className="text-[11px] text-[var(--text-secondary)] num-tabular">
                    Gold {modelOps.grpoAudit.meanGoldReward.toFixed(2)} vs Corrupted{' '}
                    {modelOps.grpoAudit.meanCorruptedReward.toFixed(2)} · KL β=
                    {modelOps.grpoAudit.klBeta}
                  </div>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="micro-label">65K CORPUS INTEGRITY</span>
                    <StatusBadge tone="emerald" size="xs">
                      0 LEAKAGE
                    </StatusBadge>
                  </div>
                  <div className="text-xs font-semibold text-[var(--text-primary)]">
                    四维组隔离 + FinMCP 评测防火墙
                  </div>
                  <div className="num-tabular text-xl font-bold text-[var(--gold-bright)]">
                    {modelOps.datasetFactory.targetTotal.toLocaleString('en-US')}{' '}
                    <span className="text-xs font-normal text-[var(--text-tertiary)]">样本</span>
                  </div>
                  <div className="text-[11px] text-[var(--text-secondary)] num-tabular">
                    数学验真 {(modelOps.datasetFactory.mathVerificationRate * 100).toFixed(0)}% ·
                    Starter 已产出 {modelOps.datasetFactory.starterSplits.total} 条
                  </div>
                </div>
              </div>
            </GlassCard>

            {/* 65,000-Sample 12-Domain Stacked Bar Chart (7 cols) + License Firewall Table (5 cols) */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
              <GlassCard variant="elevated" padding="md" className="xl:col-span-7 min-w-0">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <div>
                    <div className="micro-label text-[var(--gold-primary)]">
                      65,000-SAMPLE 12-DOMAIN TRAINING DATASET FACTORY
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                      12 大金融领域精确配比（Train 55,250 / Val 6,500 / Test 3,250）
                    </h3>
                  </div>
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <StatusBadge tone="emerald" size="xs">
                      0 跨集泄漏
                    </StatusBadge>
                    <StatusBadge tone="gold" size="xs">
                      FinMCP 防火墙完好
                    </StatusBadge>
                  </div>
                </div>
                <EChartContainer
                  option={dataset65kChartOption}
                  theme={theme}
                  height={380}
                  ariaLabel="65000样本12大金融领域训练验证测试分布图"
                />
              </GlassCard>

              <GlassCard variant="default" padding="md" className="xl:col-span-5 space-y-3 min-w-0">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div>
                    <div className="micro-label text-[var(--gold-primary)]">
                      OPEN-SOURCE LICENSE FIREWALL
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                      开源语料许可治理与评测防火墙
                    </h3>
                  </div>
                  <StatusBadge tone="crimson" size="xs">
                    NC-SA 严格禁训
                  </StatusBadge>
                </div>

                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/65 overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-[var(--border-subtle)] text-[10.5px] text-[var(--text-tertiary)]">
                        <th className="py-2 px-3 font-medium">数据集来源</th>
                        <th className="py-2 px-2 font-medium">开源协议</th>
                        <th className="py-2 px-2 text-right font-medium">65K 规划</th>
                        <th className="py-2 px-3 text-right font-medium">治理策略</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      {modelOps.datasetFactory.licenseGovernance.map((item) => (
                        <tr
                          key={item.dataset}
                          className="hover:bg-[var(--bg-surface-3)]/40 transition-colors"
                        >
                          <td className="py-2 px-3 font-semibold text-[var(--text-primary)] whitespace-nowrap">
                            {item.dataset}
                          </td>
                          <td className="py-2 px-2 text-[11px] text-[var(--text-secondary)]">
                            {item.license}
                          </td>
                          <td className="py-2 px-2 text-right num-tabular text-[var(--text-primary)]">
                            {item.planned65k.toLocaleString('en-US')}
                          </td>
                          <td className="py-2 px-3 text-right whitespace-nowrap">
                            {item.evalOnlyFirewall ? (
                              <StatusBadge tone="crimson" size="xs">
                                EVAL-ONLY
                              </StatusBadge>
                            ) : (
                              <StatusBadge tone="emerald" size="xs">
                                商用可训
                              </StatusBadge>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="rounded-xl bg-[var(--bg-surface-3)]/60 border border-[var(--border-subtle)] p-2.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                  <strong className="text-[var(--text-primary)]">零泄漏与合规红线：</strong>
                  <code className="num-tabular mx-0.5 rounded bg-[var(--bg-inset)] px-1 py-0.5 text-[10.5px] text-[var(--gold-primary)]">
                    FinMCP-Bench
                  </code>
                  与
                  <code className="num-tabular mx-0.5 rounded bg-[var(--bg-inset)] px-1 py-0.5 text-[10.5px] text-[var(--gold-primary)]">
                    FinanceIQ
                  </code>
                  物理隔离至独立评测目录（
                  <code className="num-tabular text-[10.5px] text-[var(--risk-crimson)]">
                    eval_only=True
                  </code>
                  ），严禁流入训练集；全部样本按 4 轴复合键（entity / time / source / case）组隔离切分。
                </div>
              </GlassCard>
            </div>

            {/* 11-Phase Implementation Roadmap Cards */}
            <GlassCard variant="default" padding="md" className="space-y-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="micro-label text-[var(--gold-primary)]">
                    11-PHASE ENTERPRISE IMPLEMENTATION ROADMAP
                  </div>
                  <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                    11 阶段企业级落地路线图与硬性准出红线 (Exit Gates)
                  </h3>
                </div>
                <StatusBadge tone="gold" size="sm" dot>
                  按实测状态展示 · 训练设备 RTX 4060 Laptop 8GB / 数据盘 E: HP P900
                </StatusBadge>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
                {modelOps.roadmap11Phases.map((p) => {
                  const statusTone: StatusTone =
                    p.status === 'completed'
                      ? 'emerald'
                      : p.status === 'ready-for-gpu'
                        ? 'gold'
                        : 'sapphire';
                  const statusText =
                    p.status === 'completed'
                      ? '已验证'
                      : p.status === 'ready-for-gpu'
                        ? '待 GPU 训练'
                        : '进行中';

                  return (
                    <div
                      key={p.phase}
                      className={cn(
                        'rounded-xl border p-3 space-y-1.5 transition-colors',
                        p.status === 'ready-for-gpu'
                          ? 'bg-[var(--gold-wash)]/45 border-[var(--border-gold)]'
                          : 'bg-[var(--bg-surface-2)]/80 border-[var(--border-subtle)]'
                      )}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="num-tabular text-[11px] font-bold text-[var(--gold-primary)]">
                          {p.phase}
                        </span>
                        <StatusBadge tone={statusTone} size="xs" dot>
                          {statusText}
                        </StatusBadge>
                      </div>
                      <div className="text-xs font-semibold text-[var(--text-primary)] leading-snug">
                        {p.titleCn}
                      </div>
                      <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
                        {p.milestoneCn}
                      </p>
                      <div className="pt-1 border-t border-[var(--border-subtle)] text-[10.5px] text-[var(--text-tertiary)]">
                        门禁：{p.exitGateCn}
                      </div>
                    </div>
                  );
                })}
              </div>
            </GlassCard>

            {/* Collapsible HP P900 20-Directory Enterprise Architecture Map */}
            <GlassCard variant="default" padding="md" className="space-y-3">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  <div className="h-9 w-9 rounded-xl bg-[var(--gold-wash)] border border-[var(--border-gold)] flex items-center justify-center text-[var(--gold-primary)] shrink-0">
                    <FolderTree className="h-4 w-4" />
                  </div>
                  <div className="min-w-0">
                    <div className="micro-label text-[var(--gold-primary)]">
                      E: HP P900 数据盘 20 目录规划结构
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)] truncate">
                      {modelOps.layout20Dirs.targetRoot}（{modelOps.layout20Dirs.directoryCount}{' '}
                      主目录 · {modelOps.layout20Dirs.totalSubdirectories} 子目录）
                    </h3>
                  </div>
                </div>

                <div className="flex items-center gap-2 flex-wrap">
                  <div className="flex items-center gap-2 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] px-3 py-1.5 max-w-full overflow-x-auto">
                    <Terminal className="h-3.5 w-3.5 text-[var(--gold-primary)] shrink-0" />
                    <code className="num-tabular text-[11px] text-[var(--text-primary)] whitespace-nowrap">
                      {modelOps.layout20Dirs.provisioningCommand}
                    </code>
                  </div>
                  <GoldButton
                    variant="secondary"
                    size="xs"
                    leftIcon={<Copy className="h-3 w-3" />}
                    onClick={handleCopyBootstrapCmd}
                  >
                    复制命令
                  </GoldButton>
                  <GoldButton
                    variant="ghost"
                    size="xs"
                    rightIcon={
                      show20Dirs ? (
                        <ChevronUp className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" />
                      )
                    }
                    onClick={() => setShow20Dirs((v) => !v)}
                  >
                    {show20Dirs ? '收起 20 目录详情' : '展开全部 20 目录'}
                  </GoldButton>
                </div>
              </div>

              <AnimatePresence initial={false}>
                {show20Dirs && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{
                      height: 'auto',
                      opacity: 1,
                      transition: { duration: 0.25, ease: LUXURY_EASE },
                    }}
                    exit={{ height: 0, opacity: 0, transition: { duration: 0.16 } }}
                    className="overflow-hidden"
                  >
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-2 border-t border-[var(--border-subtle)]">
                      {modelOps.layout20Dirs.directories.map((dir) => (
                        <div
                          key={dir.index}
                          className="rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] p-3 space-y-1.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="num-tabular text-xs font-semibold text-[var(--gold-primary)]">
                              {dir.dirName}
                            </span>
                            <div className="flex items-center gap-1.5 shrink-0">
                              <StatusBadge tone="neutral" size="xs">
                                {dir.phaseOwner}
                              </StatusBadge>
                              <StatusBadge tone="sapphire" size="xs">
                                {dir.storageTier}
                              </StatusBadge>
                            </div>
                          </div>
                          <p className="text-[11.5px] text-[var(--text-secondary)]">
                            {dir.purposeCn}
                          </p>
                          <div className="flex flex-wrap gap-1">
                            {dir.subdirectories.map((sub) => (
                              <code
                                key={sub}
                                className="num-tabular rounded bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--text-tertiary)]"
                              >
                                /{sub}
                              </code>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </GlassCard>
          </motion.div>
        )}

        {/* ====================================================================
            TAB 2: BGE-M3 + FAISS + BM25 HYBRID RAG & PYMUPDF REPORT PARSER
           ==================================================================== */}
        {activeTab === 'rag-parser' && (
          <motion.div
            key="tab-rag-parser"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.24, ease: LUXURY_EASE } }}
            exit={{ opacity: 0, y: -4, transition: { duration: 0.14 } }}
            className="space-y-5"
          >
            {/* SECTION A: LIVE Hybrid RAG Search Console */}
            <GlassCard variant="gold-accent" padding="md" className="space-y-4">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                <div>
                  <div className="micro-label text-[var(--gold-primary)]">
                    HYBRID FINANCIAL KNOWLEDGE BASE · 混合检索器实时状态
                  </div>
                  <h3 className="text-base font-semibold text-[var(--text-primary)] mt-0.5">
                    实时混合金融法规与投研知识库检索引擎
                  </h3>
                </div>
                <div className="flex items-center gap-2 flex-wrap">
                  <StatusBadge
                    tone={ragResult?.bgem3Loaded ? 'emerald' : 'sapphire'}
                    size="xs"
                    className="num-tabular"
                  >
                    当前检索器：{ragResult?.activeRetriever ?? 'bm25_plus_lsa_faiss'}（
                    {ragResult?.bgem3Loaded ? 'BGE-M3 已加载' : 'BM25 + LSA/FAISS'}）
                  </StatusBadge>
                  <StatusBadge tone="gold" size="xs" className="num-tabular">
                    语料库 {ragResult?.docCount ?? 44} 篇 · {ragResult?.latencyMs ?? 4}ms
                  </StatusBadge>
                  <GoldButton
                    variant="secondary"
                    size="xs"
                    leftIcon={<Plus className="h-3.5 w-3.5" />}
                    onClick={() => setShowIngestForm((v) => !v)}
                  >
                    {showIngestForm ? '收起入库表单' : '入库新金融知识'}
                  </GoldButton>
                </div>
              </div>

              {/* Search Input + 4 Institutional Quick Chips */}
              <div className="space-y-2.5">
                <div className="flex flex-col sm:flex-row gap-2">
                  <div className="relative flex-1 min-w-0">
                    <Search className="h-4 w-4 text-[var(--gold-primary)] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      type="text"
                      value={ragQuery}
                      onChange={(e) => setRagQuery(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') void handleSearchRag();
                      }}
                      placeholder="检索金融法规、税损规则、量化模型原理或宏观对冲逻辑..."
                      className="w-full h-10 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] focus:border-[var(--border-gold-strong)] pl-10 pr-4 text-xs sm:text-[13px] text-[var(--text-primary)] outline-none"
                    />
                  </div>
                  <GoldButton
                    variant="primary"
                    size="md"
                    loading={ragLoading}
                    leftIcon={<Search className="h-3.5 w-3.5" />}
                    onClick={() => void handleSearchRag()}
                  >
                    混合检索 (RRF)
                  </GoldButton>
                </div>

                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-[11px] text-[var(--text-tertiary)] mr-1">快捷检索:</span>
                  {QUICK_RAG_QUERIES.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => void handleSearchRag(q)}
                      className={cn(
                        'rounded-lg px-2.5 py-1 text-[11px] font-medium border transition-colors',
                        ragQuery === q
                          ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-primary)]'
                          : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)] hover:text-[var(--text-primary)]'
                      )}
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>

              {/* Collapsible Live Knowledge Ingestion Form */}
              <AnimatePresence initial={false}>
                {showIngestForm && (
                  <motion.form
                    onSubmit={(e) => void handleIngestRag(e)}
                    initial={{ height: 0, opacity: 0 }}
                    animate={{
                      height: 'auto',
                      opacity: 1,
                      transition: { duration: 0.22, ease: LUXURY_EASE },
                    }}
                    exit={{ height: 0, opacity: 0, transition: { duration: 0.14 } }}
                    className="overflow-hidden"
                  >
                    <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-gold)] p-4 space-y-3">
                      <div className="micro-label text-[var(--gold-primary)]">
                        LIVE KNOWLEDGE INGESTION · 在线写入混合索引（自动签发 SHA-256 溯源码）
                      </div>
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                        <input
                          type="text"
                          value={ingestTitle}
                          onChange={(e) => setIngestTitle(e.target.value)}
                          placeholder="文档标题（如：2026跨境ETF分红预提税新规）"
                          className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-default)] px-3 py-2 text-xs text-[var(--text-primary)] outline-none focus:border-[var(--border-gold-strong)]"
                        />
                        <select
                          value={ingestCategory}
                          onChange={(e) => setIngestCategory(e.target.value)}
                          className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-default)] px-3 py-2 text-xs text-[var(--text-primary)] outline-none focus:border-[var(--border-gold-strong)]"
                        >
                          {RAG_CATEGORIES.map((c) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                        <input
                          type="text"
                          value={ingestAuthority}
                          onChange={(e) => setIngestAuthority(e.target.value)}
                          placeholder="发布权威机构"
                          className="rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-default)] px-3 py-2 text-xs text-[var(--text-primary)] outline-none focus:border-[var(--border-gold-strong)]"
                        />
                      </div>
                      <textarea
                        rows={3}
                        value={ingestContent}
                        onChange={(e) => setIngestContent(e.target.value)}
                        placeholder="粘贴金融法规条文、投研结论或量化合规指南正文..."
                        className="w-full rounded-xl bg-[var(--bg-surface-2)] border border-[var(--border-default)] px-3 py-2 text-xs text-[var(--text-primary)] outline-none focus:border-[var(--border-gold-strong)]"
                      />
                      <div className="flex justify-end gap-2">
                        <GoldButton
                          variant="ghost"
                          size="xs"
                          onClick={() => setShowIngestForm(false)}
                        >
                          取消
                        </GoldButton>
                        <GoldButton
                          type="submit"
                          variant="primary"
                          size="xs"
                          loading={ingestSubmitting}
                          leftIcon={<Plus className="h-3.5 w-3.5" />}
                        >
                          写入混合索引并验证溯源
                        </GoldButton>
                      </div>
                    </div>
                  </motion.form>
                )}
              </AnimatePresence>

              {/* Ranked Hybrid RAG Results */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
                {(ragResult?.results ?? []).map((chunk, idx) => (
                  <div
                    key={`${chunk.docId}-${idx}`}
                    className="rounded-2xl bg-[var(--bg-surface-2)]/85 border border-[var(--border-subtle)] hover:border-[var(--border-gold)] transition-colors p-4 space-y-2.5"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 flex-wrap mb-1">
                          <span className="num-tabular text-[11px] font-bold text-[var(--gold-primary)]">
                            #{idx + 1}
                          </span>
                          <StatusBadge tone="gold" size="xs" className="num-tabular">
                            {chunk.citationTag}
                          </StatusBadge>
                          <StatusBadge tone="neutral" size="xs">
                            {chunk.category}
                          </StatusBadge>
                        </div>
                        <h4 className="text-[13.5px] font-semibold text-[var(--text-primary)] leading-snug">
                          {chunk.title}
                        </h4>
                      </div>
                    </div>

                    <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                      {chunk.content}
                    </p>

                    {/* BM25 / Vector / RRF Score Pills + SHA-256 Provenance */}
                    <div className="pt-2 border-t border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2 text-[11px] num-tabular">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="rounded-md bg-[var(--analytics-sapphire-soft)] text-[var(--analytics-sapphire)] px-1.5 py-0.5 font-medium">
                          BM25 {chunk.bm25Score.toFixed(2)}
                        </span>
                        <span className="rounded-md bg-[var(--alpha-emerald-soft)] text-[var(--alpha-emerald)] px-1.5 py-0.5 font-medium">
                          Vec {chunk.vectorScore.toFixed(3)}
                        </span>
                        <span className="rounded-md bg-[var(--gold-wash)] text-[var(--gold-primary)] px-1.5 py-0.5 font-semibold">
                          RRF {chunk.rrfScore.toFixed(4)}
                        </span>
                      </div>
                      <span className="text-[10.5px] text-[var(--text-tertiary)] truncate">
                        {chunk.asOfDate} · sha256:{chunk.sha256.slice(0, 10)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </GlassCard>

            {/* SECTION B: LIVE PyMuPDF + OCR Financial Report Parser & Accounting Identity Gate */}
            <GlassCard variant="elevated" padding="md" className="space-y-4">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                <div>
                  <div className="micro-label text-[var(--gold-primary)]">
                    PYMUPDF + RAPIDOCR FINANCIAL STATEMENT PARSER &amp; ACCOUNTING GATE
                  </div>
                  <h3 className="text-base font-semibold text-[var(--text-primary)] mt-0.5">
                    上市公司财报结构化抽取与会计恒等式硬校验台
                  </h3>
                </div>

                <div className="flex items-center gap-1.5 flex-wrap">
                  {(reportSamples.length > 0
                    ? reportSamples
                    : [
                        { sampleId: 'moutai_2025', companyCn: '贵州茅台 2025' },
                        { sampleId: 'catl_2025', companyCn: '宁德时代 2025' },
                        { sampleId: 'apple_fy2025', companyCn: 'Apple FY2025' },
                      ]
                  ).map((s) => {
                    const active = !useCustomReportText && selectedSampleId === s.sampleId;
                    return (
                      <button
                        key={s.sampleId}
                        type="button"
                        onClick={() => void handleAnalyzeSample(s.sampleId)}
                        className={cn(
                          'rounded-xl px-3 py-1.5 text-xs font-medium border transition-colors',
                          active
                            ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-primary)]'
                            : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:border-[var(--border-gold)]'
                        )}
                      >
                        {s.companyCn.split('（')[0]}
                      </button>
                    );
                  })}

                  <button
                    type="button"
                    onClick={() => setUseCustomReportText((v) => !v)}
                    className={cn(
                      'rounded-xl px-3 py-1.5 text-xs font-medium border transition-colors',
                      useCustomReportText
                        ? 'bg-[var(--analytics-sapphire-soft)] border-[color:color-mix(in_srgb,var(--analytics-sapphire)_40%,transparent)] text-[var(--analytics-sapphire)]'
                        : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)]'
                    )}
                  >
                    自定义文本解析
                  </button>

                  <GoldButton
                    variant="danger"
                    size="xs"
                    leftIcon={<ShieldAlert className="h-3.5 w-3.5" />}
                    onClick={handleInjectOcrTypoTest}
                  >
                    模拟 OCR 错字拦截
                  </GoldButton>
                </div>
              </div>

              {useCustomReportText && (
                <div className="rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] p-3 space-y-2.5">
                  <textarea
                    rows={5}
                    value={customReportText}
                    onChange={(e) => setCustomReportText(e.target.value)}
                    className="num-tabular w-full rounded-lg bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] p-2.5 text-xs text-[var(--text-primary)] outline-none focus:border-[var(--border-gold-strong)]"
                  />
                  <div className="flex justify-end">
                    <GoldButton
                      size="xs"
                      loading={reportLoading}
                      leftIcon={<FileSearch className="h-3.5 w-3.5" />}
                      onClick={() => void handleAnalyzeCustomText()}
                    >
                      立即解析并运行会计恒等式校验
                    </GoldButton>
                  </div>
                </div>
              )}

              {reportResult && (
                <div className="space-y-4">
                  {/* Accounting Identity Gate Banner */}
                  <div
                    className={cn(
                      'rounded-2xl border p-4 flex flex-col gap-3',
                      reportResult.allIdentitiesPassed
                        ? 'bg-[var(--alpha-emerald-soft)] border-[color:color-mix(in_srgb,var(--alpha-emerald)_35%,transparent)]'
                        : 'bg-[var(--risk-crimson-soft)] border-[color:color-mix(in_srgb,var(--risk-crimson)_45%,transparent)]'
                    )}
                  >
                    <div className="flex items-start gap-3 min-w-0">
                      {reportResult.allIdentitiesPassed ? (
                        <CheckCircle2 className="h-5 w-5 text-[var(--alpha-emerald)] shrink-0 mt-0.5" />
                      ) : (
                        <AlertOctagon className="h-5 w-5 text-[var(--risk-crimson)] shrink-0 mt-0.5" />
                      )}
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span
                            className={cn(
                              'text-sm font-semibold',
                              reportResult.allIdentitiesPassed
                                ? 'text-[var(--alpha-emerald)]'
                                : 'text-[var(--risk-crimson)]'
                            )}
                          >
                            {reportResult.allIdentitiesPassed
                              ? '会计恒等式校验门通过 · 总资产 = 总负债 + 股东权益'
                              : '会计恒等式校验拦截 · REQUIRES HUMAN REVIEW'}
                          </span>
                          <StatusBadge
                            tone={reportResult.allIdentitiesPassed ? 'emerald' : 'crimson'}
                            size="xs"
                            className="num-tabular"
                          >
                            恒等式误差 {reportResult.identityErrorPct.toFixed(3)}%
                          </StatusBadge>
                          <StatusBadge
                            tone={
                              INPUT_SOURCE_KIND_META[reportResult.inputSourceKind]?.tone ?? 'gold'
                            }
                            size="xs"
                          >
                            输入来源：
                            {INPUT_SOURCE_KIND_META[reportResult.inputSourceKind]?.labelCn ??
                              '内置示例'}
                          </StatusBadge>
                        </div>
                        <div className="text-xs text-[var(--text-secondary)] mt-0.5">
                          {reportResult.reportTitle} · 引擎：{reportResult.extractorEngine}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5 flex-wrap pt-2.5 border-t border-[var(--border-subtle)]">
                      {reportResult.identityChecks.map((chk) => (
                        <StatusBadge
                          key={chk.ruleId}
                          tone={chk.passed ? 'emerald' : 'crimson'}
                          size="xs"
                          className="num-tabular"
                        >
                          {chk.ruleId}: {chk.passed ? 'PASS' : 'BREACH'}
                        </StatusBadge>
                      ))}
                    </div>
                  </div>

                  {/* 10 Extracted Financial Metrics Grid */}
                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
                    {reportResult.metrics.map((m) => (
                      <div
                        key={m.key}
                        className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3 space-y-1"
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className="text-[11px] text-[var(--text-tertiary)] truncate">
                            {m.labelCn}
                          </span>
                          <span
                            className={cn(
                              'h-2 w-2 rounded-full shrink-0',
                              m.verified
                                ? 'bg-[var(--alpha-emerald)]'
                                : 'bg-[var(--risk-crimson)]'
                            )}
                          />
                        </div>
                        <div className="num-tabular text-base font-semibold text-[var(--text-primary)] truncate">
                          {m.formatted}
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Detailed Identity Audit Rules */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                    {reportResult.identityChecks.map((chk) => (
                      <div
                        key={`detail-${chk.ruleId}`}
                        className="rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] p-3 space-y-1"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-[var(--text-primary)]">
                            {chk.nameCn}
                          </span>
                          <StatusBadge tone={chk.passed ? 'emerald' : 'crimson'} size="xs">
                            {chk.passed ? '通过' : '拦截'}
                          </StatusBadge>
                        </div>
                        <div className="text-[11px] text-[var(--text-tertiary)]">
                          规则：{chk.expectedFormulaCn}
                        </div>
                        <div className="num-tabular text-[11px] text-[var(--text-secondary)]">
                          实测：{chk.actualDetailCn}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </GlassCard>
          </motion.div>
        )}

        {/* ====================================================================
            TAB 3: LANGGRAPH STATEGRAPH ORCHESTRATION & SQLITE WAL MEMORY
           ==================================================================== */}
        {activeTab === 'langgraph-memory' && (
          <motion.div
            key="tab-langgraph-memory"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.24, ease: LUXURY_EASE } }}
            exit={{ opacity: 0, y: -4, transition: { duration: 0.14 } }}
            className="space-y-5"
          >
            {/* SECTION A: LIVE LangGraph StateGraph Execution Studio */}
            <GlassCard variant="gold-accent" padding="md" className="space-y-4">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                <div>
                  <div className="micro-label text-[var(--gold-primary)]">
                    LANGGRAPH STATEGRAPH ORCHESTRATION · 8-NODE VETO &amp; ZERO-HALLUCINATION GATE
                  </div>
                  <h3 className="text-base font-semibold text-[var(--text-primary)] mt-0.5">
                    实时 LangGraph 多节点状态机编排与本地 Qwen3.5-4B 零幻觉验证台
                  </h3>
                </div>

                <div className="flex items-center gap-2 flex-wrap">
                  <button
                    type="button"
                    onClick={() => setLgStrictAudit((v) => !v)}
                    className={cn(
                      'inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium border transition-colors',
                      lgStrictAudit
                        ? 'bg-[var(--risk-crimson-soft)] border-[color:color-mix(in_srgb,var(--risk-crimson)_40%,transparent)] text-[var(--risk-crimson)]'
                        : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)]'
                    )}
                  >
                    <ShieldAlert className="h-3.5 w-3.5" />
                    严格风控 VETO 复议：{lgStrictAudit ? '开启' : '关闭'}
                  </button>
                </div>
              </div>

              {/* Prompt Input + Primary CTA */}
              <div className="space-y-2">
                <div className="flex flex-col sm:flex-row gap-2">
                  <input
                    type="text"
                    value={lgQuery}
                    onChange={(e) => setLgQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && !lgRunning) void handleRunLangGraph();
                    }}
                    placeholder="输入投顾任务指令，触发 LangGraph 8 节点闭环编排..."
                    className="flex-1 h-10 rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] focus:border-[var(--border-gold-strong)] px-3.5 text-xs sm:text-[13px] text-[var(--text-primary)] outline-none"
                  />
                  <GoldButton
                    variant="primary"
                    size="md"
                    loading={lgRunning}
                    leftIcon={<Play className="h-3.5 w-3.5 fill-current" />}
                    onClick={() => void handleRunLangGraph()}
                  >
                    运行 LangGraph 全链路编排
                  </GoldButton>
                </div>

                <div className="flex items-center gap-1.5 flex-wrap">
                  {QUICK_LANGGRAPH_PROMPTS.map((p, idx) => (
                    <button
                      key={`lgp-${idx}`}
                      type="button"
                      onClick={() => void handleRunLangGraph(p)}
                      className="rounded-lg bg-[var(--bg-surface-2)] border border-[var(--border-subtle)] hover:border-[var(--border-gold)] px-2.5 py-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] truncate max-w-full sm:max-w-[340px]"
                    >
                      示例 {idx + 1}：{p}
                    </button>
                  ))}
                </div>
              </div>

              {/* Grounding & 5-State Approval Telemetry Strip */}
              {lgResult && (
                <>
                  <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                    <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3">
                      <div className="text-[11px] text-[var(--text-tertiary)]">
                        风控审批状态（5态契约）
                      </div>
                      <div className="mt-1 flex items-center gap-1.5 flex-wrap">
                        <StatusBadge
                          tone={
                            APPROVAL_STATUS_META[lgResult.approvalStatus]?.tone ?? 'neutral'
                          }
                          size="sm"
                          dot
                        >
                          {APPROVAL_STATUS_META[lgResult.approvalStatus]?.labelCn ??
                            lgResult.approvalStatusCn}
                        </StatusBadge>
                        <code className="num-tabular text-[10px] text-[var(--text-tertiary)]">
                          {lgResult.approvalStatus}
                        </code>
                      </div>
                      <div className="text-[10.5px] text-[var(--text-tertiary)] mt-1">
                        {APPROVAL_STATUS_META[lgResult.approvalStatus]?.hintCn}
                      </div>
                    </div>

                    <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3">
                      <div className="text-[11px] text-[var(--text-tertiary)]">引用与数值校验</div>
                      <div className="num-tabular text-lg font-bold text-[var(--alpha-emerald)] mt-0.5">
                        {lgResult.fabricatedFiguresCount === 0
                          ? '引用检查通过'
                          : `检出 ${lgResult.fabricatedFiguresCount} 处异常`}
                      </div>
                      <div className="text-[10.5px] text-[var(--text-tertiary)]">
                        引用命中率 {(lgResult.citationsVerifiedRate * 100).toFixed(0)}% · 外部 LLM ={' '}
                        {lgResult.externalLlmDependency}
                      </div>
                    </div>

                    <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3">
                      <div className="text-[11px] text-[var(--text-tertiary)]">风控 VETO 回环</div>
                      <div
                        className={cn(
                          'num-tabular text-lg font-bold mt-0.5',
                          lgResult.approvalStatus === 'infeasible'
                            ? 'text-[var(--risk-crimson)]'
                            : lgResult.vetoTriggered
                              ? 'text-[var(--gold-primary)]'
                              : 'text-[var(--alpha-emerald)]'
                        )}
                      >
                        {lgResult.approvalStatus === 'infeasible'
                          ? '重算后仍无可行解'
                          : lgResult.vetoTriggered
                            ? `触发 ×${Math.max(1, lgResult.remediationRounds)} 已复核`
                            : '按实测结果展示'}
                      </div>
                      <div className="text-[10.5px] text-[var(--text-tertiary)]">
                        {lgResult.nodes.length} 节点轨迹
                      </div>
                    </div>

                    <div className="rounded-xl bg-[var(--bg-surface-2)]/90 border border-[var(--border-subtle)] p-3">
                      <div className="text-[11px] text-[var(--text-tertiary)]">全链路端到端耗时</div>
                      <div className="num-tabular text-lg font-bold text-[var(--analytics-sapphire)] mt-0.5">
                        {lgResult.totalDurationMs} ms
                      </div>
                      <div className="num-tabular text-[10.5px] text-[var(--text-tertiary)] truncate">
                        Run: {lgResult.runId}
                      </div>
                    </div>
                  </div>

                  {/* Execution Trace Grid (7 cols) + Grounded Explanation Panel (5 cols) */}
                  <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
                    <div className="xl:col-span-7 space-y-2.5 min-w-0">
                      <div className="micro-label text-[var(--gold-primary)] flex items-center gap-1.5">
                        <GitBranch className="h-3.5 w-3.5" />
                        LANGGRAPH NODE EXECUTION TRACE ({lgResult.nodes.length} STEPS)
                      </div>
                      <div className="space-y-2">
                        {lgResult.nodes.map((node, idx) => (
                          <div
                            key={`${node.nodeId}-${idx}`}
                            className={cn(
                              'rounded-xl border p-3 space-y-1.5',
                              node.status === 'veto'
                                ? 'bg-[var(--risk-crimson-soft)]/70 border-[color:color-mix(in_srgb,var(--risk-crimson)_45%,transparent)]'
                                : node.status === 'remediated'
                                  ? 'bg-[var(--gold-wash)]/55 border-[var(--border-gold-strong)]'
                                  : 'bg-[var(--bg-surface-2)]/85 border-[var(--border-subtle)]'
                            )}
                          >
                            <div className="flex items-center justify-between gap-2 flex-wrap">
                              <div className="flex items-center gap-2 min-w-0">
                                <span className="num-tabular text-[11px] font-bold text-[var(--gold-primary)]">
                                  0{idx + 1}
                                </span>
                                <span className="text-xs font-semibold text-[var(--text-primary)] truncate">
                                  {node.nodeNameCn}
                                </span>
                                <code className="num-tabular text-[10px] text-[var(--text-tertiary)] hidden sm:inline">
                                  {node.nodeId}
                                </code>
                              </div>
                              <div className="flex items-center gap-1.5 shrink-0">
                                <StatusBadge
                                  tone={
                                    node.status === 'veto'
                                      ? 'crimson'
                                      : node.status === 'remediated'
                                        ? 'gold'
                                        : 'emerald'
                                  }
                                  size="xs"
                                >
                                  {node.status.toUpperCase()}
                                </StatusBadge>
                                <span className="num-tabular text-[10.5px] text-[var(--text-tertiary)]">
                                  {node.durationMs}ms
                                </span>
                              </div>
                            </div>
                            <p className="text-[11.5px] leading-relaxed text-[var(--text-secondary)]">
                              {sanitizeProse(node.summaryCn)}
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="xl:col-span-5 space-y-3 min-w-0">
                      <div className="rounded-2xl bg-[var(--bg-inset)]/80 border border-[var(--border-gold)] p-4 space-y-3">
                        <div className="flex items-center justify-between gap-2 flex-wrap">
                          <span className="micro-label text-[var(--gold-primary)] flex items-center gap-1.5">
                            <Sparkles className="h-3.5 w-3.5" />
                            GROUNDED LOCAL EXPLANATION
                          </span>
                          <StatusBadge
                            tone={
                              lgResult.fabricatedFiguresCount === 0 ? 'emerald' : 'crimson'
                            }
                            size="xs"
                          >
                            {lgResult.fabricatedFiguresCount === 0
                              ? '引用检查通过'
                              : `检出 ${lgResult.fabricatedFiguresCount} 处引用异常`}
                          </StatusBadge>
                        </div>

                        {renderFormattedNarrative(lgResult.finalAnswerCn)}

                        {lgResult.approvalStatus === 'infeasible' && lgResult.infeasibleReport && (
                          <div className="rounded-xl bg-[var(--risk-crimson-soft)] border border-[color:color-mix(in_srgb,var(--risk-crimson)_40%,transparent)] p-3 space-y-2">
                            <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--risk-crimson)]">
                              <AlertOctagon className="h-4 w-4 shrink-0" />
                              <span>没有可行组合 · 已拦截采纳</span>
                            </div>
                            <p className="text-[11.5px] text-[var(--text-secondary)]">
                              {lgResult.infeasibleReport.reasonCn}
                            </p>
                            {lgResult.infeasibleReport.failedConstraints.length > 0 && (
                              <div className="space-y-1">
                                <div className="text-[10.5px] font-semibold text-[var(--text-primary)]">
                                  未通过的硬约束：
                                </div>
                                <ul className="space-y-1 text-[11px] text-[var(--text-secondary)]">
                                  {lgResult.infeasibleReport.failedConstraints.map((fc, i) => (
                                    <li key={`${fc.checkId}-${i}`} className="num-tabular">
                                      • {fc.ruleCn || fc.checkId}
                                      {fc.detailCn ? `：${fc.detailCn}` : ''}
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                            {lgResult.infeasibleReport.userAdjustableOptions.length > 0 && (
                              <div className="space-y-1 pt-1 border-t border-[var(--border-subtle)]">
                                <div className="text-[10.5px] font-semibold text-[var(--text-primary)]">
                                  用户可调整选项：
                                </div>
                                <ul className="space-y-1 text-[11px] text-[var(--text-secondary)]">
                                  {lgResult.infeasibleReport.userAdjustableOptions.map((opt) => (
                                    <li key={opt.optionId}>
                                      • <strong>{opt.labelCn}</strong>：{opt.descriptionCn}
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>
                        )}

                        <div className="pt-2.5 border-t border-[var(--border-subtle)] space-y-2">
                          <div className="micro-label">VERIFIED CITATIONS · 可追溯证据链</div>
                          <div className="flex flex-wrap gap-1.5">
                            {lgResult.citations.map((cit) => (
                              <StatusBadge key={cit} tone="gold" size="xs" className="num-tabular">
                                {cit}
                              </StatusBadge>
                            ))}
                          </div>
                        </div>

                        <GoldButton
                          variant="primary"
                          size="sm"
                          fullWidth
                          loading={lgAdopting}
                          disabled={
                            lgResult.approvalStatus !== 'approved' || lgResult.canAdopt !== true
                          }
                          leftIcon={<Zap className="h-3.5 w-3.5" />}
                          onClick={() => void handleAdoptLangGraphWeights()}
                        >
                          {lgResult.approvalStatus === 'approved' && lgResult.canAdopt
                            ? '采纳为目标配置方案（非实盘交易）'
                            : `当前状态「${APPROVAL_STATUS_META[lgResult.approvalStatus]?.labelCn ?? lgResult.approvalStatusCn}」不可采纳`}
                        </GoldButton>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </GlassCard>

            {/* SECTION B: SQLite WAL Long-Term Memory & Feedback-to-DPO Studio */}
            {memoryData && (
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
                {/* Left 7 Cols: SQLite WAL Profile + Posterior Log + Advisory Memories */}
                <GlassCard variant="default" padding="md" className="xl:col-span-7 space-y-4 min-w-0">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="micro-label text-[var(--gold-primary)]">
                        SQLITE WAL LONG-TERM INVESTOR MEMORY
                      </div>
                      <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                        {memoryData.nameCn}（{memoryData.riskTier}）持久化档案与贝叶斯风险轨迹
                      </h3>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <StatusBadge tone="emerald" size="xs" dot>
                        WAL Mode ON
                      </StatusBadge>
                      <StatusBadge tone="gold" size="xs" className="num-tabular">
                        DPO 样本 {memoryData.dpoExportCount} 条
                      </StatusBadge>
                    </div>
                  </div>

                  {/* Balance Sheet Telemetry Strip */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                    <div className="rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] p-2.5">
                      <div className="text-[10.5px] text-[var(--text-tertiary)]">总资产</div>
                      <div className="num-tabular text-sm font-semibold text-[var(--text-primary)] mt-0.5">
                        {formatMoney(memoryData.totalAssetsCny, currency, true)}
                      </div>
                    </div>
                    <div className="rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] p-2.5">
                      <div className="text-[10.5px] text-[var(--text-tertiary)]">总负债</div>
                      <div className="num-tabular text-sm font-semibold text-[var(--risk-crimson)] mt-0.5">
                        {formatMoney(memoryData.totalLiabilitiesCny, currency, true)}
                      </div>
                    </div>
                    <div className="rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] p-2.5">
                      <div className="text-[10.5px] text-[var(--text-tertiary)]">家庭净资产</div>
                      <div className="num-tabular text-sm font-semibold text-[var(--gold-bright)] mt-0.5">
                        {formatMoney(memoryData.netWorthCny, currency, true)}
                      </div>
                    </div>
                    <div className="rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] p-2.5">
                      <div className="text-[10.5px] text-[var(--text-tertiary)]">应急缓冲 / 税率</div>
                      <div className="num-tabular text-sm font-semibold text-[var(--alpha-emerald)] mt-0.5">
                        {memoryData.liquidityMonths}月 · {(memoryData.marginalTaxRate * 100).toFixed(0)}%
                      </div>
                    </div>
                  </div>

                  {/* Bayesian Posterior History */}
                  <div className="space-y-2">
                    <div className="micro-label">BAYESIAN RISK POSTERIOR LOG · 贝叶斯风险演进</div>
                    <div className="space-y-2">
                      {memoryData.posteriorHistory.map((h) => (
                        <div
                          key={h.id}
                          className="rounded-xl bg-[var(--bg-surface-2)]/80 border border-[var(--border-subtle)] p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2"
                        >
                          <div className="min-w-0">
                            <div className="text-xs font-medium text-[var(--text-primary)]">
                              {h.triggerEventCn}
                            </div>
                            <div className="num-tabular text-[10.5px] text-[var(--text-tertiary)] mt-0.5">
                              {h.timestamp.slice(0, 10)} · 先验 {h.priorMean.toFixed(1)} → 后验{' '}
                              <strong className="text-[var(--gold-primary)]">
                                {h.posteriorMean.toFixed(1)}
                              </strong>
                            </div>
                          </div>
                          <StatusBadge tone="sapphire" size="xs" className="num-tabular shrink-0">
                            90% CI [{h.credibleLow.toFixed(1)}, {h.credibleHigh.toFixed(1)}]
                          </StatusBadge>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Persisted Advisory Memories */}
                  <div className="space-y-2">
                    <div className="micro-label">ADVISORY MEMORIES · 持久化投顾共识记忆</div>
                    <div className="space-y-2">
                      {memoryData.advisoryMemories.map((mem) => (
                        <div
                          key={mem.id}
                          className="rounded-xl bg-[var(--bg-inset)]/65 border border-[var(--border-subtle)] p-3 space-y-1"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <StatusBadge tone="neutral" size="xs">
                              {mem.category}
                            </StatusBadge>
                            <div className="flex items-center gap-1.5 num-tabular text-[10.5px] text-[var(--text-tertiary)]">
                              {mem.citationTag && (
                                <span className="text-[var(--gold-primary)] font-semibold">
                                  {mem.citationTag}
                                </span>
                              )}
                              <span>{mem.timestamp.slice(0, 10)}</span>
                            </div>
                          </div>
                          <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                            {mem.summaryCn}
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                </GlassCard>

                {/* Right 5 Cols: Live Feedback-to-DPO Studio */}
                <GlassCard variant="gold-accent" padding="md" className="xl:col-span-5 space-y-3.5 min-w-0">
                  <div>
                    <div className="micro-label text-[var(--gold-primary)] flex items-center gap-1.5">
                      <MessageSquarePlus className="h-3.5 w-3.5" />
                      CONTINUOUS FEEDBACK-TO-DPO LOOP
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)] mt-0.5">
                      提交反馈并自动生成 DPO 微调样本
                    </h3>
                    <p className="text-xs text-[var(--text-secondary)] mt-1 leading-relaxed">
                      客户与投顾专家的每条纠偏记录均持久化写入 SQLite WAL，并自动构造标准{' '}
                      <code className="num-tabular text-[11px] text-[var(--gold-primary)]">
                        (prompt, chosen, rejected)
                      </code>{' '}
                      偏好对驱动 Qwen3.5-4B 按月进化。
                    </p>
                  </div>

                  <form onSubmit={(e) => void handleSubmitDpoFeedback(e)} className="space-y-3">
                    <div className="space-y-1.5">
                      <label className="block text-[11px] font-medium text-[var(--text-secondary)]">
                        反馈评级 (Rating)
                      </label>
                      <div className="grid grid-cols-3 gap-1.5">
                        {[
                          { v: 5, label: '5★ 专家优选' },
                          { v: 3, label: '3★ 策略纠偏' },
                          { v: 1, label: '1★ 驳回修正' },
                        ].map((opt) => (
                          <button
                            key={opt.v}
                            type="button"
                            onClick={() => setFbRating(opt.v)}
                            className={cn(
                              'rounded-xl py-1.5 text-xs font-medium border transition-colors',
                              fbRating === opt.v
                                ? 'bg-[var(--gold-wash)] border-[var(--border-gold-strong)] text-[var(--gold-primary)]'
                                : 'bg-[var(--bg-surface-2)] border-[var(--border-subtle)] text-[var(--text-secondary)]'
                            )}
                          >
                            {opt.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-1">
                      <label className="block text-[11px] font-medium text-[var(--text-secondary)]">
                        原始提问 (Prompt)
                      </label>
                      <input
                        type="text"
                        value={fbPrompt}
                        onChange={(e) => setFbPrompt(e.target.value)}
                        className="w-full rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] px-3 py-2 text-xs text-[var(--text-primary)] outline-none focus:border-[var(--border-gold-strong)]"
                      />
                    </div>

                    <div className="space-y-1">
                      <label className="block text-[11px] font-medium text-[var(--text-secondary)]">
                        待优化回复 (Rejected Baseline)
                      </label>
                      <textarea
                        rows={2}
                        value={fbOriginal}
                        onChange={(e) => setFbOriginal(e.target.value)}
                        className="w-full rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] px-3 py-2 text-xs text-[var(--text-secondary)] outline-none focus:border-[var(--border-gold-strong)]"
                      />
                    </div>

                    <div className="space-y-1">
                      <label className="block text-[11px] font-medium text-[var(--text-secondary)]">
                        专家优选纠偏回复 (Chosen Target)
                      </label>
                      <textarea
                        rows={3}
                        value={fbCorrection}
                        onChange={(e) => setFbCorrection(e.target.value)}
                        className="w-full rounded-xl bg-[var(--bg-inset)] border border-[var(--border-default)] px-3 py-2 text-xs text-[var(--text-primary)] outline-none focus:border-[var(--border-gold-strong)]"
                      />
                    </div>

                    <GoldButton
                      type="submit"
                      variant="primary"
                      size="md"
                      fullWidth
                      loading={fbSubmitting}
                      leftIcon={<Database className="h-3.5 w-3.5" />}
                    >
                      写入 SQLite 并自动生成 DPO 偏好对
                    </GoldButton>
                  </form>

                  {lastDpoResponse && (
                    <div
                      className={cn(
                        'rounded-xl border p-3 space-y-1.5',
                        lastDpoResponse.status === 'recorded'
                          ? 'bg-[var(--alpha-emerald-soft)] border-[color:color-mix(in_srgb,var(--alpha-emerald)_32%,transparent)]'
                          : 'bg-[var(--risk-crimson-soft)] border-[color:color-mix(in_srgb,var(--risk-crimson)_40%,transparent)]'
                      )}
                    >
                      <div
                        className={cn(
                          'flex items-center justify-between text-xs font-semibold',
                          lastDpoResponse.status === 'recorded'
                            ? 'text-[var(--alpha-emerald)]'
                            : 'text-[var(--risk-crimson)]'
                        )}
                      >
                        <span>
                          {lastDpoResponse.status === 'recorded'
                            ? `反馈保存回执 #${lastDpoResponse.feedbackId}`
                            : '反馈持久化失败（后端离线）'}
                        </span>
                        <span className="num-tabular">
                          {lastDpoResponse.status === 'recorded'
                            ? `DPO 导出 ${lastDpoResponse.dpoExportCount} 对`
                            : '未写入 SQLite · 未导出 DPO'}
                        </span>
                      </div>
                      {lastDpoResponse.errorCn ? (
                        <p className="text-[11px] text-[var(--text-secondary)]">
                          {lastDpoResponse.errorCn}
                        </p>
                      ) : (
                        <pre className="num-tabular text-[10.5px] leading-relaxed text-[var(--text-secondary)] overflow-x-auto whitespace-pre-wrap break-all">
                          {JSON.stringify(lastDpoResponse.dpoPreview, null, 2)}
                        </pre>
                      )}
                    </div>
                  )}
                </GlassCard>
              </div>
            )}
          </motion.div>
        )}

        {/* ====================================================================
            TAB 4: 10-KPI ENGINEERING ACCEPTANCE SCORECARD & DUCKDB LINEAGE
           ==================================================================== */}
        {activeTab === 'kpi-warehouse' && modelOps && warehouse && (
          <motion.div
            key="tab-kpi-warehouse"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.24, ease: LUXURY_EASE } }}
            exit={{ opacity: 0, y: -4, transition: { duration: 0.14 } }}
            className="space-y-5"
          >
            {/* 10-KPI Acceptance Summary Banner */}
            <GlassCard variant="gold-accent" padding="md">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="micro-label text-[var(--gold-primary)] flex items-center gap-1.5">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    EVALUATION SCORECARD &amp; DATA PROVENANCE
                  </div>
                  <h3 className="font-editorial text-xl font-semibold text-[var(--text-primary)]">
                    {modelOps.eval10Kpi.testSamplesEvaluated > 0
                      ? `工程评测按实测结果展示 · ${modelOps.eval10Kpi.passedKpis} / ${modelOps.eval10Kpi.totalKpis} 项达标`
                      : '尚未评测 · 等待运行独立评测集后按实测结果展示'}
                  </h3>
                  <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--text-secondary)] num-tabular">
                    <span>独立隔离测试集：{modelOps.eval10Kpi.testSamplesEvaluated} 条</span>
                    <span>·</span>
                    <span>稳定性压测：{modelOps.eval10Kpi.soakIterations} 轮</span>
                    <span>·</span>
                    <span>P50 {modelOps.eval10Kpi.soakP50Ms.toFixed(1)}ms</span>
                    <span>·</span>
                    <span>P95 {modelOps.eval10Kpi.soakP95Ms.toFixed(1)}ms</span>
                    <span>·</span>
                    <span>{modelOps.eval10Kpi.soakThroughputIps.toFixed(1)} iter/s</span>
                  </div>
                </div>
                <StatusBadge
                  tone={
                    modelOps.eval10Kpi.testSamplesEvaluated > 0
                      ? modelOps.eval10Kpi.passedKpis === modelOps.eval10Kpi.totalKpis
                        ? 'emerald'
                        : 'amber'
                      : 'neutral'
                  }
                  size="md"
                  dot
                >
                  {modelOps.eval10Kpi.testSamplesEvaluated > 0
                    ? modelOps.eval10Kpi.overallBadge
                    : '尚未评测'}
                </StatusBadge>
              </div>
            </GlassCard>

            {/* 10 Crisp KPI Status Cards Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
              {modelOps.eval10Kpi.kpis.map((kpi) => (
                <GlassCard
                  key={kpi.id}
                  variant="interactive"
                  padding="sm"
                  className="flex flex-col justify-between gap-2.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="num-tabular text-[11px] font-bold text-[var(--gold-primary)]">
                      {kpi.id}
                    </span>
                    <StatusBadge tone={kpi.passed ? 'emerald' : 'crimson'} size="xs" dot>
                      {kpi.status}
                    </StatusBadge>
                  </div>

                  <div>
                    <div className="text-xs font-semibold text-[var(--text-primary)] leading-snug">
                      {kpi.name}
                    </div>
                    <div
                      className={cn(
                        'num-tabular text-2xl font-bold mt-1.5',
                        kpi.passed ? 'text-[var(--alpha-emerald)]' : 'text-[var(--risk-crimson)]'
                      )}
                    >
                      {kpi.measuredDisplay}
                    </div>
                    <div className="num-tabular text-[11px] text-[var(--text-tertiary)] mt-0.5">
                      验收红线：{kpi.targetDisplay}
                    </div>
                  </div>

                  <div className="pt-2 border-t border-[var(--border-subtle)] text-[10.5px] leading-snug text-[var(--text-secondary)]">
                    {kpi.evidence}
                  </div>
                </GlassCard>
              ))}
            </div>

            {/* DuckDB + Parquet Warehouse Lineage & Macro Snapshot */}
            <GlassCard variant="elevated" padding="md" className="space-y-4">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  <div className="h-9 w-9 rounded-xl bg-[var(--analytics-sapphire-soft)] border border-[color:color-mix(in_srgb,var(--analytics-sapphire)_30%,transparent)] flex items-center justify-center text-[var(--analytics-sapphire)] shrink-0">
                    <HardDrive className="h-4 w-4" />
                  </div>
                  <div>
                    <div className="micro-label text-[var(--gold-primary)]">
                      DUCKDB + HIVE-PARTITIONED PARQUET WAREHOUSE LINEAGE
                    </div>
                    <h3 className="text-[15px] font-semibold text-[var(--text-primary)]">
                      不可变金融数仓血缘与 SHA-256 防篡改校验账本
                    </h3>
                  </div>
                </div>

                <div className="flex items-center gap-2 flex-wrap num-tabular">
                  <StatusBadge tone="sapphire" size="xs">
                    DuckDB {warehouse.duckdbVersion} · PyArrow {warehouse.pyarrowVersion}
                  </StatusBadge>
                  <StatusBadge tone="emerald" size="xs" dot>
                    可追溯率 {(warehouse.traceabilityRate * 100).toFixed(1)}% · 未追踪{' '}
                    {warehouse.untrackedSourceCount}
                  </StatusBadge>
                  <StatusBadge tone="neutral" size="xs">
                    As-Of {warehouse.asOfDate}
                  </StatusBadge>
                </div>
              </div>

              {/* Latest Macro Indicators Snapshot */}
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
                {[
                  { label: '美国 CPI YoY', val: `${warehouse.latestMacro.usCpiYoy.toFixed(2)}%` },
                  {
                    label: '美联储基准利率',
                    val: `${warehouse.latestMacro.fedFundsRate.toFixed(2)}%`,
                  },
                  {
                    label: '美债 10Y-2Y 利差',
                    val: `${warehouse.latestMacro.us10y2ySpread >= 0 ? '+' : ''}${warehouse.latestMacro.us10y2ySpread.toFixed(2)}%`,
                  },
                  {
                    label: '中国 10Y 国债 / PMI',
                    val: `${warehouse.latestMacro.cn10yYield.toFixed(2)}% / ${warehouse.latestMacro.cnPmi.toFixed(1)}`,
                  },
                  {
                    label: 'VIX / 现货黄金',
                    val: `${warehouse.latestMacro.vix.toFixed(1)} / $${warehouse.latestMacro.goldSpotUsd.toFixed(0)}`,
                  },
                ].map((m) => (
                  <div
                    key={m.label}
                    className="rounded-xl bg-[var(--bg-inset)]/70 border border-[var(--border-subtle)] p-2.5"
                  >
                    <div className="text-[10.5px] text-[var(--text-tertiary)]">{m.label}</div>
                    <div className="num-tabular text-sm font-semibold text-[var(--text-primary)] mt-0.5">
                      {m.val}
                    </div>
                  </div>
                ))}
              </div>

              {/* Parquet Tables Table */}
              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-inset)]/65 overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border-subtle)] text-[10.5px] text-[var(--text-tertiary)]">
                      <th className="py-2.5 px-3 font-medium">Parquet 数据表</th>
                      <th className="py-2.5 px-2.5 font-medium">存储格式</th>
                      <th className="py-2.5 px-2.5 text-right font-medium">记录行数</th>
                      <th className="py-2.5 px-2.5 font-medium">分区与覆盖维度</th>
                      <th className="py-2.5 px-2.5 font-medium">SHA-256 指纹</th>
                      <th className="py-2.5 px-3 text-right font-medium">防篡改校验</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {warehouse.tables.map((tb) => (
                      <tr
                        key={tb.tableName}
                        className="hover:bg-[var(--bg-surface-3)]/40 transition-colors"
                      >
                        <td className="py-2.5 px-3 num-tabular font-semibold text-[var(--gold-primary)] whitespace-nowrap">
                          <span className="inline-flex items-center gap-1.5">
                            <Layers className="h-3.5 w-3.5 shrink-0" />
                            {tb.tableName}
                          </span>
                        </td>
                        <td className="py-2.5 px-2.5 text-[var(--text-secondary)] whitespace-nowrap">
                          {tb.format}
                        </td>
                        <td className="py-2.5 px-2.5 text-right num-tabular font-semibold text-[var(--text-primary)]">
                          {tb.rowCount.toLocaleString('en-US')}
                        </td>
                        <td className="py-2.5 px-2.5 text-[var(--text-secondary)]">
                          {tb.partitionSpec}
                        </td>
                        <td className="py-2.5 px-2.5 num-tabular text-[11px] text-[var(--text-tertiary)]">
                          {tb.sha256.slice(0, 16)}…
                        </td>
                        <td className="py-2.5 px-3 text-right whitespace-nowrap">
                          <StatusBadge
                            tone={tb.status === 'VERIFIED' ? 'emerald' : 'crimson'}
                            size="xs"
                            dot
                          >
                            {tb.status}
                          </StatusBadge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Provenance Registry Badges */}
              <div className="space-y-2">
                <div className="micro-label flex items-center gap-1.5">
                  <Server className="h-3 w-3 text-[var(--gold-primary)]" />
                  PROVENANCE REGISTRY · 不可变数据源血缘清单 ({warehouse.provenanceRecords.length})
                </div>
                <div className="flex flex-wrap gap-2">
                  {warehouse.provenanceRecords.map((rec) => (
                    <div
                      key={rec.sourceId}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--bg-surface-2)]/85 border border-[var(--border-subtle)] px-2.5 py-1.5 text-[11px] num-tabular"
                    >
                      <FileText className="h-3 w-3 text-[var(--gold-primary)] shrink-0" />
                      <span className="font-semibold text-[var(--text-primary)]">
                        {rec.sourceId}
                      </span>
                      <span className="text-[var(--text-tertiary)]">
                        {rec.sha256.slice(0, 8)}
                      </span>
                      <span
                        className={cn(
                          'h-1.5 w-1.5 rounded-full',
                          rec.verified ? 'bg-[var(--alpha-emerald)]' : 'bg-[var(--risk-crimson)]'
                        )}
                      />
                    </div>
                  ))}
                </div>
              </div>
            </GlassCard>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default ModelOpsHubPage;
