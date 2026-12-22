import React from 'react';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import { Toaster } from 'sonner';
import {
  Activity,
  Bot,
  Compass,
  Layers,
  Scale,
  ShieldCheck,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import { LUXURY_EASE } from '@/lib/cn';
import { PERSONA_MAP } from '@/data/assets';
import { useWealthStore } from '@/store/useWealthStore';
import { AppShell, NAV_ITEM_MAP, type NavPageId } from '@/components/layout';
import {
  GlassCard,
  GoldButton,
  KpiMetric,
  SectionHeader,
  StatusBadge,
} from '@/components/ui';

/**
 * Clean luxury placeholder view used until individual page modules in `src/pages/*`
 * are wired into `App.tsx`. Grounded in real live store state so shell QA & transitions
 * work seamlessly across all 8 views.
 */
const PagePlaceholderView: React.FC<{ pageId: NavPageId }> = ({ pageId }) => {
  const activePersonaId = useWealthStore((s) => s.activePersonaId);
  const totalCapital = useWealthStore((s) => s.totalCapital);
  const riskDnaResult = useWealthStore((s) => s.riskDnaResult);
  const currentMetrics = useWealthStore((s) => s.currentMetrics);
  const rebalancePlan = useWealthStore((s) => s.rebalancePlan);
  const monteCarloResult = useWealthStore((s) => s.monteCarloResult);
  const setCopilotOpen = useWealthStore((s) => s.setCopilotOpen);
  const setCommandOpen = useWealthStore((s) => s.setCommandOpen);

  const meta = NAV_ITEM_MAP[pageId];
  const persona = PERSONA_MAP[activePersonaId];

  return (
    <div className="space-y-6">
      <SectionHeader
        editorial
        eyebrow={meta.labelEn}
        title={meta.labelCn}
        subtitle={`${meta.descriptionCn} · 当前受托账户：${persona.nameCn}（${riskDnaResult.tierCode} ${riskDnaResult.tierNameCn}）`}
        badge={
          meta.badgeTag ? (
            <StatusBadge tone="gold" size="sm">
              {meta.badgeTag}
            </StatusBadge>
          ) : undefined
        }
        action={
          <>
            <GoldButton
              variant="secondary"
              size="sm"
              onClick={() => setCommandOpen(true)}
            >
              打开 Ctrl+K 指令面板
            </GoldButton>
            <GoldButton
              variant="primary"
              size="sm"
              leftIcon={<Sparkles className="h-3.5 w-3.5" />}
              onClick={() => setCopilotOpen(true)}
            >
              咨询 AI CIO
            </GoldButton>
          </>
        }
      />

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 sm:gap-5">
        <KpiMetric
          eyebrow="EXPECTED RETURN"
          label="组合预期年化收益"
          value={Number((currentMetrics.expectedReturn * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={`夏普 ${currentMetrics.sharpe.toFixed(2)}`}
          deltaTone="positive"
          tooltip={{ term: 'sharpe' }}
          icon={<TrendingUp className="h-4 w-4" />}
        />
        <KpiMetric
          eyebrow="PORTFOLIO RISK"
          label="年化波动率 / 95% CVaR"
          value={Number((currentMetrics.volatility * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={`CVaR -${(currentMetrics.cvar95 * 100).toFixed(1)}%`}
          deltaTone="gold"
          tooltip={{ term: 'cvar' }}
          icon={<ShieldCheck className="h-4 w-4" />}
        />
        <KpiMetric
          eyebrow="DRIFT MONITOR"
          label="持仓总漂移度"
          value={Number((rebalancePlan.totalDrift * 100).toFixed(2))}
          suffix="%"
          format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
          delta={
            rebalancePlan.status === 'action-required'
              ? '建议再平衡'
              : rebalancePlan.status === 'mild'
                ? '轻度偏离'
                : '均衡健康'
          }
          deltaTone={
            rebalancePlan.status === 'action-required'
              ? 'negative'
              : rebalancePlan.status === 'mild'
                ? 'gold'
                : 'positive'
          }
          tooltip={{ term: 'drift' }}
          icon={<Scale className="h-4 w-4" />}
        />
        <KpiMetric
          eyebrow="GOAL PROBABILITY"
          label="蒙特卡洛目标达成率"
          value={Number(monteCarloResult.goalAchievementProbability.toFixed(1))}
          suffix="%"
          format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
          delta={`受托 ¥${(totalCapital / 10000).toFixed(1)}万`}
          deltaTone="positive"
          icon={
            pageId === 'agent-council' ? (
              <Bot className="h-4 w-4" />
            ) : pageId === 'portfolio-lab' ? (
              <Compass className="h-4 w-4" />
            ) : pageId === 'assets' ? (
              <Layers className="h-4 w-4" />
            ) : (
              <Activity className="h-4 w-4" />
            )
          }
        />
      </div>

      <GlassCard variant="gold-accent" padding="lg">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="micro-label text-[var(--gold-primary)]">
              MODULE WORKSPACE READY · {meta.id.toUpperCase()}
            </div>
            <h3 className="font-editorial text-xl font-semibold text-[var(--text-primary)]">
              {meta.labelCn} 模块画布已就绪
            </h3>
            <p className="text-xs sm:text-sm text-[var(--text-secondary)] max-w-2xl leading-relaxed">
              实时 Zustand 量化状态总线、双主题设计令牌与 WebGL/ECharts 渲染容器已接通，待页面工程师接入专属交互模块。
            </p>
          </div>
          <StatusBadge tone="emerald" size="md" dot>
            Store &amp; Quant Synced
          </StatusBadge>
        </div>
      </GlassCard>
    </div>
  );
};

export function App() {
  const theme = useWealthStore((s) => s.theme);
  const activePage = useWealthStore((s) => s.activePage) as NavPageId;

  const renderPage = (pageId: NavPageId) => {
    switch (pageId) {
      case 'cockpit':
      case 'risk-dna':
      case 'portfolio-lab':
      case 'rebalance':
      case 'assets':
      case 'agent-council':
      case 'simulation':
      case 'copilot':
      default:
        return <PagePlaceholderView pageId={pageId} />;
    }
  };

  return (
    <MotionConfig reducedMotion="user">
      <AppShell>
        <AnimatePresence mode="wait">
          <motion.div
            key={activePage}
            initial={{ opacity: 0, y: 8 }}
            animate={{
              opacity: 1,
              y: 0,
              transition: { duration: 0.24, ease: LUXURY_EASE },
            }}
            exit={{
              opacity: 0,
              y: -4,
              transition: { duration: 0.14, ease: LUXURY_EASE },
            }}
          >
            {renderPage(activePage)}
          </motion.div>
        </AnimatePresence>
      </AppShell>

      <Toaster
        theme={theme}
        position="bottom-right"
        toastOptions={{
          style: {
            background: 'var(--bg-glass-elevated)',
            color: 'var(--text-primary)',
            border: '1px solid var(--border-gold)',
            backdropFilter: 'blur(16px)',
            boxShadow: 'var(--shadow-float)',
          },
        }}
      />
    </MotionConfig>
  );
}

export default App;
