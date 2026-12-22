/**
 * Aurelia Wealth · 曜金智投 — Explainable AI Wealth Copilot (Virtual CIO) Engine
 *
 * Deterministic, zero-hallucination quantitative advisory engine grounded 100% in the
 * live portfolio store state (net worth, drift, Sharpe, Risk DNA, stress drawdowns,
 * Monte Carlo goal probability, Black-Litterman views, and Tax-Loss Harvesting savings).
 * Outputs structured Chinese private-wealth insights with metric badges and 1-click executable actions.
 */

import { ASSET_MAP } from '../data/assets';
import type {
  CopilotActionCard,
  CopilotLiveContext,
  CopilotMessage,
  CopilotMetricBadge,
} from '../types/wealth';
import { computeRiskContributions } from './riskParity';

export interface CopilotQuickPrompt {
  id: string;
  categoryCn: string;
  titleCn: string;
  prompt: string;
}

export const COPILOT_QUICK_PROMPTS: readonly CopilotQuickPrompt[] = [
  {
    id: 'qp-diagnose',
    categoryCn: '全景体检',
    titleCn: '诊断我当前组合的最大风险敞口',
    prompt: '请全面诊断我当前组合的风险敞口、夏普效率与漂移状态。',
  },
  {
    id: 'qp-rebalance',
    categoryCn: '纪律调仓',
    titleCn: '当前是否需要再平衡？调仓能带来多少改善？',
    prompt: '帮我分析当前持仓漂移情况，是否应该立即执行智能再平衡？',
  },
  {
    id: 'qp-tlh',
    categoryCn: '税务 Alpha',
    titleCn: '计算我账户当前可做的税务亏损收割 (TLH)',
    prompt: '请帮我扫描持仓浮亏批次，测算当前税务亏损收割（TLH）可节省多少税额？',
  },
  {
    id: 'qp-2022',
    categoryCn: '压力测试',
    titleCn: '如果 2022 股债双杀或滞胀重演，组合会亏多少？',
    prompt: '如果 2022 激进加息股债双杀或高通胀滞胀重演，我当前组合的最大回撤是多少？如何增强防御？',
  },
  {
    id: 'qp-goal85',
    categoryCn: '蒙特卡洛',
    titleCn: '如何把我的财富目标达成率提升到 85% 以上？',
    prompt: '根据蒙特卡洛推演，我目前的财务目标达成概率是多少？如何提升到 85% 以上？',
  },
  {
    id: 'qp-rp',
    categoryCn: '全天候模型',
    titleCn: '为什么风险平价 (Risk Parity) 建议增配国债与黄金？',
    prompt: '对比我当前组合和全天候风险平价（Risk Parity）的风险贡献拆解，为什么它建议提高债券和黄金权重？',
  },
  {
    id: 'qp-bl',
    categoryCn: '宏观观点',
    titleCn: '对比 MVO 和 Black-Litterman 在我账户上的差异',
    prompt: '请对比 Markowitz MVO 与当前 Black-Litterman 宏观观点叠加在我组合上的收益与权重差异。',
  },
  {
    id: 'qp-fee',
    categoryCn: '费率透视',
    titleCn: '对比传统私行主动基金，10 年能省下多少隐性费用？',
    prompt: '测算我这套全球 ETF 组合的加权费率 TER，对比传统 1.50% 主动基金 10 年能省多少钱？',
  },
] as const;

function fmtPct(v: number, digits = 2, signed = false): string {
  const num = (v * 100).toFixed(digits);
  if (signed && v > 0) return `+${num}%`;
  return `${num}%`;
}

function fmtCny(v: number): string {
  return `¥${Math.round(v).toLocaleString('en-US')}`;
}

function makeMsgId(): string {
  return `cio-${Date.now()}-${Math.floor(Math.random() * 10000)}`;
}

/**
 * Generates the initial CIO greeting card seeded with live portfolio metrics.
 */
export function createInitialCopilotWelcomeMessage(ctx: CopilotLiveContext): CopilotMessage {
  const topDrift = [...ctx.rebalancePlan.drifts].sort(
    (a, b) => Math.abs(b.absoluteDrift) - Math.abs(a.absoluteDrift)
  )[0];
  const topDriftAsset = ASSET_MAP[topDrift.assetId];
  const actions: CopilotActionCard[] = [];

  if (ctx.rebalancePlan.status !== 'healthy' && ctx.rebalancePlan.orders.length > 0) {
    actions.push({
      id: 'act-init-rebal',
      type: 'APPLY_REBALANCE',
      labelCn: '一键执行智能再平衡',
      descriptionCn: `消除 ${topDriftAsset.ticker} ${fmtPct(topDrift.absoluteDrift, 1, true)} 等偏离，恢复目标纪律权重`,
      impactBadgeCn: `漂移 ${fmtPct(ctx.rebalancePlan.totalDrift, 1)} → 0.0%`,
    });
  }

  if (ctx.rebalancePlan.totalEstimatedTaxAlphaCny > 0) {
    actions.push({
      id: 'act-init-tlh',
      type: 'HARVEST_TAX_LOSS',
      labelCn: '一键收割可用税务亏损 (TLH)',
      descriptionCn: `无损切换至高相关替代 ETF，锁定可抵税亏损并严守 30 天防洗售规则`,
      impactBadgeCn: `节税 ${fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny)}`,
    });
  }

  return {
    id: 'cio-welcome-001',
    role: 'assistant',
    timestamp: new Date().toISOString(),
    summaryCn: `${ctx.persona.nameCn}您好，已完成您 ${fmtCny(ctx.totalCapital)} 账户的实时量化体检。当前检测到持仓漂移 ${fmtPct(ctx.rebalancePlan.totalDrift, 1)} 与 ${fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny)} 可立即落袋的税务优化空间。`,
    contentCn: `我是您的 **Aurelia 曜金虚拟首席投资官（Virtual CIO）**，已实时同步您的 **${ctx.riskDna.tierCode} ${ctx.riskDna.tierNameCn}（Risk DNA ${ctx.riskDna.score} 分）**、全部 10 类全球 ETF 持仓、有效前沿、蒙特卡洛路径及 6 大压力测试敞口。\n\n- **核心待办 1（漂移治理）**：\`${topDriftAsset.ticker} (${topDriftAsset.shortNameCn})\` 相对目标偏离 **${fmtPct(topDrift.absoluteDrift, 1, true)}**，建议及时再平衡锁定超额盈利并低位补仓。\n- **核心待办 2（税务 Alpha）**：检测到 **${fmtCny(ctx.rebalancePlan.totalHarvestableLossCny)}** 可收割浮亏批次，预计当年节省资本利得税 **${fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny)}**。\n- **费率效率**：组合综合费率 TER 仅 **${fmtPct(ctx.currentMetrics.weightedTer, 2)}**，10 年复利预计较传统主动基金多留存 **${fmtCny(ctx.rebalancePlan.tenYearFeeSavingsCny)}**。`,
    metrics: [
      {
        labelCn: '预期年化收益',
        value: fmtPct(ctx.currentMetrics.expectedReturn, 2),
        tone: 'gold',
      },
      {
        labelCn: '夏普比率',
        value: ctx.currentMetrics.sharpe.toFixed(2),
        tone: 'emerald',
      },
      {
        labelCn: '组合总漂移',
        value: fmtPct(ctx.rebalancePlan.totalDrift, 1),
        tone: ctx.rebalancePlan.status === 'healthy' ? 'emerald' : 'crimson',
      },
      {
        labelCn: '可用 TLH 节税',
        value: fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny),
        tone: 'sapphire',
      },
    ],
    methodologyNoteCn:
      '实时引用：MVO 协方差矩阵 Σ (10×10 Cholesky 正定) · 漂移监测器 D = ½Σ|Δwᵢ| · TLH 边际税率 20% 测算。',
    actions,
  };
}

/**
 * Generates an explainable, quantitative CIO response to any user query using live store state.
 */
export function generateCopilotResponse(
  query: string,
  ctx: CopilotLiveContext
): CopilotMessage {
  const q = query.toLowerCase();

  // Compute live risk contributions of current portfolio
  const riskContribs = computeRiskContributions(ctx.currentWeights);
  const equityRiskShare = riskContribs
    .filter((r) => ASSET_MAP[r.assetId].category === 'equity')
    .reduce((acc, r) => acc + r.riskContributionPct, 0);
  const equityWeightShare = riskContribs
    .filter((r) => ASSET_MAP[r.assetId].category === 'equity')
    .reduce((acc, r) => acc + r.weight, 0);
  const topRiskItem = [...riskContribs].sort(
    (a, b) => b.riskContributionPct - a.riskContributionPct
  )[0];
  const topRiskAsset = ASSET_MAP[topRiskItem.assetId];

  const sortedDrifts = [...ctx.rebalancePlan.drifts].sort(
    (a, b) => Math.abs(b.absoluteDrift) - Math.abs(a.absoluteDrift)
  );
  const topDrift = sortedDrifts[0];
  const topDriftAsset = ASSET_MAP[topDrift.assetId];

  // 1. Tax-Loss Harvesting (TLH) Intent
  if (
    q.includes('tlh') ||
    q.includes('税') ||
    q.includes('收割') ||
    q.includes('洗售') ||
    q.includes('tax')
  ) {
    const activeOpps = ctx.rebalancePlan.tlhOpportunities.filter((o) => !o.isLocked);
    const metrics: CopilotMetricBadge[] = [
      {
        labelCn: '可收割浮亏批次',
        value: `${activeOpps.length} 笔`,
        tone: 'sapphire',
      },
      {
        labelCn: '可抵税亏损总额',
        value: fmtCny(ctx.rebalancePlan.totalHarvestableLossCny),
        tone: 'gold',
      },
      {
        labelCn: '当期预估节税',
        value: fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny),
        tone: 'emerald',
      },
      {
        labelCn: '本年累计已节税',
        value: fmtCny(ctx.harvestedTaxTotal),
        tone: 'neutral',
      },
    ];

    if (activeOpps.length === 0) {
      return {
        id: makeMsgId(),
        role: 'assistant',
        timestamp: new Date().toISOString(),
        summaryCn: `当前账户所有符合条件的浮亏批次均已收割完毕，累计已为您锁定 ${fmtCny(ctx.harvestedTaxTotal)} 税务 Alpha，且 30 天防洗售护栏正在生效中。`,
        contentCn: `经穿透扫描您的全部 Tax Lots，目前暂无新增超过 ¥500 的未收割浮亏批次。系统将继续 7×24 监控全球 ETF 成本基线，一旦市场回调触发新浮亏窗口将第一时间提醒。`,
        metrics,
        methodologyNoteCn: '遵循 IRS 30-Day Wash-Sale 隔离规范，替代标的与原 ETF 相关性 r > 0.96。',
      };
    }

    const oppLines = activeOpps
      .map(
        (o) =>
          `- **${o.ticker} (${o.nameCn})**：浮亏 **${fmtCny(o.unrealizedLossCny)}**（${fmtPct(o.unrealizedLossPct, 1)}），建议无缝切换至 **${o.substitute.ticker} (${o.substitute.nameCn})**（相关性 \`r=${o.substitute.correlation.toFixed(3)}\`），单笔预估节税 **${fmtCny(o.estimatedTaxSavingsCny)}**。`
      )
      .join('\n');

    return {
      id: makeMsgId(),
      role: 'assistant',
      timestamp: new Date().toISOString(),
      summaryCn: `当前扫描到 ${activeOpps.length} 笔高价值 TLH 机会，总可收割亏损 ${fmtCny(ctx.rebalancePlan.totalHarvestableLossCny)}，一键换仓预计直接为您节省 ${fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny)} 资本利得税。`,
      contentCn: `**税务亏损收割（Tax-Loss Harvesting）明细拆解：**\n\n${oppLines}\n\n**执行护栏说明**：卖出浮亏批次的同时毫秒级买入不同发行方/追踪指数的高相关替代 ETF，在**保持市场 Beta 敞口 99% 不踏空**的前提下，将账面浮亏转化为可抵扣资本利得的真金白银，并自动开启 30 天防洗售锁定期。`,
      metrics,
      methodologyNoteCn:
        '节税测算 = 可收割浮亏金额 × 20% 资本利得边际税率；30 天内禁止回买实质相同证券代码。',
      actions: [
        {
          id: `act-tlh-${Date.now()}`,
          type: 'HARVEST_TAX_LOSS',
          labelCn: '一键执行全部 TLH 节税换仓',
          descriptionCn: `同步完成 ${activeOpps.map((o) => `${o.ticker}→${o.substitute.ticker}`).join('、')} 并记入审计流水`,
          impactBadgeCn: `立省 ${fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny)}`,
        },
      ],
    };
  }

  // 2. Rebalance & Drift Intent
  if (
    q.includes('再平衡') ||
    q.includes('漂移') ||
    q.includes('调仓') ||
    q.includes('rebalance') ||
    q.includes('drift')
  ) {
    const plan = ctx.rebalancePlan;
    const statusLabel =
      plan.status === 'action-required'
        ? '建议立即再平衡'
        : plan.status === 'mild'
          ? '轻度偏离观察'
          : '均衡健康';
    const top3Lines = sortedDrifts
      .slice(0, 3)
      .map((d) => {
        const a = ASSET_MAP[d.assetId];
        return `- **${a.ticker} (${a.shortNameCn})**：当前 ${fmtPct(d.currentWeight, 1)} vs 目标 ${fmtPct(d.targetWeight, 1)}（偏离 **${fmtPct(d.absoluteDrift, 1, true)}**）`;
      })
      .join('\n');

    const actions: CopilotActionCard[] =
      plan.orders.length > 0
        ? [
            {
              id: `act-rebal-${Date.now()}`,
              type: 'APPLY_REBALANCE',
              labelCn: '立即执行标准完全再平衡',
              descriptionCn: `生成并执行 ${plan.orders.length} 笔调仓单（总换手 ${fmtCny(plan.totalTurnoverCny)}，预估交易费仅 ${fmtCny(plan.totalEstimatedFeeCny)}）`,
              impactBadgeCn: `夏普 ${plan.preMetrics.sharpe.toFixed(2)} → ${plan.postMetrics.sharpe.toFixed(2)}`,
            },
          ]
        : [];

    return {
      id: makeMsgId(),
      role: 'assistant',
      timestamp: new Date().toISOString(),
      summaryCn: `组合当前总漂移度为 ${fmtPct(plan.totalDrift, 2)}（状态：${statusLabel}），最大偏离标的为 ${topDriftAsset.ticker} (${fmtPct(topDrift.absoluteDrift, 1, true)})。`,
      contentCn: `**持仓漂移深度归因：**\n\n${top3Lines}\n\n由于近期权益科技强势上涨与美债/港科回调，您的组合实际风险水平已偏离既定 **${ctx.riskDna.tierCode}** 轨道。执行智能再平衡将逆人性“高卖超配、低买低配”，预计将组合夏普比率由 **${plan.preMetrics.sharpe.toFixed(2)}** 优化至 **${plan.postMetrics.sharpe.toFixed(2)}**，预估交易摩擦仅 **${fmtCny(plan.totalEstimatedFeeCny)}**（万分之 2.5）。`,
      metrics: [
        {
          labelCn: '组合总漂移 D',
          value: fmtPct(plan.totalDrift, 2),
          tone: plan.status === 'healthy' ? 'emerald' : 'crimson',
        },
        {
          labelCn: '最大单资产偏离',
          value: fmtPct(topDrift.absoluteDrift, 1, true),
          tone: Math.abs(topDrift.absoluteDrift) >= 0.03 ? 'crimson' : 'gold',
        },
        {
          labelCn: '调仓总金额',
          value: fmtCny(plan.totalTurnoverCny),
          tone: 'sapphire',
        },
        {
          labelCn: '预估手续费',
          value: fmtCny(plan.totalEstimatedFeeCny),
          tone: 'neutral',
        },
      ],
      methodologyNoteCn:
        '总漂移度 D = ½Σ|w_curr - w_target|；自动过滤低于 ¥1,000 碎单噪音，严控交易滑点。',
      actions,
    };
  }

  // 3. Stress Test / Crisis / 2008 / 2022 / Stagflation Intent
  if (
    q.includes('压力') ||
    q.includes('2022') ||
    q.includes('2008') ||
    q.includes('滞胀') ||
    q.includes('股灾') ||
    q.includes('崩盘') ||
    q.includes('危机') ||
    q.includes('回撤') ||
    q.includes('stress')
  ) {
    const hike2022 = ctx.stressResults.find((s) => s.scenario.id === 'HIKE_2022')!;
    const gfc2008 = ctx.stressResults.find((s) => s.scenario.id === 'GFC_2008')!;
    const stag = ctx.stressResults.find((s) => s.scenario.id === 'STAGFLATION')!;
    const worstScenario = [...ctx.stressResults].sort(
      (a, b) => a.portfolioReturn - b.portfolioReturn
    )[0];

    const worstAsset22 = ASSET_MAP[hike2022.worstContributor.assetId];
    const bestAsset22 = ASSET_MAP[hike2022.bestContributor.assetId];

    return {
      id: makeMsgId(),
      role: 'assistant',
      timestamp: new Date().toISOString(),
      summaryCn: `若 2022 股债双杀重演，您当前组合预计回撤 ${fmtPct(hike2022.portfolioReturn, 1)}（约 ${fmtCny(hike2022.estimatedPnlCny)}），相对 60/40 基准实现 ${hike2022.defensiveAlphaBps >= 0 ? '+' : ''}${hike2022.defensiveAlphaBps} bps 超额防御；高通胀滞胀情景下回撤为 ${fmtPct(stag.portfolioReturn, 1)}。`,
      contentCn: `**三大极端宏微观情景穿透评估：**\n\n- **2022 激进加息股债双杀**：组合回撤 **${fmtPct(hike2022.portfolioReturn, 2)}**（vs 60/40 基准 ${fmtPct(hike2022.benchmark6040Return, 1)}）。最大拖累为 \`${worstAsset22.ticker}\`（贡献 ${fmtPct(hike2022.worstContributor.contribution, 2)}），最佳避风港为 \`${bestAsset22.ticker}\`（贡献 ${fmtPct(hike2022.bestContributor.contribution, 2, true)}）。\n- **2008 全球金融危机**：组合回撤 **${fmtPct(gfc2008.portfolioReturn, 2)}**（vs 沪深300 ${fmtPct(gfc2008.csi300Return, 1)}），主权国债与黄金提供显著负相关缓冲。\n- **前瞻高通胀滞胀**：组合回撤 **${fmtPct(stag.portfolioReturn, 2)}**，实物黄金（+24.5%）与抗通胀 REITs 成为核心对冲盾牌。\n\n**CIO 防御建议**：若您希望显著压缩极端尾部回撤（如 2008 最差情景 ${fmtPct(worstScenario.portfolioReturn, 1)}），可一键切换至 **全天候风险平价（Risk Parity）** 或 **稳健防御配比**。`,
      metrics: [
        {
          labelCn: '2022 股债双杀回撤',
          value: fmtPct(hike2022.portfolioReturn, 1),
          tone: 'crimson',
        },
        {
          labelCn: '2022 相对60/40 Alpha',
          value: `${hike2022.defensiveAlphaBps >= 0 ? '+' : ''}${hike2022.defensiveAlphaBps} bps`,
          tone: hike2022.defensiveAlphaBps >= 0 ? 'emerald' : 'crimson',
        },
        {
          labelCn: '滞胀情景冲击',
          value: fmtPct(stag.portfolioReturn, 1),
          tone: 'gold',
        },
        {
          labelCn: '2008 极端回撤',
          value: fmtPct(gfc2008.portfolioReturn, 1),
          tone: 'crimson',
        },
      ],
      methodologyNoteCn:
        '基于 6 大历史与宏观前瞻资产冲击向量 R_stress = Σ wᵢ · rᵢ,scenario 精确归因。',
      actions: [
        {
          id: `act-def-rp-${Date.now()}`,
          type: 'APPLY_RISK_PARITY',
          labelCn: '一键应用全天候风险平价防御',
          descriptionCn: `将组合年化波动率由 ${fmtPct(ctx.currentMetrics.volatility, 1)} 压缩至 ${fmtPct(ctx.riskParityResult.metrics.volatility, 1)}`,
          impactBadgeCn: `波动率 ${fmtPct(ctx.riskParityResult.metrics.volatility, 1)}`,
        },
        {
          id: `act-def-sim-${Date.now()}`,
          type: 'SWITCH_DEFENSIVE',
          labelCn: '开启高防御护城河配置（增配黄金+国债）',
          descriptionCn: '动态调低高波科技仓位，提高黄金与中美主权国债抗滞胀安全垫',
          impactBadgeCn: '防御强化',
        },
      ],
    };
  }

  // 4. Monte Carlo / Goal 85% Intent
  if (
    q.includes('蒙特卡洛') ||
    q.includes('达成') ||
    q.includes('85%') ||
    q.includes('定投') ||
    q.includes('目标') ||
    q.includes('养老') ||
    q.includes('monte')
  ) {
    const mc = ctx.monteCarlo;
    const extraSip = mc.suggestedExtraMonthlyFor85Pct;
    const actions: CopilotActionCard[] = [
      {
        id: `act-nav-sim-${Date.now()}`,
        type: 'NAVIGATE_SIMULATION',
        labelCn: '打开蒙特卡洛推演实验室',
        descriptionCn: '可视化查看 1,200 条随机财富置信锥（P10–P90）与肥尾冲击模拟',
        impactBadgeCn: `达成率 ${mc.goalAchievementProbability.toFixed(1)}%`,
      },
    ];
    if (extraSip > 0) {
      actions.unshift({
        id: `act-sip-${Date.now()}`,
        type: 'BOOST_MONTHLY_SIP',
        labelCn: `采纳建议：月定投提升 +${fmtCny(extraSip)}`,
        descriptionCn: `将月度定投由 ${fmtCny(ctx.monthlyContribution)} 增至 ${fmtCny(ctx.monthlyContribution + extraSip)}，推动目标达成概率突破 85%`,
        impactBadgeCn: '目标达成率 ≥ 85%',
        payload: { extraMonthly: extraSip },
      });
    }

    return {
      id: makeMsgId(),
      role: 'assistant',
      timestamp: new Date().toISOString(),
      summaryCn: `基于 1,200 条相关多资产蒙特卡洛路径推演，您当前目标达成概率为 ${mc.goalAchievementProbability.toFixed(1)}%，中位终值（P50）为 ${fmtCny(mc.medianFinalWealth)}。${extraSip > 0 ? `若要将把握提升至 85%，建议月定投增加 ${fmtCny(extraSip)}。` : '当前规划已高于 85% 机构黄金安全线！'}`,
      contentCn: `**蒙特卡洛随机财富分布诊断：**\n\n- **中位预期终值（P50）**：**${fmtCny(mc.medianFinalWealth)}**\n- **保守悲观尾部（P10）**：**${fmtCny(mc.p10FinalWealth)}**（衡量穿越极端逆风周期的安全底线）\n- **乐观顺风上限（P90）**：**${fmtCny(mc.p90FinalWealth)}**\n- **路径实证索提诺比率**：**${mc.simulatedSortino.toFixed(2)}**\n\n${extraSip > 0 ? `**量化逆向求解方案**：在保持当前 ${ctx.riskDna.tierCode} 风险等级不变（不盲目加杠杆赌波动）的前提下，仅需将月定投提高 **+${fmtCny(extraSip)}/月**，即可将财务目标达成概率稳固推升至 **85% 以上**。` : '**达成度卓越**：您的本金规模与月定投纪律已建立充裕安全边际，可考虑适当提高防御性国债/黄金配置以进一步抬升 P10 悲观底线。'}`,
      metrics: [
        {
          labelCn: '目标达成概率',
          value: `${mc.goalAchievementProbability.toFixed(1)}%`,
          tone: mc.goalAchievementProbability >= 80 ? 'emerald' : 'gold',
        },
        {
          labelCn: 'P50 中位终值',
          value: fmtCny(mc.medianFinalWealth),
          tone: 'gold',
        },
        {
          labelCn: 'P10 悲观底线',
          value: fmtCny(mc.p10FinalWealth),
          tone: 'sapphire',
        },
        {
          labelCn: '85% 达标需增定投',
          value: extraSip > 0 ? `+${fmtCny(extraSip)}/月` : '已达标',
          tone: extraSip > 0 ? 'crimson' : 'emerald',
        },
      ],
      methodologyNoteCn:
        '采用 10×10 Cholesky 相关性分解 + 1,200 条月度步进多资产几何布朗运动（GBM）推演。',
      actions,
    };
  }

  // 5. Risk Parity Intent
  if (
    q.includes('风险平价') ||
    q.includes('全天候') ||
    q.includes('risk parity') ||
    q.includes('erc') ||
    q.includes('黄金')
  ) {
    const rp = ctx.riskParityResult;
    const rpBondGoldW =
      rp.weights.US_BOND + rp.weights.CN_BOND + rp.weights.GOLD + rp.weights.CASH;
    const currBondGoldW =
      ctx.currentWeights.US_BOND +
      ctx.currentWeights.CN_BOND +
      ctx.currentWeights.GOLD +
      ctx.currentWeights.CASH;

    return {
      id: makeMsgId(),
      role: 'assistant',
      timestamp: new Date().toISOString(),
      summaryCn: `您当前权益类资产虽仅占资金权重 ${fmtPct(equityWeightShare, 1)}，却贡献了高达 ${fmtPct(equityRiskShare, 1)} 的组合波动风险！风险平价（ERC）通过增配低波国债与黄金，可将组合年化波动率显著降至 ${fmtPct(rp.metrics.volatility, 1)}。`,
      contentCn: `**为什么传统按“资金权重”配置会暗藏风险集中？**\n\n- **当前持仓真相**：权益资产资金占比 **${fmtPct(equityWeightShare, 1)}**，但边际风险贡献占比（RC%）高达 **${fmtPct(equityRiskShare, 1)}**，其中单一标的 \`${topRiskAsset.ticker}\` 就占据 **${fmtPct(topRiskItem.riskContributionPct, 1)}** 的总风险预算。\n- **全天候风险平价解法**：通过 Spinu 凸优化求解使各资产风险贡献趋于均衡，将国债+黄金+现金防御权重由 **${fmtPct(currBondGoldW, 1)}** 提升至 **${fmtPct(rpBondGoldW, 1)}**，从而在滞胀、衰退与加息周期均保持高度稳健。\n- **效率对比**：风险平价组合年化波动率仅 **${fmtPct(rp.metrics.volatility, 2)}**，分散化比率高达 **${rp.metrics.diversificationRatio.toFixed(2)}x**，夏普比率 **${rp.metrics.sharpe.toFixed(2)}**。`,
      metrics: [
        {
          labelCn: '当前权益风险占比',
          value: fmtPct(equityRiskShare, 1),
          tone: 'crimson',
        },
        {
          labelCn: '风险平价波动率',
          value: fmtPct(rp.metrics.volatility, 2),
          tone: 'emerald',
        },
        {
          labelCn: '风险平价夏普',
          value: rp.metrics.sharpe.toFixed(2),
          tone: 'gold',
        },
        {
          labelCn: '分散化比率 DR',
          value: `${rp.metrics.diversificationRatio.toFixed(2)}x`,
          tone: 'sapphire',
        },
      ],
      methodologyNoteCn:
        '边际风险贡献 MRCᵢ = (Σw)ᵢ / σ_p，风险贡献占比 RC%ᵢ = wᵢ·MRCᵢ / σ_p（总和恒为 100%）。',
      actions: [
        {
          id: `act-rp-${Date.now()}`,
          type: 'APPLY_RISK_PARITY',
          labelCn: '一键切换至全天候风险平价策略',
          descriptionCn: '将目标模型权重更新为 Risk Parity ERC 均衡解并同步至组合实验室',
          impactBadgeCn: `波动率 ${fmtPct(ctx.currentMetrics.volatility, 1)} → ${fmtPct(rp.metrics.volatility, 1)}`,
        },
      ],
    };
  }

  // 6. Black-Litterman vs MVO Intent
  if (
    q.includes('black') ||
    q.includes('litterman') ||
    q.includes('bl') ||
    q.includes('观点') ||
    q.includes('宏观') ||
    q.includes('mvo')
  ) {
    const bl = ctx.blResult;
    const activeViews = ctx.blViews.filter((v) => v.enabled);
    const biggestTilt = Object.entries(bl.weightDeltas).sort(
      (a, b) => Math.abs(b[1]) - Math.abs(a[1])
    )[0];
    const tiltAsset = ASSET_MAP[biggestTilt[0] as keyof typeof ASSET_MAP];

    return {
      id: makeMsgId(),
      role: 'assistant',
      timestamp: new Date().toISOString(),
      summaryCn: `当前已启用 ${activeViews.length} 组机构宏观观点，Black-Litterman 贝叶斯后验组合预期收益为 ${fmtPct(bl.metrics.expectedReturn, 2)}，夏普比率 ${bl.metrics.sharpe.toFixed(2)}，最大配置倾斜为 ${tiltAsset.ticker} (${fmtPct(biggestTilt[1], 1, true)})。`,
      contentCn: `**Markowitz MVO vs Black-Litterman 量化对比：**\n\n- **传统 MVO 的局限**：对历史均值假设高度敏感，微小收益变动容易产生极端“角点解”。\n- **Black-Litterman 贝叶斯优势**：以全球市值权重反推市场均衡隐含收益 \`Π = δΣw_mkt\` 作为先验锚点，再通过置信度标度矩阵 \`Ω\` 温和融合您的 **${activeViews.length} 项宏观观点**（${activeViews.map((v) => v.nameCn).join('；') || '暂无启用观点'}）。\n- **关键仓位变化**：后验权重中 \`${tiltAsset.ticker} (${tiltAsset.shortNameCn})\` 相对均衡先验调整 **${fmtPct(biggestTilt[1], 1, true)}**，组合年化波动率 **${fmtPct(bl.metrics.volatility, 2)}**，兼顾宏观前瞻性与高度分散纪律。`,
      metrics: [
        {
          labelCn: '启用宏观观点数',
          value: `${activeViews.length} 项`,
          tone: 'sapphire',
        },
        {
          labelCn: 'BL 后验预期收益',
          value: fmtPct(bl.metrics.expectedReturn, 2),
          tone: 'gold',
        },
        {
          labelCn: 'BL 组合夏普比率',
          value: bl.metrics.sharpe.toFixed(2),
          tone: 'emerald',
        },
        {
          labelCn: '最大权重倾斜',
          value: `${tiltAsset.ticker} ${fmtPct(biggestTilt[1], 1, true)}`,
          tone: 'gold',
        },
      ],
      methodologyNoteCn:
        'He-Litterman 闭式后验解：τ = 0.05，δ = 2.5，μ_BL = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹[(τΣ)⁻¹Π + PᵀΩ⁻¹Q]。',
      actions: [
        {
          id: `act-bl-${Date.now()}`,
          type: 'APPLY_BL_OPTIMAL',
          labelCn: '一键采纳 Black-Litterman 观点最优配置',
          descriptionCn: '以当前宏观观点后验权重设为全站目标策略，并自动切换至 BL 引擎视图',
          impactBadgeCn: `预期收益 ${fmtPct(bl.metrics.expectedReturn, 2)}`,
        },
      ],
    };
  }

  // 7. Fee / TER Transparency Intent
  if (q.includes('费') || q.includes('ter') || q.includes('成本') || q.includes('佣金')) {
    const terDiff = 0.015 - ctx.currentMetrics.weightedTer;
    return {
      id: makeMsgId(),
      role: 'assistant',
      timestamp: new Date().toISOString(),
      summaryCn: `您当前全球 ETF 组合加权管理费率 TER 仅 ${fmtPct(ctx.currentMetrics.weightedTer, 2)}，较传统 1.50% 主动基金每年立省 ${fmtPct(terDiff, 2)}，10 年复利累计为您多留存 ${fmtCny(ctx.rebalancePlan.tenYearFeeSavingsCny)}。`,
      contentCn: `**买方立场与穿透费率审计报告：**\n\n- **本平台综合加权 TER**：**${fmtPct(ctx.currentMetrics.weightedTer, 2)}**（核心标普500 \`VOO\` 费率低至 0.03%，欧日 \`IEFA\` 仅 0.07%），零申购费、零隐性尾随佣金。\n- **对比传统私行/主动基金**：传统主动产品综合费率普遍在 1.50%–2.20%，在复利长跑中每年无声吞噬超额收益。\n- **10 年复利节费红利**：按您当前 **${fmtCny(ctx.totalCapital)}** 资金体量测算，仅费率透明一项，10 年后即可额外留存 **${fmtCny(ctx.rebalancePlan.tenYearFeeSavingsCny)}** 纯净财富，且组合股息/票息率达 **${fmtPct(ctx.currentMetrics.dividendYield, 2)}**。`,
      metrics: [
        {
          labelCn: '组合加权 TER',
          value: fmtPct(ctx.currentMetrics.weightedTer, 2),
          tone: 'emerald',
        },
        {
          labelCn: '传统主动基金基准',
          value: '1.50%',
          tone: 'crimson',
        },
        {
          labelCn: '10年复利节费总额',
          value: fmtCny(ctx.rebalancePlan.tenYearFeeSavingsCny),
          tone: 'gold',
        },
        {
          labelCn: '组合年化股息票息',
          value: fmtPct(ctx.currentMetrics.dividendYield, 2),
          tone: 'sapphire',
        },
      ],
      methodologyNoteCn:
        '复利节费公式：W₀ × [(1 + μ_gross - TER_aurelia)^10 - (1 + μ_gross - 1.50%)^10]。',
    };
  }

  // 8. Default / Comprehensive Portfolio Diagnosis
  const actions: CopilotActionCard[] = [];
  if (ctx.rebalancePlan.orders.length > 0 && ctx.rebalancePlan.totalDrift >= 0.015) {
    actions.push({
      id: `act-diag-rebal-${Date.now()}`,
      type: 'APPLY_REBALANCE',
      labelCn: '一键执行再平衡修复漂移',
      descriptionCn: `消除 ${topDriftAsset.ticker} ${fmtPct(topDrift.absoluteDrift, 1, true)} 偏离，提升组合风险调整后收益`,
      impactBadgeCn: `总漂移 ${fmtPct(ctx.rebalancePlan.totalDrift, 1)} → 0%`,
    });
  }
  if (ctx.rebalancePlan.totalEstimatedTaxAlphaCny > 0) {
    actions.push({
      id: `act-diag-tlh-${Date.now()}`,
      type: 'HARVEST_TAX_LOSS',
      labelCn: '收割浮亏锁定税务 Alpha',
      descriptionCn: `无损切换替代 ETF，预计节税 ${fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny)}`,
      impactBadgeCn: `节税 ${fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny)}`,
    });
  }
  actions.push({
    id: `act-diag-rp-${Date.now()}`,
    type: 'APPLY_RISK_PARITY',
    labelCn: '预览并应用全天候风险平价',
    descriptionCn: `降低单一权益风险集中度（当前 ${fmtPct(equityRiskShare, 1)}），增强危机韧性`,
    impactBadgeCn: `波动率 ${fmtPct(ctx.riskParityResult.metrics.volatility, 1)}`,
  });

  return {
    id: makeMsgId(),
    role: 'assistant',
    timestamp: new Date().toISOString(),
    summaryCn: `组合全景诊断完成：当前预期年化收益 ${fmtPct(ctx.currentMetrics.expectedReturn, 2)}、波动率 ${fmtPct(ctx.currentMetrics.volatility, 2)}、夏普 ${ctx.currentMetrics.sharpe.toFixed(2)}；最大风险源为 ${topRiskAsset.ticker}（贡献 ${fmtPct(topRiskItem.riskContributionPct, 1)} 波动）。`,
    contentCn: `**Aurelia CIO 实时组合穿透体检（${ctx.persona.nameCn} · ${ctx.riskDna.tierCode} ${ctx.riskDna.tierNameCn}）：**\n\n1. **风险归因集中度**：权益类资产占用资金 **${fmtPct(equityWeightShare, 1)}**，贡献了 **${fmtPct(equityRiskShare, 1)}** 的组合风险，其中 \`${topRiskAsset.ticker} (${topRiskAsset.shortNameCn})\` 为单一最大风险来源（RC% = **${fmtPct(topRiskItem.riskContributionPct, 1)}**）。\n2. **尾部风险与分散效率**：组合分散化比率 **${ctx.currentMetrics.diversificationRatio.toFixed(2)}x**，1 年期 95% 参数化 VaR 为 **-${fmtPct(ctx.currentMetrics.var95, 1)}**，CVaR（极端期望损失）为 **-${fmtPct(ctx.currentMetrics.cvar95, 1)}**。\n3. **纪律执行空间**：当前漂移度 **${fmtPct(ctx.rebalancePlan.totalDrift, 1)}**（最大偏离 \`${topDriftAsset.ticker}\` ${fmtPct(topDrift.absoluteDrift, 1, true)}），另有 **${fmtCny(ctx.rebalancePlan.totalEstimatedTaxAlphaCny)}** TLH 节税机会可直接落袋。`,
    metrics: [
      {
        labelCn: '夏普比率',
        value: ctx.currentMetrics.sharpe.toFixed(2),
        tone: 'gold',
      },
      {
        labelCn: '最大风险贡献源',
        value: `${topRiskAsset.ticker} ${fmtPct(topRiskItem.riskContributionPct, 1)}`,
        tone: 'crimson',
      },
      {
        labelCn: '1Y 95% CVaR',
        value: `-${fmtPct(ctx.currentMetrics.cvar95, 1)}`,
        tone: 'sapphire',
      },
      {
        labelCn: '分散化比率',
        value: `${ctx.currentMetrics.diversificationRatio.toFixed(2)}x`,
        tone: 'emerald',
      },
    ],
    methodologyNoteCn:
      '基于当前真实持仓权重、10×10 协方差矩阵 Σ、VaR/CVaR (95%) 与边际风险贡献 MRC 实时计算。',
    actions,
  };
}
