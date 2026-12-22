/**
 * Aurelia Wealth · 曜金智投 — Behavioral Finance KYC & Risk DNA Engine
 *
 * Implements two-axis orthogonal scoring (Objective Risk Capacity vs Behavioral Risk Tolerance)
 * with Prospect Theory loss-aversion calibration (lambda) and the Min-Cap Fiduciary Guardrail:
 *   RiskDNAScore = clamp(min(0.5 * S_cap + 0.5 * S_tol, S_cap + 12), 1, 100)
 */

import { vectorToWeights } from '../data/assets';
import type {
  RiskDnaAnswers,
  RiskDnaResult,
  RiskRadarDimension,
  RiskTierCode,
} from '../types/wealth';
import { riskDnaToGamma, solveMeanVarianceUtility } from './mvo';

const CAPACITY_SCALE = {
  horizon: [0, 22, 46, 70, 96],
  liquidity: [0, 18, 44, 70, 94],
  incomeStability: [0, 20, 46, 70, 94],
  wealthRatio: [0, 20, 42, 60, 88],
} as const;

const TOLERANCE_SCALE = {
  drawdownReaction: [0, 14, 40, 62, 94],
  returnDrawdownChoice: [0, 16, 42, 64, 96],
  cycleExperience: [0, 20, 46, 72, 92],
  globalDiversification: [0, 20, 42, 60, 90],
} as const;

interface TierMeta {
  code: RiskTierCode;
  nameCn: string;
  nameEn: string;
  targetVolRange: [number, number];
  maxDrawdownTolerance: number;
}

export function getRiskTierMeta(score: number): TierMeta {
  if (score <= 20) {
    return {
      code: 'C1',
      nameCn: '资本保全型',
      nameEn: 'Capital Preservation',
      targetVolRange: [0.035, 0.052],
      maxDrawdownTolerance: -0.06,
    };
  }
  if (score <= 40) {
    return {
      code: 'C2',
      nameCn: '稳健收益型',
      nameEn: 'Conservative Income',
      targetVolRange: [0.052, 0.08],
      maxDrawdownTolerance: -0.1,
    };
  }
  if (score <= 60) {
    return {
      code: 'C3',
      nameCn: '均衡配置型',
      nameEn: 'Balanced Growth',
      targetVolRange: [0.08, 0.115],
      maxDrawdownTolerance: -0.15,
    };
  }
  if (score <= 80) {
    return {
      code: 'C4',
      nameCn: '积极成长型',
      nameEn: 'Dynamic Growth',
      targetVolRange: [0.115, 0.15],
      maxDrawdownTolerance: -0.22,
    };
  }
  return {
    code: 'C5',
    nameCn: '全球进取型',
    nameEn: 'Aggressive Alpha',
    targetVolRange: [0.15, 0.19],
    maxDrawdownTolerance: -0.3,
  };
}

/**
 * Evaluates all 8 Behavioral KYC answers, applies the Min-Cap fiduciary guardrail,
 * builds the 6-dimension Risk Radar, and solves personalized MVO recommended target weights.
 */
export function evaluateRiskDna(answers: RiskDnaAnswers): RiskDnaResult {
  const sHorizon = CAPACITY_SCALE.horizon[answers.horizon];
  const sLiquidity = CAPACITY_SCALE.liquidity[answers.liquidity];
  const sIncome = CAPACITY_SCALE.incomeStability[answers.incomeStability];
  const sWealth = CAPACITY_SCALE.wealthRatio[answers.wealthRatio];

  const rawCapacity =
    0.35 * sHorizon + 0.25 * sLiquidity + 0.2 * sIncome + 0.2 * sWealth;

  const sDrawdown = TOLERANCE_SCALE.drawdownReaction[answers.drawdownReaction];
  const sTradeoff = TOLERANCE_SCALE.returnDrawdownChoice[answers.returnDrawdownChoice];
  const sExp = TOLERANCE_SCALE.cycleExperience[answers.cycleExperience];
  const sGlobal = TOLERANCE_SCALE.globalDiversification[answers.globalDiversification];

  const rawTolerance =
    0.35 * sDrawdown + 0.35 * sTradeoff + 0.15 * sExp + 0.15 * sGlobal;

  const capacityScore = Math.round(rawCapacity);
  const toleranceScore = Math.round(rawTolerance);

  // Min-Cap Fiduciary Guardrail: cannot exceed objective capacity + 12 points
  const blended = 0.5 * rawCapacity + 0.5 * rawTolerance;
  const capped = rawCapacity + 12;
  const guardrailTriggered = blended > capped + 0.5;
  const finalScore = Math.max(1, Math.min(100, Math.round(Math.min(blended, capped))));

  const tier = getRiskTierMeta(finalScore);
  const riskAversionGamma = Number(riskDnaToGamma(finalScore).toFixed(2));

  // Kahneman & Tversky Prospect Theory loss-aversion parameter lambda in [1.25, 3.15]
  const lossAversionLambda = Number(
    (3.15 - (rawTolerance / 100) * 1.85).toFixed(2)
  );

  // 6-Dimension Risk Radar Profile
  const radarDimensions: RiskRadarDimension[] = [
    {
      key: 'growth',
      labelCn: '收益增长诉求',
      labelEn: 'Growth Ambition',
      score: Math.round(0.6 * sTradeoff + 0.4 * sHorizon),
    },
    {
      key: 'resilience',
      labelCn: '下行抗压韧性',
      labelEn: 'Drawdown Resilience',
      score: Math.round(0.65 * sDrawdown + 0.35 * sExp),
    },
    {
      key: 'horizon',
      labelCn: '长期期限耐心',
      labelEn: 'Horizon Patience',
      score: Math.round(sHorizon),
    },
    {
      key: 'liquidity',
      labelCn: '流动性安全垫',
      labelEn: 'Liquidity Cushion',
      score: Math.round(0.6 * sLiquidity + 0.4 * sIncome),
    },
    {
      key: 'global',
      labelCn: '全球分散意识',
      labelEn: 'Global Diversification',
      score: Math.round(0.7 * sGlobal + 0.3 * sExp),
    },
    {
      key: 'discipline',
      labelCn: '抗波动定力',
      labelEn: 'Behavioral Discipline',
      score: Math.round(0.5 * sDrawdown + 0.3 * sWealth + 0.2 * sExp),
    },
  ];

  // Behavioral finance diagnostic badges
  const behavioralTags: string[] = [`损失厌恶 λ = ${lossAversionLambda.toFixed(2)}`];
  if (guardrailTriggered) {
    behavioralTags.push('触发信义短板护栏');
  }
  if (answers.horizon >= 3 && answers.drawdownReaction >= 3) {
    behavioralTags.push('长期主义复利者');
  }
  if (answers.drawdownReaction <= 2) {
    behavioralTags.push('高回撤敏感 · 建议防御压舱');
  }
  if (answers.globalDiversification >= 3) {
    behavioralTags.push('全球跨资产视野');
  } else {
    behavioralTags.push('警惕本土单一市场偏好');
  }
  if (answers.liquidity <= 2) {
    behavioralTags.push('预留高流动性短债缓冲');
  }

  const guardrailMessageCn = guardrailTriggered
    ? `信义适当性护栏已激活：您的心理风险偏好（${toleranceScore} 分）显著高于客观财务承载力（${capacityScore} 分），系统已自动将有效风险 DNA 锁定在 ${finalScore} 分，避免流动性错配风险。`
    : undefined;

  // Personalized target weights computed directly from the MVO engine
  const recVec = solveMeanVarianceUtility(undefined, undefined, riskAversionGamma);
  const recommendedWeights = vectorToWeights(recVec);

  return {
    score: finalScore,
    capacityScore,
    toleranceScore,
    guardrailTriggered,
    guardrailMessageCn,
    tierCode: tier.code,
    tierNameCn: tier.nameCn,
    tierNameEn: tier.nameEn,
    riskAversionGamma,
    lossAversionLambda,
    targetVolRange: tier.targetVolRange,
    maxDrawdownTolerance: tier.maxDrawdownTolerance,
    radarDimensions,
    behavioralTags,
    recommendedWeights,
  };
}

export const KYC_QUESTION_METADATA = [
  {
    field: 'horizon' as const,
    group: 'capacity' as const,
    titleCn: '1. 本笔资金的预期投资期限',
    subtitleCn: '投资久期决定复利空间与穿越熊市修复的能力（权重 35%）',
    options: [
      { value: 1 as const, labelCn: '1–3 年', descCn: '近期有明确大额支出安排' },
      { value: 2 as const, labelCn: '3–5 年', descCn: '中期置业或阶段性资金规划' },
      { value: 3 as const, labelCn: '5–10 年', descCn: '跨周期中长期财富增值' },
      { value: 4 as const, labelCn: '10 年以上', descCn: '养老/子女教育/家族永续复利' },
    ],
  },
  {
    field: 'liquidity' as const,
    group: 'capacity' as const,
    titleCn: '2. 家庭应急备用金充裕度',
    subtitleCn: '独立于本投资组合外的现金/货基可覆盖月支出时长（权重 25%）',
    options: [
      { value: 1 as const, labelCn: '不足 3 个月', descCn: '应急缓冲较薄，需保留高流动性' },
      { value: 2 as const, labelCn: '3–6 个月', descCn: '基本满足日常应急周转' },
      { value: 3 as const, labelCn: '6–12 个月', descCn: '安全垫充裕，可从容应对波动' },
      { value: 4 as const, labelCn: '12 个月以上', descCn: '极强流动性防线，零被迫割肉风险' },
    ],
  },
  {
    field: 'incomeStability' as const,
    group: 'capacity' as const,
    titleCn: '3. 未来 3–5 年现金流与收入稳定性',
    subtitleCn: '稳定持续的增量现金流有助于在低位实施无摩擦再平衡（权重 20%）',
    options: [
      { value: 1 as const, labelCn: '波动较大', descCn: '收入受周期影响明显或即将退休' },
      { value: 2 as const, labelCn: '相对稳定', descCn: '可覆盖基本开支，略有结余' },
      { value: 3 as const, labelCn: '稳健高结余', descCn: '主业稳定，每月可稳定定投' },
      { value: 4 as const, labelCn: '多元充沛', descCn: '高储蓄率或具备多源被动现金流' },
    ],
  },
  {
    field: 'wealthRatio' as const,
    group: 'capacity' as const,
    titleCn: '4. 本组合占家庭可投资金融资产比例',
    subtitleCn: '衡量单一账户回撤对家庭整体资产负债表的冲击权重（权重 20%）',
    options: [
      { value: 1 as const, labelCn: '超过 75%', descCn: '家庭核心身家，需严守本金防线' },
      { value: 2 as const, labelCn: '50% – 75%', descCn: '家庭主力配置盘，稳健优先' },
      { value: 3 as const, labelCn: '25% – 50%', descCn: '合理分仓，具备良好风险吸收能力' },
      { value: 4 as const, labelCn: '低于 25%', descCn: '卫星增值盘，可承受较高波动' },
    ],
  },
  {
    field: 'drawdownReaction' as const,
    group: 'tolerance' as const,
    titleCn: '5. 行为情景测试：若组合单季浮亏 18%，您的第一反应？',
    subtitleCn: '基于前景理论（Prospect Theory）测度真实损失厌恶系数 λ',
    options: [
      { value: 1 as const, labelCn: '立即全部清仓', descCn: '难以承受账面亏损，转入存款避险' },
      { value: 2 as const, labelCn: '减仓一半降波', descCn: '削减风险敞口，等待局势明朗' },
      { value: 3 as const, labelCn: '保持定力持有', descCn: '信任资产配置模型，等待均值回归' },
      { value: 4 as const, labelCn: '纪律化低位补仓', descCn: '视回调为优质资产折价再平衡良机' },
    ],
  },
  {
    field: 'returnDrawdownChoice' as const,
    group: 'tolerance' as const,
    titleCn: '6. 年度预期收益与极端回撤的心理舒适组合',
    subtitleCn: '在长期复利弹性与净值波动舒适度之间确立您的均衡锚点',
    options: [
      { value: 1 as const, labelCn: '+5% / -4%', descCn: '绝对稳健，优先跑赢通胀与理财' },
      { value: 2 as const, labelCn: '+9% / -10%', descCn: '攻守兼备，可接受温和年度波动' },
      { value: 3 as const, labelCn: '+14% / -18%', descCn: '注重长期成长，容忍阶段性回调' },
      { value: 4 as const, labelCn: '+20% / -28%', descCn: '追求高夏普进取，愿以波动换复利' },
    ],
  },
  {
    field: 'cycleExperience' as const,
    group: 'tolerance' as const,
    titleCn: '7. 跨资产与完整牛熊周期实战经验',
    subtitleCn: '经历过真实市场周期的投资者往往在极端恐慌时具备更强理性',
    options: [
      { value: 1 as const, labelCn: '主要持有存款/货基', descCn: '初次接触多资产 ETF 量化配置' },
      { value: 2 as const, labelCn: '1–3 年基金经验', descCn: '经历过局部行业轮动与净值回调' },
      { value: 3 as const, labelCn: '3–8 年跨周期经验', descCn: '熟悉股票、债券、黄金指数工具' },
      { value: 4 as const, labelCn: '8 年以上全球经验', descCn: '深谙多资产对冲与再平衡纪律' },
    ],
  },
  {
    field: 'globalDiversification' as const,
    group: 'tolerance' as const,
    titleCn: '8. 对全球跨地域、多币种分散配置的接受度',
    subtitleCn: '克服本土偏好（Home Bias），利用低相关性提升组合夏普比率',
    options: [
      { value: 1 as const, labelCn: '仅限境内人民币固收', descCn: '偏好熟悉标的，回避汇率与境外波动' },
      { value: 2 as const, labelCn: '境内为主 + 少量黄金', descCn: '适度引入避险资产平滑净值' },
      { value: 3 as const, labelCn: '中美欧日全球核心', descCn: '认可标普/纳指/国债/黄金均衡分散' },
      { value: 4 as const, labelCn: '全天候全球多资产', descCn: '拥抱跨洲权益、主权债、黄金与 REITs' },
    ],
  },
] as const;
