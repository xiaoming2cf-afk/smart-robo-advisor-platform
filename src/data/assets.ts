/**
 * Aurelia Wealth · 曜金智投 — Global 10-Asset ETF Universe, CMAs, Correlation Matrix,
 * 4 Client Personas, 6 Crisis/Macro Stress Scenarios, Black-Litterman Views,
 * Seeded Tax Lots & 3-Year Historical NAV Series.
 *
 * All numeric assumptions strictly follow `docs/02-product-architecture.md` and
 * semantic color tokens strictly follow `docs/03-design-system.md`.
 */

import type {
  AssetDefinition,
  AssetId,
  BlackLittermanView,
  ClientPersona,
  HistoricalNavPoint,
  LedgerTransaction,
  PersonaId,
  StressScenario,
  TaxLot,
  WeightMap,
} from '../types/wealth';

export const RISK_FREE_RATE = 0.025; // 2.50% annual risk-free benchmark
export const TRADITIONAL_ACTIVE_TER = 0.015; // 1.50% traditional active fund benchmark TER
export const TRANSACTION_FEE_RATE = 0.00025; // 2.5 bps (万分之2.5) brokerage/ETF execution cost
export const USD_CNY_RATE = 7.22;

export const ASSET_IDS: readonly AssetId[] = [
  'US_EQ',
  'US_TECH',
  'CN_A',
  'HK_TECH',
  'DEV_INTL',
  'US_BOND',
  'CN_BOND',
  'GOLD',
  'REITS',
  'CASH',
] as const;

/**
 * Deterministic sparkline generator (26 bi-weekly points over 1 year)
 * anchored to each asset's realistic volatility and recent regime.
 */
function buildSparkline(seed: number, drift: number, vol: number, endBoost = 0): number[] {
  let state = seed >>> 0;
  const rand = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const points: number[] = [100];
  let level = 100;
  const steps = 25;
  const dt = 1 / steps;
  for (let i = 1; i <= steps; i++) {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    const stepReturn = (drift + endBoost * (i / steps)) * dt + vol * Math.sqrt(dt) * z;
    level = Math.max(55, level * Math.exp(stepReturn));
    points.push(Number(level.toFixed(2)));
  }
  return points;
}

/**
 * 10 Global Multi-Asset ETFs — Exact CMAs, Bounds, Market Weights, Colors & TLH Substitutes
 */
export const ASSETS: readonly AssetDefinition[] = [
  {
    id: 'US_EQ',
    index: 0,
    ticker: 'VOO',
    nameCn: '美国大盘核心股 ETF',
    nameEn: 'Vanguard S&P 500 ETF',
    shortNameCn: '美国大盘',
    assetClassCn: '发达权益',
    assetClassEn: 'US Large Cap',
    category: 'equity',
    regionCn: '美国',
    currency: 'USD',
    colorDark: '#38BDF8',
    colorLight: '#0284C7',
    expectedReturn: 0.092,
    volatility: 0.158,
    dividendYield: 0.0145,
    ter: 0.0003,
    minWeight: 0.0,
    maxWeight: 0.4,
    marketCapWeight: 0.26,
    esgScore: 81,
    unitPriceCny: 3720,
    tlhSubstitute: {
      ticker: 'IVV',
      nameCn: 'iShares 标普500核心 ETF',
      nameEn: 'iShares Core S&P 500 ETF',
      correlation: 0.996,
      issuer: 'BlackRock iShares',
    },
    tlhAlternatives: ['IVV', 'SCHX', 'VTI'],
    roleDescriptionCn: '全球核心权益增长压舱石，覆盖标普500头部跨国盈利机器，费率低至 0.03%。',
    sparkline1Y: buildSparkline(101, 0.14, 0.145, 0.03),
  },
  {
    id: 'US_TECH',
    index: 1,
    ticker: 'QQQ',
    nameCn: '美国纳斯达克科技 ETF',
    nameEn: 'Invesco QQQ Trust (Nasdaq-100)',
    shortNameCn: '纳指科技',
    assetClassCn: '科技成长',
    assetClassEn: 'US Innovation & AI',
    category: 'equity',
    regionCn: '美国',
    currency: 'USD',
    colorDark: '#818CF8',
    colorLight: '#4F46E5',
    expectedReturn: 0.118,
    volatility: 0.215,
    dividendYield: 0.0065,
    ter: 0.002,
    minWeight: 0.0,
    maxWeight: 0.25,
    marketCapWeight: 0.12,
    esgScore: 84,
    unitPriceCny: 3650,
    tlhSubstitute: {
      ticker: 'QQQM',
      nameCn: 'Invesco 纳斯达克100微型费率 ETF',
      nameEn: 'Invesco NASDAQ 100 ETF',
      correlation: 0.994,
      issuer: 'Invesco',
    },
    tlhAlternatives: ['QQQM', 'VGT', 'XLK'],
    roleDescriptionCn: 'AI 算力、云计算与全球数字生产力核心引擎，提供组合高弹性长期超额收益。',
    sparkline1Y: buildSparkline(202, 0.22, 0.205, 0.08),
  },
  {
    id: 'CN_A',
    index: 2,
    ticker: '510300',
    nameCn: '中国A股核心宽基 ETF',
    nameEn: 'Huatai-PineBridge CSI 300 ETF',
    shortNameCn: '中国A股',
    assetClassCn: '新兴权益',
    assetClassEn: 'China A-Shares Core',
    category: 'equity',
    regionCn: '中国内地',
    currency: 'CNY',
    colorDark: '#FB7185',
    colorLight: '#E11D48',
    expectedReturn: 0.084,
    volatility: 0.195,
    dividendYield: 0.0265,
    ter: 0.0015,
    minWeight: 0.0,
    maxWeight: 0.3,
    marketCapWeight: 0.12,
    esgScore: 73,
    unitPriceCny: 4.02,
    tlhSubstitute: {
      ticker: '510330',
      nameCn: '华夏沪深300 ETF',
      nameEn: 'ChinaAMC CSI 300 ETF',
      correlation: 0.992,
      issuer: '华夏基金',
    },
    tlhAlternatives: ['510330', '159919'],
    roleDescriptionCn: '本土人民币权益核心敞口，与美股低相关性（r=0.36）且股息率稳步抬升。',
    sparkline1Y: buildSparkline(303, 0.08, 0.19, 0.02),
  },
  {
    id: 'HK_TECH',
    index: 3,
    ticker: '3067',
    secondaryTicker: 'HSTECH',
    nameCn: '中国港股互联网科技 ETF',
    nameEn: 'iShares Hang Seng TECH ETF',
    shortNameCn: '港股科技',
    assetClassCn: '新兴科技',
    assetClassEn: 'HK Internet & Tech',
    category: 'equity',
    regionCn: '中国香港',
    currency: 'HKD',
    colorDark: '#C084FC',
    colorLight: '#9333EA',
    expectedReturn: 0.106,
    volatility: 0.275,
    dividendYield: 0.011,
    ter: 0.0025,
    minWeight: 0.0,
    maxWeight: 0.18,
    marketCapWeight: 0.05,
    esgScore: 76,
    unitPriceCny: 9.85,
    tlhSubstitute: {
      ticker: '513180',
      nameCn: '华夏恒生科技指数 ETF',
      nameEn: 'ChinaAMC Hang Seng Tech ETF',
      correlation: 0.968,
      issuer: '华夏基金',
    },
    tlhAlternatives: ['513180', '513330'],
    roleDescriptionCn: '深度估值修复与离岸科技卫星资产，波动率高、适合纪律化再平衡与 TLH 收割。',
    sparkline1Y: buildSparkline(404, -0.05, 0.27, -0.04),
  },
  {
    id: 'DEV_INTL',
    index: 4,
    ticker: 'IEFA',
    nameCn: '欧日发达市场股票 ETF',
    nameEn: 'iShares Core MSCI EAFE ETF',
    shortNameCn: '欧日发达',
    assetClassCn: '发达权益',
    assetClassEn: 'Developed ex-US',
    category: 'equity',
    regionCn: '欧洲/日本/澳新',
    currency: 'USD',
    colorDark: '#2DD4BF',
    colorLight: '#0D9488',
    expectedReturn: 0.078,
    volatility: 0.162,
    dividendYield: 0.0315,
    ter: 0.0007,
    minWeight: 0.0,
    maxWeight: 0.22,
    marketCapWeight: 0.1,
    esgScore: 88,
    unitPriceCny: 545,
    tlhSubstitute: {
      ticker: 'VEA',
      nameCn: 'Vanguard 富时发达市场 ETF',
      nameEn: 'Vanguard FTSE Developed Markets ETF',
      correlation: 0.985,
      issuer: 'Vanguard',
    },
    tlhAlternatives: ['VEA', 'EFA'],
    roleDescriptionCn: '覆盖欧洲精品制造、医药与日本公司治理红利，兼具 3.15% 稳定股息与跨币种分散。',
    sparkline1Y: buildSparkline(505, 0.095, 0.145, 0.01),
  },
  {
    id: 'US_BOND',
    index: 5,
    ticker: 'TLT',
    secondaryTicker: 'IEF',
    nameCn: '美国中长期国债 ETF',
    nameEn: 'iShares 20+ Year Treasury Bond ETF',
    shortNameCn: '美国国债',
    assetClassCn: '全球主权债',
    assetClassEn: 'US Sovereign Duration',
    category: 'fixed-income',
    regionCn: '美国',
    currency: 'USD',
    colorDark: '#10B981',
    colorLight: '#059669',
    expectedReturn: 0.046,
    volatility: 0.115,
    dividendYield: 0.0435,
    ter: 0.0015,
    minWeight: 0.0,
    maxWeight: 0.35,
    marketCapWeight: 0.11,
    esgScore: 86,
    unitPriceCny: 658,
    tlhSubstitute: {
      ticker: 'VGLT',
      nameCn: 'Vanguard 长期美债 ETF',
      nameEn: 'Vanguard Long-Term Treasury ETF',
      correlation: 0.978,
      issuer: 'Vanguard',
    },
    tlhAlternatives: ['VGLT', 'SPTL', 'GOVT'],
    roleDescriptionCn: '衰退危机期核心负相关对冲工具（与美股 r=-0.18），锁定 4.35% 美元票息收益。',
    sparkline1Y: buildSparkline(606, -0.045, 0.115, -0.03),
  },
  {
    id: 'CN_BOND',
    index: 6,
    ticker: '511010',
    nameCn: '中国中长期国债 ETF',
    nameEn: 'Guotai 5-Year China Gov Bond ETF',
    shortNameCn: '中国国债',
    assetClassCn: '境内主权债',
    assetClassEn: 'China Sovereign Bond',
    category: 'fixed-income',
    regionCn: '中国内地',
    currency: 'CNY',
    colorDark: '#34D399',
    colorLight: '#047857',
    expectedReturn: 0.034,
    volatility: 0.036,
    dividendYield: 0.0255,
    ter: 0.0015,
    minWeight: 0.0,
    maxWeight: 0.45,
    marketCapWeight: 0.1,
    esgScore: 85,
    unitPriceCny: 138.4,
    tlhSubstitute: {
      ticker: '511020',
      nameCn: '平安5-10年活跃国债 ETF',
      nameEn: 'Ping An 5-10Y Active Treasury ETF',
      correlation: 0.962,
      issuer: '平安基金',
    },
    tlhAlternatives: ['511020', '511260'],
    roleDescriptionCn: '极低波动率（3.6%）境内无信用风险防御基石，与 A 股天然负相关（r=-0.22）。',
    sparkline1Y: buildSparkline(707, 0.042, 0.032, 0.008),
  },
  {
    id: 'GOLD',
    index: 7,
    ticker: 'GLD',
    secondaryTicker: '518880',
    nameCn: '实物黄金 ETF',
    nameEn: 'SPDR Gold Shares',
    shortNameCn: '实物黄金',
    assetClassCn: '避险商品',
    assetClassEn: 'Physical Gold Bullion',
    category: 'alternatives',
    regionCn: '全球',
    currency: 'USD',
    colorDark: '#D6B36A',
    colorLight: '#B48422',
    expectedReturn: 0.064,
    volatility: 0.142,
    dividendYield: 0.0,
    ter: 0.0025,
    minWeight: 0.0,
    maxWeight: 0.2,
    marketCapWeight: 0.06,
    esgScore: 79,
    unitPriceCny: 1790,
    tlhSubstitute: {
      ticker: 'IAU',
      nameCn: 'iShares 实物黄金信托 ETF',
      nameEn: 'iShares Gold Trust',
      correlation: 0.998,
      issuer: 'BlackRock iShares',
    },
    tlhAlternatives: ['IAU', 'GLDM', '159934'],
    roleDescriptionCn: '对抗主权信用扩张、地缘黑天鹅与高通胀滞胀的跨世纪终极价值存储资产。',
    sparkline1Y: buildSparkline(808, 0.15, 0.13, 0.04),
  },
  {
    id: 'REITS',
    index: 8,
    ticker: 'VNQ',
    nameCn: '全球不动产信托 REITs ETF',
    nameEn: 'Vanguard Real Estate ETF',
    shortNameCn: '全球REITs',
    assetClassCn: '实物另类',
    assetClassEn: 'Global Real Estate',
    category: 'alternatives',
    regionCn: '美国/全球',
    currency: 'USD',
    colorDark: '#F59E0B',
    colorLight: '#D97706',
    expectedReturn: 0.075,
    volatility: 0.174,
    dividendYield: 0.041,
    ter: 0.0012,
    minWeight: 0.0,
    maxWeight: 0.18,
    marketCapWeight: 0.04,
    esgScore: 82,
    unitPriceCny: 642,
    tlhSubstitute: {
      ticker: 'SCHH',
      nameCn: 'Schwab 美国 REITs ETF',
      nameEn: 'Schwab U.S. REIT ETF',
      correlation: 0.974,
      issuer: 'Charles Schwab',
    },
    tlhAlternatives: ['SCHH', 'IYR'],
    roleDescriptionCn: '数据中心、物流仓储与核心商业地产租金现金流，提供 4.10% 抗通胀高分红。',
    sparkline1Y: buildSparkline(909, 0.065, 0.165, 0.0),
  },
  {
    id: 'CASH',
    index: 9,
    ticker: 'SGOV',
    secondaryTicker: '511990',
    nameCn: '短债与货币增强 ETF',
    nameEn: 'iShares 0-3 Month Treasury Bond ETF',
    shortNameCn: '货币现金',
    assetClassCn: '现金管理',
    assetClassEn: 'T-Bill Liquidity',
    category: 'cash',
    regionCn: '全球/现金',
    currency: 'USD',
    colorDark: '#94A3B8',
    colorLight: '#64748B',
    expectedReturn: 0.028,
    volatility: 0.008,
    dividendYield: 0.028,
    ter: 0.0009,
    minWeight: 0.02,
    maxWeight: 0.4,
    marketCapWeight: 0.04,
    esgScore: 91,
    unitPriceCny: 726,
    tlhSubstitute: {
      ticker: 'BIL',
      nameCn: 'SPDR 1-3个月短债 ETF',
      nameEn: 'SPDR Bloomberg 1-3 Month T-Bill ETF',
      correlation: 0.995,
      issuer: 'State Street SPDR',
    },
    tlhAlternatives: ['BIL', 'SHV', '511880'],
    roleDescriptionCn: '组合流动性安全垫与危机低位抄底弹药库，保证极端市场下零被迫割肉。',
    sparkline1Y: buildSparkline(1010, 0.029, 0.007, 0.0),
  },
] as const;

export const ASSET_MAP: Record<AssetId, AssetDefinition> = ASSETS.reduce(
  (acc, asset) => {
    acc[asset.id] = asset;
    return acc;
  },
  {} as Record<AssetId, AssetDefinition>
);

export const EXPECTED_RETURNS_VEC: number[] = ASSETS.map((a) => a.expectedReturn);
export const VOLATILITIES_VEC: number[] = ASSETS.map((a) => a.volatility);
export const MIN_WEIGHTS_VEC: number[] = ASSETS.map((a) => a.minWeight);
export const MAX_WEIGHTS_VEC: number[] = ASSETS.map((a) => a.maxWeight);
export const MARKET_WEIGHTS_VEC: number[] = ASSETS.map((a) => a.marketCapWeight);

/**
 * Exact Cholesky-verified 10×10 Correlation Matrix (min diagonal L_ii = 0.475 > 0)
 * Order: US_EQ, US_TECH, CN_A, HK_TECH, DEV_INTL, US_BOND, CN_BOND, GOLD, REITS, CASH
 */
export const CORRELATION_MATRIX: number[][] = [
  [1.0, 0.88, 0.36, 0.42, 0.78, -0.18, -0.05, 0.08, 0.68, 0.02],
  [0.88, 1.0, 0.32, 0.48, 0.68, -0.14, -0.04, 0.05, 0.56, 0.01],
  [0.36, 0.32, 1.0, 0.72, 0.4, -0.06, -0.22, 0.12, 0.28, 0.03],
  [0.42, 0.48, 0.72, 1.0, 0.44, -0.08, -0.16, 0.1, 0.3, 0.02],
  [0.78, 0.68, 0.4, 0.44, 1.0, -0.15, -0.06, 0.16, 0.62, 0.02],
  [-0.18, -0.14, -0.06, -0.08, -0.15, 1.0, 0.28, 0.24, 0.12, 0.1],
  [-0.05, -0.04, -0.22, -0.16, -0.06, 0.28, 1.0, 0.14, 0.04, 0.18],
  [0.08, 0.05, 0.12, 0.1, 0.16, 0.24, 0.14, 1.0, 0.18, 0.05],
  [0.68, 0.56, 0.28, 0.3, 0.62, 0.12, 0.04, 0.18, 1.0, 0.03],
  [0.02, 0.01, 0.03, 0.02, 0.02, 0.1, 0.18, 0.05, 0.03, 1.0],
];

/**
 * Helper: convert WeightMap <-> canonical 10-element vector
 */
export function weightsToVector(weights: WeightMap): number[] {
  return ASSET_IDS.map((id) => weights[id] ?? 0);
}

export function vectorToWeights(vec: number[]): WeightMap {
  const out = {} as WeightMap;
  for (let i = 0; i < ASSET_IDS.length; i++) {
    out[ASSET_IDS[i]] = Number(Math.max(0, vec[i] ?? 0).toFixed(6));
  }
  return out;
}

/**
 * Default Black-Litterman Institutional Macro Views (6 intuitive sliders covering US Tech,
 * China A-Shares, Gold, US Treasuries, HK Tech, and REITs — 4 enabled by default per architecture spec).
 */
export const DEFAULT_BL_VIEWS: BlackLittermanView[] = [
  {
    id: 'view-us-tech-ai',
    nameCn: 'AI 生产力跃升（纳指跑赢标普）',
    nameEn: 'AI Productivity Surge (QQQ vs VOO)',
    descriptionCn: '算力与企业软件盈利周期延续，预期纳斯达克科技相对标普500年化超额收益 +2.5%。',
    enabled: true,
    type: 'relative',
    longAssets: [{ assetId: 'US_TECH', weight: 1 }],
    shortAssets: [{ assetId: 'US_EQ', weight: 1 }],
    expectedDelta: 0.025,
    confidence: 0.65,
    minDelta: -0.04,
    maxDelta: 0.06,
  },
  {
    id: 'view-cn-equity-reval',
    nameCn: '中国权益估值修复（A股+港科）',
    nameEn: 'China Equity Re-rating (CN_A & HK_TECH)',
    descriptionCn: '政策发力与高股息/回购共振，预期沪深300与恒生科技等权组合超额收益 +3.0%。',
    enabled: true,
    type: 'absolute',
    longAssets: [
      { assetId: 'CN_A', weight: 0.5 },
      { assetId: 'HK_TECH', weight: 0.5 },
    ],
    expectedDelta: 0.03,
    confidence: 0.55,
    minDelta: -0.04,
    maxDelta: 0.06,
  },
  {
    id: 'view-gold-hedge',
    nameCn: '全球央行购金与去美元化（黄金）',
    nameEn: 'Central Bank Gold Accumulation',
    descriptionCn: '财政赤字扩张与地缘避险需求推升实物黄金中枢，上调黄金预期收益 +2.2%。',
    enabled: true,
    type: 'absolute',
    longAssets: [{ assetId: 'GOLD', weight: 1 }],
    expectedDelta: 0.022,
    confidence: 0.7,
    minDelta: -0.04,
    maxDelta: 0.06,
  },
  {
    id: 'view-us-bond-cuts',
    nameCn: '降息周期长债久期红利（美债）',
    nameEn: 'Rate-Cut Cycle Treasury Duration',
    descriptionCn: '发达经济体步入预防式降息通道，上调美国中长期国债预期收益 +1.8%。',
    enabled: false,
    type: 'absolute',
    longAssets: [{ assetId: 'US_BOND', weight: 1 }],
    expectedDelta: 0.018,
    confidence: 0.6,
    minDelta: -0.04,
    maxDelta: 0.05,
  },
  {
    id: 'view-hk-tech-alpha',
    nameCn: '港股科技独立超跌反弹（3067）',
    nameEn: 'HK Tech Deep-Value Rebound',
    descriptionCn: '南向资金与互联网龙头盈利质量改善，单独微调港股科技相对均衡预期偏移。',
    enabled: false,
    type: 'absolute',
    longAssets: [{ assetId: 'HK_TECH', weight: 1 }],
    expectedDelta: 0.028,
    confidence: 0.5,
    minDelta: -0.05,
    maxDelta: 0.07,
  },
  {
    id: 'view-reits-income',
    nameCn: '利率回落利好全球 REITs（VNQ）',
    nameEn: 'Global REITs Yield Compression',
    descriptionCn: '无风险利率下行修复不动产资本化率，释放 4.1% 租金分红与估值弹性。',
    enabled: false,
    type: 'absolute',
    longAssets: [{ assetId: 'REITS', weight: 1 }],
    expectedDelta: 0.015,
    confidence: 0.5,
    minDelta: -0.04,
    maxDelta: 0.05,
  },
];

/**
 * 6 Historical Crisis & Forward-Looking Macro Stress Scenarios
 * Exact shock vectors from docs/02-product-architecture.md Section 3.5
 */
export const STRESS_SCENARIOS: readonly StressScenario[] = [
  {
    id: 'GFC_2008',
    nameCn: '2008 全球金融危机',
    nameEn: '2008 Global Financial Crisis',
    periodLabel: '2007.10 – 2009.03',
    category: 'historical',
    descriptionCn: '次贷危机引发全球系统性流动性枯竭与信贷紧缩，风险资产同步暴跌，主权国债与实物黄金凸显终极避险属性。',
    shocks: {
      US_EQ: -0.508,
      US_TECH: -0.465,
      CN_A: -0.582,
      HK_TECH: -0.55,
      DEV_INTL: -0.546,
      US_BOND: 0.224,
      CN_BOND: 0.102,
      GOLD: 0.058,
      REITS: -0.62,
      CASH: 0.032,
    },
    benchmark6040Shock: -0.265,
    csi300Shock: -0.582,
    recoveryMonths: 34,
    recoveryLabelCn: '约 34 个月',
  },
  {
    id: 'CN_2015',
    nameCn: '2015 A股去杠杆股灾',
    nameEn: '2015 China De-Leveraging Crash',
    periodLabel: '2015.06 – 2016.01',
    category: 'historical',
    descriptionCn: '境内配资去杠杆叠加熔断机制冲击，A股与港股深度回撤；全球分散配置的美股、美债与境内国债显著缓冲组合净值。',
    shocks: {
      US_EQ: -0.054,
      US_TECH: -0.038,
      CN_A: -0.432,
      HK_TECH: -0.326,
      DEV_INTL: -0.125,
      US_BOND: 0.046,
      CN_BOND: 0.072,
      GOLD: 0.035,
      REITS: -0.042,
      CASH: 0.021,
    },
    benchmark6040Shock: -0.032,
    csi300Shock: -0.432,
    recoveryMonths: 22,
    recoveryLabelCn: '约 22 个月',
  },
  {
    id: 'COVID_2020',
    nameCn: '2020 新冠流动性冲击',
    nameEn: '2020 COVID-19 Liquidity Shock',
    periodLabel: '2020.02 – 2020.03',
    category: 'historical',
    descriptionCn: '全球封锁触发 33 天极速熊市与美元现金抢兑，美债暴涨提供强劲保护，随后超宽松货币政策推动 5 个月快速修复。',
    shocks: {
      US_EQ: -0.338,
      US_TECH: -0.28,
      CN_A: -0.154,
      HK_TECH: -0.185,
      DEV_INTL: -0.326,
      US_BOND: 0.128,
      CN_BOND: 0.041,
      GOLD: 0.046,
      REITS: -0.385,
      CASH: 0.004,
    },
    benchmark6040Shock: -0.168,
    csi300Shock: -0.154,
    recoveryMonths: 5,
    recoveryLabelCn: '约 5 个月',
  },
  {
    id: 'HIKE_2022',
    nameCn: '2022 激进加息股债双杀',
    nameEn: '2022 Aggressive Rate-Hike Shock',
    periodLabel: '2022.01 – 2022.10',
    category: 'historical',
    descriptionCn: '美联储四十年来最激进加息导致传统美股+美债 60/40 罕见双杀；中国国债、黄金与短债现金成为罕见正收益避风港。',
    shocks: {
      US_EQ: -0.238,
      US_TECH: -0.335,
      CN_A: -0.264,
      HK_TECH: -0.412,
      DEV_INTL: -0.251,
      US_BOND: -0.286,
      CN_BOND: 0.038,
      GOLD: -0.024,
      REITS: -0.294,
      CASH: 0.024,
    },
    benchmark6040Shock: -0.226,
    csi300Shock: -0.264,
    recoveryMonths: 19,
    recoveryLabelCn: '约 19 个月',
  },
  {
    id: 'STAGFLATION',
    nameCn: '前瞻：高通胀滞胀周期',
    nameEn: 'Forward: Persistent Stagflation Regime',
    periodLabel: '宏观压力假设 (CPI > 5%)',
    category: 'macro-forward',
    descriptionCn: '供给冲击叠加通胀黏性超过 5%、实际增长停滞，长久期科技股与名义国债承压，实物黄金（+24.5%）与抗通胀 REITs 领跑。',
    shocks: {
      US_EQ: -0.18,
      US_TECH: -0.26,
      CN_A: -0.14,
      HK_TECH: -0.2,
      DEV_INTL: -0.16,
      US_BOND: -0.145,
      CN_BOND: 0.022,
      GOLD: 0.245,
      REITS: 0.065,
      CASH: 0.045,
    },
    benchmark6040Shock: -0.158,
    csi300Shock: -0.14,
    recoveryMonths: 24,
    recoveryLabelCn: '约 24 个月',
  },
  {
    id: 'AI_BOOM',
    nameCn: '前瞻：AI 生产力大爆发',
    nameEn: 'Forward: AI Productivity Boom',
    periodLabel: '顺周期扩张情景',
    category: 'macro-forward',
    descriptionCn: '人工智能推动全要素生产率跃升与温和反通胀，中美科技股与核心大盘股全面扩张，检验组合上行捕获能力。',
    shocks: {
      US_EQ: 0.245,
      US_TECH: 0.39,
      CN_A: 0.165,
      HK_TECH: 0.31,
      DEV_INTL: 0.18,
      US_BOND: 0.042,
      CN_BOND: 0.028,
      GOLD: 0.055,
      REITS: 0.11,
      CASH: 0.03,
    },
    benchmark6040Shock: 0.168,
    csi300Shock: 0.165,
    recoveryMonths: 0,
    recoveryLabelCn: '顺周期扩张',
  },
] as const;

/**
 * 4 Flagship Target Client Personas with realistic Risk DNA, Goals, and Seeded Drifted Portfolios
 * Default Persona: 林知行 (affluent-growth), ¥2,480,000, Risk DNA = 64 (C4 积极成长型)
 */
export const CLIENT_PERSONAS: readonly ClientPersona[] = [
  {
    id: 'affluent-growth',
    nameCn: '林知行',
    age: 34,
    titleCn: '一线互联网技术总监 · 双薪家庭',
    segmentCn: '进阶新中产 · 资产增值',
    segmentEn: 'Affluent Growth Builder',
    taglineCn: '多目标定投复利 · 告别赛道追涨杀跌',
    avatarInitials: '林',
    defaultCapitalCny: 2480000,
    monthlyContributionCny: 25000,
    preferredEngine: 'mvo',
    // Exact calibration: capacity = 68, tolerance = 60 => Risk DNA = 64 (C4 积极成长型)
    riskDnaAnswers: {
      horizon: 3, // 5-10年 (70)
      liquidity: 3, // 6-12月 (70)
      incomeStability: 3, // 稳定高结余 (70)
      wealthRatio: 3, // 25-50% (60) -> weighted cap = 68
      drawdownReaction: 3, // 持有观望 (66)
      returnDrawdownChoice: 3, // +24%/-18% (68)
      cycleExperience: 2, // 经历一轮波动 (46)
      globalDiversification: 3, // 认可全球配置 (60) -> weighted tol = 60
    },
    // Target weights sum = 1.000 (C4 balanced-growth multi-asset core)
    seededTargetWeights: {
      US_EQ: 0.22,
      US_TECH: 0.15,
      CN_A: 0.12,
      HK_TECH: 0.07,
      DEV_INTL: 0.08,
      US_BOND: 0.131,
      CN_BOND: 0.079,
      GOLD: 0.07,
      REITS: 0.05,
      CASH: 0.03,
    },
    // Seeded 8-month drifted portfolio (sum = 1.000):
    // US_TECH +4.4% overweight, US_BOND -3.1% underweight, HK_TECH -2.2% underweight
    seededCurrentWeights: {
      US_EQ: 0.232, // +1.2%
      US_TECH: 0.194, // +4.4% (overweight trigger!)
      CN_A: 0.114, // -0.6%
      HK_TECH: 0.048, // -2.2% (underweight + TLH lot!)
      DEV_INTL: 0.077, // -0.3%
      US_BOND: 0.1, // -3.1% (underweight + TLH lot!)
      CN_BOND: 0.081, // +0.2%
      GOLD: 0.081, // +1.1%
      REITS: 0.044, // -0.6%
      CASH: 0.029, // -0.1%
    },
    goals: [
      {
        id: 'goal-lin-edu',
        nameCn: '子女海外教育储备金',
        category: 'education',
        targetAmountCny: 2600000,
        currentAllocatedCny: 780000,
        monthlyContributionCny: 8000,
        horizonYears: 12,
        priority: 'essential',
      },
      {
        id: 'goal-lin-home',
        nameCn: '5年品质改善置业首付',
        category: 'housing',
        targetAmountCny: 2200000,
        currentAllocatedCny: 1050000,
        monthlyContributionCny: 10000,
        horizonYears: 5,
        priority: 'important',
      },
      {
        id: 'goal-lin-fire',
        nameCn: '48岁财务自由跃迁桶',
        category: 'wealth',
        targetAmountCny: 8000000,
        currentAllocatedCny: 650000,
        monthlyContributionCny: 7000,
        horizonYears: 14,
        priority: 'aspirational',
      },
    ],
    painPointsCn: [
      '高强度研发管理工作，无暇每日盯盘与跟踪全球宏观变量',
      '过往重仓单一热门行业基金曾遭遇 -35% 回撤，缺乏跨国别分散',
      '缺乏纪律化再平衡机制，容易在上涨后仓位失衡、下跌时犹豫踏空',
    ],
    behavioralBiasesCn: ['近因偏差（追热点倾向）', '处置效应（止盈过早、深套观望）'],
  },
  {
    id: 'hnw-private',
    nameCn: '陈启明',
    age: 46,
    titleCn: '先进制造企业主 · 跨境家族财富',
    segmentCn: '高净值私人财富 · HNW',
    segmentEn: 'Private Wealth & Family Office',
    taglineCn: 'Black-Litterman 宏观对冲 · 跨境税务 Alpha',
    avatarInitials: '陈',
    defaultCapitalCny: 12800000,
    monthlyContributionCny: 80000,
    preferredEngine: 'black-litterman',
    riskDnaAnswers: {
      horizon: 3,
      liquidity: 3,
      incomeStability: 3,
      wealthRatio: 2,
      drawdownReaction: 2,
      returnDrawdownChoice: 2,
      cycleExperience: 4,
      globalDiversification: 3,
    },
    seededTargetWeights: {
      US_EQ: 0.2,
      US_TECH: 0.1,
      CN_A: 0.08,
      HK_TECH: 0.04,
      DEV_INTL: 0.1,
      US_BOND: 0.16,
      CN_BOND: 0.12,
      GOLD: 0.1,
      REITS: 0.06,
      CASH: 0.04,
    },
    seededCurrentWeights: {
      US_EQ: 0.218,
      US_TECH: 0.129,
      CN_A: 0.072,
      HK_TECH: 0.028,
      DEV_INTL: 0.096,
      US_BOND: 0.132,
      CN_BOND: 0.123,
      GOLD: 0.114,
      REITS: 0.051,
      CASH: 0.037,
    },
    goals: [
      {
        id: 'goal-chen-legacy',
        nameCn: '家族永续信托母基金',
        category: 'legacy',
        targetAmountCny: 30000000,
        currentAllocatedCny: 9200000,
        monthlyContributionCny: 55000,
        horizonYears: 15,
        priority: 'essential',
      },
      {
        id: 'goal-chen-liquidity',
        nameCn: '企业逆周期流动性安全垫',
        category: 'wealth',
        targetAmountCny: 6000000,
        currentAllocatedCny: 3600000,
        monthlyContributionCny: 25000,
        horizonYears: 6,
        priority: 'important',
      },
    ],
    painPointsCn: [
      '实业资产高度绑定单一宏观周期，急需全球低相关资产构筑护城河',
      '传统私行产品费率高达 1.5%–2.5% 且底层不透明',
      '高净值跨境仓位面临显著资本利得税负与黑天鹅回撤压力',
    ],
    behavioralBiasesCn: ['本土偏好（Home Bias）', '宏观判断过度自信'],
  },
  {
    id: 'retirement-preservation',
    nameCn: '周婉清',
    age: 54,
    titleCn: '高校金融系教授 · 临近退休规划',
    segmentCn: '稳健退休养老 · 资本保全',
    segmentEn: 'Retirement & Preservation',
    taglineCn: '低波防御压舱石 · 抗通胀永续提领',
    avatarInitials: '周',
    defaultCapitalCny: 4200000,
    monthlyContributionCny: 12000,
    preferredEngine: 'risk-parity',
    riskDnaAnswers: {
      horizon: 2,
      liquidity: 3,
      incomeStability: 2,
      wealthRatio: 1,
      drawdownReaction: 1,
      returnDrawdownChoice: 1,
      cycleExperience: 3,
      globalDiversification: 3,
    },
    seededTargetWeights: {
      US_EQ: 0.11,
      US_TECH: 0.04,
      CN_A: 0.07,
      HK_TECH: 0.02,
      DEV_INTL: 0.06,
      US_BOND: 0.2,
      CN_BOND: 0.26,
      GOLD: 0.11,
      REITS: 0.05,
      CASH: 0.08,
    },
    seededCurrentWeights: {
      US_EQ: 0.125,
      US_TECH: 0.058,
      CN_A: 0.065,
      HK_TECH: 0.015,
      DEV_INTL: 0.059,
      US_BOND: 0.172,
      CN_BOND: 0.264,
      GOLD: 0.121,
      REITS: 0.043,
      CASH: 0.078,
    },
    goals: [
      {
        id: 'goal-zhou-retire',
        nameCn: '60岁品质养老永续提领池',
        category: 'retirement',
        targetAmountCny: 6800000,
        currentAllocatedCny: 3400000,
        monthlyContributionCny: 10000,
        horizonYears: 8,
        priority: 'essential',
      },
      {
        id: 'goal-zhou-med',
        nameCn: '高端医疗与长寿保障储备',
        category: 'wealth',
        targetAmountCny: 1500000,
        currentAllocatedCny: 800000,
        monthlyContributionCny: 2000,
        horizonYears: 10,
        priority: 'important',
      },
    ],
    painPointsCn: [
      '大额存单与传统理财利率持续走低，难跑赢医疗与生活通胀',
      '心理最大回撤容忍低于 8%–10%，深跌极易破坏养老现金流计划',
      '亟需科学测算退休后每月稳定提取 ¥22,000 的永续存活概率',
    ],
    behavioralBiasesCn: ['高度损失厌恶（Prospect λ > 2.4）', '现金拖累陷阱（Cash Drag）'],
  },
  {
    id: 'nextgen-global',
    nameCn: '苏晏',
    age: 27,
    titleCn: '量化科技架构师 · 海外归国精英',
    segmentCn: '新生代全球配置 · 积极进取',
    segmentEn: 'Next-Gen Global Allocator',
    taglineCn: '25年长久期复利 · 全球科技核心-卫星',
    avatarInitials: '苏',
    defaultCapitalCny: 380000,
    monthlyContributionCny: 14000,
    preferredEngine: 'mvo',
    riskDnaAnswers: {
      horizon: 4,
      liquidity: 3,
      incomeStability: 4,
      wealthRatio: 4,
      drawdownReaction: 4,
      returnDrawdownChoice: 4,
      cycleExperience: 3,
      globalDiversification: 4,
    },
    seededTargetWeights: {
      US_EQ: 0.28,
      US_TECH: 0.22,
      CN_A: 0.11,
      HK_TECH: 0.1,
      DEV_INTL: 0.09,
      US_BOND: 0.05,
      CN_BOND: 0.03,
      GOLD: 0.05,
      REITS: 0.04,
      CASH: 0.03,
    },
    seededCurrentWeights: {
      US_EQ: 0.295,
      US_TECH: 0.264,
      CN_A: 0.098,
      HK_TECH: 0.076,
      DEV_INTL: 0.088,
      US_BOND: 0.036,
      CN_BOND: 0.031,
      GOLD: 0.054,
      REITS: 0.032,
      CASH: 0.026,
    },
    goals: [
      {
        id: 'goal-su-million',
        nameCn: '35岁首批全球千万资产起点',
        category: 'wealth',
        targetAmountCny: 3200000,
        currentAllocatedCny: 380000,
        monthlyContributionCny: 14000,
        horizonYears: 10,
        priority: 'essential',
      },
    ],
    painPointsCn: [
      '厌恶臃肿说教的传统金融软件，追求透明可验算的机构级量化终端',
      '人力资本久期长达 25 年，希望最大化夏普比率与全球科技复利',
      '需要用数学规则约束社交资讯引发的高频交易冲动',
    ],
    behavioralBiasesCn: ['高频调仓冲动', '高波成长股过度集中风险'],
  },
] as const;

export const PERSONA_MAP: Record<PersonaId, ClientPersona> = CLIENT_PERSONAS.reduce(
  (acc, persona) => {
    acc[persona.id] = persona;
    return acc;
  },
  {} as Record<PersonaId, ClientPersona>
);

/**
 * Generates realistic seeded Tax Lots for any persona & total capital so that:
 * - Total market value equals `totalCapital`
 * - `US_BOND (TLT)` and `HK_TECH (3067)` carry realistic unrealized loss lots (for 林知行 at ¥2,480,000,
 *   US_BOND loss = ¥19,600 & HK_TECH loss = ¥14,600 => total harvestable loss = ¥34,200 => ¥6,840 tax alpha @ 20%!)
 * - Winning lots (`US_TECH`, `US_EQ`, `GOLD`) show healthy unrealized gains.
 */
export function buildSeededTaxLots(
  weights: WeightMap,
  totalCapital: number,
  personaId: PersonaId = 'affluent-growth'
): TaxLot[] {
  // Realistic 8-month return profile per asset (producing exact ¥34,200 TLH loss on 林知行's ¥2.48M account)
  const returnProfile: Record<AssetId, number> = {
    US_EQ: 0.142,
    US_TECH: 0.268,
    CN_A: 0.038,
    HK_TECH: -0.109248, // For 林知行: current = 0.048 * 2,480,000 = 119,040 => cost ≈ 133,640 => loss = -14,600
    DEV_INTL: 0.074,
    US_BOND: -0.073244, // For 林知行: current = 0.100 * 2,480,000 = 248,000 => cost ≈ 267,600 => loss = -19,600
    CN_BOND: 0.036,
    GOLD: 0.185,
    REITS: -0.042, // Minor unrealized loss for optional 3rd TLH opportunity if threshold permits
    CASH: 0.024,
  };

  const acquiredDates: Record<AssetId, string> = {
    US_EQ: '2026-04-14',
    US_TECH: '2026-04-14',
    CN_A: '2026-04-15',
    HK_TECH: '2026-05-08',
    DEV_INTL: '2026-04-14',
    US_BOND: '2026-04-18',
    CN_BOND: '2026-04-15',
    GOLD: '2026-04-16',
    REITS: '2026-06-03',
    CASH: '2026-04-14',
  };

  const lots: TaxLot[] = [];
  for (const asset of ASSETS) {
    const w = weights[asset.id] ?? 0;
    if (w <= 0.0001) continue;
    const currentValueCny = Math.round(totalCapital * w);
    const r = returnProfile[asset.id];
    const costBasisCny = Math.round(currentValueCny / (1 + r));
    const unrealizedPnlCny = currentValueCny - costBasisCny;
    const unrealizedPnlPct = costBasisCny > 0 ? unrealizedPnlCny / costBasisCny : 0;
    const shares = Number((currentValueCny / asset.unitPriceCny).toFixed(2));
    const holdingDays = asset.id === 'REITS' ? 202 : asset.id === 'HK_TECH' ? 228 : 252;

    lots.push({
      id: `lot-${personaId}-${asset.id.toLowerCase()}`,
      assetId: asset.id,
      ticker: asset.ticker,
      acquiredDate: acquiredDates[asset.id],
      shares,
      costBasisCny,
      currentValueCny,
      unrealizedPnlCny,
      unrealizedPnlPct,
      holdingDays,
      harvested: false,
    });
  }
  return lots;
}

/**
 * Generates initial seeded Execution Ledger entries (showing historical disciplined onboarding)
 */
export function buildInitialLedger(
  weights: WeightMap,
  totalCapital: number,
  personaNameCn: string
): LedgerTransaction[] {
  const initialCapitalAtOnboarding = Math.round(totalCapital / 1.118);
  return ASSETS.filter((a) => (weights[a.id] ?? 0) > 0.005)
    .slice(0, 6)
    .map((asset, idx) => {
      const amt = Math.round(initialCapitalAtOnboarding * (weights[asset.id] ?? 0));
      const shares = Number((amt / (asset.unitPriceCny * 0.92)).toFixed(2));
      return {
        id: `TX-20260414-${String(idx + 1).padStart(3, '0')}`,
        timestamp: `2026-04-14T09:3${idx}:18Z`,
        type: 'INITIAL_ALLOCATION',
        assetId: asset.id,
        ticker: asset.ticker,
        amountCny: amt,
        shares,
        feeCny: Number((amt * TRANSACTION_FEE_RATE).toFixed(2)),
        noteCn: `${personaNameCn}账户初始全球多资产建仓 · MVO 基准执行`,
        status: 'EXECUTED_PAPER',
      };
    });
}

/**
 * Deterministic 3-Year (156 weekly observations + ending date) Historical NAV & Benchmark Series
 * Covers 2023-12-29 through 2026-12-18 with realistic macro regimes (2024 AI rally, 2025 consolidation,
 * 2026 steady compounding) so TradingView Lightweight Charts v5 renders crisp multi-timeframe curves
 * for Portfolio, 沪深300, S&P 500, and 60/40 Benchmark with authentic underwater drawdowns.
 */
function generateHistoricalNavSeries(): HistoricalNavPoint[] {
  let state = 20261222;
  const rand = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const randn = () => {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  const totalWeeks = 156; // 3 full years of weekly trading closes
  const startDate = new Date(Date.UTC(2023, 11, 29)); // 2023-12-29
  const dt = 1 / 52;

  let port = 100;
  let sp500 = 100;
  let csi300 = 100;
  let b6040 = 100;

  const rawPoints: Array<{
    time: string;
    port: number;
    csi300: number;
    sp500: number;
    b6040: number;
  }> = [];

  for (let i = 0; i <= totalWeeks; i++) {
    const d = new Date(startDate.getTime() + i * 7 * 86400 * 1000);
    const yyyy = d.getUTCFullYear();
    const mm = String(d.getUTCMonth() + 1).padStart(2, '0');
    const dd = String(d.getUTCDate()).padStart(2, '0');
    const time = `${yyyy}-${mm}-${dd}`;

    if (i > 0) {
      const zGlobal = randn();
      const zChina = 0.36 * zGlobal + Math.sqrt(1 - 0.36 * 0.36) * randn();
      const zBond = -0.18 * zGlobal + Math.sqrt(1 - 0.18 * 0.18) * randn();
      const zAlpha = randn();

      // Inject realistic mild pullbacks around week 34 (Aug 2024 yen carry), week 72 (spring 2025 tariff dip), week 118
      let shockGlobal = 0;
      let shockChina = 0;
      if (i >= 31 && i <= 34) shockGlobal = -0.022;
      if (i >= 70 && i <= 74) {
        shockGlobal = -0.024;
        shockChina = -0.018;
      }
      if (i >= 38 && i <= 42) shockChina = 0.036; // China stimulus rebound
      if (i >= 116 && i <= 119) shockGlobal = -0.015;

      const rSp500 = 0.105 * dt + 0.148 * Math.sqrt(dt) * zGlobal + shockGlobal;
      const rCsi300 = 0.048 * dt + 0.195 * Math.sqrt(dt) * zChina + shockChina;
      const rBond = 0.038 * dt + 0.075 * Math.sqrt(dt) * zBond - 0.25 * shockGlobal;
      const rB6040 = 0.6 * rSp500 + 0.4 * rBond;
      // Aurelia globally diversified portfolio: higher Sharpe, shallower drawdowns
      const rPort =
        0.46 * rSp500 +
        0.19 * rCsi300 +
        0.35 * rBond +
        0.026 * dt +
        0.022 * Math.sqrt(dt) * zAlpha;

      sp500 *= Math.exp(rSp500);
      csi300 *= Math.exp(rCsi300);
      b6040 *= Math.exp(rB6040);
      port *= Math.exp(rPort);
    }

    rawPoints.push({ time, port, csi300, sp500, b6040 });
  }

  // Scale portfolio CNY value so ending value aligns with default ¥2,480,000
  const endPort = rawPoints[rawPoints.length - 1].port;
  const scaleToDefaultCapital = 2480000 / endPort;

  let runningPeak = 0;
  return rawPoints.map((pt) => {
    if (pt.port > runningPeak) runningPeak = pt.port;
    const dd = runningPeak > 0 ? (pt.port - runningPeak) / runningPeak : 0;
    return {
      time: pt.time,
      portfolioNav: Number(pt.port.toFixed(2)),
      portfolioValueCny: Math.round(pt.port * scaleToDefaultCapital),
      csi300Nav: Number(pt.csi300.toFixed(2)),
      sp500Nav: Number(pt.sp500.toFixed(2)),
      benchmark6040Nav: Number(pt.b6040.toFixed(2)),
      drawdownPct: Number(dd.toFixed(4)),
    };
  });
}

export const HISTORICAL_NAV_SERIES: readonly HistoricalNavPoint[] = generateHistoricalNavSeries();
