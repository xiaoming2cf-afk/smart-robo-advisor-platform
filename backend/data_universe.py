"""
Aurelia Wealth · 曜金智投 — Canonical 10-Asset Global ETF Universe, Capital Market Assumptions,
Cholesky-Verified 10x10 Correlation Matrix, 6 Stress Scenarios, 6 BL Views & 4 Client Personas.

100% numerically mirrored from `src/data/assets.ts` and `docs/02-product-architecture.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

RISK_FREE_RATE: float = 0.025
TRADITIONAL_ACTIVE_TER: float = 0.015
TRANSACTION_FEE_RATE: float = 0.00025  # 2.5 bps brokerage commission
USD_CNY_RATE: float = 7.22

AssetId = Literal[
    "US_EQ",
    "US_TECH",
    "CN_A",
    "HK_TECH",
    "DEV_INTL",
    "US_BOND",
    "CN_BOND",
    "GOLD",
    "REITS",
    "CASH",
]

ASSET_IDS: Tuple[str, ...] = (
    "US_EQ",
    "US_TECH",
    "CN_A",
    "HK_TECH",
    "DEV_INTL",
    "US_BOND",
    "CN_BOND",
    "GOLD",
    "REITS",
    "CASH",
)

ASSET_INDEX: Dict[str, int] = {aid: idx for idx, aid in enumerate(ASSET_IDS)}


@dataclass(frozen=True)
class TlhSubstitute:
    ticker: str
    name_cn: str
    name_en: str
    correlation: float
    issuer: str


@dataclass(frozen=True)
class AssetSpec:
    id: str
    index: int
    ticker: str
    secondary_ticker: Optional[str]
    name_cn: str
    name_en: str
    short_name_cn: str
    asset_class_cn: str
    asset_class_en: str
    category: str  # 'equity' | 'fixed-income' | 'alternatives' | 'cash'
    region_cn: str
    currency: str
    expected_return: float
    volatility: float
    dividend_yield: float
    ter: float
    min_weight: float
    max_weight: float
    market_cap_weight: float
    esg_score: int
    unit_price_cny: float
    bid_ask_spread_bps: float
    impact_coeff_bps: float  # square-root market impact scale per 1M CNY order
    tlh_substitute: TlhSubstitute
    tlh_alternatives: Tuple[str, ...]
    role_description_cn: str


ASSETS: Tuple[AssetSpec, ...] = (
    AssetSpec(
        id="US_EQ",
        index=0,
        ticker="VOO",
        secondary_ticker=None,
        name_cn="美国大盘核心股 ETF",
        name_en="Vanguard S&P 500 ETF",
        short_name_cn="美国大盘",
        asset_class_cn="发达权益",
        asset_class_en="US Large Cap",
        category="equity",
        region_cn="美国",
        currency="USD",
        expected_return=0.092,
        volatility=0.158,
        dividend_yield=0.0145,
        ter=0.0003,
        min_weight=0.0,
        max_weight=0.40,
        market_cap_weight=0.26,
        esg_score=81,
        unit_price_cny=3720.0,
        bid_ask_spread_bps=1.0,
        impact_coeff_bps=0.30,
        tlh_substitute=TlhSubstitute("IVV", "iShares 标普500核心 ETF", "iShares Core S&P 500 ETF", 0.996, "BlackRock iShares"),
        tlh_alternatives=("IVV", "SCHX", "VTI"),
        role_description_cn="全球核心权益增长压舱石，覆盖标普500头部跨国盈利机器，费率低至 0.03%。",
    ),
    AssetSpec(
        id="US_TECH",
        index=1,
        ticker="QQQ",
        secondary_ticker=None,
        name_cn="美国纳斯达克科技 ETF",
        name_en="Invesco QQQ Trust (Nasdaq-100)",
        short_name_cn="纳指科技",
        asset_class_cn="科技成长",
        asset_class_en="US Innovation & AI",
        category="equity",
        region_cn="美国",
        currency="USD",
        expected_return=0.118,
        volatility=0.215,
        dividend_yield=0.0065,
        ter=0.0020,
        min_weight=0.0,
        max_weight=0.25,
        market_cap_weight=0.12,
        esg_score=84,
        unit_price_cny=3650.0,
        bid_ask_spread_bps=1.2,
        impact_coeff_bps=0.35,
        tlh_substitute=TlhSubstitute("QQQM", "Invesco 纳斯达克100微型费率 ETF", "Invesco NASDAQ 100 ETF", 0.994, "Invesco"),
        tlh_alternatives=("QQQM", "VGT", "XLK"),
        role_description_cn="AI 算力、云计算与全球数字生产力核心引擎，提供组合高弹性长期超额收益。",
    ),
    AssetSpec(
        id="CN_A",
        index=2,
        ticker="510300",
        secondary_ticker=None,
        name_cn="中国A股核心宽基 ETF",
        name_en="Huatai-PineBridge CSI 300 ETF",
        short_name_cn="中国A股",
        asset_class_cn="新兴权益",
        asset_class_en="China A-Shares Core",
        category="equity",
        region_cn="中国内地",
        currency="CNY",
        expected_return=0.084,
        volatility=0.195,
        dividend_yield=0.0265,
        ter=0.0015,
        min_weight=0.0,
        max_weight=0.30,
        market_cap_weight=0.12,
        esg_score=73,
        unit_price_cny=4.02,
        bid_ask_spread_bps=2.5,
        impact_coeff_bps=0.60,
        tlh_substitute=TlhSubstitute("510330", "华夏沪深300 ETF", "ChinaAMC CSI 300 ETF", 0.992, "华夏基金"),
        tlh_alternatives=("510330", "159919"),
        role_description_cn="本土人民币权益核心敞口，与美股低相关性（r=0.36）且股息率稳步抬升。",
    ),
    AssetSpec(
        id="HK_TECH",
        index=3,
        ticker="3067",
        secondary_ticker="HSTECH",
        name_cn="中国港股互联网科技 ETF",
        name_en="iShares Hang Seng TECH ETF",
        short_name_cn="港股科技",
        asset_class_cn="新兴科技",
        asset_class_en="HK Internet & Tech",
        category="equity",
        region_cn="中国香港",
        currency="HKD",
        expected_return=0.106,
        volatility=0.275,
        dividend_yield=0.0110,
        ter=0.0025,
        min_weight=0.0,
        max_weight=0.18,
        market_cap_weight=0.05,
        esg_score=76,
        unit_price_cny=9.85,
        bid_ask_spread_bps=5.5,
        impact_coeff_bps=1.35,
        tlh_substitute=TlhSubstitute("513180", "华夏恒生科技指数 ETF", "ChinaAMC Hang Seng Tech ETF", 0.968, "华夏基金"),
        tlh_alternatives=("513180", "513330"),
        role_description_cn="深度估值修复与离岸科技卫星资产，波动率高、适合纪律化再平衡与 TLH 收割。",
    ),
    AssetSpec(
        id="DEV_INTL",
        index=4,
        ticker="IEFA",
        secondary_ticker=None,
        name_cn="欧日发达市场股票 ETF",
        name_en="iShares Core MSCI EAFE ETF",
        short_name_cn="欧日发达",
        asset_class_cn="发达权益",
        asset_class_en="Developed ex-US",
        category="equity",
        region_cn="欧洲/日本/澳新",
        currency="USD",
        expected_return=0.078,
        volatility=0.162,
        dividend_yield=0.0315,
        ter=0.0007,
        min_weight=0.0,
        max_weight=0.22,
        market_cap_weight=0.10,
        esg_score=88,
        unit_price_cny=545.0,
        bid_ask_spread_bps=2.0,
        impact_coeff_bps=0.50,
        tlh_substitute=TlhSubstitute("VEA", "Vanguard 富时发达市场 ETF", "Vanguard FTSE Developed Markets ETF", 0.985, "Vanguard"),
        tlh_alternatives=("VEA", "EFA"),
        role_description_cn="覆盖欧洲精品制造、医药与日本公司治理红利，兼具 3.15% 稳定股息与跨币种分散。",
    ),
    AssetSpec(
        id="US_BOND",
        index=5,
        ticker="TLT",
        secondary_ticker="IEF",
        name_cn="美国中长期国债 ETF",
        name_en="iShares 20+ Year Treasury Bond ETF",
        short_name_cn="美国国债",
        asset_class_cn="全球主权债",
        asset_class_en="US Sovereign Duration",
        category="fixed-income",
        region_cn="美国",
        currency="USD",
        expected_return=0.046,
        volatility=0.115,
        dividend_yield=0.0435,
        ter=0.0015,
        min_weight=0.0,
        max_weight=0.35,
        market_cap_weight=0.11,
        esg_score=86,
        unit_price_cny=658.0,
        bid_ask_spread_bps=1.8,
        impact_coeff_bps=0.45,
        tlh_substitute=TlhSubstitute("VGLT", "Vanguard 长期美债 ETF", "Vanguard Long-Term Treasury ETF", 0.978, "Vanguard"),
        tlh_alternatives=("VGLT", "SPTL", "GOVT"),
        role_description_cn="衰退危机期核心负相关对冲工具（与美股 r=-0.18），锁定 4.35% 美元票息收益。",
    ),
    AssetSpec(
        id="CN_BOND",
        index=6,
        ticker="511010",
        secondary_ticker=None,
        name_cn="中国中长期国债 ETF",
        name_en="Guotai 5-Year China Gov Bond ETF",
        short_name_cn="中国国债",
        asset_class_cn="境内主权债",
        asset_class_en="China Sovereign Bond",
        category="fixed-income",
        region_cn="中国内地",
        currency="CNY",
        expected_return=0.034,
        volatility=0.036,
        dividend_yield=0.0255,
        ter=0.0015,
        min_weight=0.0,
        max_weight=0.45,
        market_cap_weight=0.10,
        esg_score=85,
        unit_price_cny=138.4,
        bid_ask_spread_bps=2.0,
        impact_coeff_bps=0.50,
        tlh_substitute=TlhSubstitute("511020", "平安5-10年活跃国债 ETF", "Ping An 5-10Y Active Treasury ETF", 0.962, "平安基金"),
        tlh_alternatives=("511020", "511260"),
        role_description_cn="极低波动率（3.6%）境内无信用风险防御基石，与 A 股天然负相关（r=-0.22）。",
    ),
    AssetSpec(
        id="GOLD",
        index=7,
        ticker="GLD",
        secondary_ticker="518880",
        name_cn="实物黄金 ETF",
        name_en="SPDR Gold Shares",
        short_name_cn="实物黄金",
        asset_class_cn="避险商品",
        asset_class_en="Physical Gold Bullion",
        category="alternatives",
        region_cn="全球",
        currency="USD",
        expected_return=0.064,
        volatility=0.142,
        dividend_yield=0.0,
        ter=0.0025,
        min_weight=0.0,
        max_weight=0.20,
        market_cap_weight=0.06,
        esg_score=79,
        unit_price_cny=1790.0,
        bid_ask_spread_bps=1.8,
        impact_coeff_bps=0.40,
        tlh_substitute=TlhSubstitute("IAU", "iShares 实物黄金信托 ETF", "iShares Gold Trust", 0.998, "BlackRock iShares"),
        tlh_alternatives=("IAU", "GLDM", "159934"),
        role_description_cn="对抗主权信用扩张、地缘黑天鹅与高通胀滞胀的跨世纪终极价值存储资产。",
    ),
    AssetSpec(
        id="REITS",
        index=8,
        ticker="VNQ",
        secondary_ticker=None,
        name_cn="全球不动产信托 REITs ETF",
        name_en="Vanguard Real Estate ETF",
        short_name_cn="全球REITs",
        asset_class_cn="实物另类",
        asset_class_en="Global Real Estate",
        category="alternatives",
        region_cn="美国/全球",
        currency="USD",
        expected_return=0.075,
        volatility=0.174,
        dividend_yield=0.0410,
        ter=0.0012,
        min_weight=0.0,
        max_weight=0.18,
        market_cap_weight=0.04,
        esg_score=82,
        unit_price_cny=642.0,
        bid_ask_spread_bps=2.5,
        impact_coeff_bps=0.65,
        tlh_substitute=TlhSubstitute("SCHH", "Schwab 美国 REITs ETF", "Schwab U.S. REIT ETF", 0.974, "Charles Schwab"),
        tlh_alternatives=("SCHH", "IYR"),
        role_description_cn="数据中心、物流仓储与核心商业地产租金现金流，提供 4.10% 抗通胀高分红。",
    ),
    AssetSpec(
        id="CASH",
        index=9,
        ticker="SGOV",
        secondary_ticker="511990",
        name_cn="短债与货币增强 ETF",
        name_en="iShares 0-3 Month Treasury Bond ETF",
        short_name_cn="货币现金",
        asset_class_cn="现金管理",
        asset_class_en="T-Bill Liquidity",
        category="cash",
        region_cn="全球/现金",
        currency="USD",
        expected_return=0.028,
        volatility=0.008,
        dividend_yield=0.0280,
        ter=0.0009,
        min_weight=0.02,
        max_weight=0.40,
        market_cap_weight=0.04,
        esg_score=91,
        unit_price_cny=726.0,
        bid_ask_spread_bps=0.8,
        impact_coeff_bps=0.15,
        tlh_substitute=TlhSubstitute("BIL", "SPDR 1-3个月短债 ETF", "SPDR Bloomberg 1-3 Month T-Bill ETF", 0.995, "State Street SPDR"),
        tlh_alternatives=("BIL", "SHV", "511880"),
        role_description_cn="组合流动性安全垫与危机低位抄底弹药库，保证极端市场下零被迫割肉。",
    ),
)

ASSET_MAP: Dict[str, AssetSpec] = {a.id: a for a in ASSETS}
TICKER_TO_ASSET_ID: Dict[str, str] = {a.ticker: a.id for a in ASSETS}

EXPECTED_RETURNS: np.ndarray = np.array([a.expected_return for a in ASSETS], dtype=np.float64)
VOLATILITIES: np.ndarray = np.array([a.volatility for a in ASSETS], dtype=np.float64)
DIVIDEND_YIELDS: np.ndarray = np.array([a.dividend_yield for a in ASSETS], dtype=np.float64)
TER_VECTOR: np.ndarray = np.array([a.ter for a in ASSETS], dtype=np.float64)
ESG_VECTOR: np.ndarray = np.array([a.esg_score for a in ASSETS], dtype=np.float64)
MIN_WEIGHTS: np.ndarray = np.array([a.min_weight for a in ASSETS], dtype=np.float64)
MAX_WEIGHTS: np.ndarray = np.array([a.max_weight for a in ASSETS], dtype=np.float64)
MARKET_WEIGHTS: np.ndarray = np.array([a.market_cap_weight for a in ASSETS], dtype=np.float64)
SPREAD_BPS_VECTOR: np.ndarray = np.array([a.bid_ask_spread_bps for a in ASSETS], dtype=np.float64)
IMPACT_COEFF_VECTOR: np.ndarray = np.array([a.impact_coeff_bps for a in ASSETS], dtype=np.float64)

# Exact 10x10 Cholesky-verified Correlation Matrix matching src/data/assets.ts
CORRELATION_MATRIX: np.ndarray = np.array(
    [
        [1.00, 0.88, 0.36, 0.42, 0.78, -0.18, -0.05, 0.08, 0.68, 0.02],
        [0.88, 1.00, 0.32, 0.48, 0.68, -0.14, -0.04, 0.05, 0.56, 0.01],
        [0.36, 0.32, 1.00, 0.72, 0.40, -0.06, -0.22, 0.12, 0.28, 0.03],
        [0.42, 0.48, 0.72, 1.00, 0.44, -0.08, -0.16, 0.10, 0.30, 0.02],
        [0.78, 0.68, 0.40, 0.44, 1.00, -0.15, -0.06, 0.16, 0.62, 0.02],
        [-0.18, -0.14, -0.06, -0.08, -0.15, 1.00, 0.28, 0.24, 0.12, 0.10],
        [-0.05, -0.04, -0.22, -0.16, -0.06, 0.28, 1.00, 0.14, 0.04, 0.18],
        [0.08, 0.05, 0.12, 0.10, 0.16, 0.24, 0.14, 1.00, 0.18, 0.05],
        [0.68, 0.56, 0.28, 0.30, 0.62, 0.12, 0.04, 0.18, 1.00, 0.03],
        [0.02, 0.01, 0.03, 0.02, 0.02, 0.10, 0.18, 0.05, 0.03, 1.00],
    ],
    dtype=np.float64,
)

COVARIANCE_MATRIX: np.ndarray = np.outer(VOLATILITIES, VOLATILITIES) * CORRELATION_MATRIX
COVARIANCE_CHOLESKY: np.ndarray = np.linalg.cholesky(COVARIANCE_MATRIX)

EQUITY_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 4)
BOND_INDICES: Tuple[int, ...] = (5, 6)
ALT_INDICES: Tuple[int, ...] = (7, 8)
CASH_INDICES: Tuple[int, ...] = (9,)


def weights_dict_to_vector(weights: Dict[str, float]) -> np.ndarray:
    """Converts an AssetId->weight mapping (or ticker->weight mapping) into canonical 10-vec."""
    vec = np.zeros(len(ASSET_IDS), dtype=np.float64)
    for k, v in weights.items():
        if k in ASSET_INDEX:
            vec[ASSET_INDEX[k]] = float(v)
        elif k in TICKER_TO_ASSET_ID:
            vec[ASSET_INDEX[TICKER_TO_ASSET_ID[k]]] = float(v)
    total = float(np.sum(vec))
    if total > 1e-12 and abs(total - 1.0) > 1e-6:
        vec = vec / total
    return vec


def vector_to_weights_dict(vec: Sequence[float] | np.ndarray, decimals: int = 6) -> Dict[str, float]:
    arr = np.asarray(vec, dtype=np.float64)
    arr = np.maximum(0.0, arr)
    s = float(np.sum(arr))
    if s > 1e-12:
        arr = arr / s
    return {ASSET_IDS[i]: round(float(arr[i]), decimals) for i in range(len(ASSET_IDS))}


# 6 Historical Crisis & Forward-Looking Macro Stress Scenarios (exact mirror of src/data/assets.ts)
STRESS_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "GFC_2008",
        "nameCn": "2008 全球金融危机",
        "nameEn": "2008 Global Financial Crisis",
        "periodLabel": "2007.10 – 2009.03",
        "category": "historical",
        "descriptionCn": "次贷危机引发全球系统性流动性枯竭与信贷紧缩，风险资产同步暴跌，主权国债与实物黄金凸显终极避险属性。",
        "shocks": {
            "US_EQ": -0.508,
            "US_TECH": -0.465,
            "CN_A": -0.582,
            "HK_TECH": -0.550,
            "DEV_INTL": -0.546,
            "US_BOND": 0.224,
            "CN_BOND": 0.102,
            "GOLD": 0.058,
            "REITS": -0.620,
            "CASH": 0.032,
        },
        "benchmark6040Shock": -0.265,
        "csi300Shock": -0.582,
        "recoveryMonths": 34,
        "recoveryLabelCn": "约 34 个月",
    },
    {
        "id": "CN_2015",
        "nameCn": "2015 A股去杠杆股灾",
        "nameEn": "2015 China De-Leveraging Crash",
        "periodLabel": "2015.06 – 2016.01",
        "category": "historical",
        "descriptionCn": "境内配资去杠杆叠加熔断机制冲击，A股与港股深度回撤；全球分散配置的美股、美债与境内国债显著缓冲组合净值。",
        "shocks": {
            "US_EQ": -0.054,
            "US_TECH": -0.038,
            "CN_A": -0.432,
            "HK_TECH": -0.326,
            "DEV_INTL": -0.125,
            "US_BOND": 0.046,
            "CN_BOND": 0.072,
            "GOLD": 0.035,
            "REITS": -0.042,
            "CASH": 0.021,
        },
        "benchmark6040Shock": -0.032,
        "csi300Shock": -0.432,
        "recoveryMonths": 22,
        "recoveryLabelCn": "约 22 个月",
    },
    {
        "id": "COVID_2020",
        "nameCn": "2020 新冠流动性冲击",
        "nameEn": "2020 COVID-19 Liquidity Shock",
        "periodLabel": "2020.02 – 2020.03",
        "category": "historical",
        "descriptionCn": "全球封锁触发 33 天极速熊市与美元现金抢兑，美债暴涨提供强劲保护，随后超宽松货币政策推动 5 个月快速修复。",
        "shocks": {
            "US_EQ": -0.338,
            "US_TECH": -0.280,
            "CN_A": -0.154,
            "HK_TECH": -0.185,
            "DEV_INTL": -0.326,
            "US_BOND": 0.128,
            "CN_BOND": 0.041,
            "GOLD": 0.046,
            "REITS": -0.385,
            "CASH": 0.004,
        },
        "benchmark6040Shock": -0.168,
        "csi300Shock": -0.154,
        "recoveryMonths": 5,
        "recoveryLabelCn": "约 5 个月",
    },
    {
        "id": "HIKE_2022",
        "nameCn": "2022 激进加息股债双杀",
        "nameEn": "2022 Aggressive Rate-Hike Shock",
        "periodLabel": "2022.01 – 2022.10",
        "category": "historical",
        "descriptionCn": "美联储四十年来最激进加息导致传统美股+美债 60/40 罕见双杀；中国国债、黄金与短债现金成为罕见正收益避风港。",
        "shocks": {
            "US_EQ": -0.238,
            "US_TECH": -0.335,
            "CN_A": -0.264,
            "HK_TECH": -0.412,
            "DEV_INTL": -0.251,
            "US_BOND": -0.286,
            "CN_BOND": 0.038,
            "GOLD": -0.024,
            "REITS": -0.294,
            "CASH": 0.024,
        },
        "benchmark6040Shock": -0.226,
        "csi300Shock": -0.264,
        "recoveryMonths": 19,
        "recoveryLabelCn": "约 19 个月",
    },
    {
        "id": "STAGFLATION",
        "nameCn": "前瞻：高通胀滞胀周期",
        "nameEn": "Forward: Persistent Stagflation Regime",
        "periodLabel": "宏观压力假设 (CPI > 5%)",
        "category": "macro-forward",
        "descriptionCn": "供给冲击叠加通胀黏性超过 5%、实际增长停滞，长久期科技股与名义国债承压，实物黄金（+24.5%）与抗通胀 REITs 领跑。",
        "shocks": {
            "US_EQ": -0.180,
            "US_TECH": -0.260,
            "CN_A": -0.140,
            "HK_TECH": -0.200,
            "DEV_INTL": -0.160,
            "US_BOND": -0.145,
            "CN_BOND": 0.022,
            "GOLD": 0.245,
            "REITS": 0.065,
            "CASH": 0.045,
        },
        "benchmark6040Shock": -0.158,
        "csi300Shock": -0.140,
        "recoveryMonths": 24,
        "recoveryLabelCn": "约 24 个月",
    },
    {
        "id": "AI_BOOM",
        "nameCn": "前瞻：AI 生产力大爆发",
        "nameEn": "Forward: AI Productivity Boom",
        "periodLabel": "顺周期扩张情景",
        "category": "macro-forward",
        "descriptionCn": "人工智能推动全要素生产率跃升与温和反通胀，中美科技股与核心大盘股全面扩张，检验组合上行捕获能力。",
        "shocks": {
            "US_EQ": 0.245,
            "US_TECH": 0.390,
            "CN_A": 0.165,
            "HK_TECH": 0.310,
            "DEV_INTL": 0.180,
            "US_BOND": 0.042,
            "CN_BOND": 0.028,
            "GOLD": 0.055,
            "REITS": 0.110,
            "CASH": 0.030,
        },
        "benchmark6040Shock": 0.168,
        "csi300Shock": 0.165,
        "recoveryMonths": 0,
        "recoveryLabelCn": "顺周期扩张",
    },
]

STRESS_SCENARIO_MAP: Dict[str, Dict[str, Any]] = {s["id"]: s for s in STRESS_SCENARIOS}

DEFAULT_BL_VIEWS: List[Dict[str, Any]] = [
    {
        "id": "view-us-tech-ai",
        "nameCn": "AI 生产力跃升（纳指跑赢标普）",
        "nameEn": "AI Productivity Surge (QQQ vs VOO)",
        "enabled": True,
        "type": "relative",
        "longAssets": [{"assetId": "US_TECH", "weight": 1.0}],
        "shortAssets": [{"assetId": "US_EQ", "weight": 1.0}],
        "expectedDelta": 0.025,
        "confidence": 0.65,
    },
    {
        "id": "view-cn-equity-reval",
        "nameCn": "中国权益估值修复（A股+港科）",
        "nameEn": "China Equity Re-rating (CN_A & HK_TECH)",
        "enabled": True,
        "type": "absolute",
        "longAssets": [
            {"assetId": "CN_A", "weight": 0.5},
            {"assetId": "HK_TECH", "weight": 0.5},
        ],
        "shortAssets": [],
        "expectedDelta": 0.030,
        "confidence": 0.55,
    },
    {
        "id": "view-gold-hedge",
        "nameCn": "全球央行购金与去美元化（黄金）",
        "nameEn": "Central Bank Gold Accumulation",
        "enabled": True,
        "type": "absolute",
        "longAssets": [{"assetId": "GOLD", "weight": 1.0}],
        "shortAssets": [],
        "expectedDelta": 0.022,
        "confidence": 0.70,
    },
    {
        "id": "view-us-bond-cuts",
        "nameCn": "降息周期长债久期红利（美债）",
        "nameEn": "Rate-Cut Cycle Treasury Duration",
        "enabled": False,
        "type": "absolute",
        "longAssets": [{"assetId": "US_BOND", "weight": 1.0}],
        "shortAssets": [],
        "expectedDelta": 0.018,
        "confidence": 0.60,
    },
    {
        "id": "view-hk-tech-alpha",
        "nameCn": "港股科技独立超跌反弹（3067）",
        "nameEn": "HK Tech Deep-Value Rebound",
        "enabled": False,
        "type": "absolute",
        "longAssets": [{"assetId": "HK_TECH", "weight": 1.0}],
        "shortAssets": [],
        "expectedDelta": 0.028,
        "confidence": 0.50,
    },
    {
        "id": "view-reits-income",
        "nameCn": "利率回落利好全球 REITs（VNQ）",
        "nameEn": "Global REITs Yield Compression",
        "enabled": False,
        "type": "absolute",
        "longAssets": [{"assetId": "REITS", "weight": 1.0}],
        "shortAssets": [],
        "expectedDelta": 0.015,
        "confidence": 0.50,
    },
]

# 4 Flagship Personas mirrored from src/data/assets.ts
CLIENT_PERSONAS: Dict[str, Dict[str, Any]] = {
    "affluent-growth": {
        "id": "affluent-growth",
        "nameCn": "林知行",
        "age": 34,
        "titleCn": "一线互联网技术总监 · 双薪家庭",
        "segmentCn": "进阶新中产 · 资产增值",
        "defaultCapitalCny": 2480000.0,
        "monthlyContributionCny": 25000.0,
        "preferredEngine": "mvo",
        "riskDnaScore": 64,
        "seededTargetWeights": {
            "US_EQ": 0.22,
            "US_TECH": 0.15,
            "CN_A": 0.12,
            "HK_TECH": 0.07,
            "DEV_INTL": 0.08,
            "US_BOND": 0.131,
            "CN_BOND": 0.079,
            "GOLD": 0.07,
            "REITS": 0.05,
            "CASH": 0.03,
        },
        "seededCurrentWeights": {
            "US_EQ": 0.232,
            "US_TECH": 0.194,
            "CN_A": 0.114,
            "HK_TECH": 0.048,
            "DEV_INTL": 0.077,
            "US_BOND": 0.100,
            "CN_BOND": 0.081,
            "GOLD": 0.081,
            "REITS": 0.044,
            "CASH": 0.029,
        },
    },
    "hnw-private": {
        "id": "hnw-private",
        "nameCn": "陈启明",
        "age": 46,
        "titleCn": "先进制造企业主 · 跨境家族财富",
        "segmentCn": "高净值私人财富 · HNW",
        "defaultCapitalCny": 12800000.0,
        "monthlyContributionCny": 80000.0,
        "preferredEngine": "black-litterman",
        "riskDnaScore": 58,
        "seededTargetWeights": {
            "US_EQ": 0.20,
            "US_TECH": 0.10,
            "CN_A": 0.08,
            "HK_TECH": 0.04,
            "DEV_INTL": 0.10,
            "US_BOND": 0.16,
            "CN_BOND": 0.12,
            "GOLD": 0.10,
            "REITS": 0.06,
            "CASH": 0.04,
        },
        "seededCurrentWeights": {
            "US_EQ": 0.218,
            "US_TECH": 0.129,
            "CN_A": 0.072,
            "HK_TECH": 0.028,
            "DEV_INTL": 0.096,
            "US_BOND": 0.132,
            "CN_BOND": 0.123,
            "GOLD": 0.114,
            "REITS": 0.051,
            "CASH": 0.037,
        },
    },
    "retirement-preservation": {
        "id": "retirement-preservation",
        "nameCn": "周婉清",
        "age": 54,
        "titleCn": "高校金融系教授 · 临近退休规划",
        "segmentCn": "稳健退休养老 · 资本保全",
        "defaultCapitalCny": 4200000.0,
        "monthlyContributionCny": 12000.0,
        "preferredEngine": "risk-parity",
        "riskDnaScore": 39,
        "seededTargetWeights": {
            "US_EQ": 0.11,
            "US_TECH": 0.04,
            "CN_A": 0.07,
            "HK_TECH": 0.02,
            "DEV_INTL": 0.06,
            "US_BOND": 0.20,
            "CN_BOND": 0.26,
            "GOLD": 0.11,
            "REITS": 0.05,
            "CASH": 0.08,
        },
        "seededCurrentWeights": {
            "US_EQ": 0.125,
            "US_TECH": 0.058,
            "CN_A": 0.065,
            "HK_TECH": 0.015,
            "DEV_INTL": 0.059,
            "US_BOND": 0.172,
            "CN_BOND": 0.264,
            "GOLD": 0.121,
            "REITS": 0.043,
            "CASH": 0.078,
        },
    },
    "nextgen-global": {
        "id": "nextgen-global",
        "nameCn": "苏晏",
        "age": 27,
        "titleCn": "量化科技架构师 · 海外归国精英",
        "segmentCn": "新生代全球配置 · 积极进取",
        "defaultCapitalCny": 380000.0,
        "monthlyContributionCny": 14000.0,
        "preferredEngine": "mvo",
        "riskDnaScore": 89,
        "seededTargetWeights": {
            "US_EQ": 0.28,
            "US_TECH": 0.22,
            "CN_A": 0.11,
            "HK_TECH": 0.10,
            "DEV_INTL": 0.09,
            "US_BOND": 0.05,
            "CN_BOND": 0.03,
            "GOLD": 0.05,
            "REITS": 0.04,
            "CASH": 0.03,
        },
        "seededCurrentWeights": {
            "US_EQ": 0.295,
            "US_TECH": 0.264,
            "CN_A": 0.098,
            "HK_TECH": 0.076,
            "DEV_INTL": 0.088,
            "US_BOND": 0.036,
            "CN_BOND": 0.031,
            "GOLD": 0.054,
            "REITS": 0.032,
            "CASH": 0.026,
        },
    },
}


def get_risk_tier_meta(score: float) -> Dict[str, Any]:
    """Maps Risk DNA score in [1, 100] to C1-C5 fiduciary risk tier & volatility ceilings."""
    s = max(1.0, min(100.0, float(score)))
    if s <= 20:
        return {
            "code": "C1",
            "nameCn": "资本保全型",
            "nameEn": "Capital Preservation",
            "targetVolMin": 0.035,
            "targetVolMax": 0.052,
            "maxDrawdownTolerance": -0.06,
            "maxEquityCap": 0.25,
            "maxSingleAssetCap": 0.35,
            "maxStress2008Drawdown": -0.10,
        }
    if s <= 40:
        return {
            "code": "C2",
            "nameCn": "稳健收益型",
            "nameEn": "Conservative Income",
            "targetVolMin": 0.052,
            "targetVolMax": 0.080,
            "maxDrawdownTolerance": -0.10,
            "maxEquityCap": 0.42,
            "maxSingleAssetCap": 0.35,
            "maxStress2008Drawdown": -0.16,
        }
    if s <= 60:
        return {
            "code": "C3",
            "nameCn": "均衡配置型",
            "nameEn": "Balanced Growth",
            "targetVolMin": 0.080,
            "targetVolMax": 0.115,
            "maxDrawdownTolerance": -0.15,
            "maxEquityCap": 0.62,
            "maxSingleAssetCap": 0.35,
            "maxStress2008Drawdown": -0.24,
        }
    if s <= 80:
        return {
            "code": "C4",
            "nameCn": "积极成长型",
            "nameEn": "Dynamic Growth",
            "targetVolMin": 0.115,
            "targetVolMax": 0.150,
            "maxDrawdownTolerance": -0.22,
            "maxEquityCap": 0.78,
            "maxSingleAssetCap": 0.38,
            "maxStress2008Drawdown": -0.33,
        }
    return {
        "code": "C5",
        "nameCn": "全球进取型",
        "nameEn": "Aggressive Alpha",
        "targetVolMin": 0.150,
        "targetVolMax": 0.190,
        "maxDrawdownTolerance": -0.30,
        "maxEquityCap": 0.90,
        "maxSingleAssetCap": 0.40,
        "maxStress2008Drawdown": -0.44,
    }


def build_seeded_tax_lots(
    weights: Dict[str, float],
    total_capital: float,
    persona_id: str = "affluent-growth",
) -> List[Dict[str, Any]]:
    """Generates exact seeded tax lots mirrored from `buildSeededTaxLots` in `src/data/assets.ts`."""
    return_profile = {
        "US_EQ": 0.142,
        "US_TECH": 0.268,
        "CN_A": 0.038,
        "HK_TECH": -0.109248,
        "DEV_INTL": 0.074,
        "US_BOND": -0.073244,
        "CN_BOND": 0.036,
        "GOLD": 0.185,
        "REITS": -0.042,
        "CASH": 0.024,
    }
    acquired_dates = {
        "US_EQ": "2026-04-14",
        "US_TECH": "2026-04-14",
        "CN_A": "2026-04-15",
        "HK_TECH": "2026-05-08",
        "DEV_INTL": "2026-04-14",
        "US_BOND": "2026-04-18",
        "CN_BOND": "2026-04-15",
        "GOLD": "2026-04-16",
        "REITS": "2026-06-03",
        "CASH": "2026-04-14",
    }
    lots: List[Dict[str, Any]] = []
    for asset in ASSETS:
        w = float(weights.get(asset.id, 0.0))
        if w <= 0.0001:
            continue
        current_val = round(total_capital * w)
        r = return_profile[asset.id]
        cost_basis = round(current_val / (1.0 + r))
        pnl = current_val - cost_basis
        pnl_pct = pnl / cost_basis if cost_basis > 0 else 0.0
        shares = round(current_val / asset.unit_price_cny, 2)
        holding_days = 202 if asset.id == "REITS" else 228 if asset.id == "HK_TECH" else 252
        lots.append(
            {
                "id": f"lot-{persona_id}-{asset.id.lower()}",
                "assetId": asset.id,
                "ticker": asset.ticker,
                "acquiredDate": acquired_dates[asset.id],
                "shares": shares,
                "costBasisCny": cost_basis,
                "currentValueCny": current_val,
                "unrealizedPnlCny": pnl,
                "unrealizedPnlPct": round(pnl_pct, 6),
                "holdingDays": holding_days,
                "harvested": False,
            }
        )
    return lots
