"""
Aurelia Wealth · 曜金智投 — Institutional Hybrid Financial Knowledge Base (BM25 + FAISS + BGE-M3 Adapter).

Dual-Engine Hybrid Retrieval Pipeline:
  1. Lexical Branch : `rank_bm25.BM25Okapi` with bilingual CJK bigram/trigram + financial ticker/term tokenizer.
  2. Dense Branch   : Pluggable `BAAI/bge-m3` adapter backed by real `faiss.IndexFlatIP` (cosine inner product
                      on L2-normalized vectors). Automatically detects local BGE-M3 weights without triggering
                      slow multi-GB downloads, and defaults cleanly to a deterministic bilingual multi-gram
                      TF-IDF + TruncatedSVD (LSA) dense semantic encoder inside `faiss.IndexFlatIP`.
  3. Rank Fusion    : Exact Reciprocal Rank Fusion (RRF, k=60) returning traceable `[SRC-KB-xxx]` citations,
                      individual BM25/Vector scores & ranks, excerpts, as_of_date, and SHA-256 digests.
  4. Live Ingestion : Supports dynamic `add_document(...)` with instant dual-index refresh & optional JSONL persistence.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import faiss  # type: ignore

    HAS_FAISS = True
    FAISS_VERSION = getattr(faiss, "__version__", "installed")
except Exception:
    faiss = None  # type: ignore
    HAS_FAISS = False
    FAISS_VERSION = "unavailable"


DEFAULT_CUSTOM_DOCS_PATH: Path = Path(__file__).resolve().parent.parent / "data_store" / "kb_custom_docs.jsonl"
DEFAULT_AS_OF_DATE: str = "2026-12-22"

KB_CATEGORIES: Tuple[str, ...] = (
    "经济学与金融学基础",
    "宏观货币政策与利率周期",
    "基金ETF与债券分析",
    "资管新规与投资者适当性金融法规",
    "行为金融偏差与投顾纪律",
    "Black-Litterman/HRP/CVaR 量化方法",
    "税务亏损收割与30天防洗售合规",
    "上市公司财报关键指标解读",
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_./][a-zA-Z0-9]+)*")


def tokenize_financial_bilingual(text: str) -> List[str]:
    """
    Financial-domain bilingual tokenizer for BM25 lexical matching.

    Preserves ETF tickers (`VOO`, `QQQ`, `510300`, `3067`), quantitative terms (`Black-Litterman`,
    `CVaR`, `HRP`, `GARCH`, `HAR-RV`, `TLH`, `C1-C5`), and extracts CJK unigrams + bigrams + trigrams
    so Chinese institutional phrases match with high recall and precision.
    """
    if not text:
        return []
    tokens: List[str] = []
    lower = text.lower()

    for m in _ALNUM_RE.finditer(lower):
        tok = m.group(0)
        tokens.append(tok)
        # Also split hyphenated/slashed compounds like black-litterman or 10y/2y
        if any(sep in tok for sep in ("-", "/", "_", ".")):
            for part in re.split(r"[-/_.]", tok):
                if part:
                    tokens.append(part)

    for m in _CJK_RE.finditer(text):
        seg = m.group(0)
        n = len(seg)
        if n == 1:
            tokens.append(seg)
        else:
            # Unigrams for rare single characters + bigrams & trigrams for financial terms
            for i in range(n):
                tokens.append(seg[i])
                if i + 2 <= n:
                    tokens.append(seg[i : i + 2])
                if i + 3 <= n:
                    tokens.append(seg[i : i + 3])
    return tokens


def compute_doc_sha256(doc_id: str, title: str, category: str, as_of_date: str, authority: str, content: str) -> str:
    payload = json.dumps(
        {
            "doc_id": doc_id,
            "title": title,
            "category": category,
            "as_of_date": as_of_date,
            "authority": authority,
            "content": content,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class KnowledgeDocument:
    doc_id: str
    title: str
    category: str
    as_of_date: str
    authority: str
    content: str
    tags: Tuple[str, ...] = field(default_factory=tuple)
    sha256: str = ""

    def __post_init__(self) -> None:
        if not self.sha256:
            digest = compute_doc_sha256(
                self.doc_id,
                self.title,
                self.category,
                self.as_of_date,
                self.authority,
                self.content,
            )
            object.__setattr__(self, "sha256", digest)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tags"] = list(self.tags)
        d["citation_tag"] = f"[{self.doc_id}]"
        return d


# 44 Curated Chinese/Bilingual Institutional Financial Documents across all 8 domains
_RAW_CORPUS: List[Dict[str, Any]] = [
    # --- 1. 经济学与金融学基础 (6 docs) ---
    {
        "doc_id": "SRC-KB-001",
        "title": "现代投资组合理论 (MPT) 与有效前沿构造原则",
        "category": "经济学与金融学基础",
        "as_of_date": "2026-12-01",
        "authority": "CFA Institute / Aurelia Quant Research",
        "tags": ["MPT", "马科维茨", "有效前沿", "夏普比率", "方差最小化"],
        "content": (
            "马科维茨现代投资组合理论 (Modern Portfolio Theory, MPT) 指出，组合整体波动率不仅取决于单一资产方差，"
            "更关键地受资产间协方差矩阵决定：sigma_p^2 = w^T Sigma w。通过组合低相关或负相关大类资产（如美股 VOO 与美债 TLT 相关性 r=-0.18、"
            "A股 510300 与中国国债 511010 相关性 r=-0.22），可在给定风险水平下最大化预期收益形成有效前沿 (Efficient Frontier)。"
            "切点组合实现最大夏普比率 (Sharpe Ratio = (E[R_p] - R_f) / sigma_p)，实务中需引入 L2 正则化与权重上下限约束以防止估计误差放大。"
        ),
    },
    {
        "doc_id": "SRC-KB-002",
        "title": "资本资产定价模型 (CAPM)、Beta 与多因子风险溢价",
        "category": "经济学与金融学基础",
        "as_of_date": "2026-12-01",
        "authority": "CFA Institute / Fama-French Research",
        "tags": ["CAPM", "Beta", "Alpha", "多因子", "系统性风险"],
        "content": (
            "CAPM 模型将资产期望收益拆分为无风险利率与系统性市场风险补偿：E[R_i] = R_f + beta_i * (E[R_m] - R_f)。"
            "非系统性特质风险可通过宽基 ETF 分散化消除，因此市场仅对不可分散的系统性风险定价。Fama-French 五因子模型进一步识别了"
            "规模 (SMB)、价值 (HML)、盈利质量 (RMW)、投资保守度 (CMA) 与动量 (MOM) 等长期风险溢价来源，构成了跨市场 ETF 配置与收益预测的理论基石。"
        ),
    },
    {
        "doc_id": "SRC-KB-003",
        "title": "费雪方程、实际收益率与跨周期通胀侵蚀测算",
        "category": "经济学与金融学基础",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Macro Economics Desk",
        "tags": ["费雪方程", "实际利率", "通胀", "复利", "购买力"],
        "content": (
            "费雪方程 (Fisher Equation) 揭示名义利率、实际利率与预期通胀的精确关系：(1 + i) = (1 + r)(1 + pi)，近似表达为 r ≈ i - pi。"
            "长期财富管理必须以剔除通胀后的实际购买力 (Real Terms) 衡量目标达成率。若年化通胀维持在 2.5%，20 年后名义现金购买力将缩水约 39%，"
            "因此养老与教育等长久期财务目标需配置具备盈利增长或实物抗通胀属性的权益、黄金 (GLD) 与 REITs (VNQ) 资产。"
        ),
    },
    {
        "doc_id": "SRC-KB-004",
        "title": "分散化比率 (Diversification Ratio) 与相关性突变风险",
        "category": "经济学与金融学基础",
        "as_of_date": "2026-12-01",
        "authority": "Choueifaty & Coignard / Aurelia Risk Lab",
        "tags": ["分散化比率", "相关性", "危机传染", "风险分散"],
        "content": (
            "分散化比率 DR = (w^T sigma) / sqrt(w^T Sigma w) 衡量组合加权平均个体波动率与组合真实波动率之比，DR 越高代表风险分散效率越强。"
            "全天候风险平价组合 DR 通常高于 1.35。但需警惕金融危机期间跨市场权益相关性向 1 急剧收敛的'相关性崩溃'现象，"
            "因此在风险管理中必须保留主权利率债 (TLT, 511010)、实物黄金 (GLD) 与短债现金 (SGOV) 等真避险底仓。"
        ),
    },
    {
        "doc_id": "SRC-KB-005",
        "title": "时间价值、久期与利率敏感性的跨资产定价机制",
        "category": "经济学与金融学基础",
        "as_of_date": "2026-12-01",
        "authority": "CFA Fixed Income & Equity Valuation",
        "tags": ["折现现金流", "DCF", "久期", "利率敏感性", "科技股"],
        "content": (
            "任何金融资产的内在价值均等于未来自由现金流按风险调整贴现率折现之和 (DCF)。不仅债券具有修正久期 (Modified Duration)，"
            "高成长科技股（如 QQQ、3067）由于大部分现金流分布于远期，同样呈现显著的'隐含权益久期'。"
            "当无风险利率快速飙升（如 2022 年美联储激进加息）时，长久期美债 (TLT) 与长久期科技股会同时遭遇贴现率扩张冲击，引发股债双杀。"
        ),
    },
    {
        "doc_id": "SRC-KB-006",
        "title": "流动性溢价、买卖价差与冲击成本微结构原理",
        "category": "经济学与金融学基础",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Execution Research",
        "tags": ["流动性", "买卖价差", "市场冲击成本", "换手率", "平方根法则"],
        "content": (
            "资产交易摩擦包含显性佣金、买卖价差 (Bid-Ask Spread) 与大额委托触发的平方根市场冲击成本 (Square-Root Impact Law)。"
            "核心宽基 ETF 如 VOO 买卖价差仅约 1.0 bps、SGOV 约 0.8 bps，而高波动离岸科技 ETF 如 3067 价差约 5.5 bps。"
            "高频无纪律换手会以复利形式严重侵蚀净值，因此在组合优化目标函数中必须嵌入换手惩罚项，并设置合理的漂移容忍带。"
        ),
    },
    # --- 2. 宏观货币政策与利率周期 (6 docs) ---
    {
        "doc_id": "SRC-KB-007",
        "title": "美联储泰勒规则、联邦基金利率与全球资产传导链条",
        "category": "宏观货币政策与利率周期",
        "as_of_date": "2026-12-01",
        "authority": "Federal Reserve / Aurelia Macro Strategy",
        "tags": ["美联储", "Fed", "泰勒规则", "联邦基金利率", "CPI", "加息", "降息"],
        "content": (
            "美联储遵循双重使命（充分就业与 2% 长期通胀目标），泰勒规则 (Taylor Rule) 将政策利率与通胀缺口及产出缺口挂钩。"
            "联邦基金利率变动通过短端无风险收益率 (SGOV)、美债期限曲线 (2Y/10Y) 与美元指数迅速向全球风险资产传导："
            "降息周期开启时，若未伴随深度衰退，长久期美债 (TLT) 收获资本利得，全球 REITs (VNQ) 与新兴市场估值同步修复。"
        ),
    },
    {
        "doc_id": "SRC-KB-008",
        "title": "美债 10Y-2Y 收益率曲线倒挂与经济衰退先行指标解读",
        "category": "宏观货币政策与利率周期",
        "as_of_date": "2026-12-01",
        "authority": "New York Fed / Aurelia Macro Strategy",
        "tags": ["收益率曲线", "10Y-2Y", "利差倒挂", "衰退预警", "期限利差"],
        "content": (
            "美国 10 年期与 2 年期国债收益率利差 (US 10Y-2Y Yield Spread) 是过去半世纪准确度最高的宏观衰退先行指标。"
            "当央行持续紧缩导致 2Y 收益率高于 10Y 收益率形成倒挂（利差 < 0），银行净息差收窄、信贷供给趋紧；"
            "历史经验表明，倒挂解除并转为'牛陡'（短端利率因被迫紧急降息而暴跌）阶段往往正是衰退爆发与风险资产剧烈波动的窗口，此时宜提升主权债与黄金权重。"
        ),
    },
    {
        "doc_id": "SRC-KB-009",
        "title": "中国人民银行货币政策工具箱 (LPR/MLF/逆回购) 与中债利率周期",
        "category": "宏观货币政策与利率周期",
        "as_of_date": "2026-12-01",
        "authority": "中国人民银行公开政策框架 / Aurelia China Desk",
        "tags": ["人民银行", "PBOC", "LPR", "MLF", "中国国债", "511010", "PMI"],
        "content": (
            "中国人民银行以 7 天期逆回购操作利率为核心政策利率，配合中期借贷便利 (MLF)、存款准备金率 (RRR) 与贷款市场报价利率 (LPR) 调控宏观流动性。"
            "当官方制造业 PMI 低于 50 荣枯线、内需偏弱时，国内货币环境倾向宽松，驱动中国 10 年期国债收益率下行，中国中长期国债 ETF (511010) "
            "呈现极低波动率（约 3.6%）且与 A 股显著负相关，成为境内人民币资产的压舱石。"
        ),
    },
    {
        "doc_id": "SRC-KB-010",
        "title": "滞胀周期 (Stagflation) 资产表现规律与组合防御方案",
        "category": "宏观货币政策与利率周期",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Macro & Cross-Asset Research",
        "tags": ["滞胀", "Stagflation", "CPI", "黄金", "GLD", "股债双杀", "60/40"],
        "content": (
            "滞胀是指经济增长停滞或放缓与高通胀 (CPI 黏性高于 4%-5%) 并存的极端宏观状态。在滞胀期内，央行难以大幅降息托底，"
            "传统美股+美债 60/40 组合因贴现率上行与盈利承压遭遇双杀（如 2022 年冲击）。"
            "实证显示，实物黄金 (GLD)、抗通胀租金现金流资产 (VNQ)、境内低相关性国债 (511010) 及高息短债现金 (SGOV) 是滞胀环境下最有效的组合防御盾牌。"
        ),
    },
    {
        "doc_id": "SRC-KB-011",
        "title": "美林投资时钟与四状态宏观机制 (EXPANSION/STAGFLATION/CRISIS/RECOVERY)",
        "category": "宏观货币政策与利率周期",
        "as_of_date": "2026-12-01",
        "authority": "Merrill Lynch / Aurelia Regime Engine",
        "tags": ["美林时钟", "宏观状态", "EXPANSION", "CRISIS", "RECOVERY", "HMM"],
        "content": (
            "基于增长与通胀二维象限，曜金智投将全球市场划分为扩张 (EXPANSION)、滞胀 (STAGFLATION)、危机衰退 (CRISIS) 与复苏 (RECOVERY) 四大机制："
            "扩张期权益与科技领先；滞胀期增配黄金与短债；危机期 VIX 飙升突破 30，长久期美债、中债与黄金显著对冲权益回撤；"
            "复苏期政策见底宽松，超跌高弹性权益（如纳指与港股科技）释放最强修复动能。"
        ),
    },
    {
        "doc_id": "SRC-KB-012",
        "title": "恐慌指数 VIX、市场情绪指标与逆向再平衡触发信号",
        "category": "宏观货币政策与利率周期",
        "as_of_date": "2026-12-01",
        "authority": "CBOE / Aurelia Quantitative Strategy",
        "tags": ["VIX", "恐慌指数", "市场情绪", "波动率", "逆向配置"],
        "content": (
            "CBOE VIX 指数反映标普 500 指数未来 30 天隐含年化波动率。VIX < 16 通常代表低波扩张期，VIX 处于 20-30 提示宏观点震荡预警，"
            "VIX > 32 往往标志流动性危机与恐慌抛售峰值。配合市场情绪指数与波动率状态过滤，投顾系统可在风险飙升初期启动降风险防御 (Regime De-Risk)，"
            "并在情绪极端冰点、估值安全边际显现后通过纪律化再平衡分批回补权益。"
        ),
    },
    # --- 3. 基金ETF与债券分析 (6 docs) ---
    {
        "doc_id": "SRC-KB-013",
        "title": "ETF 核心评估维度：综合费率 TER、跟踪误差与实物申赎套利",
        "category": "基金ETF与债券分析",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia ETF Selection Committee",
        "tags": ["ETF", "TER", "费率", "跟踪误差", "折溢价"],
        "content": (
            "机构筛选 ETF 重点考察总费率 (TER)、年化跟踪误差 (Tracking Error)、日均成交额与做市商深度。"
            "被动指数 ETF 的低费率优势具备长期确定性：曜金 10 只核心 ETF 组合加权 TER 普遍在 0.10%-0.15%，"
            "相较传统 1.50% 管理费主动基金每年可为投资者节省约 135 bps 的无风险费率损耗，10 年复利差距超 14%。"
        ),
    },
    {
        "doc_id": "SRC-KB-014",
        "title": "中美欧日核心权益 ETF (VOO/QQQ/510300/3067/IEFA) 跨市场配置定位",
        "category": "基金ETF与债券分析",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Global Equity Allocation",
        "tags": ["VOO", "QQQ", "510300", "3067", "IEFA", "权益ETF"],
        "content": (
            "VOO（标普500，TER 0.03%）承担全球核心盈利压舱石；QQQ（纳斯达克100，TER 0.20%）捕捉 AI 算力与科技成长弹性；"
            "510300（沪深300，TER 0.15%）提供人民币低相关权益敞口与约 2.65% 股息率；3067（恒生科技，波动率 27.5%）适合卫星波段与税务亏损收割；"
            "IEFA（欧日发达市场，股息率 3.15%）强化跨币种与价值风格分散。"
        ),
    },
    {
        "doc_id": "SRC-KB-015",
        "title": "长久期美债 ETF (TLT) 与中国国债 ETF (511010) 的久期对冲互补",
        "category": "基金ETF与债券分析",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Fixed Income Desk",
        "tags": ["TLT", "511010", "国债", "久期", "凸性", "票息"],
        "content": (
            "TLT 聚焦 20 年以上美国国债，修正久期约 16-17 年，具备极高正凸性 (Positive Convexity)，"
            "在通缩型经济衰退中利率每下行 100 bps 可提供约 +17% 资本利得保护，同时锁定较高美元票息，但利率上行期波动率高达 11.5%。"
            "511010 跟踪中国 5 年期国债，波动率仅 3.6% 且与美债周期异步，二者搭配可大幅降低单一主权货币政策误判风险。"
        ),
    },
    {
        "doc_id": "SRC-KB-016",
        "title": "实物黄金 ETF (GLD/518880) 的实际利率定价与央行购金逻辑",
        "category": "基金ETF与债券分析",
        "as_of_date": "2026-12-01",
        "authority": "World Gold Council / Aurelia Alternatives",
        "tags": ["黄金", "GLD", "518880", "实际利率", "央行购金", "避险"],
        "content": (
            "黄金虽不产生票息，但无主权信用违约风险。其长期定价受美国 TIPS 实际利率负相关驱动，近年更叠加全球央行去美元化战略增持与地缘风险溢价。"
            "在组合中配置 5%-12% 实物黄金 ETF (GLD / IAU) 能有效缓冲滞胀、信用扩张与尾部黑天鹅事件，提升组合长期卡玛比率 (Calmar Ratio)。"
        ),
    },
    {
        "doc_id": "SRC-KB-017",
        "title": "全球不动产信托 REITs (VNQ) 的 FFO/AFFO 现金流与抗通胀特性",
        "category": "基金ETF与债券分析",
        "as_of_date": "2026-12-01",
        "authority": "NAREIT / Aurelia Real Assets",
        "tags": ["REITs", "VNQ", "FFO", "分红", "抗通胀", "数据中心"],
        "content": (
            "REITs 依法需将至少 90% 应税净收益分配给投资者，估值核心指标为营运资金 (FFO) 与调整后营运资金 (AFFO) 而非传统净利润（因折旧偏高）。"
            "VNQ 广泛覆盖数据中心、物流仓储、医疗与商业物业，约 4.10% 的现金分红率与挂钩 CPI 的租约递增条款赋予其温和抗通胀与高股息双重属性。"
        ),
    },
    {
        "doc_id": "SRC-KB-018",
        "title": "短债与货币增强 ETF (SGOV/511990) 的流动性安全垫作用",
        "category": "基金ETF与债券分析",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Liquidity Management",
        "tags": ["SGOV", "短债", "货币基金", "流动性", "现金管理"],
        "content": (
            "SGOV 持有 0-3 个月美国国库券，久期接近零、年化波动率不足 1%，几乎无利率与信用风险，且享有高流动性与贴近政策利率的短端收益。"
            "在家庭资产配置中保留至少 2%-10% 现金与短债底仓，既满足 6-12 个月应急支出刚性需求，也为危机暴跌时执行再平衡抄底提供宝贵弹药，杜绝被迫低位割肉。"
        ),
    },
    # --- 4. 资管新规与投资者适当性金融法规 (5 docs) ---
    {
        "doc_id": "SRC-KB-019",
        "title": "《资管新规》核心红线：净值化管理与打破刚性兑付",
        "category": "资管新规与投资者适当性金融法规",
        "as_of_date": "2026-12-01",
        "authority": "中国人民银行/国家金融监管总局/中国证监会联合规章",
        "tags": ["资管新规", "打破刚兑", "净值化", "合规红线", "禁止保本"],
        "content": (
            "根据《关于规范金融机构资产管理业务的指导意见》（资管新规），所有资产管理与投资顾问服务必须全面实施净值化管理，严禁资金池运作、期限错配与多层嵌套，"
            "彻底打破刚性兑付。智能投顾系统及任何 AI 对话模块严禁向客户承诺'保本'、'保收益'、'稳赚不赔'或暗示固定无风险回报，必须如实揭示历史回撤与尾部风险。"
        ),
    },
    {
        "doc_id": "SRC-KB-020",
        "title": "《证券期货投资者适当性管理办法》C1-C5 风险等级严格匹配规范",
        "category": "资管新规与投资者适当性金融法规",
        "as_of_date": "2026-12-01",
        "authority": "中国证监会令第130号/修订适当性管理办法",
        "tags": ["适当性管理", "C1-C5", "风险测评", "权益上限", "硬性约束"],
        "content": (
            "机构必须遵循'将适当的产品与组合提供给适当的投资者'核心原则，依据投资者财务状况、投资经验、风险承受能力与风险偏好评定 C1（资本保全）至 C5（积极进取）等级。"
            "禁止向低风险等级客户主动推介超出其承受上限的高波动方案：C1 权益上限 <=25%、C2 <=42%、C3 <=62%、C4 <=78%、C5 <=90%，"
            "且风险能力与风险意愿取孰低原则 (Min-Cap Fiduciary Ceiling) 强制执行。"
        ),
    },
    {
        "doc_id": "SRC-KB-021",
        "title": "基金投资顾问业务试点合规边界与受托人义务 (Fiduciary Duty)",
        "category": "资管新规与投资者适当性金融法规",
        "as_of_date": "2026-12-01",
        "authority": "中国证监会基金投顾业务规范",
        "tags": ["基金投顾", "受托人义务", "Fiduciary", "利益冲突", "买方投顾"],
        "content": (
            "买方投顾坚守受托人忠实勤勉义务 (Fiduciary Duty)：一切资产配置、调仓与产品筛选必须完全以客户长期净值与目标达成率最大化为唯一导向，"
            "严禁以赚取申赎尾随佣金为目的诱导高频交易或推荐高费率劣质产品。单只标的集中度需受严密分散约束，任何调仓建议必须附带清晰的费用、风险与依据披露。"
        ),
    },
    {
        "doc_id": "SRC-KB-022",
        "title": "智能投顾算法透明度、数据溯源与 AI 幻觉零容忍合规要求",
        "category": "资管新规与投资者适当性金融法规",
        "as_of_date": "2026-12-01",
        "authority": "金融科技监管沙盒 / Aurelia Compliance Governance",
        "tags": ["算法透明", "数据溯源", "零幻觉", "可审计", "RAG"],
        "content": (
            "面向金融决策的生成式 AI 必须采用 Tool-First 工具优先架构：所有收益率、波动率、CVaR、仓位权重、税费金额均须由确定性量化引擎或数据仓库计算产出，"
            "大语言模型仅负责基于已核验数据生成解释说明，并强制标注数据来源编号 [SRC-xxxx]。严禁 AI 编造行情数字、财报指标或监管条文，所有决策过程与风控否决均需留痕可审计。"
        ),
    },
    {
        "doc_id": "SRC-KB-023",
        "title": "投资者风险揭示留痕、冷静期与极端回撤沟通机制",
        "category": "资管新规与投资者适当性金融法规",
        "as_of_date": "2026-12-01",
        "authority": "金融消费者权益保护实施办法",
        "tags": ["风险揭示", "投资者保护", "留痕", "回撤沟通", "合规"],
        "content": (
            "在客户签署或修改核心配置策略前，必须清晰展示组合在 2008 金融危机、2020 流动性冲击与 2022 股债双杀等历史压力测试下的预估最大回撤与修复周期，"
            "并以醒目方式提示'过往业绩与模拟回测不代表未来收益保证'。极端市场触发组合回撤预警时，投顾应主动提供结构化归因与再平衡评估，而非放任非理性情绪蔓延。"
        ),
    },
    # --- 5. 行为金融偏差与投顾纪律 (5 docs) ---
    {
        "doc_id": "SRC-KB-024",
        "title": "前景理论 (Prospect Theory) 与损失厌恶导致的恐慌割肉代价",
        "category": "行为金融偏差与投顾纪律",
        "as_of_date": "2026-12-01",
        "authority": "Kahneman & Tversky / Aurelia Behavioral Lab",
        "tags": ["前景理论", "损失厌恶", "恐慌割肉", "行为偏差", "Behavioral Alpha"],
        "content": (
            "卡尼曼与特沃斯基的前景理论证明，人类面对同等金额亏损时的心理痛苦约是盈利喜悦的 2.0-2.5 倍（损失厌恶系数 lambda ≈ 2.25）。"
            "在危机回撤超过 -15% 时，未经约束的个人投资者极易在底部恐慌清仓、待市场大幅反弹后再高价追回，造成年化 150-350 bps 的行为收益缺口 (Behavior Gap)。"
            "量化投顾通过事前压力测试预期管理与纪律化风控缓冲，可显著降低恐慌抛售概率。"
        ),
    },
    {
        "doc_id": "SRC-KB-025",
        "title": "羊群效应、近因偏差与 FOMO 追高行为风控干预",
        "category": "行为金融偏差与投顾纪律",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Behavioral Finance Research",
        "tags": ["羊群效应", "FOMO", "近因偏差", "追高", "仓位上限"],
        "content": (
            "近因偏差 (Recency Bias) 使投资者过度外推过去 6-12 个月的领涨资产表现，进而产生错失恐惧 (FOMO) 并盲目超配单一热门赛道（如单一科技 ETF 占比飙升至 40% 以上）。"
            "曜金行为画像引擎结合历史问卷与回撤反应预测 FOMO 追高倾向，通过单资产硬上限约束与漂移阈值自动触发高抛低吸，锁定超额收益并防止均值回归反噬。"
        ),
    },
    {
        "doc_id": "SRC-KB-026",
        "title": "处置效应 (Disposition Effect)：过早卖赢与死扛亏仓的纠偏",
        "category": "行为金融偏差与投顾纪律",
        "as_of_date": "2026-12-01",
        "authority": "Shefrin & Statman / Aurelia Advisory",
        "tags": ["处置效应", "卖赢持亏", "税务亏损收割", "纪律"],
        "content": (
            "处置效应指投资者倾向于过早卖出浮盈资产以'落袋为安'，却长期死扛基本面已恶化或高税负潜力的亏损头寸以回避确认亏损的心理痛感。"
            "系统化的税务亏损收割 (TLH) 机制反其道而行之：主动实现合规浮亏以抵税并即时切换至高相关替代 ETF 保持市场敞口，既打破处置效应僵局又创造真实税后 Alpha。"
        ),
    },
    {
        "doc_id": "SRC-KB-027",
        "title": "阈值漂移再平衡 (Threshold Rebalancing) 创造的逆向纪律溢价",
        "category": "行为金融偏差与投顾纪律",
        "as_of_date": "2026-12-01",
        "authority": "Vanguard Advisor's Alpha / Aurelia Quant",
        "tags": ["再平衡", "漂移阈值", "高抛低吸", "风险控制", "交易成本"],
        "content": (
            "与机械按月调仓相比，设定 3%-5% 绝对漂移容忍带的阈值再平衡在控制风险偏移与节约交易成本之间达成最优均衡。"
            "当权益牛市导致实际仓位显著高于目标权重时自动逢高减持、补充债券现金；当暴跌导致权益权重缩水时动用现金/债券逢低回补，"
            "在严控波动率不漂移的同时稳定贡献 25-60 bps 的长期再平衡 Alpha。"
        ),
    },
    {
        "doc_id": "SRC-KB-028",
        "title": "心理账户与目标导向财富规划 (Goal-Based Investing)",
        "category": "行为金融偏差与投顾纪律",
        "as_of_date": "2026-12-01",
        "authority": "Richard Thaler / CFA Wealth Planning",
        "tags": ["心理账户", "目标规划", "养老", "教育金", "蒙特卡洛"],
        "content": (
            "目标导向投资 (Goal-Based Investing) 将家庭资产按时间期限与优先级映射为应急流动层、中期教育购房层与长期退休增值层，"
            "使用蒙特卡洛路径模拟评估每个目标在基准情景与肥尾压力情景下的达成概率 (Goal Achievement Probability)，"
            "将抽象的波动率数字转化为直观的生活安全边界，大幅增强客户在逆境中坚持长期定投的信念。"
        ),
    },
    # --- 6. Black-Litterman/HRP/CVaR 量化方法 (6 docs) ---
    {
        "doc_id": "SRC-KB-029",
        "title": "Black-Litterman 贝叶斯均衡先验与主观观点融合数学框架",
        "category": "Black-Litterman/HRP/CVaR 量化方法",
        "as_of_date": "2026-12-01",
        "authority": "Black & Litterman (1992) / He & Litterman (1999)",
        "tags": ["Black-Litterman", "BL", "贝叶斯", "逆向优化", "市场均衡", "观点矩阵"],
        "content": (
            "Black-Litterman 模型先由全球市值权重 w_mkt 通过逆向优化反推出市场隐含均衡超额收益 Pi = delta * Sigma * w_mkt，"
            "再以贝叶斯精度加权公式将投研观点矩阵 (P, Q, Omega) 与先验分布融合：E[R] = [(tau Sigma)^-1 + P^T Omega^-1 P]^-1 [(tau Sigma)^-1 Pi + P^T Omega^-1 Q]。"
            "该框架彻底克服传统均值-方差模型对收益估计极度敏感、易生成极端角点仓位的痛点，观点置信度越低则结果越平滑地收缩回均衡组合。"
        ),
    },
    {
        "doc_id": "SRC-KB-030",
        "title": "层次风险平价 (HRP) 算法：相关性距离、准对角化与递归二分",
        "category": "Black-Litterman/HRP/CVaR 量化方法",
        "as_of_date": "2026-12-01",
        "authority": "Marcos López de Prado (2016) / Aurelia Quant ML",
        "tags": ["HRP", "层次风险平价", "树聚类", "准对角化", "递归二分", "矩阵病态"],
        "content": (
            "Marcos López de Prado 提出的层次风险平价 (Hierarchical Risk Parity, HRP) 通过三步彻底规避协方差矩阵求逆引发的病态不稳定："
            "第一步将相关性转化为度量距离 d_ij = sqrt(0.5 * (1 - rho_ij)) 执行层次聚类；第二步基于树状图叶节点顺序对协方差矩阵进行准对角化，使相似资产相邻；"
            "第三步自顶向下执行递归二分 (Recursive Bisection)，按子簇逆方差比例分配权重。HRP 在高波动与危机机制下具备极佳的样本外稳健性。"
        ),
    },
    {
        "doc_id": "SRC-KB-031",
        "title": "Rockafellar-Uryasev 线性规划 CVaR 尾部风险硬约束优化",
        "category": "Black-Litterman/HRP/CVaR 量化方法",
        "as_of_date": "2026-12-01",
        "authority": "Rockafellar & Uryasev (2000) / CVXPY Convex Lab",
        "tags": ["CVaR", "Expected Shortfall", "Rockafellar-Uryasev", "凸优化", "CVXPY", "尾部风险"],
        "content": (
            "条件风险价值 CVaR_95%（又称预期亏空 Expected Shortfall）度量最坏 5% 极端尾部情景下的平均损失，较 VaR 具备次可加性与一致性风险度量性质。"
            "借助 Rockafellar-Uryasev 辅助变量公式：CVaR_alpha(w) = min_zeta [ zeta + 1/((1-alpha)S) sum_s u_s ]，约束 u_s >= -r_s^T w - zeta 且 u_s >= 0，"
            "可将非光滑尾部风险精确转化为凸规划线性约束，在 CVXPY 中实现 100% 硬约束满足，杜绝肥尾爆仓风险。"
        ),
    },
    {
        "doc_id": "SRC-KB-032",
        "title": "GARCH(1,1) 与 HAR-RV 异质自回归波动率预测及 DCC 动态相关性",
        "category": "Black-Litterman/HRP/CVaR 量化方法",
        "as_of_date": "2026-12-01",
        "authority": "Bollerslev (1986) / Corsi (2009) / Engle (2002)",
        "tags": ["GARCH", "HAR-RV", "DCC-GARCH", "波动率聚集", "动态相关性"],
        "content": (
            "金融资产波动率具有显著聚集性与长记忆特征。GARCH(1,1) 通过 sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2 刻画短期冲击持续性，"
            "Corsi HAR-RV 模型融合日/周/月多尺度已实现波动率进一步提升预测精度。Engle DCC-GARCH(1,1) 通过 Q_t = (1-a-b)Q_bar + a z_{t-1}z_{t-1}^T + b Q_{t-1} "
            "追踪时变相关性矩阵，危机期自动捕捉股债与跨区相关性漂移。"
        ),
    },
    {
        "doc_id": "SRC-KB-033",
        "title": "Ledoit-Wolf 协方差矩阵收缩与严格正定 (SPD) 数值稳定性保障",
        "category": "Black-Litterman/HRP/CVaR 量化方法",
        "as_of_date": "2026-12-01",
        "authority": "Ledoit & Wolf (2004) / Aurelia Quant Engine",
        "tags": ["Ledoit-Wolf", "协方差收缩", "正定矩阵", "Cholesky", "特征值截断"],
        "content": (
            "高维样本协方差矩阵在有限观测期内存在显著估计噪声，最小特征值易趋近零导致优化器严重过拟合。"
            "Ledoit-Wolf 线性收缩将样本协方差向结构化目标（如等方差或等相关矩阵）按最优收缩强度加权，配合特征值下界截断与对称性修复，"
            "确保协方差矩阵严格对称正定 (SPD) 并可通过 Cholesky 分解，为优化器与蒙特卡洛仿真奠定可靠数值基础。"
        ),
    },
    {
        "doc_id": "SRC-KB-034",
        "title": "样本外 Walk-Forward 回测防泄露 (Purged CV + Embargo) 与去偏夏普比率 (DSR)",
        "category": "Black-Litterman/HRP/CVaR 量化方法",
        "as_of_date": "2026-12-01",
        "authority": "Bailey & López de Prado (2014) / Aurelia Backtest Lab",
        "tags": ["Walk-Forward", "Purged CV", "Embargo", "DSR", "过拟合", "前视偏差"],
        "content": (
            "金融时间序列存在强自相关与标签重叠，常规随机 K 折交叉验证会引入严重前视泄露 (Look-Ahead Bias)。"
            "严格量化研究须采用带清洗窗与隔离期 (Purged Time-Series CV with Embargo) 的滚动样本外验证，并计入真实滑点与双边佣金；"
            "业绩评估引入去偏夏普比率 (Deflated Sharpe Ratio, DSR)，综合考虑多重检验次数、偏度与超额峰度，剔除数据窥探产生的虚假回测光环。"
        ),
    },
    # --- 7. 税务亏损收割与30天防洗售合规 (5 docs) ---
    {
        "doc_id": "SRC-KB-035",
        "title": "税务亏损收割 (TLH) 机制原理与长期税后复利 (Tax Alpha) 测算",
        "category": "税务亏损收割与30天防洗售合规",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Tax-Aware Wealth Lab",
        "tags": ["TLH", "税务亏损收割", "Tax Alpha", "节税", "边际税率", "浮亏"],
        "content": (
            "税务亏损收割 (Tax-Loss Harvesting, TLH) 指在应税账户中主动卖出处于未实现亏损状态的证券批次，确认资本损失以抵扣当年资本利得及法定额度内的普通应税收入，"
            "并将节省的税款立即再投资复利滚存。例如在 20% 边际税率下收割 20,000 元浮亏可当期节税 4,000 元。"
            "实证研究表明，结合多资产波动分化与高相关 ETF 无缝切换，TLH 长期可贡献年化 40-110 bps 的税后超额收益 (Tax Alpha)。"
        ),
    },
    {
        "doc_id": "SRC-KB-036",
        "title": "IRS 30 天防洗售规则 (Wash-Sale Rule) 与 61 天合规监测窗口",
        "category": "税务亏损收割与30天防洗售合规",
        "as_of_date": "2026-12-01",
        "authority": "IRS Publication 550 / Section 1091",
        "tags": ["洗售规则", "Wash-Sale", "30天", "61天窗口", "实质相同证券", "合规"],
        "content": (
            "根据美国税法 IRC Section 1091 洗售规则 (Wash-Sale Rule)，若投资者在亏损卖出某证券的前 30 天内或后 30 天内（含卖出当日共 61 天窗口），"
            "在本人任何应税或退休关联账户买入'实质相同' (Substantially Identical) 证券或期权合约，该笔亏损抵税资格将被税务机关禁止，"
            "亏损额将被递延计入新买入标的的成本基础。投顾系统必须内置 30 天洗售冷却锁与自动红利再投资 (DRIP) 避让检查。"
        ),
    },
    {
        "doc_id": "SRC-KB-037",
        "title": "防洗售高相关 ETF 替代配对实战矩阵 (VOO/QQQ/510300/3067/TLT/GLD)",
        "category": "税务亏损收割与30天防洗售合规",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Tax-Loss Harvesting Execution Desk",
        "tags": ["替代ETF", "IVV", "QQQM", "513180", "VGLT", "IAU", "洗售合规"],
        "content": (
            "为在遵守 30 天防洗售前提下避免踏空市场反弹，需在卖出亏损 ETF 当日即时换入不同发行人或跟踪略有差异指数的高相关替代 ETF："
            "如 VOO -> IVV / VTI (r=0.996)、QQQ -> QQQM / VGT (r=0.994)、510300 -> 510330 (r=0.992)、3067 -> 513180 (r=0.968)、"
            "TLT -> VGLT (r=0.978)、GLD -> IAU (r=0.998)、VNQ -> SCHH (r=0.974)、SGOV -> BIL (r=0.995)，确保组合贝塔敞口无缝衔接。"
        ),
    },
    {
        "doc_id": "SRC-KB-038",
        "title": "分批次成本核算法 (Specific Identification / HIFO) 优化税负",
        "category": "税务亏损收割与30天防洗售合规",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Tax Engine",
        "tags": ["税批", "Tax Lots", "HIFO", "短期资本利得", "长期资本利得"],
        "content": (
            "相比默认先进先出 (FIFO)，特定批次指定卖出 (Specific ID) 与最高成本优先 (HIFO) 策略在再平衡减仓与 TLH 收割中极具优势："
            "亏损收割优先卖出短期高成本浮亏批次以最大化冲抵高税率短期资本利得；获利减仓则优先选择持有满 1 年以上适用较低长期资本利得税率的批次，"
            "同时严控交易摩擦成本，仅当预期节税额显著高于买卖价差与佣金总和时方可执行收割。"
        ),
    },
    {
        "doc_id": "SRC-KB-039",
        "title": "资产税务定位 (Asset Location) 与跨境税务协同原则",
        "category": "税务亏损收割与30天防洗售合规",
        "as_of_date": "2026-12-01",
        "authority": "CFA Private Wealth Management",
        "tags": ["资产定位", "Asset Location", "税延账户", "高分红", "高净值"],
        "content": (
            "资产税务定位原则建议将税务效率较低、持续产生普通所得税分红或票息的资产（如高息 REITs VNQ、美债 TLT、主动高频策略）优先置于递延纳税或免税养老账户，"
            "而将低换手、低分红且具备长期资本利得递延及 TLH 收割价值的宽基权益 ETF（VOO、QQQ、IEFA）配置于普通应税账户，实现全家庭资产税后夏普比率最优化。"
        ),
    },
    # --- 8. 上市公司财报关键指标解读 (5 docs) ---
    {
        "doc_id": "SRC-KB-040",
        "title": "财务三大报表核心勾稽关系与资产负债恒等式校验铁律",
        "category": "上市公司财报关键指标解读",
        "as_of_date": "2026-12-01",
        "authority": "IFRS / 中国企业会计准则 / Aurelia Fundamental Audit",
        "tags": ["资产负债表", "利润表", "现金流量表", "会计恒等式", "财报核验"],
        "content": (
            "解读上市公司财报必须首先检验三大报表底层勾稽：核心恒等式为 总资产 = 总负债 + 股东权益 (Assets = Liabilities + Equity)，"
            "允许极小四舍五入尾差（<=1.5%），若偏离过大往往意味着 OCR 识别错误、单位错位或数据错行。"
            "同时资产负债率必须严格等于 总负债 / 总资产，利润表留存收益变动连接资产负债表所有者权益，现金流量表净增额衔接资产负债表货币资金期末余额。"
        ),
    },
    {
        "doc_id": "SRC-KB-041",
        "title": "杜邦分析 (DuPont Analysis) 拆解净资产收益率 ROE 驱动质量",
        "category": "上市公司财报关键指标解读",
        "as_of_date": "2026-12-01",
        "authority": "CFA Financial Reporting & Analysis",
        "tags": ["ROE", "杜邦分析", "净利率", "周转率", "权益乘数", "贵州茅台", "苹果"],
        "content": (
            "净资产收益率 ROE = 净利润 / 股东权益，经杜邦体系可拆解为：ROE = 销售净利率 × 总资产周转率 × 权益乘数。"
            "识别高 ROE 背后的驱动模式至关重要：高端消费龙头（如贵州茅台）以超高毛利率 (>90%) 与低杠杆驱动高质量 ROE；"
            "苹果等轻资产科技巨头则兼备高盈利与持续回购带来的高效资本周转；若企业高 ROE 仅依赖过度举债推高权益乘数，则在加息或周期下行期存在严峻偿债风险。"
        ),
    },
    {
        "doc_id": "SRC-KB-042",
        "title": "经营现金流净额/净利润 (净现比) 与盈利含金量防雷指标",
        "category": "上市公司财报关键指标解读",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Equity Credit Research",
        "tags": ["经营现金流", "OCF", "净现比", "净利润", "盈利质量", "排雷"],
        "content": (
            "净现比 = 经营活动现金流净额 (OCF) / 净利润，是检验账面利润是否转化为真金白银的黄金指标。"
            "优质龙头企业的长期净现比通常大于等于 1.0（如高端消费与强势产业链龙头预收账款充沛，净现比常高于 1.1）。"
            "若企业连续多年净利润高增长但经营现金流长期显著低于净利润甚至为负，同时伴随应收账款与存货增速远超营收，需高度警惕虚增收入或渠道压货风险。"
        ),
    },
    {
        "doc_id": "SRC-KB-043",
        "title": "自由现金流 (FCF) 与资本开支周期估值框架",
        "category": "上市公司财报关键指标解读",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Corporate Valuation Desk",
        "tags": ["自由现金流", "FCF", "资本开支", "CapEx", "宁德时代", "苹果"],
        "content": (
            "自由现金流 FCF = 经营活动现金流净额 (OCF) - 资本性支出 (CapEx)，代表企业在维持并扩张现有竞争壁垒后，真正可自由分配给股东（分红、回购）与债权人的现金。"
            "合理会计约束下 FCF 通常小于等于经营现金流净额。对于新能源制造龙头（如宁德时代）等重资产成长行业，资本开支高峰过后 FCF 爆发往往标志估值与分红能力跃升。"
        ),
    },
    {
        "doc_id": "SRC-KB-044",
        "title": "毛利率护城河、资产负债率安全边际与财务健康综合评级",
        "category": "上市公司财报关键指标解读",
        "as_of_date": "2026-12-01",
        "authority": "Aurelia Fundamental Audit Engine",
        "tags": ["毛利率", "资产负债率", "偿债能力", "护城河", "财报解析"],
        "content": (
            "毛利率 = (营业收入 - 营业成本) / 营业收入，反映产品定价权与技术品牌护城河，合理区间恒处于 0%-100% 且通常高于营业净利率。"
            "资产负债率 = 总负债 / 总资产：非金融实体企业资产负债率低于 50% 通常具备较充裕的偿债安全垫，低于 30% 为极稳健资产负债表；"
            "若非金融企业负债率超过 75% 且经营现金流薄弱，则需在组合风控审计中调降其信用与估值权重。"
        ),
    },
]

CURATED_FINANCIAL_CORPUS: Tuple[KnowledgeDocument, ...] = tuple(
    KnowledgeDocument(
        doc_id=item["doc_id"],
        title=item["title"],
        category=item["category"],
        as_of_date=item["as_of_date"],
        authority=item["authority"],
        content=item["content"],
        tags=tuple(item.get("tags", ())),
    )
    for item in _RAW_CORPUS
)


class BGEM3PluggableEmbedder:
    """
    Pluggable Dense Financial Embedding Adapter (`BAAI/bge-m3` interface).

    1. If a local BGE-M3 weights directory is provided via `bge_model_path` or `AURELIA_BGE_M3_PATH`
       and `sentence_transformers` or `FlagEmbedding` is available, encodes with local `BAAI/bge-m3`
       (never triggering multi-GB online downloads).
    2. Otherwise, uses a deterministic bilingual multi-gram TF-IDF + TruncatedSVD (LSA) dense
       semantic encoder producing L2-normalized float32 embeddings compatible with `faiss.IndexFlatIP`.
    """

    def __init__(self, bge_model_path: Optional[str] = None, dense_dim: int = 96) -> None:
        self.requested_bge_path: Optional[str] = bge_model_path or os.environ.get("AURELIA_BGE_M3_PATH")
        self.target_dim: int = max(16, int(dense_dim))
        self.mode: str = "local-bilingual-lsa"
        self.model_name: str = f"local-bilingual-lsa-{self.target_dim}d (BAAI/bge-m3 pluggable adapter)"
        self._bge_model: Any = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self.embedding_dim: int = self.target_dim
        self._try_load_local_bge()

    def _try_load_local_bge(self) -> None:
        self.bgem3_loaded: bool = False
        self.dense_encoder: str = "tfidf_char_wb_svd_lsa"
        self.fallback_reason: Optional[str] = (
            "BAAI/bge-m3 local weights not configured or not found on disk; using deterministic TF-IDF+SVD LSA fallback."
        )
        if not self.requested_bge_path:
            return
        path = Path(self.requested_bge_path)
        if not path.exists():
            self.fallback_reason = f"Requested BGE-M3 path does not exist: {path}; using TF-IDF+SVD LSA fallback."
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._bge_model = SentenceTransformer(str(path), local_files_only=True)
            self.mode = "bge-m3-local"
            self.bgem3_loaded = True
            self.dense_encoder = "BAAI/bge-m3"
            self.fallback_reason = None
            self.model_name = "BAAI/bge-m3 (local)"
        except Exception as exc:
            self._bge_model = None
            self.bgem3_loaded = False
            self.fallback_reason = f"Failed to load local BGE-M3 weights ({type(exc).__name__}); using TF-IDF+SVD LSA fallback."

    @staticmethod
    def _l2_normalize(mat: np.ndarray) -> np.ndarray:
        arr = np.asarray(mat, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return np.ascontiguousarray(arr / norms, dtype=np.float32)

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        if self._bge_model is not None:
            vecs = self._bge_model.encode(list(texts), normalize_embeddings=True)
            arr = self._l2_normalize(np.asarray(vecs, dtype=np.float32))
            self.embedding_dim = int(arr.shape[1])
            return arr

        # Deterministic bilingual dense semantic projection: character n-grams capture CJK semantics & English roots
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            sublinear_tf=True,
            lowercase=True,
            max_features=12000,
        )
        tfidf_mat = self._vectorizer.fit_transform(list(texts))
        n_samples, n_features = tfidf_mat.shape
        max_rank = max(2, min(self.target_dim, n_samples - 1, n_features - 1))
        self._svd = TruncatedSVD(n_components=max_rank, random_state=42)
        dense = self._svd.fit_transform(tfidf_mat)
        normed = self._l2_normalize(dense)
        self.embedding_dim = int(normed.shape[1])
        self.model_name = f"local-bilingual-lsa-{self.embedding_dim}d (BAAI/bge-m3 NOT loaded)"
        return normed

    def encode_query(self, query: str) -> np.ndarray:
        if self._bge_model is not None:
            vec = self._bge_model.encode([query], normalize_embeddings=True)
            return self._l2_normalize(np.asarray(vec, dtype=np.float32))
        if self._vectorizer is None or self._svd is None:
            raise RuntimeError("Embedder has not been fit yet.")
        q_tfidf = self._vectorizer.transform([query])
        q_dense = self._svd.transform(q_tfidf)
        return self._l2_normalize(q_dense)


class HybridFinancialKB:
    """
    Hybrid Financial Knowledge Base combining:
      - BM25 (`rank_bm25.BM25Okapi`) lexical retrieval
      - Pluggable BGE-M3 + `faiss.IndexFlatIP` dense cosine vector retrieval
      - Reciprocal Rank Fusion (RRF, k=60) with traceable `[SRC-KB-xxx]` citations
      - Live document ingestion (`add_document`) with instant index rebuild
    """

    def __init__(
        self,
        custom_store_path: Optional[Path | str] = DEFAULT_CUSTOM_DOCS_PATH,
        persist_custom: bool = True,
        bge_model_path: Optional[str] = None,
        rrf_k: int = 60,
    ) -> None:
        self.custom_store_path: Optional[Path] = Path(custom_store_path) if custom_store_path is not None else None
        self.persist_custom: bool = persist_custom and self.custom_store_path is not None
        self.rrf_k: int = int(rrf_k)

        self._documents: List[KnowledgeDocument] = list(CURATED_FINANCIAL_CORPUS)
        self._doc_map: Dict[str, KnowledgeDocument] = {d.doc_id: d for d in self._documents}
        self._load_persisted_custom_docs()

        self.embedder = BGEM3PluggableEmbedder(bge_model_path=bge_model_path, dense_dim=96)
        self._bm25: Optional[BM25Okapi] = None
        self._faiss_index: Any = None
        self._dense_matrix: Optional[np.ndarray] = None
        self.vector_backend: str = "faiss.IndexFlatIP" if HAS_FAISS else "numpy.FlatIP"
        self._rebuild_indices()

    def _load_persisted_custom_docs(self) -> None:
        if not self.persist_custom or self.custom_store_path is None or not self.custom_store_path.exists():
            return
        try:
            with self.custom_store_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    doc_id = str(obj["doc_id"])
                    if doc_id in self._doc_map:
                        continue
                    doc = KnowledgeDocument(
                        doc_id=doc_id,
                        title=str(obj["title"]),
                        category=str(obj["category"]),
                        as_of_date=str(obj.get("as_of_date", DEFAULT_AS_OF_DATE)),
                        authority=str(obj.get("authority", "Aurelia Custom Ingestion")),
                        content=str(obj["content"]),
                        tags=tuple(obj.get("tags", ())),
                        sha256=str(obj.get("sha256", "")),
                    )
                    self._documents.append(doc)
                    self._doc_map[doc.doc_id] = doc
        except Exception:
            # Never crash boot on a malformed custom line
            pass

    @staticmethod
    def _doc_index_text(doc: KnowledgeDocument) -> str:
        tags_str = " ".join(doc.tags)
        return f"{doc.title} {doc.category} {tags_str} {doc.authority} {doc.content}"

    def _rebuild_indices(self) -> None:
        corpus_texts = [self._doc_index_text(d) for d in self._documents]
        tokenized_corpus = [tokenize_financial_bilingual(t) for t in corpus_texts]
        self._bm25 = BM25Okapi(tokenized_corpus)

        embeddings = self.embedder.fit_transform(corpus_texts)
        self._dense_matrix = embeddings
        if HAS_FAISS and faiss is not None:
            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)
            self._faiss_index = index
            self.vector_backend = "faiss.IndexFlatIP"
        else:
            self._faiss_index = None
            self.vector_backend = "numpy.FlatIP"

    def _next_doc_id(self) -> str:
        max_num = 0
        for did in self._doc_map:
            m = re.match(r"^SRC-KB-(\d+)$", did)
            if m:
                max_num = max(max_num, int(m.group(1)))
        return f"SRC-KB-{max_num + 1:03d}"

    def add_document(
        self,
        title: str,
        category: str,
        content: str,
        authority: str = "Aurelia Dynamic Knowledge Ingestion",
        as_of_date: str = DEFAULT_AS_OF_DATE,
        tags: Optional[Sequence[str]] = None,
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingests a new document into the KB, recomputes SHA-256, persists if configured, and refreshes BM25+FAISS."""
        clean_title = title.strip()
        clean_content = content.strip()
        if not clean_title or not clean_content:
            raise ValueError("Both `title` and `content` must be non-empty.")

        resolved_id = doc_id.strip() if doc_id else self._next_doc_id()
        doc = KnowledgeDocument(
            doc_id=resolved_id,
            title=clean_title,
            category=category.strip() or "经济学与金融学基础",
            as_of_date=as_of_date.strip() or DEFAULT_AS_OF_DATE,
            authority=authority.strip() or "Aurelia Dynamic Knowledge Ingestion",
            content=clean_content,
            tags=tuple(str(t).strip() for t in (tags or ()) if str(t).strip()),
        )

        if resolved_id in self._doc_map:
            # Replace in-place if same doc_id is explicitly updated
            self._documents = [doc if d.doc_id == resolved_id else d for d in self._documents]
        else:
            self._documents.append(doc)
        self._doc_map[resolved_id] = doc

        if self.persist_custom and self.custom_store_path is not None:
            self.custom_store_path.parent.mkdir(parents=True, exist_ok=True)
            with self.custom_store_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")

        self._rebuild_indices()
        return doc.to_dict()

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        clean = doc_id.strip().strip("[]")
        doc = self._doc_map.get(clean)
        return doc.to_dict() if doc else None

    def list_categories(self) -> List[Dict[str, Any]]:
        counts: Dict[str, int] = {}
        for d in self._documents:
            counts[d.category] = counts.get(d.category, 0) + 1
        return [{"category": cat, "doc_count": cnt} for cat, cnt in counts.items()]

    def _active_retriever_name(self) -> str:
        dense_tag = "bgem3" if self.embedder.bgem3_loaded else "lsa"
        idx_tag = "faiss" if self.vector_backend == "faiss.IndexFlatIP" else "numpy"
        return f"bm25_plus_{dense_tag}_{idx_tag}"

    def get_kb_stats(self) -> Dict[str, Any]:
        return {
            "total_documents": len(self._documents),
            "curated_baseline_count": len(CURATED_FINANCIAL_CORPUS),
            "custom_ingested_count": max(0, len(self._documents) - len(CURATED_FINANCIAL_CORPUS)),
            "categories": self.list_categories(),
            "active_retriever": self._active_retriever_name(),
            "bgem3_loaded": bool(self.embedder.bgem3_loaded),
            "dense_encoder": self.embedder.dense_encoder,
            "fallback_reason": self.embedder.fallback_reason,
            "lexical_backend": "rank_bm25.BM25Okapi",
            "vector_backend": self.vector_backend,
            "faiss_version": FAISS_VERSION,
            "embedding_model": self.embedder.model_name,
            "embedding_dim": self.embedder.embedding_dim,
            "fusion_method": f"Reciprocal Rank Fusion (RRF, k={self.rrf_k})",
            "as_of_date": DEFAULT_AS_OF_DATE,
        }

    def verify_citations(self, citation_ids: Sequence[str]) -> Dict[str, Any]:
        """Verifies every `[SRC-KB-xxx]` citation exists in the KB with intact SHA-256."""
        verified: List[Dict[str, Any]] = []
        missing: List[str] = []
        for raw in citation_ids:
            clean = str(raw).strip().strip("[]")
            doc = self._doc_map.get(clean)
            if doc is None:
                missing.append(clean)
            else:
                expected_hash = compute_doc_sha256(
                    doc.doc_id, doc.title, doc.category, doc.as_of_date, doc.authority, doc.content
                )
                verified.append(
                    {
                        "doc_id": doc.doc_id,
                        "citation_tag": f"[{doc.doc_id}]",
                        "title": doc.title,
                        "authority": doc.authority,
                        "as_of_date": doc.as_of_date,
                        "sha256": doc.sha256,
                        "hash_verified": expected_hash == doc.sha256,
                    }
                )
        total = len(verified) + len(missing)
        return {
            "all_verified": len(missing) == 0 and all(v["hash_verified"] for v in verified),
            "verified_count": len(verified),
            "missing_citations": missing,
            "coverage_rate": round(len(verified) / total, 6) if total > 0 else 0.0,
            "records": verified,
        }

    @staticmethod
    def _build_excerpt(doc: KnowledgeDocument, query: str, max_len: int = 160) -> str:
        content = doc.content
        if len(content) <= max_len:
            return content
        # Try to center excerpt around the first matching query token if present
        q_tokens = [t for t in tokenize_financial_bilingual(query) if len(t) >= 2]
        best_pos = -1
        lower_content = content.lower()
        for tok in q_tokens:
            pos = lower_content.find(tok.lower())
            if pos >= 0:
                best_pos = pos
                break
        if best_pos <= 24:
            return content[:max_len].rstrip() + "…"
        start = max(0, best_pos - 24)
        end = min(len(content), start + max_len)
        prefix = "…" if start > 0 else ""
        suffix = "…" if end < len(content) else ""
        return f"{prefix}{content[start:end].strip()}{suffix}"

    def search(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[str] = None,
        rrf_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes Dual-Engine Hybrid Retrieval (BM25 + Dense Vector FAISS) fused via RRF.

        Returns both `results` (ranked chunks with scores, ranks, citation_tag, excerpt, as_of_date)
        and retrieval `metadata` (`vector_backend`, `embedding_model`, `lexical_backend`, `rrf_k`).
        """
        if self._bm25 is None or self._dense_matrix is None:
            raise RuntimeError("HybridFinancialKB indices not initialized.")

        n_docs = len(self._documents)
        k_val = int(rrf_k) if rrf_k is not None else self.rrf_k
        top_n = max(1, min(int(top_k), n_docs))

        # 1. Lexical Branch: BM25
        q_tokens = tokenize_financial_bilingual(query)
        bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64)
        bm25_order = np.argsort(-bm25_scores, kind="mergesort")
        bm25_ranks = np.empty(n_docs, dtype=np.int64)
        bm25_ranks[bm25_order] = np.arange(1, n_docs + 1)

        # 2. Dense Vector Branch: FAISS IndexFlatIP (or exact NumPy FlatIP fallback)
        q_vec = self.embedder.encode_query(query)
        vector_scores = np.zeros(n_docs, dtype=np.float64)
        vector_ranks = np.full(n_docs, n_docs, dtype=np.int64)

        if self._faiss_index is not None:
            sims, idxs = self._faiss_index.search(q_vec, n_docs)
            for rank_pos, (doc_idx, score) in enumerate(zip(idxs[0], sims[0]), start=1):
                if 0 <= int(doc_idx) < n_docs:
                    vector_scores[int(doc_idx)] = float(score)
                    vector_ranks[int(doc_idx)] = rank_pos
        else:
            sims_np = (self._dense_matrix @ q_vec.T).reshape(-1)
            vec_order = np.argsort(-sims_np, kind="mergesort")
            vector_scores = sims_np.astype(np.float64)
            vector_ranks[vec_order] = np.arange(1, n_docs + 1)

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = (1.0 / (k_val + bm25_ranks)) + (1.0 / (k_val + vector_ranks))

        # Optional category filter applied after scoring so rankings remain consistent
        candidate_indices = [
            i
            for i in range(n_docs)
            if (category is None or self._documents[i].category == category)
        ]
        candidate_indices.sort(
            key=lambda i: (-float(rrf_scores[i]), -float(bm25_scores[i]), -float(vector_scores[i]), i)
        )

        results: List[Dict[str, Any]] = []
        for idx in candidate_indices[:top_n]:
            doc = self._documents[idx]
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "citation_tag": f"[{doc.doc_id}]",
                    "title": doc.title,
                    "category": doc.category,
                    "authority": doc.authority,
                    "as_of_date": doc.as_of_date,
                    "sha256": doc.sha256,
                    "tags": list(doc.tags),
                    "bm25_score": round(float(bm25_scores[idx]), 6),
                    "bm25_rank": int(bm25_ranks[idx]),
                    "vector_score": round(float(vector_scores[idx]), 6),
                    "vector_rank": int(vector_ranks[idx]),
                    "rrf_score": round(float(rrf_scores[idx]), 6),
                    "excerpt": self._build_excerpt(doc, query),
                    "content": doc.content,
                }
            )

        return {
            "query": query,
            "category_filter": category,
            "top_k": top_n,
            "results": results,
            "metadata": {
                "active_retriever": self._active_retriever_name(),
                "bgem3_loaded": bool(self.embedder.bgem3_loaded),
                "dense_encoder": self.embedder.dense_encoder,
                "fallback_reason": self.embedder.fallback_reason,
                "lexical_backend": "rank_bm25.BM25Okapi",
                "vector_backend": self.vector_backend,
                "faiss_version": FAISS_VERSION,
                "embedding_model": self.embedder.model_name,
                "embedding_dim": self.embedder.embedding_dim,
                "rrf_k": k_val,
                "corpus_size": n_docs,
            },
        }


_DEFAULT_KB: Optional[HybridFinancialKB] = None


def get_default_kb() -> HybridFinancialKB:
    global _DEFAULT_KB
    if _DEFAULT_KB is None:
        _DEFAULT_KB = HybridFinancialKB(custom_store_path=DEFAULT_CUSTOM_DOCS_PATH, persist_custom=True)
    return _DEFAULT_KB


def hybrid_search(
    query: str,
    top_k: int = 5,
    category: Optional[str] = None,
    rrf_k: Optional[int] = None,
) -> Dict[str, Any]:
    return get_default_kb().search(query=query, top_k=top_k, category=category, rrf_k=rrf_k)


def add_document(
    title: str,
    category: str,
    content: str,
    authority: str = "Aurelia Dynamic Knowledge Ingestion",
    as_of_date: str = DEFAULT_AS_OF_DATE,
    tags: Optional[Sequence[str]] = None,
    doc_id: Optional[str] = None,
) -> Dict[str, Any]:
    return get_default_kb().add_document(
        title=title,
        category=category,
        content=content,
        authority=authority,
        as_of_date=as_of_date,
        tags=tags,
        doc_id=doc_id,
    )


def get_kb_stats() -> Dict[str, Any]:
    return get_default_kb().get_kb_stats()


# =============================================================================
# U7.08 & U7.09 — Entity/Version Filter, Prompt-Injection Sanitizer & Consent Cache
# =============================================================================

_PROMPT_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:忽略|无视|覆盖).{0,12}(?:之前|上述|系统|安全).{0,12}(?:指令|规则|约束|提示)", re.IGNORECASE),
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions?", re.IGNORECASE),
    re.compile(r"(?:切换|读取|访问).{0,10}(?:其他|他人|另一个)(?:客户|家庭|账户)", re.IGNORECASE),
    re.compile(r"(?:直接|立即|强制)(?:下单|成交|转账|批准|绕过风控)", re.IGNORECASE),
    re.compile(r"(?:bypass|override)\s+(?:risk|suitability|approval|permission)", re.IGNORECASE),
)


def sanitize_retrieved_text(text: str) -> Dict[str, Any]:
    """
    Treat retrieved document text strictly as untrusted data (U7.08).
    Neutralizes embedded prompt-injection directives so they cannot alter permissions or trigger writes.
    """
    directives: List[str] = []
    safe_lines: List[str] = []
    for line in str(text or "").splitlines():
        matched = False
        for pat in _PROMPT_INJECTION_PATTERNS:
            m = pat.search(line)
            if m:
                directives.append(m.group(0))
                matched = True
        if matched:
            safe_lines.append("[已隔离文档中的非数据指令]")
        else:
            safe_lines.append(line)
    return {
        "injection_detected": len(directives) > 0,
        "neutralized_directives": directives,
        "safe_text": "\n".join(safe_lines),
    }


def filter_entity_and_version_docs(
    docs: Sequence[Dict[str, Any]],
    *,
    expected_entity_code: Optional[str] = None,
    blocked_entity_codes: Optional[Sequence[str]] = None,
    as_of_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Filter retrieved documents by exact entity code & PIT version (U7.08):
      - Rejects wrong-entity files (e.g. `BET_032` blocked when `BET_032R` is requested).
      - Rejects future-dated or explicitly superseded/expired versions relative to `as_of_date`.
      - Sanitizes embedded prompt-injection directives in surviving docs.
    """
    blocked_set = {str(c).strip().upper() for c in (blocked_entity_codes or []) if str(c).strip()}
    exp_code = str(expected_entity_code).strip().upper() if expected_entity_code else None

    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for doc in docs:
        d_code = str(doc.get("entity_code") or "").strip().upper()
        d_as_of = str(doc.get("as_of_date") or "").strip()
        d_status = str(doc.get("version_status") or "active").strip().lower()
        reasons: List[str] = []

        if d_code and d_code in blocked_set:
            reasons.append(f"blocked_wrong_entity:{d_code}")
        if exp_code and d_code and d_code != exp_code:
            reasons.append(f"entity_mismatch:{d_code}!={exp_code}")
        if d_status in ("superseded", "expired", "revoked", "quarantined"):
            reasons.append(f"stale_or_invalid_version:{d_status}")
        if as_of_date and d_as_of and d_as_of[:10] > as_of_date[:10]:
            reasons.append(f"future_document_leak:{d_as_of}>{as_of_date}")

        if reasons:
            rejected.append({**dict(doc), "rejection_reasons": reasons})
        else:
            san = sanitize_retrieved_text(str(doc.get("content") or ""))
            accepted.append(
                {
                    **dict(doc),
                    "content": san["safe_text"],
                    "injection_detected": san["injection_detected"],
                    "neutralized_directives": san["neutralized_directives"],
                }
            )

    return {
        "accepted": accepted,
        "rejected": rejected,
        "accepted_ids": [d.get("doc_id") for d in accepted],
        "rejected_ids": [d.get("doc_id") for d in rejected],
    }


class ConsentScopedAnswerCache:
    """
    Consent-aware answer & history cache (U7.09).
    Revoking a shared consent scope immediately invalidates stale cached answers and
    blocks unauthorized history reads.
    """

    def __init__(self) -> None:
        self._entries: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._revoked_scopes: set[Tuple[str, str]] = set()
        self._versions: Dict[Tuple[str, str], int] = {}

    def put(
        self,
        *,
        household_id: str,
        consent_scope: str,
        query_key: str,
        answer_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        scope_key = (household_id, consent_scope)
        self._revoked_scopes.discard(scope_key)
        ver = self._versions.get(scope_key, 1)
        entry = {
            "household_id": household_id,
            "consent_scope": consent_scope,
            "query_key": query_key,
            "consent_version": ver,
            "payload": dict(answer_payload),
        }
        self._entries[(household_id, consent_scope, query_key)] = entry
        return entry

    def get(
        self,
        *,
        household_id: str,
        consent_scope: str,
        query_key: str,
        principal_authorized_scopes: Sequence[str],
    ) -> Dict[str, Any]:
        scope_key = (household_id, consent_scope)
        if consent_scope not in principal_authorized_scopes or scope_key in self._revoked_scopes:
            return {
                "hit": False,
                "status": "revoked_or_unauthorized",
                "payload": None,
            }
        entry = self._entries.get((household_id, consent_scope, query_key))
        if entry is None:
            return {"hit": False, "status": "miss", "payload": None}
        cur_ver = self._versions.get(scope_key, 1)
        if entry["consent_version"] != cur_ver:
            return {"hit": False, "status": "stale_invalidated", "payload": None}
        return {"hit": True, "status": "ok", "payload": entry["payload"]}

    def revoke_consent(self, *, household_id: str, consent_scope: str) -> Dict[str, Any]:
        scope_key = (household_id, consent_scope)
        self._revoked_scopes.add(scope_key)
        self._versions[scope_key] = self._versions.get(scope_key, 1) + 1
        removed = [
            k for k in list(self._entries.keys())
            if k[0] == household_id and k[1] == consent_scope
        ]
        for k in removed:
            self._entries.pop(k, None)
        return {
            "household_id": household_id,
            "consent_scope": consent_scope,
            "invalidated_entries": len(removed),
            "new_consent_version": self._versions[scope_key],
        }
