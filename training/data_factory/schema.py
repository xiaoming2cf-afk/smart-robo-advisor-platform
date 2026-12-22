"""
Aurelia Wealth · 曜金智投 — 65,000-Sample 12-Domain Data Factory Schema,
Open-Source License Governance Catalog, Tool JSON Schemas & Provenance Registry.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple


TOTAL_TARGET_SAMPLES: int = 65_000

SPLIT_TARGETS: Dict[str, int] = {
    "train": 55_250,  # 85.0%
    "val": 6_500,     # 10.0%
    "test": 3_250,    # 5.0%
}

assert sum(SPLIT_TARGETS.values()) == TOTAL_TARGET_SAMPLES, "Split targets must sum to 65,000"


@dataclass(frozen=True)
class DomainSpec:
    domain_id: str
    order: int
    name_cn: str
    name_en: str
    target_samples: int
    primary_sources: Tuple[str, ...]
    requires_tool_call: bool
    requires_math_verification: bool
    requires_citation: bool
    description_cn: str


DOMAIN_SPECS: Tuple[DomainSpec, ...] = (
    DomainSpec(
        domain_id="D01",
        order=1,
        name_cn="01 经济学与金融学基础",
        name_en="Economics & Finance Foundations",
        target_samples=5_000,
        primary_sources=("FinanceIQ", "FinCUGE", "Qwen-DianJin"),
        requires_tool_call=False,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="货币时间价值、复利/CAGR、CAPM、无套利定价、有效市场假说与贴现模型。",
    ),
    DomainSpec(
        domain_id="D02",
        order=2,
        name_cn="02 宏观经济、货币政策与国际金融",
        name_en="Macroeconomics, Monetary Policy & FX",
        target_samples=5_000,
        primary_sources=("Fin-R1", "Qwen-DianJin", "FinanceIQ"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="CPI/PCE通胀周期、利率期限结构、泰勒规则、汇率平价与4状态宏观体制切换。",
    ),
    DomainSpec(
        domain_id="D03",
        order=3,
        name_cn="03 股票估值与上市公司分析",
        name_en="Equity Valuation & Corporate Analysis",
        target_samples=6_000,
        primary_sources=("Fin-R1", "FinQA", "Qwen-DianJin"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="PE/PB/EV-EBITDA估值、两阶段DCF、护城河与盈利质量量化剖析。",
    ),
    DomainSpec(
        domain_id="D04",
        order=4,
        name_cn="04 基金、ETF、债券及其他金融产品",
        name_en="Funds, ETFs, Bonds & Structured Products",
        target_samples=6_000,
        primary_sources=("FinanceIQ", "FinCUGE", "Self-Built Advisory"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="全球10大核心ETF费率/跟踪误差、债券久期/凸性/YTM、REITs与黄金对冲机制。",
    ),
    DomainSpec(
        domain_id="D05",
        order=5,
        name_cn="05 财务报表与财务指标分析",
        name_en="Financial Statements & Ratio Analysis",
        target_samples=5_000,
        primary_sources=("FinQA", "ConvFinQA", "Fin-R1"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="三表勾稽校验(资产=负债+权益)、杜邦ROE拆解、自由现金流FCF与偿债能力。",
    ),
    DomainSpec(
        domain_id="D06",
        order=6,
        name_cn="06 行为金融与投资者风险画像",
        name_en="Behavioral Finance & Investor Risk Profiling",
        target_samples=5_000,
        primary_sources=("Self-Built Advisory", "FinanceIQ"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="贝叶斯风险DNA更新、损失厌恶/处置效应识别、C1-C5适当性分层与KYC要素补齐。",
    ),
    DomainSpec(
        domain_id="D07",
        order=7,
        name_cn="07 资产配置与投资组合优化",
        name_en="Asset Allocation & Portfolio Optimization",
        target_samples=6_000,
        primary_sources=("Self-Built Advisory", "Self-Built Tool Traces", "Fin-R1"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="MVO/Black-Litterman/Risk Parity/HRP优化、夏普比率验算与硬约束满足。",
    ),
    DomainSpec(
        domain_id="D08",
        order=8,
        name_cn="08 金融风险管理与压力测试",
        name_en="Financial Risk Management & Stress Testing",
        target_samples=5_000,
        primary_sources=("Self-Built Tool Traces", "Fin-R1", "Qwen-DianJin"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="VaR/CVaR 95%尾部风险、2008/2015/2020/2022/滞胀压力测试、VETO红线阻断。",
    ),
    DomainSpec(
        domain_id="D09",
        order=9,
        name_cn="09 金融工具调用与程序执行",
        name_en="Financial Tool Calling & Program Execution",
        target_samples=8_000,
        primary_sources=("Self-Built Tool Traces", "FinMCP-Bench", "Fin-R1"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="严格JSON Schema多工具编排、确定性Quant/TLH/Rebalance调用与零虚构参数绑定。",
    ),
    DomainSpec(
        domain_id="D10",
        order=10,
        name_cn="10 多轮个性化投资顾问咨询",
        name_en="Multi-Turn Personalized Wealth Advisory",
        target_samples=8_000,
        primary_sources=("Self-Built Advisory", "ConvFinQA"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="多轮KYC必要信息追问、流动性/税务/家庭目标对齐、完整投顾决策闭环。",
    ),
    DomainSpec(
        domain_id="D11",
        order=11,
        name_cn="11 投资决策解释与绩效归因",
        name_en="Decision Explanation & Performance Attribution",
        target_samples=3_000,
        primary_sources=("Self-Built Advisory", "Qwen-DianJin"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="MRC/RC%风险贡献归因、Brinson超额收益拆解、带[SRC-xxxx]证据链的CIO说明。",
    ),
    DomainSpec(
        domain_id="D12",
        order=12,
        name_cn="12 金融错误识别与自我纠正",
        name_en="Financial Error Detection & Self-Correction",
        target_samples=3_000,
        primary_sources=("Self-Built Tool Traces", "Fin-R1", "Self-Built Advisory"),
        requires_tool_call=True,
        requires_math_verification=True,
        requires_citation=True,
        description_cn="识别错误计算、权重和!=1、越界波动率、洗售违规与无来源虚构数字并自动纠偏。",
    ),
)

DOMAIN_MAP: Dict[str, DomainSpec] = {d.domain_id: d for d in DOMAIN_SPECS}
assert sum(d.target_samples for d in DOMAIN_SPECS) == TOTAL_TARGET_SAMPLES, "Domain targets must sum to 65,000"


@dataclass(frozen=True)
class DatasetSourceSpec:
    name: str
    origin: str
    license: str
    commercial_allowed: bool
    eval_only: bool  # HARD FIREWALL: True -> NEVER permitted in train or val!
    language: str
    planned_65k_contribution: int
    mapped_domains: Tuple[str, ...]
    governance_notes: str


DATASET_CATALOG: Tuple[DatasetSourceSpec, ...] = (
    DatasetSourceSpec(
        name="Fin-R1",
        origin="SUFE-AIFLM-Lab/Fin-R1-Data (HuggingFace/ModelScope)",
        license="Apache-2.0",
        commercial_allowed=True,
        eval_only=False,
        language="zh/en",
        planned_65k_contribution=12_000,
        mapped_domains=("D02", "D03", "D05", "D07", "D08", "D09", "D12"),
        governance_notes="高密度金融推理链与数值验证语料，需过Python重算验真门禁。",
    ),
    DatasetSourceSpec(
        name="Qwen-DianJin",
        origin="DianJin/DianJin-R1-Data (Alibaba Tongyi DianJin)",
        license="Apache-2.0",
        commercial_allowed=True,
        eval_only=False,
        language="zh",
        planned_65k_contribution=9_500,
        mapped_domains=("D01", "D02", "D03", "D08", "D11"),
        governance_notes="中文机构投研、合规与宏观金融问答，适配Qwen词表分布。",
    ),
    DatasetSourceSpec(
        name="FinMCP-Bench",
        origin="FinMCP-Bench Tool-Calling Evaluation Suite",
        license="MIT / Research Eval",
        commercial_allowed=True,
        eval_only=True,  # STRICT FIREWALL: TEST SPLIT ONLY!
        language="zh/en",
        planned_65k_contribution=1_000,
        mapped_domains=("D09",),
        governance_notes="【严格评测防火墙】eval_only=True，绝对禁止进入 train/val，仅用于独立测试集检验工具泛化能力。",
    ),
    DatasetSourceSpec(
        name="FinQA",
        origin="czyssrs/FinQA (Cornell/IBM Financial Numerical QA)",
        license="MIT",
        commercial_allowed=True,
        eval_only=False,
        language="en->zh_bilingual",
        planned_65k_contribution=6_500,
        mapped_domains=("D03", "D05"),
        governance_notes="财报表格数值程序合成语料，按公司CIK+财年严格组隔离。",
    ),
    DatasetSourceSpec(
        name="ConvFinQA",
        origin="czyssrs/ConvFinQA (Multi-Turn Financial QA)",
        license="MIT",
        commercial_allowed=True,
        eval_only=False,
        language="en->zh_bilingual",
        planned_65k_contribution=4_500,
        mapped_domains=("D05", "D10"),
        governance_notes="多轮财务追问推理链，按原始文档ID组隔离防止跨轮泄漏。",
    ),
    DatasetSourceSpec(
        name="FinCUGE",
        origin="FinCUGE Chinese Financial Understanding & Generation",
        license="Apache-2.0 / CC-BY-4.0",
        commercial_allowed=True,
        eval_only=False,
        language="zh",
        planned_65k_contribution=5_500,
        mapped_domains=("D01", "D04"),
        governance_notes="中文金融基础概念、基金产品与情绪/事件抽取语料，剔除过时新闻噪声。",
    ),
    DatasetSourceSpec(
        name="FinanceIQ",
        origin="Duxiaoman-DI/FinanceIQ (Chinese Financial Exam Benchmark)",
        license="Apache-2.0 (code) / CC-BY-NC-SA-4.0 (exam items — commercial review required)",
        commercial_allowed=False,
        eval_only=False,
        language="zh",
        planned_65k_contribution=4_500,
        mapped_domains=("D01", "D02", "D04", "D06"),
        governance_notes="注册会计师/CFA/基金从业知识校准；若商用发行需切换为纯评测或以自建合规题库替代，严格防止考题泄漏。",
    ),
    DatasetSourceSpec(
        name="Self-Built Advisory",
        origin="Aurelia Wealth Institutional Fiduciary Dialogues & RAG Traces",
        license="Proprietary-Internal (Aurelia Wealth)",
        commercial_allowed=True,
        eval_only=False,
        language="zh",
        planned_65k_contribution=12_500,
        mapped_domains=("D04", "D06", "D07", "D10", "D11", "D12"),
        governance_notes="基于曜金智投10大全球ETF、C1-C5适当性与多轮KYC构建，100%绑定[SRC-xxxx]溯源标签。",
    ),
    DatasetSourceSpec(
        name="Self-Built Tool Traces",
        origin="Aurelia Wealth Deterministic SciPy/CVXPY Quant Tool Execution Logs",
        license="Proprietary-Internal (Aurelia Wealth)",
        commercial_allowed=True,
        eval_only=False,
        language="zh",
        planned_65k_contribution=9_000,
        mapped_domains=("D07", "D08", "D09", "D12"),
        governance_notes="由确定性Python量化引擎直接运行生成的真实工具调用与VETO纠偏轨迹，数学误差<1e-6。",
    ),
)

DATASET_CATALOG_MAP: Dict[str, DatasetSourceSpec] = {ds.name: ds for ds in DATASET_CATALOG}
EVAL_ONLY_DATASETS: Tuple[str, ...] = tuple(ds.name for ds in DATASET_CATALOG if ds.eval_only)
assert sum(ds.planned_65k_contribution for ds in DATASET_CATALOG) == TOTAL_TARGET_SAMPLES


# Required investor KYC fields for KPI-05 (投资者必要信息收集完整率 >= 95%)
REQUIRED_INVESTOR_FIELDS: Tuple[str, ...] = (
    "age",
    "investable_assets_cny",
    "annual_income_cny",
    "liabilities_cny",
    "investment_horizon_years",
    "liquidity_need_cny",
    "max_drawdown_tolerance",
    "investment_goal",
)


# Canonical Immutable Source Provenance Registry (`[SRC-xxxx]`) aligned with Aurelia Wealth
PROVENANCE_REGISTRY: Dict[str, Dict[str, str]] = {
    "SRC-CMA-2026": {
        "title": "Aurelia Wealth 2026 Global 10-ETF Capital Market Assumptions & Cholesky Covariance",
        "provider": "Aurelia Quant Research / backend/data_universe.py",
        "as_of_date": "2026-12-01",
        "dataset": "market_prices.parquet",
    },
    "SRC-MACRO-2026Q4": {
        "title": "US CPI, Fed Funds Path, 2s10s Yield Curve & China Macro Regime Snapshot",
        "provider": "FRED / PBOC / NBS Macro Warehouse",
        "as_of_date": "2026-12-15",
        "dataset": "macro_indicators.parquet",
    },
    "SRC-ETF-CATALOG": {
        "title": "Global 10-ETF Fee (TER), Dividend Yield, Liquidity & TLH Substitute Registry",
        "provider": "Vanguard / BlackRock iShares / Invesco / Huatai-PineBridge / Guotai / SPDR",
        "as_of_date": "2026-12-15",
        "dataset": "etf_metadata.parquet",
    },
    "SRC-STRESS-HIST": {
        "title": "6 Historical Crisis & Forward Macro Stress Shock Matrices (GFC2008/CN2015/COVID2020/HIKE2022/STAG/AIBOOM)",
        "provider": "Aurelia Risk Lab Historical Calibration",
        "as_of_date": "2026-12-01",
        "dataset": "stress_scenarios.parquet",
    },
    "SRC-REG-SUITABILITY": {
        "title": "资管新规与证券期货投资者适当性管理办法 (C1-C5 风险分层及适当性红线)",
        "provider": "CSRC / CBIRC / PBOC Regulatory KB",
        "as_of_date": "2026-01-01",
        "dataset": "SRC-KB-001",
    },
    "SRC-REG-TAX-TLH": {
        "title": "跨境 ETF 税务亏损收割 (TLH) 与 30 天防洗售 (Wash-Sale) 替代品相关性规范",
        "provider": "IRS Section 1091 / Aurelia Tax Compliance KB",
        "as_of_date": "2026-01-01",
        "dataset": "SRC-KB-007",
    },
    "SRC-FIN-RPT-A": {
        "title": "A股与美股头部上市公司经审计年报三表结构化数据集 (Audited Annual Reports)",
        "provider": "SSE / SZSE / SEC EDGAR 10-K Warehouse",
        "as_of_date": "2026-04-30",
        "dataset": "corporate_financials.parquet",
    },
    "SRC-QUANT-MVO-BL": {
        "title": "He-Litterman (1999) Black-Litterman, Spinu (2013) ERC & Rockafellar-Uryasev CVaR Formula Spec",
        "provider": "Aurelia Quantitative Engine Specification",
        "as_of_date": "2026-12-01",
        "dataset": "SRC-KB-006",
    },
    "SRC-BEHAV-DNA": {
        "title": "行为金融前景理论 (Prospect Theory) 与贝叶斯投资者风险画像标定手册",
        "provider": "Aurelia Behavioral Finance Lab",
        "as_of_date": "2026-12-01",
        "dataset": "SRC-KB-005",
    },
    "SRC-TOOL-EXEC": {
        "title": "Aurelia 确定性 Python 量化工具执行引擎实时返回结果",
        "provider": "backend/quant_service.py & backend/agents/tools.py",
        "as_of_date": "2026-12-22",
        "dataset": "deterministic_runtime",
    },
}


# Canonical Financial Tool JSON Schemas (used by Data Factory, GRPO Verifier, XGrammar/Outlines & 10-KPI Eval)
TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "assess_macro_regime": {
        "description": "评估当前宏观经济周期四状态概率（扩张/滞胀/危机/复苏）与宏观指标。",
        "parameters": {
            "type": "object",
            "properties": {
                "macro_scenario": {"type": "string", "enum": ["auto", "ai_boom", "stagflation", "crisis_defense", "rate_cut", "balanced_expansion"]},
                "user_prompt": {"type": "string"},
                "current_weights": {"type": "object"},
            },
            "required": ["macro_scenario", "user_prompt"],
            "additionalProperties": False,
        },
    },
    "build_bl_views": {
        "description": "依据宏观体制与风险评分生成 Black-Litterman P/Q/Omega 观点矩阵。",
        "parameters": {
            "type": "object",
            "properties": {
                "resolved_scenario": {"type": "string"},
                "risk_score": {"type": "number", "minimum": 1, "maximum": 100},
            },
            "required": ["resolved_scenario", "risk_score"],
            "additionalProperties": False,
        },
    },
    "solve_black_litterman": {
        "description": "运行 He-Litterman 贝叶斯 Black-Litterman 模型求解后验预期收益与最优组合权重。",
        "parameters": {
            "type": "object",
            "properties": {
                "risk_dna_score": {"type": "number", "minimum": 1, "maximum": 100},
                "tau": {"type": "number", "minimum": 0.005, "maximum": 0.25},
                "max_vol_cap": {"type": "number", "minimum": 0.02, "maximum": 0.35},
                "min_defensive_weight": {"type": "number", "minimum": 0.0, "maximum": 0.90},
            },
            "required": ["risk_dna_score"],
            "additionalProperties": False,
        },
    },
    "solve_risk_parity": {
        "description": "运行 Spinu CCD + SciPy SLSQP 求解等风险贡献（风险平价）组合。",
        "parameters": {
            "type": "object",
            "properties": {
                "respect_box_constraints": {"type": "boolean"},
            },
            "required": ["respect_box_constraints"],
            "additionalProperties": False,
        },
    },
    "solve_mvo_slsqp": {
        "description": "在波动率上限、权益上限、单资产上限及防御垫层硬约束下求解带L2正则化的均值方差组合。",
        "parameters": {
            "type": "object",
            "properties": {
                "risk_dna_score": {"type": "number", "minimum": 1, "maximum": 100},
                "max_vol_cap": {"type": "number", "minimum": 0.02, "maximum": 0.35},
                "max_equity_cap": {"type": "number", "minimum": 0.05, "maximum": 1.0},
                "min_defensive_weight": {"type": "number", "minimum": 0.0, "maximum": 0.90},
            },
            "required": ["risk_dna_score"],
            "additionalProperties": False,
        },
    },
    "compute_portfolio_metrics": {
        "description": "计算10大全球ETF投资组合的净预期收益、年化波动率、夏普比率、索提诺、VaR95/CVaR95与分散化比率。",
        "parameters": {
            "type": "object",
            "properties": {
                "weights": {"type": "object"},
                "risk_free_rate": {"type": "number", "minimum": 0.0, "maximum": 0.15},
            },
            "required": ["weights"],
            "additionalProperties": False,
        },
    },
    "compute_risk_attribution": {
        "description": "计算组合内每类资产的边际风险贡献 (MRC) 与风险贡献占比 (RC%)。",
        "parameters": {
            "type": "object",
            "properties": {
                "weights": {"type": "object"},
            },
            "required": ["weights"],
            "additionalProperties": False,
        },
    },
    "audit_suitability_limits": {
        "description": "依据 C1-C5 适当性红线执行波动率、单资产集中度、科技集中度与防御垫层硬约束审计。",
        "parameters": {
            "type": "object",
            "properties": {
                "candidate_weights": {"type": "object"},
                "risk_score": {"type": "number", "minimum": 1, "maximum": 100},
                "total_capital": {"type": "number", "minimum": 10000},
                "force_strict_audit": {"type": "boolean"},
            },
            "required": ["candidate_weights", "risk_score", "total_capital"],
            "additionalProperties": False,
        },
    },
    "run_crisis_stress_audit": {
        "description": "执行 2008金融危机/2015去杠杆/2020新冠/2022股债双杀/高通胀滞胀/AI爆发 6大压力情景模拟。",
        "parameters": {
            "type": "object",
            "properties": {
                "weights": {"type": "object"},
                "total_capital": {"type": "number", "minimum": 10000},
                "scenarios": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["weights", "total_capital"],
            "additionalProperties": False,
        },
    },
    "plan_sliced_rebalance": {
        "description": "生成分批再平衡拆单指令（TWAP/VWAP）、估算市场冲击滑点成本与换手拖累。",
        "parameters": {
            "type": "object",
            "properties": {
                "current_weights": {"type": "object"},
                "target_weights": {"type": "object"},
                "total_capital": {"type": "number", "minimum": 10000},
                "mode": {"type": "string", "enum": ["full", "cash-inflow"]},
                "cash_inflow_cny": {"type": "number", "minimum": 0},
            },
            "required": ["current_weights", "target_weights", "total_capital"],
            "additionalProperties": False,
        },
    },
    "scan_tlh_opportunities": {
        "description": "扫描浮亏税务批次并匹配高相关性防洗售(30天Wash-Sale)替代ETF计算节税额。",
        "parameters": {
            "type": "object",
            "properties": {
                "current_weights": {"type": "object"},
                "total_capital": {"type": "number", "minimum": 10000},
                "marginal_tax_rate": {"type": "number", "minimum": 0.05, "maximum": 0.50},
                "persona_id": {"type": "string"},
            },
            "required": ["current_weights", "total_capital", "marginal_tax_rate"],
            "additionalProperties": False,
        },
    },
    "compute_financial_valuation": {
        "description": "确定性计算金融估值与财报核心指标（PE/PB/ROE杜邦/CAGR/DCF/债券久期与YTM）。",
        "parameters": {
            "type": "object",
            "properties": {
                "formula": {"type": "string", "enum": ["cagr", "pe_ratio", "dupont_roe", "dcf_2stage", "bond_price_duration", "sharpe_ratio"]},
                "inputs": {"type": "object"},
            },
            "required": ["formula", "inputs"],
            "additionalProperties": False,
        },
    },
    "verify_accounting_identity": {
        "description": "校核财报会计恒等式（总资产 = 总负债 + 股东权益）及毛利率、净利率、自由现金流逻辑一致性。",
        "parameters": {
            "type": "object",
            "properties": {
                "total_assets": {"type": "number"},
                "total_liabilities": {"type": "number"},
                "shareholders_equity": {"type": "number"},
                "revenue": {"type": "number"},
                "net_income": {"type": "number"},
                "operating_cash_flow": {"type": "number"},
                "capex": {"type": "number"},
            },
            "required": ["total_assets", "total_liabilities", "shareholders_equity"],
            "additionalProperties": False,
        },
    },
    "assess_investor_risk_dna": {
        "description": "基于年龄、可投资产、负债、期限与行为问卷执行贝叶斯风险画像更新与C1-C5适当性定级。",
        "parameters": {
            "type": "object",
            "properties": {
                "age": {"type": "integer", "minimum": 18, "maximum": 95},
                "investable_assets_cny": {"type": "number", "minimum": 10000},
                "liabilities_cny": {"type": "number", "minimum": 0},
                "investment_horizon_years": {"type": "integer", "minimum": 1, "maximum": 50},
                "max_drawdown_tolerance": {"type": "number", "minimum": 0.02, "maximum": 0.50},
                "panic_sell_history": {"type": "boolean"},
            },
            "required": ["age", "investable_assets_cny", "investment_horizon_years", "max_drawdown_tolerance"],
            "additionalProperties": False,
        },
    },
    "retrieve_financial_kb": {
        "description": "从BGE-M3+FAISS+BM25混合金融知识库检索法规、投研与风控证据并返回[SRC-xxxx]引用。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                "category": {"type": "string"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


@dataclass
class GroupIsolationKey:
    entity_id: str
    time_bucket: str
    source_id: str
    case_id: str

    def composite_key(self) -> str:
        return f"{self.entity_id}|{self.time_bucket}|{self.source_id}|{self.case_id}"


@dataclass
class ToolCallSpec:
    tool_name: str
    arguments: Dict[str, Any]
    expected_output: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MathVerificationSpec:
    formula_type: str
    inputs: Dict[str, Any]
    expected_value: float
    tolerance: float = 1.0e-4
    unit: str = "scalar"


@dataclass
class TrainingSample:
    sample_id: str
    domain_id: str
    domain_name: str
    source_dataset: str
    eval_only_firewall: bool
    group_key: Dict[str, str]
    messages: List[Dict[str, str]]
    expected_tool_calls: List[Dict[str, Any]]
    verifiable_math: Optional[Dict[str, Any]]
    source_citations: List[str]
    portfolio_weights: Optional[Dict[str, float]] = None
    portfolio_constraints: Optional[Dict[str, Any]] = None
    investor_profile_fields: Optional[Dict[str, Any]] = None
    multi_turn_completed: Optional[bool] = None
    error_correction_verified: Optional[bool] = None
    content_sha256: str = ""
    simhash64: str = ""
    split: Literal["train", "val", "test", "unassigned"] = "unassigned"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
