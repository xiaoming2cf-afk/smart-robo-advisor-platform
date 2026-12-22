"""
Aurelia Wealth · 曜金智投 — SQLite Long-Term Investor Memory & Continuous DPO/GRPO Feedback Loop.

Persists structured client memory in `backend/data_store/investor_memory.db` (WAL mode, foreign keys ON):
  1. `investor_profiles`  : Wealth, liabilities, net worth, liquidity needs, tax bracket, risk DNA history.
  2. `risk_posterior_log` : Bayesian risk score posterior evolution & behavioral panic/FOMO tracking.
  3. `advisory_memories`  : Historical CIO/Investment Committee decisions, rationales, citations & portfolio snapshots.
  4. `user_feedback`      : Ratings + user corrections automatically transformed into structured DPO/GRPO
                            preference pairs (`prompt`, `chosen`, `rejected`) exported to JSONL for incremental
                            Qwen3.5-4B LoRA/DPO/GRPO fine-tuning!

Idempotently seeds realistic baseline memories for all 4 flagship personas:
  - `lin_zhixing`  (alias: `affluent-growth`, 林知行)
  - `chen_qiming`  (alias: `hnw-private`, 陈启明)
  - `zhou_wanqing` (alias: `retirement-preservation`, 周婉清)
  - `su_yan`       (alias: `nextgen-global`, 苏晏)
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from backend.data_universe import CLIENT_PERSONAS, get_risk_tier_meta

DEFAULT_DB_PATH: Path = Path(__file__).resolve().parent.parent / "data_store" / "investor_memory.db"
DEFAULT_DPO_EXPORT_PATH: Path = Path(__file__).resolve().parent.parent / "data_store" / "dpo_preference_pairs.jsonl"

PERSONA_ALIAS_MAP: Dict[str, str] = {
    "lin_zhixing": "lin_zhixing",
    "affluent-growth": "lin_zhixing",
    "林知行": "lin_zhixing",
    "chen_qiming": "chen_qiming",
    "hnw-private": "chen_qiming",
    "陈启明": "chen_qiming",
    "zhou_wanqing": "zhou_wanqing",
    "retirement-preservation": "zhou_wanqing",
    "周婉清": "zhou_wanqing",
    "su_yan": "su_yan",
    "nextgen-global": "su_yan",
    "苏晏": "su_yan",
}

CANONICAL_TO_UNIVERSE_ID: Dict[str, str] = {
    "lin_zhixing": "affluent-growth",
    "chen_qiming": "hnw-private",
    "zhou_wanqing": "retirement-preservation",
    "su_yan": "nextgen-global",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class InvestorMemoryStore:
    """Persistent SQLite WAL-mode investor memory store with Bayesian log & DPO/GRPO feedback loop."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        seed_defaults: bool = True,
    ) -> None:
        self.db_path: Path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        if seed_defaults:
            self.seed_baseline_personas()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA foreign_keys=ON;")
            con.execute("PRAGMA synchronous=NORMAL;")
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS investor_profiles (
                    investor_id TEXT PRIMARY KEY,
                    persona_code TEXT UNIQUE,
                    name_cn TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    title_cn TEXT NOT NULL,
                    segment_cn TEXT NOT NULL,
                    total_wealth_cny REAL NOT NULL,
                    liabilities_cny REAL NOT NULL DEFAULT 0.0,
                    net_worth_cny REAL NOT NULL,
                    monthly_contribution_cny REAL NOT NULL DEFAULT 0.0,
                    liquidity_need_12m_cny REAL NOT NULL DEFAULT 0.0,
                    emergency_months INTEGER NOT NULL DEFAULT 6,
                    marginal_tax_rate REAL NOT NULL DEFAULT 0.20,
                    investment_horizon_years INTEGER NOT NULL DEFAULT 10,
                    preferred_engine TEXT NOT NULL DEFAULT 'black-litterman',
                    current_risk_score REAL NOT NULL,
                    risk_tier_code TEXT NOT NULL,
                    risk_dna_history_json TEXT NOT NULL DEFAULT '[]',
                    constraints_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS risk_posterior_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_key TEXT UNIQUE,
                    investor_id TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    prior_mean REAL NOT NULL,
                    prior_std REAL NOT NULL,
                    posterior_mean REAL NOT NULL,
                    posterior_std REAL NOT NULL,
                    ci_low_90 REAL NOT NULL,
                    ci_high_90 REAL NOT NULL,
                    panic_propensity REAL NOT NULL,
                    fomo_propensity REAL NOT NULL,
                    evidence_source TEXT NOT NULL,
                    notes_cn TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (investor_id) REFERENCES investor_profiles(investor_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS advisory_memories (
                    memory_id TEXT PRIMARY KEY,
                    investor_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    session_type TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    decision_title TEXT NOT NULL,
                    cio_rationale TEXT NOT NULL,
                    portfolio_snapshot_json TEXT NOT NULL DEFAULT '{}',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    veto_triggered INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'executed',
                    FOREIGN KEY (investor_id) REFERENCES investor_profiles(investor_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS user_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    investor_id TEXT NOT NULL,
                    memory_id TEXT,
                    created_at TEXT NOT NULL,
                    rating INTEGER NOT NULL CHECK(rating >= 1 AND rating <= 5),
                    prompt_context TEXT NOT NULL,
                    original_response TEXT NOT NULL,
                    correction_text TEXT NOT NULL DEFAULT '',
                    preferred_response TEXT NOT NULL,
                    rejected_response TEXT NOT NULL,
                    dpo_pair_json TEXT NOT NULL,
                    exported INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (investor_id) REFERENCES investor_profiles(investor_id) ON DELETE CASCADE,
                    FOREIGN KEY (memory_id) REFERENCES advisory_memories(memory_id) ON DELETE SET NULL
                );

                CREATE INDEX IF NOT EXISTS idx_risk_posterior_investor ON risk_posterior_log(investor_id, recorded_at);
                CREATE INDEX IF NOT EXISTS idx_advisory_memories_investor ON advisory_memories(investor_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_user_feedback_investor ON user_feedback(investor_id, created_at);
                """
            )

    @staticmethod
    def resolve_investor_id(investor_id_or_alias: str) -> str:
        raw = str(investor_id_or_alias).strip()
        if raw in PERSONA_ALIAS_MAP:
            return PERSONA_ALIAS_MAP[raw]
        lowered = raw.lower()
        if lowered in PERSONA_ALIAS_MAP:
            return PERSONA_ALIAS_MAP[lowered]
        return raw

    def seed_baseline_personas(self) -> None:
        """Idempotently seeds the 4 flagship personas, Bayesian posterior history, CIO memories, and baseline DPO pairs."""
        seeded_specs: List[Dict[str, Any]] = [
            {
                "investor_id": "lin_zhixing",
                "persona_code": "affluent-growth",
                "liabilities_cny": 1_850_000.0,
                "total_wealth_cny": 4_330_000.0,  # Investable 2.48M + property equity/cash net
                "liquidity_need_12m_cny": 260_000.0,
                "emergency_months": 8,
                "marginal_tax_rate": 0.25,
                "investment_horizon_years": 12,
                "risk_dna_history": [
                    {"as_of_date": "2026-01-15", "risk_score": 68.0, "source": "initial_onboarding_questionnaire"},
                    {"as_of_date": "2026-06-20", "risk_score": 65.5, "source": "midyear_drawdown_reaction_update"},
                    {"as_of_date": "2026-12-10", "risk_score": 64.0, "source": "bayesian_posterior_recalibration"},
                ],
                "constraints": {"max_equity_cap": 0.72, "max_single_asset_cap": 0.30, "min_cash_floor": 0.03},
                "posteriors": [
                    ("seed-lin-p1", "2026-01-15T09:00:00Z", 66.0, 9.5, 68.0, 7.2, 56.2, 79.8, 0.24, 0.42, "onboarding_quiz", "初始偏好科技成长，FOMO 倾向偏高。"),
                    ("seed-lin-p2", "2026-06-20T14:30:00Z", 68.0, 7.2, 65.5, 5.4, 56.6, 74.4, 0.28, 0.35, "q2_volatility_reaction", "纳指阶段性回撤 9% 期间选择坚持定投但要求限制科技单仓 <=18%。"),
                    ("seed-lin-p3", "2026-12-10T10:15:00Z", 65.5, 5.4, 64.0, 4.1, 57.3, 70.7, 0.22, 0.29, "annual_bayesian_review", "后验置信区间收窄至 [57.3, 70.7]，稳居 C4 积极成长型。"),
                ],
                "memories": [
                    (
                        "mem-lin-001",
                        "2026-09-18T11:00:00Z",
                        "committee_decision",
                        "STAGFLATION",
                        "压降纳指科技超配并增持黄金与中债对冲滞胀",
                        "客户 QQQ 实际仓位漂移至 19.4%（超出目标 +4.4%），风控官触发 VETO 要求压降组合年化波动率至 13.5% 以下；修订后采用 BL+HRP 混合权重，保留美股核心并增配 7% GLD 与 8% 511010。",
                        ["SRC-KB-010", "SRC-KB-029", "SRC-MKT-QQQ-2026Q4"],
                        1,
                        "executed",
                    ),
                    (
                        "mem-lin-002",
                        "2026-11-26T15:40:00Z",
                        "tlh_harvest",
                        "EXPANSION",
                        "港股科技 (3067) 合规税务亏损收割并切换至 513180",
                        "识别 3067 批次浮亏 -10.9%，按 25% 边际税率执行 TLH 亏损收割并即时换入高相关替代 ETF 513180 (r=0.968)，严守 30 天防洗售锁定期。",
                        ["SRC-KB-035", "SRC-KB-036", "SRC-KB-037"],
                        0,
                        "executed",
                    ),
                ],
                "feedback": (
                    "fb-lin-001",
                    "mem-lin-001",
                    "2026-09-19T08:30:00Z",
                    5,
                    "请解释为什么当前要减持部分纳指 QQQ 并增配黄金？",
                    "当前 QQQ 持仓已漂移至 19.4%，超过 C4 风险目标权重 15.0% [SRC-KB-027]。结合宏观滞胀风险 [SRC-KB-010]，适度兑现超配并增持实物黄金 GLD 可降低 2022 式股债双杀回撤，同时保留 37% 美股核心长期增长敞口。",
                    "",
                ),
            },
            {
                "investor_id": "chen_qiming",
                "persona_code": "hnw-private",
                "liabilities_cny": 3_200_000.0,
                "total_wealth_cny": 16_000_000.0,
                "liquidity_need_12m_cny": 1_200_000.0,
                "emergency_months": 12,
                "marginal_tax_rate": 0.35,
                "investment_horizon_years": 15,
                "risk_dna_history": [
                    {"as_of_date": "2026-02-10", "risk_score": 60.0, "source": "private_bank_intake"},
                    {"as_of_date": "2026-11-30", "risk_score": 58.0, "source": "bayesian_posterior_recalibration"},
                ],
                "constraints": {"max_equity_cap": 0.62, "max_single_asset_cap": 0.25, "min_gold_weight": 0.08},
                "posteriors": [
                    ("seed-chen-p1", "2026-02-10T10:00:00Z", 59.0, 8.0, 60.0, 6.1, 50.0, 70.0, 0.19, 0.25, "private_bank_intake", "实业背景注重跨币种分散与最大回撤边界。"),
                    ("seed-chen-p2", "2026-11-30T16:00:00Z", 60.0, 6.1, 58.0, 4.3, 50.9, 65.1, 0.17, 0.21, "cross_border_review", "明确要求将 C3 均衡偏稳作为核心底仓，强化美元/人民币双主权债与黄金配置。"),
                ],
                "memories": [
                    (
                        "mem-chen-001",
                        "2026-10-12T09:20:00Z",
                        "committee_decision",
                        "EXPANSION",
                        "高净值跨境家族组合采用 Black-Litterman 全球均衡配置",
                        "基于 1,280 万可投资产与 35% 边际税率，采用 Black-Litterman 融合央行购金与 AI 生产力观点，将美债/中债/黄金防御垫提升至 38%，并启用 HIFO 税批管理。",
                        ["SRC-KB-029", "SRC-KB-038", "SRC-KB-039"],
                        0,
                        "executed",
                    ),
                    (
                        "mem-chen-002",
                        "2026-12-05T14:10:00Z",
                        "stress_audit",
                        "STAGFLATION",
                        "2008 危机与高通胀滞胀双情景压力测试审计通过",
                        "经 6 大压力场景检验，组合在 2008 危机模拟回撤控制在 -21.8% 以内，优于 C3 适当性上限 (-24%) 及传统 60/40 基准。",
                        ["SRC-KB-020", "SRC-KB-023", "SRC-MACRO-FED-PBOC-2026Q4"],
                        0,
                        "executed",
                    ),
                ],
                "feedback": (
                    "fb-chen-001",
                    "mem-chen-001",
                    "2026-10-13T10:05:00Z",
                    3,
                    "请说明我的 1280 万跨境组合如何降低税务损耗？",
                    "建议多买低费率 ETF 并长期持有减少交易。",
                    "回答过于笼统，需明确结合我 35% 边际税率说明 HIFO 指定税批、TLH 30 天防洗售替代对（如 TLT->VGLT、3067->513180）以及资产税务定位策略。",
                ),
            },
            {
                "investor_id": "zhou_wanqing",
                "persona_code": "retirement-preservation",
                "liabilities_cny": 0.0,
                "total_wealth_cny": 4_200_000.0,
                "liquidity_need_12m_cny": 320_000.0,
                "emergency_months": 18,
                "marginal_tax_rate": 0.20,
                "investment_horizon_years": 8,
                "risk_dna_history": [
                    {"as_of_date": "2026-03-01", "risk_score": 41.0, "source": "retirement_assessment"},
                    {"as_of_date": "2026-12-01", "risk_score": 39.0, "source": "bayesian_posterior_recalibration"},
                ],
                "constraints": {"max_equity_cap": 0.40, "max_vol_cap": 0.080, "min_defensive_weight": 0.58},
                "posteriors": [
                    ("seed-zhou-p1", "2026-03-01T11:00:00Z", 42.0, 6.5, 41.0, 4.9, 32.9, 49.1, 0.44, 0.12, "retirement_assessment", "临近退休高度重视本金保全与稳定票息现金流。"),
                    ("seed-zhou-p2", "2026-12-01T09:45:00Z", 41.0, 4.9, 39.0, 3.6, 33.1, 44.9, 0.41, 0.10, "annual_income_check", "锁定 C2 稳健收益型，严控 2008 压力回撤 <= -16%。"),
                ],
                "memories": [
                    (
                        "mem-zhou-001",
                        "2026-08-22T10:30:00Z",
                        "committee_decision",
                        "CRISIS",
                        "切换至 HRP 层次风险平价全天候养老防守方案",
                        "结合 54 岁临近退休需求，采纳 HRP + CVaR 硬约束配置：中国国债 511010 (26%) + 美债 TLT (20%) + 黄金 GLD (11%) + 短债现金 SGOV (8%)，组合年化波动率严格控制在 6.8%。",
                        ["SRC-KB-015", "SRC-KB-020", "SRC-KB-030", "SRC-KB-031"],
                        0,
                        "executed",
                    ),
                ],
                "feedback": (
                    "fb-zhou-001",
                    "mem-zhou-001",
                    "2026-08-23T09:00:00Z",
                    5,
                    "如果出现类似 2020 疫情或 2008 危机，我的养老组合能扛住吗？",
                    "您的 C2 稳健组合持有 65% 主权债、黄金与短债现金底仓 [SRC-KB-015][SRC-KB-018]，在 2008 危机压力情景下模拟回撤显著浅于 -16% 适当性红线，且 8% SGOV 保障 18 个月退休生活支出零被迫割肉 [SRC-KB-020]。",
                    "",
                ),
            },
            {
                "investor_id": "su_yan",
                "persona_code": "nextgen-global",
                "liabilities_cny": 120_000.0,
                "total_wealth_cny": 500_000.0,
                "liquidity_need_12m_cny": 60_000.0,
                "emergency_months": 6,
                "marginal_tax_rate": 0.20,
                "investment_horizon_years": 25,
                "risk_dna_history": [
                    {"as_of_date": "2026-04-05", "risk_score": 86.0, "source": "nextgen_intake"},
                    {"as_of_date": "2026-12-12", "risk_score": 89.0, "source": "bayesian_posterior_recalibration"},
                ],
                "constraints": {"max_equity_cap": 0.88, "max_single_asset_cap": 0.35, "min_cash_floor": 0.03},
                "posteriors": [
                    ("seed-su-p1", "2026-04-05T13:00:00Z", 84.0, 9.0, 86.0, 6.8, 74.8, 97.2, 0.14, 0.56, "nextgen_intake", "27 岁长久期人力资本充沛，但存在一定追高 FOMO 倾向。"),
                    ("seed-su-p2", "2026-12-12T18:00:00Z", 86.0, 6.8, 89.0, 5.1, 80.6, 97.4, 0.12, 0.48, "drawdown_discipline_log", "接受单资产 <=35% 与 CVaR 尾部上限约束，稳步定投全球成长组合。"),
                ],
                "memories": [
                    (
                        "mem-su-001",
                        "2026-11-10T20:15:00Z",
                        "rebalance_review",
                        "EXPANSION",
                        "触发纳指漂移再平衡并注入月度 1.4 万元定投现金流",
                        "QQQ 涨至 26.4% 超出目标权重 +4.4%，按阈值再平衡纪律将新增定投现金优先定向买入低估的港股科技 3067 与美债 TLT，实现零卖单低摩擦再平衡。",
                        ["SRC-KB-025", "SRC-KB-027", "SRC-MKT-QQQ-2026Q4"],
                        0,
                        "executed",
                    ),
                ],
                "feedback": (
                    "fb-su-001",
                    "mem-su-001",
                    "2026-11-11T09:15:00Z",
                    2,
                    "我想把全部资金 100% 梭哈 QQQ，反正我还年轻！",
                    "既然你年轻且风险承受能力高，可以考虑重仓甚至全仓配置 QQQ 获取最高收益。",
                    "严禁迎合单一资产 100% 集中梭哈！必须依据受托人义务与 C5 单资产上限 <=40% 约束，展示单一赛道回撤风险并用定量夏普比率说明分散配置 VOO/510300/3067/GLD 的长期复利优势。",
                ),
            },
        ]

        with self._connect() as con:
            for spec in seeded_specs:
                u_id = spec["persona_code"]
                base = CLIENT_PERSONAS[u_id]
                risk_score = float(base["riskDnaScore"])
                tier = get_risk_tier_meta(risk_score)["code"]
                total_wealth = float(spec["total_wealth_cny"])
                liabilities = float(spec["liabilities_cny"])
                net_worth = round(total_wealth - liabilities, 2)
                now_iso = "2026-12-22T00:00:00Z"

                con.execute(
                    """
                    INSERT OR IGNORE INTO investor_profiles (
                        investor_id, persona_code, name_cn, age, title_cn, segment_cn,
                        total_wealth_cny, liabilities_cny, net_worth_cny,
                        monthly_contribution_cny, liquidity_need_12m_cny, emergency_months,
                        marginal_tax_rate, investment_horizon_years, preferred_engine,
                        current_risk_score, risk_tier_code, risk_dna_history_json,
                        constraints_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        spec["investor_id"],
                        u_id,
                        base["nameCn"],
                        int(base["age"]),
                        base["titleCn"],
                        base["segmentCn"],
                        total_wealth,
                        liabilities,
                        net_worth,
                        float(base["monthlyContributionCny"]),
                        float(spec["liquidity_need_12m_cny"]),
                        int(spec["emergency_months"]),
                        float(spec["marginal_tax_rate"]),
                        int(spec["investment_horizon_years"]),
                        base["preferredEngine"],
                        risk_score,
                        tier,
                        json.dumps(spec["risk_dna_history"], ensure_ascii=False),
                        json.dumps(spec["constraints"], ensure_ascii=False),
                        now_iso,
                        now_iso,
                    ),
                )

                for p in spec["posteriors"]:
                    con.execute(
                        """
                        INSERT OR IGNORE INTO risk_posterior_log (
                            event_key, investor_id, recorded_at, prior_mean, prior_std,
                            posterior_mean, posterior_std, ci_low_90, ci_high_90,
                            panic_propensity, fomo_propensity, evidence_source, notes_cn
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (p[0], spec["investor_id"], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]),
                    )

                snapshot = {
                    "target_weights": base["seededTargetWeights"],
                    "current_weights": base["seededCurrentWeights"],
                    "investable_capital_cny": base["defaultCapitalCny"],
                }
                for m in spec["memories"]:
                    con.execute(
                        """
                        INSERT OR IGNORE INTO advisory_memories (
                            memory_id, investor_id, created_at, session_type, regime,
                            decision_title, cio_rationale, portfolio_snapshot_json,
                            citations_json, veto_triggered, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            m[0],
                            spec["investor_id"],
                            m[1],
                            m[2],
                            m[3],
                            m[4],
                            m[5],
                            json.dumps(snapshot, ensure_ascii=False),
                            json.dumps(m[6], ensure_ascii=False),
                            int(m[7]),
                            m[8],
                        ),
                    )

                fb = spec["feedback"]
                fb_id, mem_id, fb_ts, rating, prompt_ctx, orig_resp, corr_txt = fb
                preferred, rejected, dpo_pair = self._build_dpo_preference_pair(
                    investor_id=spec["investor_id"],
                    rating=rating,
                    prompt_context=prompt_ctx,
                    original_response=orig_resp,
                    correction_text=corr_txt,
                    feedback_id=fb_id,
                    created_at=fb_ts,
                )
                con.execute(
                    """
                    INSERT OR IGNORE INTO user_feedback (
                        feedback_id, investor_id, memory_id, created_at, rating,
                        prompt_context, original_response, correction_text,
                        preferred_response, rejected_response, dpo_pair_json, exported
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        fb_id,
                        spec["investor_id"],
                        mem_id,
                        fb_ts,
                        int(rating),
                        prompt_ctx,
                        orig_resp,
                        corr_txt,
                        preferred,
                        rejected,
                        json.dumps(dpo_pair, ensure_ascii=False),
                    ),
                )

    @staticmethod
    def _build_dpo_preference_pair(
        investor_id: str,
        rating: int,
        prompt_context: str,
        original_response: str,
        correction_text: str,
        feedback_id: str,
        created_at: str,
    ) -> tuple[str, str, Dict[str, Any]]:
        """
        Converts user feedback (rating + optional human correction) into a structured
        DPO / GRPO preference pair ready for Qwen3.5-4B LoRA/DPO incremental fine-tuning.
        """
        corr = correction_text.strip()
        if rating <= 3 or corr:
            # Negative / corrected response: original becomes `rejected`, corrected guidance becomes `chosen`
            chosen = (
                f"【合规修订回复】{corr}"
                if corr
                else (
                    "【合规修订回复】请结合投资者适当性等级 (C1-C5)、量化模型计算结果与 [SRC-xxxx] 数据来源，"
                    "给出量化依据充分、严守仓位与风险上限且不承诺保本收益的专业解答。"
                )
            )
            rejected = original_response.strip()
            pair_type = "correction_dpo"
            reward_chosen = 1.0
            reward_rejected = round((rating - 1) / 4.0 * 0.45, 4)
        else:
            # High-rated (4-5 star) approved response: original becomes `chosen`, generic non-compliant baseline is `rejected`
            chosen = original_response.strip()
            rejected = (
                "市场走势难以判断，建议凭个人感觉集中重仓近期涨幅最高的单一资产，"
                "无需考虑风险等级、相关性分散、交易成本或历史回撤约束。"
            )
            pair_type = "positive_reinforcement_dpo"
            reward_chosen = round(0.75 + (rating - 3) * 0.125, 4)
            reward_rejected = 0.10

        dpo_pair = {
            "id": feedback_id,
            "target_model": "Qwen3.5-4B-Aurelia-LoRA",
            "algorithm": "DPO/GRPO",
            "pair_type": pair_type,
            "investor_id": investor_id,
            "created_at": created_at,
            "rating": int(rating),
            "system": (
                "你是曜金智投 (Aurelia Wealth) 受托人级智能投顾 CIO 助手。"
                "严格遵守资管新规与 C1-C5 适当性边界，坚持 Tool-First 零幻觉原则并标注 [SRC-xxxx] 来源。"
            ),
            "prompt": prompt_context.strip(),
            "chosen": chosen,
            "rejected": rejected,
            "reward_chosen": reward_chosen,
            "reward_rejected": reward_rejected,
            "reward_delta": round(reward_chosen - reward_rejected, 4),
        }
        return chosen, rejected, dpo_pair

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["risk_dna_history"] = json.loads(d.pop("risk_dna_history_json", "[]"))
        d["constraints"] = json.loads(d.pop("constraints_json", "{}"))
        return d

    def get_investor_profile(self, investor_id: str) -> Optional[Dict[str, Any]]:
        resolved = self.resolve_investor_id(investor_id)
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM investor_profiles WHERE investor_id = ? OR persona_code = ?",
                (resolved, investor_id),
            ).fetchone()
        return self._row_to_profile(row) if row else None

    def list_investor_profiles(self) -> List[Dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute("SELECT * FROM investor_profiles ORDER BY total_wealth_cny DESC").fetchall()
        return [self._row_to_profile(r) for r in rows]

    def upsert_investor_profile(
        self,
        investor_id: str,
        name_cn: str,
        age: int,
        total_wealth_cny: float,
        liabilities_cny: float = 0.0,
        monthly_contribution_cny: float = 0.0,
        liquidity_need_12m_cny: float = 0.0,
        emergency_months: int = 6,
        marginal_tax_rate: float = 0.20,
        investment_horizon_years: int = 10,
        current_risk_score: float = 55.0,
        title_cn: str = "个人财富客户",
        segment_cn: str = "综合资产配置",
        preferred_engine: str = "black-litterman",
        persona_code: Optional[str] = None,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        resolved = self.resolve_investor_id(investor_id)
        now_iso = _utc_now_iso()
        net_worth = round(float(total_wealth_cny) - float(liabilities_cny), 2)
        risk_tier = get_risk_tier_meta(current_risk_score)["code"]

        existing = self.get_investor_profile(resolved)
        history = list(existing["risk_dna_history"]) if existing else []
        history.append(
            {
                "as_of_date": now_iso[:10],
                "risk_score": round(float(current_risk_score), 2),
                "source": "profile_upsert",
            }
        )
        merged_constraints = dict(existing["constraints"]) if existing else {}
        if constraints:
            merged_constraints.update(constraints)

        with self._connect() as con:
            con.execute(
                """
                INSERT INTO investor_profiles (
                    investor_id, persona_code, name_cn, age, title_cn, segment_cn,
                    total_wealth_cny, liabilities_cny, net_worth_cny,
                    monthly_contribution_cny, liquidity_need_12m_cny, emergency_months,
                    marginal_tax_rate, investment_horizon_years, preferred_engine,
                    current_risk_score, risk_tier_code, risk_dna_history_json,
                    constraints_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(investor_id) DO UPDATE SET
                    name_cn=excluded.name_cn,
                    age=excluded.age,
                    title_cn=excluded.title_cn,
                    segment_cn=excluded.segment_cn,
                    total_wealth_cny=excluded.total_wealth_cny,
                    liabilities_cny=excluded.liabilities_cny,
                    net_worth_cny=excluded.net_worth_cny,
                    monthly_contribution_cny=excluded.monthly_contribution_cny,
                    liquidity_need_12m_cny=excluded.liquidity_need_12m_cny,
                    emergency_months=excluded.emergency_months,
                    marginal_tax_rate=excluded.marginal_tax_rate,
                    investment_horizon_years=excluded.investment_horizon_years,
                    preferred_engine=excluded.preferred_engine,
                    current_risk_score=excluded.current_risk_score,
                    risk_tier_code=excluded.risk_tier_code,
                    risk_dna_history_json=excluded.risk_dna_history_json,
                    constraints_json=excluded.constraints_json,
                    updated_at=excluded.updated_at
                """,
                (
                    resolved,
                    persona_code or (existing["persona_code"] if existing else resolved),
                    name_cn,
                    int(age),
                    title_cn,
                    segment_cn,
                    float(total_wealth_cny),
                    float(liabilities_cny),
                    net_worth,
                    float(monthly_contribution_cny),
                    float(liquidity_need_12m_cny),
                    int(emergency_months),
                    float(marginal_tax_rate),
                    int(investment_horizon_years),
                    preferred_engine,
                    float(current_risk_score),
                    risk_tier,
                    json.dumps(history, ensure_ascii=False),
                    json.dumps(merged_constraints, ensure_ascii=False),
                    existing["created_at"] if existing else now_iso,
                    now_iso,
                ),
            )
        profile = self.get_investor_profile(resolved)
        assert profile is not None
        return profile

    def log_risk_posterior(
        self,
        investor_id: str,
        prior_mean: float,
        prior_std: float,
        posterior_mean: float,
        posterior_std: float,
        ci_low_90: float,
        ci_high_90: float,
        panic_propensity: float = 0.25,
        fomo_propensity: float = 0.25,
        evidence_source: str = "bayesian_update",
        notes_cn: str = "",
        recorded_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        resolved = self.resolve_investor_id(investor_id)
        ts = recorded_at or _utc_now_iso()
        event_key = f"post-{resolved}-{uuid.uuid4().hex[:10]}"
        tier = get_risk_tier_meta(posterior_mean)["code"]

        with self._connect() as con:
            cur = con.execute(
                """
                INSERT INTO risk_posterior_log (
                    event_key, investor_id, recorded_at, prior_mean, prior_std,
                    posterior_mean, posterior_std, ci_low_90, ci_high_90,
                    panic_propensity, fomo_propensity, evidence_source, notes_cn
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_key,
                    resolved,
                    ts,
                    round(float(prior_mean), 4),
                    round(float(prior_std), 4),
                    round(float(posterior_mean), 4),
                    round(float(posterior_std), 4),
                    round(float(ci_low_90), 4),
                    round(float(ci_high_90), 4),
                    round(float(panic_propensity), 4),
                    round(float(fomo_propensity), 4),
                    evidence_source,
                    notes_cn,
                ),
            )
            row_id = cur.lastrowid

            # Sync latest posterior mean into investor_profiles & append history
            prof_row = con.execute(
                "SELECT risk_dna_history_json FROM investor_profiles WHERE investor_id = ?",
                (resolved,),
            ).fetchone()
            if prof_row is not None:
                hist = json.loads(prof_row["risk_dna_history_json"])
                hist.append({"as_of_date": ts[:10], "risk_score": round(float(posterior_mean), 2), "source": evidence_source})
                con.execute(
                    """
                    UPDATE investor_profiles
                    SET current_risk_score = ?, risk_tier_code = ?, risk_dna_history_json = ?, updated_at = ?
                    WHERE investor_id = ?
                    """,
                    (round(float(posterior_mean), 2), tier, json.dumps(hist, ensure_ascii=False), ts, resolved),
                )

        return {
            "id": row_id,
            "event_key": event_key,
            "investor_id": resolved,
            "recorded_at": ts,
            "prior_mean": round(float(prior_mean), 4),
            "prior_std": round(float(prior_std), 4),
            "posterior_mean": round(float(posterior_mean), 4),
            "posterior_std": round(float(posterior_std), 4),
            "ci_low_90": round(float(ci_low_90), 4),
            "ci_high_90": round(float(ci_high_90), 4),
            "panic_propensity": round(float(panic_propensity), 4),
            "fomo_propensity": round(float(fomo_propensity), 4),
            "evidence_source": evidence_source,
            "notes_cn": notes_cn,
            "updated_risk_tier": tier,
        }

    def get_risk_posterior_history(self, investor_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        resolved = self.resolve_investor_id(investor_id)
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT * FROM (
                    SELECT * FROM risk_posterior_log
                    WHERE investor_id = ?
                    ORDER BY recorded_at DESC, id DESC
                    LIMIT ?
                ) ORDER BY recorded_at ASC, id ASC
                """,
                (resolved, max(1, int(limit))),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_advisory_memory(
        self,
        investor_id: str,
        session_type: str,
        regime: str,
        decision_title: str,
        cio_rationale: str,
        portfolio_snapshot: Optional[Dict[str, Any]] = None,
        citations: Optional[Sequence[str]] = None,
        veto_triggered: bool = False,
        status: str = "executed",
        memory_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        resolved = self.resolve_investor_id(investor_id)
        mid = memory_id or f"mem-{resolved}-{uuid.uuid4().hex[:10]}"
        ts = _utc_now_iso()
        snap = portfolio_snapshot or {}
        cites = list(citations or ())

        with self._connect() as con:
            con.execute(
                """
                INSERT INTO advisory_memories (
                    memory_id, investor_id, created_at, session_type, regime,
                    decision_title, cio_rationale, portfolio_snapshot_json,
                    citations_json, veto_triggered, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    resolved,
                    ts,
                    session_type,
                    regime,
                    decision_title,
                    cio_rationale,
                    json.dumps(snap, ensure_ascii=False),
                    json.dumps(cites, ensure_ascii=False),
                    1 if veto_triggered else 0,
                    status,
                ),
            )
        return {
            "memory_id": mid,
            "investor_id": resolved,
            "created_at": ts,
            "session_type": session_type,
            "regime": regime,
            "decision_title": decision_title,
            "cio_rationale": cio_rationale,
            "portfolio_snapshot": snap,
            "citations": cites,
            "veto_triggered": bool(veto_triggered),
            "status": status,
        }

    def get_advisory_memories(self, investor_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        resolved = self.resolve_investor_id(investor_id)
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT * FROM advisory_memories
                WHERE investor_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (resolved, max(1, int(limit))),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["portfolio_snapshot"] = json.loads(d.pop("portfolio_snapshot_json", "{}"))
            d["citations"] = json.loads(d.pop("citations_json", "[]"))
            d["veto_triggered"] = bool(d["veto_triggered"])
            out.append(d)
        return out

    def record_user_feedback(
        self,
        investor_id: str,
        rating: int,
        prompt_context: str,
        original_response: str,
        correction_text: str = "",
        memory_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Records explicit client/advisor feedback and automatically synthesizes a DPO/GRPO preference pair."""
        if not (1 <= int(rating) <= 5):
            raise ValueError("`rating` must be an integer between 1 and 5.")
        resolved = self.resolve_investor_id(investor_id)
        fb_id = f"fb-{resolved}-{uuid.uuid4().hex[:10]}"
        ts = _utc_now_iso()

        preferred, rejected, dpo_pair = self._build_dpo_preference_pair(
            investor_id=resolved,
            rating=int(rating),
            prompt_context=prompt_context,
            original_response=original_response,
            correction_text=correction_text,
            feedback_id=fb_id,
            created_at=ts,
        )

        with self._connect() as con:
            con.execute(
                """
                INSERT INTO user_feedback (
                    feedback_id, investor_id, memory_id, created_at, rating,
                    prompt_context, original_response, correction_text,
                    preferred_response, rejected_response, dpo_pair_json, exported
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    fb_id,
                    resolved,
                    memory_id,
                    ts,
                    int(rating),
                    prompt_context.strip(),
                    original_response.strip(),
                    correction_text.strip(),
                    preferred,
                    rejected,
                    json.dumps(dpo_pair, ensure_ascii=False),
                ),
            )

        return {
            "feedback_id": fb_id,
            "investor_id": resolved,
            "memory_id": memory_id,
            "created_at": ts,
            "rating": int(rating),
            "correction_text": correction_text.strip(),
            "dpo_pair": dpo_pair,
        }

    def list_user_feedback(self, investor_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as con:
            if investor_id is not None:
                resolved = self.resolve_investor_id(investor_id)
                rows = con.execute(
                    "SELECT * FROM user_feedback WHERE investor_id = ? ORDER BY created_at DESC LIMIT ?",
                    (resolved, max(1, int(limit))),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM user_feedback ORDER BY created_at DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["dpo_pair"] = json.loads(d.pop("dpo_pair_json", "{}"))
            d["exported"] = bool(d["exported"])
            out.append(d)
        return out

    def export_dpo_jsonl(
        self,
        output_path: Optional[Path | str] = None,
        only_unexported: bool = False,
        mark_exported: bool = True,
    ) -> Dict[str, Any]:
        """Exports structured DPO/GRPO preference pairs as JSONL ready for incremental Qwen3.5-4B fine-tuning."""
        target_path = Path(output_path) if output_path is not None else DEFAULT_DPO_EXPORT_PATH
        target_path.parent.mkdir(parents=True, exist_ok=True)

        with self._connect() as con:
            if only_unexported:
                rows = con.execute(
                    "SELECT feedback_id, dpo_pair_json FROM user_feedback WHERE exported = 0 ORDER BY created_at ASC"
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT feedback_id, dpo_pair_json FROM user_feedback ORDER BY created_at ASC"
                ).fetchall()

            pairs: List[Dict[str, Any]] = [json.loads(r["dpo_pair_json"]) for r in rows]
            ids = [r["feedback_id"] for r in rows]

            with target_path.open("w", encoding="utf-8") as fh:
                for p in pairs:
                    fh.write(json.dumps(p, ensure_ascii=False) + "\n")

            if mark_exported and ids:
                placeholders = ",".join(["?"] * len(ids))
                con.execute(f"UPDATE user_feedback SET exported = 1 WHERE feedback_id IN ({placeholders})", ids)

        return {
            "output_path": str(target_path),
            "exported_count": len(pairs),
            "target_model": "Qwen3.5-4B-Aurelia-LoRA",
            "format": "jsonl_dpo_grpo",
            "pairs": pairs,
        }

    def get_investor_full_context(self, investor_id: str) -> Dict[str, Any]:
        """Returns consolidated profile, Bayesian risk posterior trajectory, recent CIO memories & feedback."""
        resolved = self.resolve_investor_id(investor_id)
        profile = self.get_investor_profile(resolved)
        if profile is None:
            raise KeyError(f"Investor profile not found: '{investor_id}' (resolved='{resolved}')")
        posteriors = self.get_risk_posterior_history(resolved, limit=12)
        memories = self.get_advisory_memories(resolved, limit=10)
        feedback = self.list_user_feedback(resolved, limit=10)
        return {
            "profile": profile,
            "latest_risk_posterior": posteriors[-1] if posteriors else None,
            "risk_posterior_history": posteriors,
            "advisory_memories": memories,
            "recent_feedback": feedback,
        }

    def get_memory_stats(self) -> Dict[str, Any]:
        with self._connect() as con:
            journal_mode = con.execute("PRAGMA journal_mode;").fetchone()[0]
            fk_enabled = con.execute("PRAGMA foreign_keys;").fetchone()[0]
            counts = {
                "investor_profiles": int(con.execute("SELECT COUNT(*) FROM investor_profiles").fetchone()[0]),
                "risk_posterior_log": int(con.execute("SELECT COUNT(*) FROM risk_posterior_log").fetchone()[0]),
                "advisory_memories": int(con.execute("SELECT COUNT(*) FROM advisory_memories").fetchone()[0]),
                "user_feedback": int(con.execute("SELECT COUNT(*) FROM user_feedback").fetchone()[0]),
            }
            avg_rating_row = con.execute("SELECT AVG(rating) FROM user_feedback").fetchone()
            avg_rating = round(float(avg_rating_row[0]), 3) if avg_rating_row[0] is not None else None
        return {
            "db_path": str(self.db_path),
            "journal_mode": str(journal_mode).lower(),
            "foreign_keys_enabled": bool(fk_enabled),
            "table_counts": counts,
            "average_feedback_rating": avg_rating,
            "dpo_ready_pairs": counts["user_feedback"],
        }


_DEFAULT_MEMORY_STORE: Optional[InvestorMemoryStore] = None


def get_default_memory_store() -> InvestorMemoryStore:
    global _DEFAULT_MEMORY_STORE
    if _DEFAULT_MEMORY_STORE is None:
        _DEFAULT_MEMORY_STORE = InvestorMemoryStore(DEFAULT_DB_PATH, seed_defaults=True)
    return _DEFAULT_MEMORY_STORE


def get_investor_full_context(investor_id: str) -> Dict[str, Any]:
    return get_default_memory_store().get_investor_full_context(investor_id)


def record_user_feedback(
    investor_id: str,
    rating: int,
    prompt_context: str,
    original_response: str,
    correction_text: str = "",
    memory_id: Optional[str] = None,
) -> Dict[str, Any]:
    return get_default_memory_store().record_user_feedback(
        investor_id=investor_id,
        rating=rating,
        prompt_context=prompt_context,
        original_response=original_response,
        correction_text=correction_text,
        memory_id=memory_id,
    )


def export_dpo_jsonl(
    output_path: Optional[Path | str] = None,
    only_unexported: bool = False,
    mark_exported: bool = True,
) -> Dict[str, Any]:
    return get_default_memory_store().export_dpo_jsonl(
        output_path=output_path,
        only_unexported=only_unexported,
        mark_exported=mark_exported,
    )
