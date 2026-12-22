"""
Comprehensive Pytest Verification Suite for Aurelia Wealth · 曜金智投:
  1. DuckDB + Parquet Financial Data Warehouse (`backend/warehouse/duckdb_store.py`)
  2. Hybrid BM25 + FAISS/BGE-M3 + RRF Financial Knowledge Base (`backend/rag/hybrid_kb.py`)
  3. SQLite WAL Long-Term Investor Memory & DPO/GRPO Feedback Loop (`backend/memory/sqlite_memory.py`)
  4. PyMuPDF + OCR Financial Report Parser & Accounting Identity Gate (`backend/parser/report_parser.py`)
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
import pytest

from backend.data_universe import ASSET_IDS, ASSETS
from backend.memory.sqlite_memory import (
    DEFAULT_DB_PATH,
    InvestorMemoryStore,
    get_default_memory_store,
)
from backend.parser.report_parser import (
    SAMPLE_REPORTS,
    CustomCallableOCRAdapter,
    FinancialReportParser,
    RapidOCRAdapter,
    generate_sample_pdf_bytes,
    list_sample_reports,
    parse_financial_text,
    parse_pdf_bytes,
    parse_sample_report,
    validate_accounting_identities,
)
from backend.rag.hybrid_kb import (
    CURATED_FINANCIAL_CORPUS,
    KB_CATEGORIES,
    HybridFinancialKB,
)
from backend.warehouse.duckdb_store import (
    DEFAULT_PARQUET_DIR,
    TRADING_DAYS_3Y,
    FinancialDataWarehouse,
    get_default_warehouse,
)


# ============================================================================
# 1. DuckDB + Parquet Financial Data Warehouse Tests
# ============================================================================


def test_warehouse_bootstrap_parquet_and_summary(tmp_path: Path) -> None:
    wh = FinancialDataWarehouse(parquet_dir=tmp_path / "parquet", auto_bootstrap=True)
    summary = wh.get_warehouse_summary()

    assert summary["engine"] == "duckdb+parquet"
    assert summary["traceability_rate"] == 1.0
    assert summary["untracked_source_count"] == 0

    # Verify all 3 canonical Parquet files exist and are non-empty
    assert (tmp_path / "parquet" / "market_prices.parquet").exists()
    assert (tmp_path / "parquet" / "macro_indicators.parquet").exists()
    assert (tmp_path / "parquet" / "provenance_registry.parquet").exists()
    assert (tmp_path / "parquet" / "market_prices_by_asset" / "asset_id=US_EQ" / "prices.parquet").exists()

    # Exact row counts: 10 ETFs * 756 trading days = 7,560 rows
    assert summary["tables"]["market_prices"]["ticker_count"] == 10
    assert summary["tables"]["market_prices"]["row_count"] == 10 * TRADING_DAYS_3Y
    assert summary["tables"]["macro_indicators"]["row_count"] == TRADING_DAYS_3Y
    assert summary["tables"]["provenance_registry"]["row_count"] == 12  # 10 tickers + universe + macro

    # Confirm exact 10 ETF tickers match backend/data_universe.py
    tickers = {a["ticker"] for a in summary["universe_assets"]}
    assert tickers == {a.ticker for a in ASSETS}


def test_warehouse_queries_return_matrix_and_macro(tmp_path: Path) -> None:
    wh = FinancialDataWarehouse(parquet_dir=tmp_path / "parquet", auto_bootstrap=True)

    # Query by ETF ticker and by canonical asset_id (both daily & weekly)
    voo_daily = wh.query_asset_history("VOO", limit=60, freq="daily")
    assert len(voo_daily) == 60
    assert voo_daily[0]["trade_date"] < voo_daily[-1]["trade_date"]
    assert voo_daily[-1]["ticker"] == "VOO"
    assert voo_daily[-1]["asset_id"] == "US_EQ"
    # Ending close anchored accurately to canonical unit_price_cny
    assert abs(voo_daily[-1]["close"] - ASSETS[0].unit_price_cny) < 1e-2
    for row in voo_daily:
        assert row["low"] <= min(row["open"], row["close"]) + 1e-4
        assert row["high"] >= max(row["open"], row["close"]) - 1e-4
        assert row["realized_vol_20d"] > 0
        assert row["source_id"] == "SRC-MKT-VOO-2026Q4"

    cn_weekly = wh.query_asset_history("CN_A", limit=52, freq="weekly")
    assert len(cn_weekly) == 52
    assert cn_weekly[-1]["ticker"] == "510300"

    # Latest macro indicators
    macro = wh.query_macro_latest()
    for field in (
        "us_cpi_yoy",
        "fed_funds_rate",
        "us_10y_yield",
        "us_2y_yield",
        "us_10y_2y_spread",
        "cn_10y_gov_yield",
        "cn_pmi",
        "vix",
        "gold_spot_usd",
        "market_sentiment_index",
        "source_id",
    ):
        assert field in macro
    assert abs(macro["us_10y_2y_spread"] - (macro["us_10y_yield"] - macro["us_2y_yield"])) < 1e-2

    # Return matrix DataFrame (daily & weekly, aligned in canonical order, zero NaNs)
    ret_daily = wh.get_return_matrix_df(freq="daily")
    assert isinstance(ret_daily, pd.DataFrame)
    assert list(ret_daily.columns) == list(ASSET_IDS)
    assert ret_daily.shape == (TRADING_DAYS_3Y, 10)
    assert not ret_daily.isna().any().any()

    ret_weekly = wh.get_return_matrix_df(freq="weekly", lookback=104, columns_by="ticker")
    assert ret_weekly.shape == (104, 10)
    assert list(ret_weekly.columns) == [a.ticker for a in ASSETS]


def test_warehouse_source_traceability_and_determinism(tmp_path: Path) -> None:
    wh1 = FinancialDataWarehouse(parquet_dir=tmp_path / "wh1", auto_bootstrap=True)
    wh2 = FinancialDataWarehouse(parquet_dir=tmp_path / "wh2", auto_bootstrap=True)

    prov1 = wh1.list_provenance()
    prov2 = wh2.list_provenance()
    # Deterministic SHA-256 digests match across independent bootstraps
    assert [p["sha256_hash"] for p in prov1] == [p["sha256_hash"] for p in prov2]

    all_sids = [p["source_id"] for p in prov1]
    verify_ok = wh1.verify_source_traceability(all_sids, recompute_hashes=True)
    assert verify_ok["all_verified"] is True
    assert verify_ok["traceability_rate"] == 1.0
    assert verify_ok["verified_count"] == len(all_sids)
    assert verify_ok["missing_source_ids"] == []
    assert verify_ok["tampered_source_ids"] == []

    # Unknown source ID must be caught
    verify_bad = wh1.verify_source_traceability(["SRC-MKT-VOO-2026Q4", "SRC-FAKE-9999"], recompute_hashes=True)
    assert verify_bad["all_verified"] is False
    assert verify_bad["missing_source_ids"] == ["SRC-FAKE-9999"]
    assert verify_bad["traceability_rate"] == 0.5

    # Tampering with market_prices.parquet must be caught by live SHA-256 recomputation
    import pyarrow as pa
    import pyarrow.parquet as pq

    df_mkt = pq.read_table(wh1.market_prices_path).to_pandas()
    voo_idx = df_mkt.index[df_mkt["ticker"] == "VOO"][0]
    df_mkt.loc[voo_idx, "close"] = float(df_mkt.loc[voo_idx, "close"]) + 99.99
    pq.write_table(pa.Table.from_pandas(df_mkt, preserve_index=False), wh1.market_prices_path)

    verify_tampered = wh1.verify_source_traceability(["SRC-MKT-VOO-2026Q4", "SRC-MKT-QQQ-2026Q4"], recompute_hashes=True)
    assert verify_tampered["all_verified"] is False
    assert verify_tampered["tampered_source_ids"] == ["SRC-MKT-VOO-2026Q4"]
    assert verify_tampered["verified_count"] == 1


def test_default_warehouse_persists_in_data_store() -> None:
    wh = get_default_warehouse()
    summary = wh.get_warehouse_summary()
    assert summary["traceability_rate"] == 1.0
    assert (DEFAULT_PARQUET_DIR / "market_prices.parquet").exists()
    assert (DEFAULT_PARQUET_DIR / "macro_indicators.parquet").exists()
    assert (DEFAULT_PARQUET_DIR / "provenance_registry.parquet").exists()


# ============================================================================
# 2. Hybrid BM25 + FAISS/BGE-M3 + RRF Knowledge Base Tests
# ============================================================================


def test_hybrid_kb_corpus_coverage_and_backends(tmp_path: Path) -> None:
    kb = HybridFinancialKB(custom_store_path=tmp_path / "custom_kb.jsonl", persist_custom=True)
    stats = kb.get_kb_stats()

    assert stats["total_documents"] >= 40
    assert stats["curated_baseline_count"] == len(CURATED_FINANCIAL_CORPUS)
    assert stats["lexical_backend"] == "rank_bm25.BM25Okapi"
    assert stats["vector_backend"] in ("faiss.IndexFlatIP", "numpy.FlatIP")
    # faiss-cpu is installed in this workspace, assert real FAISS is active
    assert stats["vector_backend"] == "faiss.IndexFlatIP"
    assert "bge-m3" in stats["embedding_model"].lower()

    # All 8 required financial domains are represented
    cats = {c["category"] for c in stats["categories"]}
    for required_cat in KB_CATEGORIES:
        assert required_cat in cats

    # Every curated document has an immutable SHA-256 digest and SRC-KB-xxx ID
    for doc in CURATED_FINANCIAL_CORPUS:
        assert doc.doc_id.startswith("SRC-KB-")
        assert len(doc.sha256) == 64
        assert doc.as_of_date
        assert doc.authority


def test_hybrid_kb_dual_retrieval_rrf_and_live_ingestion(tmp_path: Path) -> None:
    kb = HybridFinancialKB(custom_store_path=tmp_path / "custom_kb.jsonl", persist_custom=True)

    # Query 1: Tax-Loss Harvesting & 30-day Wash-Sale Rule
    res_tlh = kb.search("税务亏损收割 TLH 30天防洗售 替代ETF", top_k=5)
    assert len(res_tlh["results"]) == 5
    top_ids = [r["doc_id"] for r in res_tlh["results"]]
    assert any(did in ("SRC-KB-035", "SRC-KB-036", "SRC-KB-037") for did in top_ids[:2])
    first = res_tlh["results"][0]
    assert first["citation_tag"] == f"[{first['doc_id']}]"
    assert first["bm25_score"] > 0
    assert isinstance(first["vector_score"], float)
    # Exact RRF formula verification
    expected_rrf = round(1.0 / (60 + first["bm25_rank"]) + 1.0 / (60 + first["vector_rank"]), 6)
    assert abs(first["rrf_score"] - expected_rrf) < 1e-6
    assert res_tlh["metadata"]["vector_backend"] == "faiss.IndexFlatIP"

    # Query 2: Black-Litterman / HRP / CVaR
    res_quant = kb.search("Rockafellar-Uryasev CVaR 尾部风险 线性规划 凸优化", top_k=3)
    assert res_quant["results"][0]["doc_id"] == "SRC-KB-031"

    # Query 3: Regulatory appropriateness C1-C5
    res_reg = kb.search("投资者适当性 C1-C5 权益上限 资管新规 打破刚兑", top_k=3)
    assert any(r["doc_id"] in ("SRC-KB-019", "SRC-KB-020") for r in res_reg["results"][:2])

    # Citation verification
    c_ver = kb.verify_citations([r["citation_tag"] for r in res_tlh["results"]])
    assert c_ver["all_verified"] is True
    assert c_ver["coverage_rate"] == 1.0

    # Live dynamic document ingestion + persistence reload check
    added = kb.add_document(
        title="2026 量子计算主题 ETF 跨境流动性风险指引",
        category="基金ETF与债券分析",
        content="量子计算主题 ETF（代号 QBIT-999）具有极高研发不确定性与 45% 极端波动率，单笔配置上限严控 <= 3% 以防尾部回撤。",
        authority="Aurelia Emerging Tech Risk Desk",
        tags=["QBIT-999", "量子计算", "主题ETF"],
    )
    assert added["doc_id"].startswith("SRC-KB-")
    assert len(added["sha256"]) == 64

    res_new = kb.search("QBIT-999 量子计算 主题ETF 波动率", top_k=3)
    assert res_new["results"][0]["doc_id"] == added["doc_id"]

    # Reload from persisted JSONL and confirm custom doc survives restart
    kb_reloaded = HybridFinancialKB(custom_store_path=tmp_path / "custom_kb.jsonl", persist_custom=True)
    assert kb_reloaded.get_document(added["doc_id"]) is not None


# ============================================================================
# 3. SQLite Long-Term Investor Memory & DPO/GRPO Feedback Loop Tests
# ============================================================================


def test_sqlite_memory_schema_wal_and_idempotent_seeding(tmp_path: Path) -> None:
    db_file = tmp_path / "test_memory.db"
    store = InvestorMemoryStore(db_path=db_file, seed_defaults=True)
    stats1 = store.get_memory_stats()

    assert stats1["journal_mode"] == "wal"
    assert stats1["foreign_keys_enabled"] is True
    assert stats1["table_counts"]["investor_profiles"] == 4
    assert stats1["table_counts"]["risk_posterior_log"] >= 8
    assert stats1["table_counts"]["advisory_memories"] >= 6
    assert stats1["table_counts"]["user_feedback"] == 4

    # Re-initializing on the same DB must be 100% idempotent (zero duplicate rows!)
    store2 = InvestorMemoryStore(db_path=db_file, seed_defaults=True)
    stats2 = store2.get_memory_stats()
    assert stats2["table_counts"] == stats1["table_counts"]

    # Alias lookup works seamlessly for both canonical IDs and frontend persona IDs
    p_lin = store.get_investor_profile("lin_zhixing")
    p_lin_alias = store.get_investor_profile("affluent-growth")
    assert p_lin is not None and p_lin_alias is not None
    assert p_lin["investor_id"] == p_lin_alias["investor_id"] == "lin_zhixing"
    assert p_lin["name_cn"] == "林知行"
    assert abs(p_lin["net_worth_cny"] - (p_lin["total_wealth_cny"] - p_lin["liabilities_cny"])) < 1e-2

    for pid in ("lin_zhixing", "chen_qiming", "zhou_wanqing", "su_yan"):
        ctx = store.get_investor_full_context(pid)
        assert ctx["profile"]["investor_id"] == pid
        assert ctx["latest_risk_posterior"] is not None
        assert len(ctx["advisory_memories"]) >= 1


def test_sqlite_memory_posterior_memory_feedback_and_dpo_export(tmp_path: Path) -> None:
    db_file = tmp_path / "test_memory_ops.db"
    dpo_file = tmp_path / "dpo_pairs.jsonl"
    store = InvestorMemoryStore(db_path=db_file, seed_defaults=True)

    # Log new Bayesian risk posterior update and confirm profile sync
    post = store.log_risk_posterior(
        investor_id="affluent-growth",
        prior_mean=64.0,
        prior_std=4.1,
        posterior_mean=61.5,
        posterior_std=3.4,
        ci_low_90=55.9,
        ci_high_90=67.1,
        panic_propensity=0.20,
        fomo_propensity=0.24,
        evidence_source="q4_stress_reaction",
        notes_cn="面对模拟滞胀测试保持冷静，风险后验小幅收敛。",
    )
    assert post["investor_id"] == "lin_zhixing"
    assert store.get_investor_profile("lin_zhixing")["current_risk_score"] == 61.5

    # Append new CIO advisory memory
    mem = store.add_advisory_memory(
        investor_id="lin_zhixing",
        session_type="committee_decision",
        regime="RECOVERY",
        decision_title="复苏期恢复均衡权益目标权重",
        cio_rationale="HMM 状态切换至 RECOVERY，稳步将权益权重从 56% 回调至目标 64%。",
        portfolio_snapshot={"US_EQ": 0.22, "US_TECH": 0.15},
        citations=["SRC-KB-011", "SRC-KB-029"],
        veto_triggered=False,
    )
    assert mem["memory_id"].startswith("mem-lin_zhixing-")

    # Record corrective user feedback -> automatically builds DPO/GRPO pair
    fb = store.record_user_feedback(
        investor_id="lin_zhixing",
        rating=2,
        prompt_context="我可以把应急资金也买成 3067 港股科技 ETF 吗？",
        original_response="可以，港股科技弹性高，适合放全部闲钱博反弹。",
        correction_text="严禁将 6-12 个月应急资金投入高波动权益 ETF！应急资金应保留在 SGOV 短债与货币增强底层确保流动性安全垫 [SRC-KB-018]。",
        memory_id=mem["memory_id"],
    )
    pair = fb["dpo_pair"]
    assert pair["pair_type"] == "correction_dpo"
    assert "SGOV" in pair["chosen"]
    assert pair["rejected"] == "可以，港股科技弹性高，适合放全部闲钱博反弹。"
    assert pair["reward_chosen"] > pair["reward_rejected"]

    # Export JSONL and verify valid JSON lines ready for Qwen3.5-4B fine-tuning
    exp = store.export_dpo_jsonl(output_path=dpo_file)
    assert dpo_file.exists()
    assert exp["exported_count"] == 5  # 4 seeded + 1 newly recorded
    lines = [json.loads(ln) for ln in dpo_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 5
    for rec in lines:
        for req_field in ("id", "target_model", "prompt", "chosen", "rejected", "reward_delta"):
            assert req_field in rec
        assert rec["reward_delta"] > 0


def test_default_memory_store_persists_in_data_store() -> None:
    store = get_default_memory_store()
    assert DEFAULT_DB_PATH.exists()
    stats = store.get_memory_stats()
    assert stats["table_counts"]["investor_profiles"] >= 4


# ============================================================================
# 4. PyMuPDF + OCR Financial Report Parser & Accounting Validator Tests
# ============================================================================


def test_parser_three_builtin_samples_pass_accounting_gate() -> None:
    samples = list_sample_reports()
    assert len(samples) == 3
    assert {s["sample_id"] for s in samples} == {"moutai_2025", "catl_2025", "apple_fy2025"}

    for sid in ("moutai_2025", "catl_2025", "apple_fy2025"):
        parsed = parse_sample_report(sid)
        m = parsed["metrics"]
        val = parsed["accounting_validation"]

        # All 10 institutional metrics extracted
        for key in (
            "revenue",
            "net_profit",
            "operating_cash_flow",
            "total_assets",
            "total_liabilities",
            "shareholders_equity",
            "roe",
            "debt_to_asset_ratio",
            "gross_margin",
            "free_cash_flow",
        ):
            assert m[key] is not None, f"Missing {key} for {sid}"

        # Strict accounting identity gate passes 100%
        assert val["passed"] is True, f"{sid} failed validation: {val['errors']}"
        assert val["error_count"] == 0
        assert val["audit_score"] >= 90.0

    # Spot check exact Moutai numbers
    mt = parse_sample_report("moutai_2025")
    assert abs(mt["metrics"]["revenue"] - 1741.44) < 1e-2
    assert abs(mt["metrics"]["gross_margin"] - 91.93) < 1e-2
    assert abs(mt["metrics"]["total_assets"] - 2989.45) < 1e-2


def test_parser_real_pymupdf_pdf_generation_and_extraction() -> None:
    for sid in ("moutai_2025", "catl_2025", "apple_fy2025"):
        pdf_bytes = generate_sample_pdf_bytes(sid)
        assert pdf_bytes[:4] == b"%PDF"

        parsed = parse_pdf_bytes(pdf_bytes, filename=f"{sid}.pdf")
        assert parsed["parser_meta"]["page_count"] == 1
        assert parsed["parser_meta"]["extraction_method"].startswith("pymupdf_")
        assert parsed["accounting_validation"]["passed"] is True
        assert parsed["metrics"]["revenue"] is not None
        assert parsed["metrics"]["total_assets"] is not None
        assert parsed["metrics"]["free_cash_flow"] is not None


def test_parser_accounting_gate_catches_ocr_errors_immediately() -> None:
    # Simulate an OCR digit corruption: Total Assets read as 1,989.45 instead of 2,989.45,
    # negative revenue, impossible gross margin > 100%, and FCF > OCF!
    corrupted_text = (
        "测试公司 (000001.SZ) 2025年年度报告摘要\n"
        "营业收入: -500.00 亿元\n"
        "毛利率: 128.50%\n"
        "净利润: 120.00 亿元\n"
        "总资产: 1,989.45 亿元\n"
        "总负债: 568.90 亿元\n"
        "股东权益: 2,420.55 亿元\n"
        "资产负债率: 19.03%\n"
        "ROE: 35.62%\n"
        "经营现金流: 100.00 亿元\n"
        "自由现金流: 250.00 亿元\n"
    )
    parsed = parse_financial_text(corrupted_text)
    val = parsed["accounting_validation"]

    assert val["passed"] is False
    assert val["status"] == "FAILED"
    failed_ids = {c["check_id"] for c in val["checks"] if not c["passed"]}
    assert "BALANCE_SHEET_IDENTITY" in failed_ids
    assert "NON_NEGATIVE_REVENUE" in failed_ids
    assert "MARGIN_CONSISTENCY" in failed_ids
    assert "DEBT_RATIO_CONSISTENCY" in failed_ids
    assert "CASH_FLOW_HIERARCHY" in failed_ids


def test_parser_pluggable_ocr_fallback_on_image_only_pdf() -> None:
    # Create a scanned/blank-text PDF page (0 selectable text chars)
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.draw_rect(fitz.Rect(20, 20, 380, 280), color=(0.2, 0.2, 0.2))
    scanned_pdf = doc.tobytes()
    doc.close()

    # Inject pluggable OCR adapter returning a valid statement (verifies OCR trigger path without slow image OCR)
    mock_ocr = CustomCallableOCRAdapter(
        fn=lambda _img_bytes: SAMPLE_REPORTS["catl_2025"]["text"],
        engine_name="MockRapidOCR",
    )
    parser = FinancialReportParser(ocr_adapter=mock_ocr)
    parsed = parser.parse_pdf_bytes(scanned_pdf, filename="scanned_catl.pdf")

    assert parsed["parser_meta"]["ocr_used"] is True
    assert parsed["parser_meta"]["extraction_method"] == "pymupdf_ocr_fallback"
    assert parsed["parser_meta"]["ocr_engine"] == "MockRapidOCR"
    assert parsed["accounting_validation"]["passed"] is True
    assert abs(parsed["metrics"]["revenue"] - 3920.80) < 1e-2

    # Also verify real RapidOCRAdapter detects rapidocr_onnxruntime availability cleanly
    rapid = RapidOCRAdapter()
    assert rapid.is_available() is True


def test_parser_pdf_file_from_disk_and_table_extraction(tmp_path: Path) -> None:
    from backend.parser.report_parser import parse_pdf_file

    pdf_file = tmp_path / "apple_fy2025.pdf"
    pdf_file.write_bytes(generate_sample_pdf_bytes("apple_fy2025"))

    parsed = parse_pdf_file(pdf_file)
    assert parsed["filename"] == "apple_fy2025.pdf"
    assert parsed["currency"] == "USD"
    assert parsed["accounting_validation"]["passed"] is True
    assert abs(parsed["metrics"]["revenue"] - 4128.50) < 1e-2
    assert abs(parsed["metrics"]["total_assets"] - 3682.40) < 1e-2
    assert abs(parsed["metrics"]["shareholders_equity"] - 686.20) < 1e-2
    assert abs(parsed["metrics"]["free_cash_flow"] - 1115.20) < 1e-2
