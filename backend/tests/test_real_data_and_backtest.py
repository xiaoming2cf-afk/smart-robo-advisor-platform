"""
Pytest Verification Suite for Sol-Data (`sources` stage):
  1. Read-only source inventory (`来源登记.csv`) & `1970-01-01` bad-row isolation
  2. Curated real financial Parquet tables with full 13-field provenance schema
     - US 10Y-2Y Treasury spread (5,003 common dates, 2006-01-03: 3 bp, 2006-01-04: 5 bp)
     - SPX.GI clean derived table (rebuilt from F-drive original workbook)
     - VIX clean derived table (rebuilt from D-drive CSV, SPY!=VOO & EFA!=IEFA distinct)
     - E-drive non-financial workbook null preservation
     - C-drive archive excluded from training samples
     - 510300 & 511010 ETF metadata & secondary/primary redemption distinction
  3. Walk-forward backtest reconciliation (`abs(prod(1 + net_ret) - nav_end / nav_start) < 1e-10`)
     & no TER double-deduction flag (`apply_ter_drag=False`)
  4. Parser honesty (`inputSourceKind`: `uploaded_file` | `pasted_text` | `builtin_demo`) + page locators
  5. Hybrid RAG honesty (`active_retriever`, `bgem3_loaded`, `dense_encoder`, `fallback_reason`)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from backend.parser.report_parser import (
    SAMPLE_REPORTS,
    CustomCallableOCRAdapter,
    FinancialReportParser,
    generate_sample_pdf_bytes,
    parse_financial_text,
    parse_pdf_bytes,
    parse_pdf_file,
    parse_sample_report,
)
from backend.quant_ml.walkforward_backtest import run_walkforward_backtest
from backend.rag.hybrid_kb import HybridFinancialKB
from backend.warehouse.real_data_pipeline import (
    CN_ETF_FACTSHEET_META,
    DEFAULT_CURATED_DIR,
    DEFAULT_EVIDENCE_DIR,
    PROVENANCE_13_FIELDS,
    SOURCE_REGISTRY_COLUMNS,
    SRC_D_RAW_CLOSE,
    SRC_E_NONFIN,
    SRC_E_SPX_BAD,
    SRC_E_US2Y,
    SRC_E_US10Y,
    SRC_E_VIX_BAD,
    SRC_F_GLOBAL_IDX,
    build_clean_spx_derived_table,
    build_clean_vix_derived_table,
    build_us_treasury_spread_table,
    fetch_cn_etf_market_and_factsheet,
    inspect_nonfinancial_workbook,
)


# ============================================================================
# 1. Curated Real Financial Data & 13-Field Provenance Tests
# ============================================================================


@pytest.mark.skipif(not (SRC_E_US2Y.exists() and SRC_E_US10Y.exists()), reason="E-drive Treasury sources missing")
def test_us_treasury_spread_exact_join_and_spot_checks(tmp_path: Path) -> None:
    out_pq = tmp_path / "ust_2y_10y.parquet"
    info = build_us_treasury_spread_table(SRC_E_US2Y, SRC_E_US10Y, output_parquet=out_pq)

    assert out_pq.exists()
    assert info["row_count"] == 5003
    assert info["date_start"] == "2006-01-03"
    assert info["date_end"] == "2025-12-31"
    assert info["spot_checks"]["2006-01-03"]["passed"] is True
    assert info["spot_checks"]["2006-01-03"]["spread_bp"] == 3.0
    assert info["spot_checks"]["2006-01-04"]["passed"] is True
    assert info["spot_checks"]["2006-01-04"]["spread_bp"] == 5.0

    df = pq.read_table(out_pq).to_pandas()
    assert len(df) == 5003
    for col in PROVENANCE_13_FIELDS:
        assert col in df.columns, f"Missing required provenance field: {col}"
        assert df[col].notna().all(), f"Null values in provenance field: {col}"

    # Verify exact arithmetic across all 5,003 rows
    diff = np.abs((df["ten_year_pct"] - df["two_year_pct"]) * 100.0 - df["spread_bp"])
    assert float(diff.max()) < 1e-3


@pytest.mark.skipif(not SRC_F_GLOBAL_IDX.exists(), reason="F-drive global index workbook missing")
def test_spx_gi_clean_rebuild_has_zero_1970_dates(tmp_path: Path) -> None:
    out_pq = tmp_path / "spx_gi.parquet"
    info = build_clean_spx_derived_table(SRC_F_GLOBAL_IDX, output_parquet=out_pq)
    df = pq.read_table(out_pq).to_pandas()

    assert info["row_count"] >= 6000
    assert not (df["observedAt"] == "1970-01-01").any()
    assert df["instrumentId"].eq("SPX.GI").all()
    for col in PROVENANCE_13_FIELDS:
        assert col in df.columns


@pytest.mark.skipif(not SRC_D_RAW_CLOSE.exists(), reason="D-drive raw_daily_close.csv missing")
def test_vix_clean_rebuild_keeps_distinct_tickers(tmp_path: Path) -> None:
    out_pq = tmp_path / "vix.parquet"
    info = build_clean_vix_derived_table(SRC_D_RAW_CLOSE, output_parquet=out_pq)
    df = pq.read_table(out_pq).to_pandas()

    assert info["row_count"] >= 3600
    assert info["distinct_ticker_checks"]["has_SPY_distinct_from_VOO"] is True
    assert info["distinct_ticker_checks"]["has_EFA_distinct_from_IEFA"] is True
    assert not (df["observedAt"] == "1970-01-01").any()
    assert df["instrumentId"].eq("^VIX").all()
    for col in PROVENANCE_13_FIELDS:
        assert col in df.columns


@pytest.mark.skipif(not SRC_E_NONFIN.exists(), reason="E-drive non-financial workbook missing")
def test_nonfinancial_workbook_preserves_nulls() -> None:
    info = inspect_nonfinancial_workbook(SRC_E_NONFIN)
    assert info["exists"] is True
    assert info["null_policy"] == "preserved_raw_never_zero_filled_or_backfilled"
    # 2024 is complete (5,209 rows, 0 nulls)
    assert info["year_stats"]["2024"]["row_count"] == 5209
    assert info["year_stats"]["2024"]["null_counts_preserved"] == {}
    # 2021/2023/2025 total assets & debt ratio nulls MUST be preserved (not zero-filled!)
    assert info["year_stats"]["2021"]["null_counts_preserved"]["总资产(亿元)"] == info["year_stats"]["2021"]["row_count"]
    assert info["year_stats"]["2025"]["null_counts_preserved"]["总资产(亿元)"] == info["year_stats"]["2025"]["row_count"]


def test_cn_etf_factsheet_offline_never_fabricates(tmp_path: Path) -> None:
    pq_out = tmp_path / "etfs.parquet"
    js_out = tmp_path / "etfs.json"
    res = fetch_cn_etf_market_and_factsheet(
        symbols=("510300", "511010"),
        output_parquet=pq_out,
        output_json=js_out,
        allow_network=False,
    )
    assert res["total_rows"] == 0
    for sym in ("510300", "511010"):
        m = res["symbols"][sym]
        assert m["sourceKind"] == "unavailable_offline"
        assert m["currency"] == "CNY"
        assert "SSE" in m["exchange"]
        assert "SECONDARY_PRICE_DIFFERS" in m["secondary_vs_primary_note"]
        assert m["total_ter_pct"] == CN_ETF_FACTSHEET_META[sym]["total_ter_pct"]
    df = pq.read_table(pq_out).to_pandas()
    assert len(df) == 0


def test_generated_evidence_files_if_present() -> None:
    reg_csv = DEFAULT_EVIDENCE_DIR / "来源登记.csv"
    recon_csv = DEFAULT_EVIDENCE_DIR / "回测对账.csv"
    ust_pq = DEFAULT_CURATED_DIR / "美国国债收益率（2年期与10年期）.parquet"

    if reg_csv.exists():
        with reg_csv.open("r", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) >= 10
        assert tuple(rows[0].keys()) == SOURCE_REGISTRY_COLUMNS
        # Confirm 1970-bad E-drive files are explicitly quarantined
        ids = {r["sourceId"]: r for r in rows}
        assert ids["SRC-E-SPX-RAW-CORRUPT"]["sourceKind"] == "raw_corrupted_isolated"
        assert ids["SRC-E-VIX-RAW-CORRUPT"]["sourceKind"] == "raw_corrupted_isolated"
        # Confirm C-drive archive is NEVER marked as training data
        for cid in ("SRC-C-ARCHIVE-STOCK", "SRC-C-ARCHIVE-FOREX", "SRC-C-ARCHIVE-BOND"):
            if cid in ids:
                assert ids[cid]["sourceKind"] == "reference_archive_not_training"

    if ust_pq.exists():
        df_ust = pq.read_table(ust_pq).to_pandas()
        assert len(df_ust) == 5003
        for col in PROVENANCE_13_FIELDS:
            assert col in df_ust.columns

    if recon_csv.exists():
        df_recon = pd.read_csv(recon_csv)
        assert len(df_recon) == 156 * 4
        assert float(df_recon["period_identity_err"].max()) < 1e-9


# ============================================================================
# 2. Walk-Forward Backtest Reconciliation Tests
# ============================================================================


def test_walkforward_backtest_strict_nav_return_reconciliation() -> None:
    res = run_walkforward_backtest(
        risk_dna_score=64.0,
        oos_weeks=104,
        rebalance_freq_weeks=4,
        include_reconciliation_ledger=True,
    )
    assert res["config"]["reconciliation_all_passed"] is True
    assert res["config"]["ter_deducted_externally"] is True

    for sid, audit in res["reconciliation_audit"].items():
        # After fix: compounded net returns MUST equal nav_end / nav_start to < 1e-10
        assert audit["reconciled"] is True, f"{sid} failed reconciliation: {audit}"
        assert audit["abs_reconciliation_error"] < 1e-10
        # Old bug MUST be measurably nonzero (proving the fix repaired a real discrepancy!)
        assert audit["legacy_vs_true_nav_error"] > 1e-4, f"Expected legacy bug discrepancy for {sid}"

    # Verify ledger arithmetic row-by-row
    ledger = res["reconciliation_ledger"]
    assert len(ledger) == 104 * 4
    for row in ledger:
        assert row["period_identity_err"] < 1e-12
        assert row["ext_cashflow"] == 0.0


def test_walkforward_backtest_no_ter_double_deduction() -> None:
    res_gross = run_walkforward_backtest(risk_dna_score=64.0, oos_weeks=52, apply_ter_drag=True)
    res_net = run_walkforward_backtest(risk_dna_score=64.0, oos_weeks=52, apply_ter_drag=False)

    assert res_gross["config"]["ter_deducted_externally"] is True
    assert res_net["config"]["ter_deducted_externally"] is False
    # Net-of-fee NAV inputs (apply_ter_drag=False) must NOT suffer extra TER deduction!
    for s_g, s_n in zip(res_gross["strategies"], res_net["strategies"]):
        assert s_n["total_return"] > s_g["total_return"]


# ============================================================================
# 3. Parser Input Source Kind & Page Locator Honesty Tests
# ============================================================================


def test_parser_distinguishes_uploaded_pasted_and_builtin_demo(tmp_path: Path) -> None:
    # 1. Built-in demo sample
    demo = parse_sample_report("moutai_2025")
    assert demo["inputSourceKind"] == "builtin_demo"
    assert demo["is_demo_sample"] is True
    assert demo["parser_meta"]["input_source_kind"] == "builtin_demo"
    assert demo["metric_provenance"]["revenue"]["page"] == 1
    assert "1,741.44" in demo["metric_provenance"]["revenue"]["snippet"]

    # 2. Pasted raw text
    pasted = parse_financial_text(SAMPLE_REPORTS["catl_2025"]["text"])
    assert pasted["inputSourceKind"] == "pasted_text"
    assert pasted["is_demo_sample"] is False
    assert pasted["source_file_path"] is None

    # 3. Uploaded PDF bytes (multi-page PDF test for exact page locator!)
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((42, 60), "Test Corp (000001.SZ) 2025 Annual Summary\nCurrency: CNY\nTotal Assets: 100.00\nTotal Liabilities: 40.00\nShareholders' Equity: 60.00", fontsize=11)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((42, 60), "Total Revenue: 80.00\nNet Profit: 12.00\nOperating Cash Flow: 15.00\nFree Cash Flow: 10.00\nGross Margin: 35.0%", fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()

    pdf_file = tmp_path / "real_test_2page.pdf"
    pdf_file.write_bytes(pdf_bytes)

    parsed_file = parse_pdf_file(pdf_file)
    assert parsed_file["inputSourceKind"] == "uploaded_file"
    assert parsed_file["is_demo_sample"] is False
    assert parsed_file["source_file_path"] == str(pdf_file.resolve())
    assert parsed_file["parser_meta"]["page_count"] == 2
    assert parsed_file["metric_provenance"]["total_assets"]["page"] == 1
    assert parsed_file["metric_provenance"]["revenue"]["page"] == 2
    assert parsed_file["metric_provenance"]["free_cash_flow"]["page"] == 2
    assert len(parsed_file["page_locators"]) == 2

    # 4. Scanned PDF OCR fallback still marks uploaded_file & ocr_used=True per page
    doc_img = fitz.open()
    doc_img.new_page(width=400, height=300)
    scanned_bytes = doc_img.tobytes()
    doc_img.close()
    mock_ocr = CustomCallableOCRAdapter(lambda _b: SAMPLE_REPORTS["apple_fy2025"]["text"], engine_name="MockOCR")
    res_ocr = FinancialReportParser(ocr_adapter=mock_ocr).parse_pdf_bytes(scanned_bytes, filename="scan.pdf")
    assert res_ocr["inputSourceKind"] == "uploaded_file"
    assert res_ocr["parser_meta"]["ocr_used"] is True
    assert res_ocr["page_locators"][0]["ocr_used"] is True


# ============================================================================
# 4. Hybrid RAG Honesty Tests (never falsely claims BGE-M3 when LSA active)
# ============================================================================


def test_hybrid_kb_honestly_reports_lsa_fallback(tmp_path: Path) -> None:
    kb = HybridFinancialKB(custom_store_path=tmp_path / "kb.jsonl", persist_custom=False, bge_model_path=None)
    stats = kb.get_kb_stats()

    assert stats["bgem3_loaded"] is False
    assert stats["active_retriever"] == "bm25_plus_lsa_faiss"
    assert stats["dense_encoder"] == "tfidf_char_wb_svd_lsa"
    assert stats["fallback_reason"] is not None
    assert "not loaded" in stats["embedding_model"].lower()

    res = kb.search("美债 10Y-2Y 收益率曲线倒挂", top_k=3)
    meta = res["metadata"]
    assert meta["bgem3_loaded"] is False
    assert meta["active_retriever"] == "bm25_plus_lsa_faiss"
    assert meta["dense_encoder"] == "tfidf_char_wb_svd_lsa"
    assert meta["fallback_reason"] is not None
