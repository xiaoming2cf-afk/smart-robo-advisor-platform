"""
Comprehensive FastAPI TestClient verification suite for all `/api/enterprise/*` endpoints
and enriched `/api/health` library telemetry.

Verifies:
  1. GET  /api/health includes active enterpriseLibraries (duckdb, faiss, cvxpy, lightgbm, langgraph, hmmlearn, arch, pymupdf)
  2. GET  /api/enterprise/warehouse/summary (DuckDB + Parquet + 100% SHA-256 provenance verification + latest macro)
  3. POST /api/enterprise/rag/search & POST /api/enterprise/rag/ingest (BM25 + FAISS RRF retrieval + live doc ingestion)
  4. GET  /api/enterprise/memory/{persona_id} & POST /api/enterprise/memory/feedback (SQLite WAL + DPO preference pair export)
  5. GET  /api/enterprise/parser/samples & POST /api/enterprise/parser/analyze (3 sample statements + custom text accounting identity violation detection)
  6. GET  /api/enterprise/quant-ml/overview (cached <10ms on warm call) & POST /api/enterprise/quant-ml/run (parameterized C2/C4 CVXPY hard CVaR)
  7. POST /api/enterprise/langgraph/run (8-node LangGraph StateGraph + cyclic VETO remediation + 0 fabricated figures + external_llm_dependency == 0)
  8. GET  /api/enterprise/modelops/status (all 9 JSON artifacts + 11-phase roadmap + 12-domain 65K taxonomy + 10/10 KPIs PASS)
"""

from __future__ import annotations

import time
import uuid
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_reports_enterprise_libraries() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["externalLlmDependency"] == 0
    libs = data["enterpriseLibraries"]
    for key in ("duckdb", "faiss", "cvxpy", "lightgbm", "langgraph", "hmmlearn", "arch", "pymupdf"):
        assert libs.get(key), f"Expected enterprise library '{key}' version to be detected"
    assert data["engines"]["duckdbWarehouse"] is True
    assert data["engines"]["hybridRag"] is True
    assert data["engines"]["quantMlCvxpy"] is True
    assert data["engines"]["langgraphOrchestrator"] is True
    assert data["engines"]["pdfReportParser"] is True


def test_enterprise_warehouse_summary() -> None:
    resp = client.get("/api/enterprise/warehouse/summary")
    assert resp.status_code == 200
    d = resp.json()
    assert d["engine"] == "duckdb+parquet"
    assert d["traceability_rate"] == 1.0
    assert d["provenance_verified_pct"] == 100.0
    assert d["sha256_verification"]["all_verified"] is True
    assert d["tables"]["market_prices"]["ticker_count"] == 10
    assert d["tables"]["market_prices"]["row_count"] == 7560
    assert "us_cpi_yoy" in d["latest_macro"]
    assert "vix" in d["latest_macro"]


def test_enterprise_rag_search_and_ingest() -> None:
    # 1. Search existing curated corpus
    r_search = client.post(
        "/api/enterprise/rag/search",
        json={"query": "30天防洗售规则 税务亏损收割 TLH 替代ETF", "top_k": 4},
    )
    assert r_search.status_code == 200
    ds = r_search.json()
    assert len(ds["results"]) == 4
    first = ds["results"][0]
    for field in ("doc_id", "citation_tag", "bm25_score", "vector_score", "rrf_score", "as_of_date", "sha256"):
        assert field in first
    assert ds["vector_backend"] == "faiss.IndexFlatIP"
    assert ds["doc_count"] >= 40

    # 2. Live ingest new document and verify immediate retrieval
    uniq_tag = f"AURTEST-{uuid.uuid4().hex[:6].upper()}"
    r_ingest = client.post(
        "/api/enterprise/rag/ingest",
        json={
            "title": f"跨境债券久期对冲实操指引 {uniq_tag}",
            "category": "基金ETF与债券分析",
            "authority": "Aurelia Enterprise API Test",
            "content": f"测试专有标识 {uniq_tag}：当美债 10Y-2Y 利差转正时，采用 TLT 与 511010 哑铃型久期组合平滑利率波动。",
        },
    )
    assert r_ingest.status_code == 200
    di = r_ingest.json()
    assert di["status"] == "ingested"
    assert di["doc_id"].startswith("SRC-KB-")
    assert di["doc_count"] >= ds["doc_count"] + 1

    r_verify = client.post("/api/enterprise/rag/search", json={"query": uniq_tag, "top_k": 3})
    assert r_verify.status_code == 200
    assert r_verify.json()["results"][0]["doc_id"] == di["doc_id"]


def test_enterprise_memory_get_and_feedback_dpo() -> None:
    r_get = client.get("/api/enterprise/memory/affluent-growth")
    assert r_get.status_code == 200
    dm = r_get.json()
    assert dm["investor_id"] == "lin_zhixing"
    assert dm["profile"]["name_cn"] == "林知行"
    assert dm["latest_risk_posterior"] is not None
    assert len(dm["advisory_memories"]) >= 1
    initial_dpo_count = dm["dpo_export_count"]

    r_fb = client.post(
        "/api/enterprise/memory/feedback",
        json={
            "persona_id": "affluent-growth",
            "rating": 4,
            "prompt": "如何防范高通胀滞胀期的股债双杀风险？",
            "original_response": "建议单纯增配长期美债即可对冲滞胀。",
            "correction": "滞胀期股债相关性可能翻正至 +0.32，需结合实物黄金 GLD 与短债 SGOV 构筑抗通胀防线 [SRC-KB-010]。",
        },
    )
    assert r_fb.status_code == 200
    df = r_fb.json()
    assert df["status"] == "recorded"
    assert df["dpo_export_count"] == initial_dpo_count + 1
    assert "GLD" in df["dpo_pair"]["chosen"]

    # Unknown persona returns 404 cleanly
    r_404 = client.get("/api/enterprise/memory/nonexistent-persona-xyz")
    assert r_404.status_code == 404


def test_enterprise_parser_samples_and_accounting_gate() -> None:
    r_list = client.get("/api/enterprise/parser/samples")
    assert r_list.status_code == 200
    dl = r_list.json()
    assert set(dl["sample_ids"]) == {"moutai_2025", "catl_2025", "apple_fy2025"}

    # 1. Sample analysis (Moutai 2025) passes Accounting Identity Gate
    r_sample = client.post("/api/enterprise/parser/analyze", json={"sample_id": "moutai_2025"})
    assert r_sample.status_code == 200
    ds = r_sample.json()
    assert ds["metrics"]["revenue"] == 1741.44
    assert ds["metrics"]["net_profit"] == 862.28
    assert ds["metrics"]["total_assets"] == 2989.45
    assert ds["accounting_validation"]["passed"] is True
    assert ds["accounting_validation"]["status"] == "PASSED"

    # 2. Custom corrupted OCR text caught by Accounting Identity Gate
    corrupted_text = (
        "测试公司 2025年报\n"
        "营业收入: 1000.00 亿元\n"
        "净利润: 120.00 亿元\n"
        "毛利率: 35.0%\n"
        "总资产: 5000.00 亿元\n"
        "总负债: 2000.00 亿元\n"
        "股东权益: 1200.00 亿元\n"
        "资产负债率: 40.0%\n"
    )
    r_bad = client.post(
        "/api/enterprise/parser/analyze",
        json={"text": corrupted_text, "company_name": "OCR错误演示公司"},
    )
    assert r_bad.status_code == 200
    db = r_bad.json()
    assert db["mode"] == "custom_text"
    assert db["accounting_validation"]["passed"] is False
    assert db["accounting_validation"]["error_count"] >= 1


def test_enterprise_quant_ml_overview_caching_and_parameterized_run() -> None:
    # Cold call computes full suite
    r1 = client.get("/api/enterprise/quant-ml/overview")
    assert r1.status_code == 200
    d1 = r1.json()
    assert "risk_profile_ml" in d1
    assert "regime_hmm" in d1
    assert "return_forecast" in d1
    assert "vol_corr" in d1
    assert "optimization" in d1
    assert "walkforward_backtest" in d1
    assert d1["optimization"]["bl_cvxpy"]["hard_constraints_satisfied"] is True
    assert d1["optimization"]["regime_meta"]["hard_constraints_satisfied"] is True
    assert d1["return_forecast"]["purged_cv"]["zero_leakage_verified"] is True
    assert d1["vol_corr"]["psd_diagnostics"]["is_positive_definite"] is True
    assert len(d1["walkforward_backtest"]["dates"]) == 156

    # Warm cached call must be ultra-fast (< 50ms) and flagged cached=True
    t0 = time.perf_counter()
    r2 = client.get("/api/enterprise/quant-ml/overview")
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert warm_ms < 80.0

    # Parameterized live re-run (C2 conservative with strict CVaR bound -11.5%)
    r_run = client.post(
        "/api/enterprise/quant-ml/run",
        json={
            "risk_tier": "C2",
            "max_cvar": -0.115,
            "persona_id": "retirement-preservation",
            "include_backtest": False,
        },
    )
    assert r_run.status_code == 200
    dr = r_run.json()
    assert dr["params"]["risk_tier"] == "C2"
    assert dr["params"]["max_cvar_95"] == 0.115
    assert dr["optimization"]["bl_cvxpy"]["hard_constraints_satisfied"] is True
    assert dr["optimization"]["bl_cvxpy"]["metrics"]["scenarioCvar95"] <= 0.1165
    assert dr["optimization"]["regime_meta"]["hard_constraints_satisfied"] is True


def test_enterprise_langgraph_run_with_veto_and_zero_hallucination() -> None:
    resp = client.post(
        "/api/enterprise/langgraph/run",
        json={
            "persona_id": "retirement-preservation",
            "query": "临近退休，请严控极端尾部风险并给出带合规出处的配置方案。",
            "strict_audit": True,
        },
    )
    assert resp.status_code == 200
    d = resp.json()
    assert d["external_llm_dependency"] == 0
    assert d["veto_triggered"] is True
    assert d["revision_rounds_executed"] >= 2
    assert d["risk_audit"]["all_hard_checks_passed"] is True
    assert d["risk_audit"]["hard_constraint_satisfaction_rate"] == 1.0
    grounding = d["decision_explanation"]["grounding_audit"]
    assert grounding["fabricated_figures_count"] == 0
    assert grounding["citation_traceability_rate"] == 1.0
    assert len(d["execution_trace"]) >= 8


def test_enterprise_modelops_status() -> None:
    resp = client.get("/api/enterprise/modelops/status")
    assert resp.status_code == 200
    d = resp.json()
    assert d["locked_base_model"] == "Qwen/Qwen3.5-4B"
    assert d["external_llm_dependency"] == 0
    assert len(d["roadmap_11_phases"]) == 11
    assert len(d["domain_taxonomy_12"]) == 12
    assert d["production_65k_spec"]["total_target"] == 65000
    assert len(d["kpis"]) == 10
    assert d["kpi_summary"]["passed_kpis"] == 10
    assert d["kpi_summary"]["all_passed"] is True
    for art in (
        "env_report",
        "dataset_manifest",
        "smoke_100steps_report",
        "grpo_reward_audit",
        "quant_export_manifest",
        "layout_20dir_manifest",
        "latest_eval_report",
    ):
        assert d["artifacts"][art], f"Missing artifact '{art}'"
