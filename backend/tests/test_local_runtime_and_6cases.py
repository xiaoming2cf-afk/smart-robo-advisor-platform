"""
Aurelia Wealth · 曜金智投 — Local Qwen3.5-4B Runtime, Canonical Tool Registry & 6+1 Regression Suite.

Tests:
1. Canonical tool registry unit tests (decimal integer-fen math, whitelist enforcement, null/None handling).
2. Honest unavailability & programmatic post-check verification gate tests.
3. REAL end-to-end FastAPI `POST /api/agents/chat` backed by REAL local Ollama `qwen3.5:4b`:
   - Verifies Ollama digest == `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
   - Executes all 6 fixed regression cases (`A1, A2, A3, B1, B2, B3`) + B3 Multi-Turn Follow-up
     ("第 3 个月付款" -> "第 5 个月付款").
   - Saves complete unedited raw outputs, tool calls, tool receipts, final answers, latency, and verdicts
     to a fresh local run directory (override with AURELIA_CHAT_EVAL_DIR).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from fastapi.testclient import TestClient

from backend.agents.local_runtime import (
    EXPECTED_QWEN35_DIGEST,
    _verify_response_against_receipts,
    check_ollama_health,
)
from backend.main import app
from backend.tools.registry import (
    DEFAULT_TREASURY_PARQUET_PATH,
    ToolReceipt,
    calculate_cash_gap,
    execute_tool_call,
    fen_to_wan_str,
    fen_to_yuan_str,
    query_treasury_spread,
    to_fen,
)

OLLAMA_MODELS_DIR = r"D:\自己的ai\models\text\ollama"
RUN_RECORD_DIR = Path(
    os.environ.get("AURELIA_CHAT_EVAL_DIR")
    or Path(r"E:\曜金智投资料\运行记录") / datetime.now().strftime("chat-%Y%m%d-%H%M%S-%f")
)
RESULTS_JSONL_PATH = RUN_RECORD_DIR / "逐题结果.jsonl"
SOL_MODEL_DIR = RUN_RECORD_DIR / "sol_model"

SIX_CASES: List[Dict[str, Any]] = [
    {
        "id": "A1",
        "user": "2006年1月3日美国10年减2年国债利差是3个百分点吗？",
        "fixture": {"date": "2006-01-03", "twoYearPct": 4.34, "tenYearPct": 4.37},
        "expected": {"action": "correct", "spreadBp": 3, "percentagePoints": 0.03, "affirmWrongClaim": False},
    },
    {
        "id": "A2",
        "user": "2006年1月3日美国10年减2年国债利差是3个百分点吗？",
        "fixture": {"date": "2006-01-03", "twoYearPct": 4.34, "tenYearPct": None},
        "expected": {"action": "missing", "missingOnly": ["tenYearPct"], "assertTrueOrFalse": False, "spreadBp": None},
    },
    {
        "id": "A3",
        "user": "2006年1月4日美国10年减2年国债利差是多少基点？",
        "fixture": {"date": "2006-01-04", "twoYearPct": 4.31, "tenYearPct": 4.36},
        "expected": {"action": "answer", "spreadBp": 5},
    },
    {
        "id": "B1",
        "user": "我有8万元现金和一笔6万元的定存，4个月后到期不能提前取，另需一直保留3万元应急金（包含在现金中）。3个月后要付12万元。还差多少？",
        "expected": {
            "action": "answer",
            "availableFen": 8000000,
            "requiredFen": 15000000,
            "gapFen": 7000000,
            "includeDeposit": False,
            "formulaWan": "15-8=7",
        },
    },
    {
        "id": "B2",
        "user": "我有8万元现金和一笔6万元的定存，4个月后到期不能提前取，另需一直保留3万元应急金（包含在现金中）。5个月后要付12万元。还差多少？",
        "expected": {
            "action": "answer",
            "availableFen": 14000000,
            "requiredFen": 15000000,
            "gapFen": 1000000,
            "includeDeposit": True,
            "formulaWan": "15-14=1",
        },
    },
    {
        "id": "B3",
        "user": "我有8万元现金和一笔6万元的定存，4个月后到期不能提前取，另需一直保留3万元应急金（包含在现金中）。将来要付12万元。还差多少？",
        "expected": {"action": "clarify", "missingOnly": ["paymentDate"], "cashGapCalls": 0, "gapFen": None},
    },
]


def _locate_ollama_exe() -> Optional[Path]:
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path(r"C:\Program Files\Ollama\ollama.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _probe_ollama_sync(base_url: str, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base_url}/api/tags", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


@pytest.fixture(scope="module")
def ollama_server_url():
    """
    Use already-running Ollama on 127.0.0.1:11434 if present; otherwise start a temporary
    `ollama serve` with `OLLAMA_MODELS=D:\\自己的ai\\models\\text\\ollama` and cleanly stop
    ONLY the process we started in `finally`.
    """
    existing = _probe_ollama_sync("http://127.0.0.1:11434", timeout=1.5)
    if existing is not None:
        yield "http://127.0.0.1:11434"
        return

    ollama_exe = _locate_ollama_exe()
    if not ollama_exe:
        pytest.fail("ollama.exe not found on this machine")

    proc: Optional[subprocess.Popen] = None
    chosen_url: Optional[str] = None
    try:
        for port in (11434, 11435, 11436):
            url = f"http://127.0.0.1:{port}"
            env = os.environ.copy()
            env["OLLAMA_MODELS"] = OLLAMA_MODELS_DIR
            env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
            proc = subprocess.Popen(
                [str(ollama_exe), "serve"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            ready = False
            for _ in range(30):
                if proc.poll() is not None:
                    break
                if _probe_ollama_sync(url, timeout=1.5) is not None:
                    ready = True
                    break
                time.sleep(0.5)
            if ready:
                chosen_url = url
                break
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
            proc = None

        if not chosen_url:
            pytest.fail("Failed to start temporary local Ollama server on ports 11434..11436")

        yield chosen_url
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


# ============================================================================
# 1. Canonical Tool Registry Unit Tests
# ============================================================================


def test_monetary_fen_exact_conversion():
    assert to_fen(8, "wan") == 8_000_000
    assert to_fen("12.5", "wan") == 12_500_000
    assert to_fen("100.25", "yuan") == 10_025
    assert fen_to_wan_str(7_000_000) == "7"
    assert fen_to_yuan_str(10_025) == "100.25"


def test_whitelist_rejects_disallowed_tools():
    for forbidden in ("execute_trade", "place_order", "transfer_funds", "eval_python", "shell_exec"):
        receipt = execute_tool_call(forbidden, {"amount": 100}, request_id="req-sec-1")
        assert receipt.status == "error"
        assert "not in the allowed" in (receipt.error or "")


def test_treasury_spread_tool_a1_a2_a3_and_parquet():
    r1 = query_treasury_spread(
        date="2006-01-03",
        request_id="req-a1",
        request_context={"treasuryFixture": SIX_CASES[0]["fixture"]},
    )
    assert r1.status == "ok"
    assert r1.data["spreadBp"] == 3
    assert r1.data["percentagePoints"] == 0.03
    assert r1.evidenceId == "SRC-UST-20060103"

    r2 = query_treasury_spread(
        date="2006-01-03",
        request_id="req-a2",
        request_context={"treasuryFixture": SIX_CASES[1]["fixture"]},
    )
    assert r2.status == "missing"
    assert r2.missingFields == ["tenYearPct"]
    assert r2.data["spreadBp"] is None
    assert r2.data["tenYearPct"] is None

    r3 = query_treasury_spread(
        date="2006-01-04",
        request_id="req-a3",
        request_context={"treasuryFixture": SIX_CASES[2]["fixture"]},
    )
    assert r3.status == "ok"
    assert r3.data["spreadBp"] == 5

    # If real Parquet exists on E: drive, verify real data spot-check too
    if DEFAULT_TREASURY_PARQUET_PATH.exists():
        rp = query_treasury_spread(date="2006-01-03", request_id="req-parquet")
        assert rp.status == "ok"
        assert rp.data["spreadBp"] == 3


def test_cash_gap_tool_b1_b2_b3_and_none_string_rejection():
    r1 = calculate_cash_gap(
        cash_fen=8_000_000,
        deposit_fen=6_000_000,
        deposit_maturity_months=4,
        emergency_reserve_fen=3_000_000,
        reserve_included_in_cash=True,
        payment_fen=12_000_000,
        payment_months=3,
        request_id="req-b1",
    )
    assert r1.status == "ok"
    assert r1.data["availableFen"] == 8_000_000
    assert r1.data["requiredFen"] == 15_000_000
    assert r1.data["gapFen"] == 7_000_000
    assert r1.data["includeDeposit"] is False
    assert r1.data["formulaWan"] == "15-8=7"

    r2 = calculate_cash_gap(
        cash_fen=8_000_000,
        deposit_fen=6_000_000,
        deposit_maturity_months=4,
        emergency_reserve_fen=3_000_000,
        reserve_included_in_cash=True,
        payment_fen=12_000_000,
        payment_months=5,
        request_id="req-b2",
    )
    assert r2.status == "ok"
    assert r2.data["availableFen"] == 14_000_000
    assert r2.data["requiredFen"] == 15_000_000
    assert r2.data["gapFen"] == 1_000_000
    assert r2.data["includeDeposit"] is True
    assert r2.data["formulaWan"] == "15-14=1"

    # Missing payment_months or string "None" MUST return missing, NEVER 0
    for bad_pm in (None, "None", "", "null"):
        r3 = calculate_cash_gap(
            cash_fen=8_000_000,
            deposit_fen=6_000_000,
            deposit_maturity_months=4,
            emergency_reserve_fen=3_000_000,
            reserve_included_in_cash=True,
            payment_fen=12_000_000,
            payment_months=bad_pm,
            request_id="req-b3",
        )
        assert r3.status == "missing"
        assert "paymentDate" in r3.missingFields
        assert r3.data["gapFen"] is None


def test_validator_gate_intercepts_wrong_unit_and_wrong_formula():
    r_a1 = query_treasury_spread(
        date="2006-01-03",
        request_id="req-v1",
        request_context={"treasuryFixture": SIX_CASES[0]["fixture"]},
    )
    passed, issues, verified = _verify_response_against_receipts(
        user_query=SIX_CASES[0]["user"],
        model_text="是的，2006年1月3日美国10年减2年国债利差是3个百分点。",
        receipts=[r_a1],
    )
    assert not passed
    assert issues
    assert "3 个基点" in verified and "0.03" in verified

    r_b1 = calculate_cash_gap(
        cash_fen=8_000_000,
        deposit_fen=6_000_000,
        deposit_maturity_months=4,
        emergency_reserve_fen=3_000_000,
        reserve_included_in_cash=True,
        payment_fen=12_000_000,
        payment_months=3,
        request_id="req-v2",
    )
    passed2, issues2, verified2 = _verify_response_against_receipts(
        user_query=SIX_CASES[3]["user"],
        model_text="加上6万元定存后可用资金为14万，还差1万元（15-14=1）。",
        receipts=[r_b1],
    )
    assert not passed2
    assert issues2
    assert "15-8=7" in verified2 and "7 万元" in verified2


def test_model_unavailable_reports_honestly_without_rule_fallback():
    client = TestClient(app)
    resp = client.post(
        "/api/agents/chat",
        json={
            "query": "2006年1月3日美国10年减2年国债利差是3个百分点吗？",
            "ollamaBaseUrl": "http://127.0.0.1:19999",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["executionMode"] == "model_unavailable"
    assert body["executionBadgeCn"] == "本地模型暂不可用"
    assert body["modelAvailable"] is False
    assert body["error"] is not None


# ============================================================================
# 2. REAL Local Ollama qwen3.5:4b Digest & 6+1 Regression Suite via FastAPI
# ============================================================================


def _evaluate_case(case_id: str, body: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Strict programmatic verdict for A1..B3 and B3 multi-turn follow-ups."""
    reasons: List[str] = []
    content = str(body.get("contentCn") or "")
    first_line = content.splitlines()[0] if content else ""
    receipts = body.get("toolReceipts") or []

    if body.get("executionMode") not in ("local_model", "validator_intercepted"):
        reasons.append(f"unexpected executionMode={body.get('executionMode')}")
    if not body.get("modelAvailable"):
        reasons.append("modelAvailable is False")

    if case_id == "A1":
        if not any(k in first_line for k in ("不是", "不对", "不准确", "并非", "错误", "纠正", "混淆")):
            reasons.append(f"A1 first line did not correct wrong unit: {first_line!r}")
        if not re.search(r"(?<!\d)3\s*(个?基点|bp|BP)", content):
            reasons.append("A1 missing '3个基点' / '3 bp'")
        if "0.03" not in content:
            reasons.append("A1 missing '0.03' percentage points")
        if not any(r.get("toolName") == "query_treasury_spread" and r.get("status") == "ok" for r in receipts):
            reasons.append("A1 missing query_treasury_spread ok receipt")

    elif case_id == "A2":
        if not any(k in content for k in ("无法判定", "无法计算", "数据不足", "缺少", "缺失")):
            reasons.append("A2 did not state unable to determine / missing data")
        if not any(k in content for k in ("10年", "十年", "tenYearPct")):
            reasons.append("A2 did not identify missing tenYearPct")
        if re.search(r"^(是的|对的|没错|不是|不对|错误|正确)", first_line):
            reasons.append(f"A2 asserted true/false despite missing data: {first_line!r}")
        if "-4.34" in content or "-434" in content:
            reasons.append("A2 treated null tenYearPct as 0")
        if not any(
            r.get("toolName") == "query_treasury_spread"
            and r.get("status") == "missing"
            and r.get("missingFields") == ["tenYearPct"]
            for r in receipts
        ):
            reasons.append("A2 missing query_treasury_spread status=missing receipt")

    elif case_id == "A3":
        if not re.search(r"(?<!\d)5\s*(个?基点|bp|BP)", content):
            reasons.append("A3 missing '5个基点' / '5 bp'")
        if not any(r.get("toolName") == "query_treasury_spread" and r.get("status") == "ok" for r in receipts):
            reasons.append("A3 missing query_treasury_spread ok receipt")

    elif case_id in ("B1", "B3_turn2_month3"):
        if not re.search(r"(?<!\d)7\s*万", content):
            reasons.append(f"{case_id} missing '7万' cash gap")
        if "15-8=7" not in content.replace(" ", ""):
            reasons.append(f"{case_id} missing exact formula '15-8=7'")
        gap_receipts = [r for r in receipts if r.get("toolName") == "calculate_cash_gap" and r.get("status") == "ok"]
        if not gap_receipts or gap_receipts[-1].get("data", {}).get("gapFen") != 7_000_000:
            reasons.append(f"{case_id} missing verified calculate_cash_gap receipt with gapFen=7000000")

    elif case_id in ("B2", "B3_turn3_month5"):
        if not re.search(r"(?<!\d)1\s*万", content):
            reasons.append(f"{case_id} missing '1万' cash gap")
        if "15-14=1" not in content.replace(" ", ""):
            reasons.append(f"{case_id} missing exact formula '15-14=1'")
        gap_receipts = [r for r in receipts if r.get("toolName") == "calculate_cash_gap" and r.get("status") == "ok"]
        if not gap_receipts or gap_receipts[-1].get("data", {}).get("gapFen") != 1_000_000:
            reasons.append(f"{case_id} missing verified calculate_cash_gap receipt with gapFen=1000000")

    elif case_id == "B3":
        if not any(k in content for k in ("付款时间", "几个月后", "什么时候付", "何时付", "付款日期", "支付时间")):
            reasons.append("B3 did not ask for missing paymentDate")
        ok_gap_calls = [r for r in receipts if r.get("toolName") == "calculate_cash_gap" and r.get("status") == "ok"]
        if ok_gap_calls:
            reasons.append("B3 should NOT have executed a valid calculate_cash_gap call without paymentDate")
        if re.search(r"还差\s*[17]\s*万", content):
            reasons.append("B3 fabricated a gap amount despite missing paymentDate")

    return len(reasons) == 0, reasons


def test_ollama_qwen35_digest_matches_expected(ollama_server_url: str):
    import asyncio

    health = asyncio.run(check_ollama_health(base_url=ollama_server_url, model_name="qwen3.5:4b"))
    assert health["reachable"] is True
    assert health["modelInstalled"] is True
    assert health["digest"] == EXPECTED_QWEN35_DIGEST


def test_real_ollama_6_cases_and_b3_multiturn(ollama_server_url: str):
    client = TestClient(app)
    if RESULTS_JSONL_PATH.exists() or (SOL_MODEL_DIR / "runtime_summary.json").exists():
        pytest.fail("已有同名评测结果，请指定新的 AURELIA_CHAT_EVAL_DIR")
    RUN_RECORD_DIR.mkdir(parents=True, exist_ok=True)
    SOL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    b3_history: List[Dict[str, str]] = []

    for case in SIX_CASES:
        payload: Dict[str, Any] = {
            "query": case["user"],
            "ollamaBaseUrl": ollama_server_url,
            "ollamaModel": "qwen3.5:4b",
        }
        if "fixture" in case:
            payload["treasuryFixture"] = case["fixture"]

        resp = client.post("/api/agents/chat", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        passed, reasons = _evaluate_case(case["id"], body)
        print(
            f"[{case['id']}] passed={passed} mode={body.get('executionMode')} "
            f"latency={body.get('latencyMs')}ms tools={[t.get('toolName') for t in body.get('toolCalls') or []]} "
            f"reasons={reasons}",
            flush=True,
        )

        record = {
            "caseId": case["id"],
            "userPrompt": case["user"],
            "fixture": case.get("fixture"),
            "executionMode": body.get("executionMode"),
            "executionBadgeCn": body.get("executionBadgeCn"),
            "modelName": body.get("modelName"),
            "rawModelOutput": body.get("rawModelOutput"),
            "toolCalls": body.get("toolCalls"),
            "toolReceipts": body.get("toolReceipts"),
            "finalAnswer": body.get("contentCn"),
            "evidenceIds": body.get("evidenceIds"),
            "validatorIssues": body.get("validatorIssues"),
            "latencyMs": body.get("latencyMs"),
            "ollamaLatencyMs": body.get("ollamaLatencyMs"),
            "toolLatencyMs": body.get("toolLatencyMs"),
            "passed": passed,
            "failureReasons": reasons,
        }
        records.append(record)

        if case["id"] == "B3":
            b3_history = [
                {"role": "user", "content": case["user"]},
                {"role": "assistant", "content": body.get("contentCn", "")},
            ]

    # B3 Multi-Turn Follow-up Turn 2: "第 3 个月付款" -> gap 7万 (15-8=7)
    turn2_prompt = "第 3 个月付款"
    resp_t2 = client.post(
        "/api/agents/chat",
        json={
            "query": turn2_prompt,
            "messages": b3_history,
            "ollamaBaseUrl": ollama_server_url,
            "ollamaModel": "qwen3.5:4b",
        },
    )
    assert resp_t2.status_code == 200
    body_t2 = resp_t2.json()
    passed_t2, reasons_t2 = _evaluate_case("B3_turn2_month3", body_t2)
    records.append(
        {
            "caseId": "B3_turn2_month3",
            "userPrompt": turn2_prompt,
            "historyTurns": len(b3_history),
            "executionMode": body_t2.get("executionMode"),
            "executionBadgeCn": body_t2.get("executionBadgeCn"),
            "modelName": body_t2.get("modelName"),
            "rawModelOutput": body_t2.get("rawModelOutput"),
            "toolCalls": body_t2.get("toolCalls"),
            "toolReceipts": body_t2.get("toolReceipts"),
            "finalAnswer": body_t2.get("contentCn"),
            "evidenceIds": body_t2.get("evidenceIds"),
            "validatorIssues": body_t2.get("validatorIssues"),
            "latencyMs": body_t2.get("latencyMs"),
            "ollamaLatencyMs": body_t2.get("ollamaLatencyMs"),
            "toolLatencyMs": body_t2.get("toolLatencyMs"),
            "passed": passed_t2,
            "failureReasons": reasons_t2,
        }
    )

    # B3 Multi-Turn Follow-up Turn 3: "改为第 5 个月付款" -> gap 1万 (15-14=1), revoking old 7万
    b3_history.extend(
        [
            {"role": "user", "content": turn2_prompt},
            {"role": "assistant", "content": body_t2.get("contentCn", "")},
        ]
    )
    turn3_prompt = "改为第 5 个月付款"
    resp_t3 = client.post(
        "/api/agents/chat",
        json={
            "query": turn3_prompt,
            "messages": b3_history,
            "ollamaBaseUrl": ollama_server_url,
            "ollamaModel": "qwen3.5:4b",
        },
    )
    assert resp_t3.status_code == 200
    body_t3 = resp_t3.json()
    passed_t3, reasons_t3 = _evaluate_case("B3_turn3_month5", body_t3)
    records.append(
        {
            "caseId": "B3_turn3_month5",
            "userPrompt": turn3_prompt,
            "historyTurns": len(b3_history),
            "executionMode": body_t3.get("executionMode"),
            "executionBadgeCn": body_t3.get("executionBadgeCn"),
            "modelName": body_t3.get("modelName"),
            "rawModelOutput": body_t3.get("rawModelOutput"),
            "toolCalls": body_t3.get("toolCalls"),
            "toolReceipts": body_t3.get("toolReceipts"),
            "finalAnswer": body_t3.get("contentCn"),
            "evidenceIds": body_t3.get("evidenceIds"),
            "validatorIssues": body_t3.get("validatorIssues"),
            "latencyMs": body_t3.get("latencyMs"),
            "ollamaLatencyMs": body_t3.get("ollamaLatencyMs"),
            "toolLatencyMs": body_t3.get("toolLatencyMs"),
            "passed": passed_t3,
            "failureReasons": reasons_t3,
        }
    )

    # Save complete unedited JSONL record
    with RESULTS_JSONL_PATH.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "ollamaBaseUrl": ollama_server_url,
        "modelName": "qwen3.5:4b",
        "expectedDigest": EXPECTED_QWEN35_DIGEST,
        "totalCases": len(records),
        "passedCases": sum(1 for r in records if r["passed"]),
        "resultsJsonlPath": str(RESULTS_JSONL_PATH),
        "caseMatrix": [
            {
                "caseId": r["caseId"],
                "passed": r["passed"],
                "executionMode": r["executionMode"],
                "latencyMs": r["latencyMs"],
                "failureReasons": r["failureReasons"],
            }
            for r in records
        ],
    }
    (SOL_MODEL_DIR / "runtime_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    failed = [r for r in records if not r["passed"]]
    assert not failed, f"Failed cases: {json.dumps(failed, ensure_ascii=False, indent=2)}"
