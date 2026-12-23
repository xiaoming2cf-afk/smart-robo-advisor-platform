"""
Aurelia Wealth · 曜金智投 — S12 Local Runtime Performance Benchmark (`evaluation/perf_benchmark.py`).

Pre-registers latency, memory, and idempotency targets, then measures on the real local machine:
  1. Cold start (isolated in-memory SQLite `HouseholdLedger` + FastAPI `TestClient`)
  2. Warm requests (30 iterations each): `/api/health`, `/api/v2/accounts/{id}/snapshot`,
     `/api/v2/accounts/{id}/calendar` — reporting P50, P95, mean, min, max (ms)
  3. Concurrent idempotency (8 simultaneous threads submitting identical `Idempotency-Key`
     order/proposal writes) — verifying `duplicate_writes == 0`
  4. Peak process RSS memory (MB) via Windows `GetProcessMemoryInfo` (or `tracemalloc` fallback)
     and GPU VRAM telemetry via `nvidia-smi` (if available)

Outputs: `evaluation/s12_perf_benchmark.json`. Exits `0` only if ALL targets pass.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import ctypes.wintypes
import json
import math
import shutil
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUTPUT_PATH = REPO_ROOT / "evaluation" / "s12_perf_benchmark.json"

TARGETS: Dict[str, Any] = {
    "cold_start_ms_max": 5000.0,
    "health_p95_ms_max": 100.0,
    "snapshot_p95_ms_max": 250.0,
    "calendar_p95_ms_max": 250.0,
    "concurrent_idempotent_duplicate_writes_max": 0,
}


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 3)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 3)


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    return {
        "min_ms": round(min(values), 3),
        "p50_ms": _percentile(values, 50.0),
        "p95_ms": _percentile(values, 95.0),
        "mean_ms": round(sum(values) / len(values), 3),
        "max_ms": round(max(values), 3),
    }


def _get_peak_rss_mb() -> float:
    """Measure real peak RSS memory on Windows via GetProcessMemoryInfo (MB)."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
            return round(float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    _, peak = tracemalloc.get_traced_memory()
    return round(float(peak) / (1024.0 * 1024.0), 2)


def _get_gpu_vram() -> Optional[Dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [exe, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "gpu_name": parts[0],
            "memory_used_mib": int(parts[1]),
            "memory_total_mib": int(parts[2]),
        }
    except Exception:
        return None


def run_benchmark(iterations: int = 30, concurrency: int = 8) -> Dict[str, Any]:
    tracemalloc.start()
    started_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    # 1. Cold start measurement (isolated in-memory SQLite + FastAPI TestClient)
    t0 = time.perf_counter()
    from fastapi.testclient import TestClient
    from backend.main import app
    from backend.memory.household_ledger import HouseholdLedger, set_default_ledger

    ledger = HouseholdLedger(":memory:")
    set_default_ledger(ledger)
    client = TestClient(app)

    sess = client.post(
        "/api/v2/sessions/issue",
        json={"principal": "perf_client", "role": "client"},
    ).json()["data"]
    hdr = {"X-Session-Token": sess["token"]}

    hh = client.post(
        "/api/v2/households",
        headers=hdr,
        json={"template_id": "H_BASE", "name": "性能基准家庭"},
    ).json()["data"]
    acc_id = hh["account_id"]

    cold_bill = client.post(
        f"/api/v2/accounts/{acc_id}/bills",
        headers=hdr,
        json={"purpose": "基准测试学费", "amount_fen": 12_000_000, "due_month": 3},
    ).json()["data"]
    bill_id = cold_bill["bill_id"]
    cold_start_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Warm requests (30 iterations per endpoint)
    health_ms: List[float] = []
    snapshot_ms: List[float] = []
    calendar_ms: List[float] = []

    for _ in range(iterations):
        ts = time.perf_counter()
        r = client.get("/api/health")
        assert r.status_code == 200
        health_ms.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        r = client.get(f"/api/v2/accounts/{acc_id}/snapshot", headers=hdr)
        assert r.status_code == 200
        snapshot_ms.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        r = client.get(f"/api/v2/accounts/{acc_id}/calendar", headers=hdr)
        assert r.status_code == 200
        calendar_ms.append((time.perf_counter() - ts) * 1000.0)

    # 3. Concurrent idempotency test (8 threads submitting same Idempotency-Key)
    idem_key = "perf_idem_key_001"
    payload = {"bill_id": bill_id, "payment_fact_confirmed": True}

    def _submit(_idx: int) -> Dict[str, Any]:
        ts = time.perf_counter()
        resp = client.post(
            f"/api/v2/accounts/{acc_id}/proposals",
            headers={**hdr, "Idempotency-Key": idem_key},
            json=payload,
        )
        dt = (time.perf_counter() - ts) * 1000.0
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        prop_id = ((body.get("data") or {}).get("proposal") or {}).get("proposal_id")
        return {"status_code": resp.status_code, "latency_ms": dt, "proposal_id": prop_id}

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        conc_results = list(pool.map(_submit, range(concurrency)))

    conc_latencies = [r["latency_ms"] for r in conc_results]
    unique_prop_ids = sorted({r["proposal_id"] for r in conc_results if r["proposal_id"]})
    duplicate_writes = max(0, len(unique_prop_ids) - 1)

    peak_rss_mb = _get_peak_rss_mb()
    gpu_info = _get_gpu_vram()

    health_s = _stats(health_ms)
    snap_s = _stats(snapshot_ms)
    cal_s = _stats(calendar_ms)
    conc_s = _stats(conc_latencies)

    checks = {
        "cold_start_ok": cold_start_ms <= TARGETS["cold_start_ms_max"],
        "health_p95_ok": health_s["p95_ms"] <= TARGETS["health_p95_ms_max"],
        "snapshot_p95_ok": snap_s["p95_ms"] <= TARGETS["snapshot_p95_ms_max"],
        "calendar_p95_ok": cal_s["p95_ms"] <= TARGETS["calendar_p95_ms_max"],
        "concurrent_idempotency_ok": duplicate_writes <= TARGETS["concurrent_idempotent_duplicate_writes_max"],
    }
    all_passed = all(checks.values())

    report: Dict[str, Any] = {
        "schema_version": "s12_perf_benchmark.v1",
        "started_at": started_at,
        "status": "PASS" if all_passed else "FAIL",
        "targets": TARGETS,
        "checks": checks,
        "iterations": iterations,
        "concurrency": concurrency,
        "measurements": {
            "cold_start_ms": cold_start_ms,
            "health": health_s,
            "snapshot": snap_s,
            "calendar": cal_s,
            "concurrent_idempotent_proposals": {
                **conc_s,
                "threads": concurrency,
                "status_codes": [r["status_code"] for r in conc_results],
                "unique_proposal_ids": unique_prop_ids,
                "duplicate_writes": duplicate_writes,
            },
            "peak_rss_mb": peak_rss_mb,
            "gpu_vram": gpu_info,
        },
        "model_queue_note": "Local Ollama qwen3.5:4b runs out-of-process; measured separately in evaluation/t056_base_model_log.jsonl.",
    }

    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run_benchmark(iterations=30, concurrency=8)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
