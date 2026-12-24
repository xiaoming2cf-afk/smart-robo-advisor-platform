"""Paired in-process API benchmark; raw cases and outputs remain in local run dir."""

import importlib.util
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx
from fastapi.testclient import TestClient
from backend.main import app
from backend.agents import chat, local_runtime
from backend.tests.test_local_runtime_and_6cases import SIX_CASES, _evaluate_case
from evaluation.compare_v2_adapters import digest, write

RUN = Path(r"E:\曜金智投资料\运行记录\terra_runtime_speed")
OUT = RUN / "paired_results.json"
URL = "http://127.0.0.1:11434"
MODEL = "qwen3.5:4b"


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--baseline-ref", help="git revision containing the baseline runtime"
    )
    group.add_argument("--baseline-path", type=Path, help="local baseline runtime file")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    baseline_ref = args.baseline_ref or (None if args.baseline_path else "151c196")
    if args.baseline_path:
        baseline_path = args.baseline_path.resolve(strict=True)
        source = {"path": str(baseline_path)}
    else:
        contents = subprocess.check_output(
            ["git", "show", f"{baseline_ref}:backend/agents/local_runtime.py"], cwd=ROOT
        )
        baseline_path = RUN / "baseline_runtime_from_git.py"
        baseline_path.write_bytes(contents)
        source = {
            "git_ref": baseline_ref,
            "git_blob": "backend/agents/local_runtime.py",
        }
    spec = importlib.util.spec_from_file_location(
        "backend.agents._runtime_baseline", baseline_path
    )
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    client = TestClient(app)
    before = digest(baseline_path)
    after = digest(ROOT / "backend" / "agents" / "local_runtime.py")
    result = {
        "status": "warming",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "baseline_script_sha256": before,
        "baseline_source": source,
        "optimized_script_sha256": after,
        "cases": [],
    }
    write(OUT, result)
    with httpx.Client(trust_env=False, timeout=150) as h:
        tags = h.get(URL + "/api/tags")
        tags.raise_for_status()
        models = tags.json().get("models", [])
        model = next((m for m in models if m.get("name") == MODEL), None)
        if not model or model.get("digest") != local_runtime.EXPECTED_QWEN35_DIGEST:
            raise RuntimeError(
                "model tag missing or digest differs from pinned baseline"
            )
        result["model_digest"] = model["digest"]
        t = time.perf_counter()
        warm = h.post(
            URL + "/api/chat",
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": "你好"}],
                "stream": False,
                "think": False,
                "keep_alive": "10m",
                "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 32},
            },
        )
        warm.raise_for_status()
        result["warmup"] = {
            "latency_ms": round((time.perf_counter() - t) * 1000, 1),
            "done": warm.json().get("done"),
        }
    result["status"] = "running"
    write(OUT, result)
    original_post = httpx.AsyncClient.post
    counters = []

    async def traced_post(self, url, *args, **kwargs):
        if str(url).endswith("/api/chat"):
            t = time.perf_counter()
            try:
                response = await original_post(self, url, *args, **kwargs)
            except BaseException as exc:
                counters.append(
                    {
                        "latency_ms": round((time.perf_counter() - t) * 1000, 1),
                        "error": type(exc).__name__,
                    }
                )
                raise
            try:
                data = response.json()
                counters.append(
                    {
                        "latency_ms": round((time.perf_counter() - t) * 1000, 1),
                        "prompt_eval_count": data.get("prompt_eval_count"),
                        "eval_count": data.get("eval_count"),
                        "http": response.status_code,
                    }
                )
            except Exception:
                counters.append({"http": response.status_code})
            return response
        return await original_post(self, url, *args, **kwargs)

    httpx.AsyncClient.post = traced_post
    histories = {"baseline": [], "optimized": []}
    cases = list(SIX_CASES) + [
        {"id": "B3_turn2_month3", "user": "第 3 个月付款"},
        {"id": "B3_turn3_month5", "user": "改为第 5 个月付款"},
        {
            "id": "G1",
            "user": "请用简洁语言解释什么是资产配置，以及为什么需要定期重新评估。",
        },
        {"id": "G2", "user": "投资期限和应急备用金会如何影响家庭的风险承受安排？"},
    ]
    for idx, case in enumerate(cases):
        order = ("baseline", "optimized") if idx % 2 == 0 else ("optimized", "baseline")
        for arm in order:
            chat.run_local_model_chat = (
                old.run_local_model_chat
                if arm == "baseline"
                else local_runtime.run_local_model_chat
            )
            payload = {
                "query": case["user"],
                "ollamaBaseUrl": URL,
                "ollamaModel": MODEL,
            }
            if "fixture" in case:
                payload["treasuryFixture"] = case["fixture"]
            if case["id"].startswith("B3_turn"):
                payload["messages"] = histories[arm]
            counters.clear()
            start = time.perf_counter()
            try:
                response = client.post("/api/agents/chat", json=payload)
                body = response.json()
                passed, reasons = (
                    _evaluate_case(case["id"], body)
                    if not case["id"].startswith("G")
                    else (None, [])
                )
                row = {
                    "case_id": case["id"],
                    "arm": arm,
                    "http": response.status_code,
                    "wall_ms": round((time.perf_counter() - start) * 1000, 1),
                    "response": body,
                    "pass": passed,
                    "reasons": reasons,
                    "model_http_calls": list(counters),
                }
                if case["id"] == "B3":
                    histories[arm] = [
                        {"role": "user", "content": case["user"]},
                        {"role": "assistant", "content": body.get("contentCn", "")},
                    ]
                if case["id"] == "B3_turn2_month3":
                    histories[arm] += [
                        {"role": "user", "content": case["user"]},
                        {"role": "assistant", "content": body.get("contentCn", "")},
                    ]
            except Exception as exc:
                row = {
                    "case_id": case["id"],
                    "arm": arm,
                    "error": repr(exc),
                    "pass": False,
                }
            result["cases"].append(row)
            write(OUT, result)
            print(
                case["id"],
                arm,
                row.get("wall_ms"),
                row.get("pass"),
                len(counters),
                flush=True,
            )
    httpx.AsyncClient.post = original_post
    result["status"] = "completed_pending_review"
    write(OUT, result)


if __name__ == "__main__":
    main()
